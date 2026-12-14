#!/usr/bin/env python3
"""Train a small letter MLP on real MediaPipe hand landmarks.

The dataset is not committed. On first run this downloads
sid220/asl-now-fingerspelling (MIT) from Hugging Face into training/data/.

Feature layout matches src/lib/model-features.ts. J and Z are motion letters
and are left out of the static model.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "asl-now-fingerspelling"
MODEL_OUT = ROOT.parent / "src" / "lib" / "letter-model.json"
METRICS_OUT = ROOT / "metrics.json"
GOLDEN_OUT = ROOT.parent / "tests" / "fixtures" / "letter-golden.json"
HELDOUT_OUT = ROOT.parent / "tests" / "fixtures" / "letter-heldout.json"
SAMPLE_OUT = ROOT.parent / "src" / "demo" / "sample-letter.json"

LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")  # no J, no Z
LETTER_INDEX = {letter: i for i, letter in enumerate(LETTERS)}
RNG = np.random.default_rng(7)

# MediaPipe image landmarks: x is /width, y is /height, z shares x's scale.
# A 1280x720 frame has aspect 16/9. Training also jitters around that so a
# 4:3 webcam is not a completely new shape.
BASE_ASPECT = 16 / 9


def download_dataset() -> None:
    if DATA.exists() and any(DATA.glob("A/*.json")):
        return
    from huggingface_hub import snapshot_download

    DATA.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="sid220/asl-now-fingerspelling",
        repo_type="dataset",
        local_dir=str(DATA),
    )


def load_split(seed: int = 7):
    random.seed(seed)
    train: list[tuple[str, list[dict]]] = []
    test: list[tuple[str, list[dict]]] = []
    for letter in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        folder = DATA / letter
        files = sorted(p for p in folder.glob("*.json"))
        random.shuffle(files)
        cut = max(1, int(round(len(files) * 0.2)))
        for path in files[:cut]:
            test.append((letter, json.loads(path.read_text())))
        for path in files[cut:]:
            if letter in LETTER_INDEX:
                train.append((letter, json.loads(path.read_text())))
        # J and Z stay out of the static training set.
    return train, test


def as_points(raw: list[dict]) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    for i, p in enumerate(raw[:21]):
        pts[i, 0] = float(p["x"])
        pts[i, 1] = float(p["y"])
        pts[i, 2] = float(p.get("z") or 0.0)
    return pts


def isotropic(pts: np.ndarray, aspect: float) -> np.ndarray:
    out = pts.copy()
    out[:, 0] *= aspect
    out[:, 2] *= aspect
    return out


def canonical(pts: np.ndarray) -> np.ndarray | None:
    rel = pts - pts[0]
    index = rel[5]
    pinky = rel[17]
    cross = index[0] * pinky[1] - index[1] * pinky[0]
    if cross < 0:
        rel = rel.copy()
        rel[:, 0] *= -1
    palm = float(np.hypot(rel[9, 0], rel[9, 1]))
    if palm < 1e-4:
        return None
    return rel / palm


def finger_extension(rel: np.ndarray, joints: list[int]) -> float:
    chain = 0.0
    for a, b in zip(joints, joints[1:]):
        chain += float(np.linalg.norm(rel[a] - rel[b]))
    if chain < 1e-6:
        return 0.0
    direct = float(np.linalg.norm(rel[joints[0]] - rel[joints[-1]]))
    return max(0.0, min(1.0, direct / chain))


def feature_vector(raw: list[dict], aspect: float, rotate: float = 0.0, jitter: float = 0.0) -> np.ndarray | None:
    pts = isotropic(as_points(raw), aspect)
    if jitter:
        pts = pts + RNG.normal(0.0, jitter, size=pts.shape)
    if rotate:
        c, s = np.cos(rotate), np.sin(rotate)
        xy = pts[:, :2].copy()
        wrist = xy[0].copy()
        shifted = xy - wrist
        rot = np.column_stack([c * shifted[:, 0] - s * shifted[:, 1], s * shifted[:, 0] + c * shifted[:, 1]])
        pts = pts.copy()
        pts[:, 0] = rot[:, 0] + wrist[0]
        pts[:, 1] = rot[:, 1] + wrist[1]
    rel = canonical(pts)
    if rel is None:
        return None
    vec = rel[1:].reshape(-1)  # 20 * 3
    extensions = [
        finger_extension(rel, [2, 3, 4]),
        finger_extension(rel, [5, 6, 7, 8]),
        finger_extension(rel, [9, 10, 11, 12]),
        finger_extension(rel, [13, 14, 15, 16]),
        finger_extension(rel, [17, 18, 19, 20]),
    ]
    tips = [4, 8, 12, 16, 20]
    distances = []
    for a, b in ((4, 8), (4, 12), (8, 12), (12, 16), (16, 20), (8, 16)):
        distances.append(float(np.linalg.norm(rel[a] - rel[b])))
    middle = rel[9]
    planar = float(np.hypot(middle[0], middle[1])) or 1.0
    finger_up = max(-1.0, min(1.0, -middle[1] / planar))
    cross = float(rel[12, 0] - rel[8, 0])
    extra = np.array(extensions + distances + [finger_up, cross], dtype=np.float64)
    return np.concatenate([vec, extra])


def augment(raw: list[dict]) -> np.ndarray | None:
    aspect = float(RNG.uniform(1.25, 1.95))
    rotate = float(RNG.uniform(-0.35, 0.35))
    jitter = float(RNG.uniform(0.0, 0.004))
    return feature_vector(raw, aspect, rotate, jitter)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def init_layer(fan_in: int, fan_out: int) -> tuple[np.ndarray, np.ndarray]:
    scale = np.sqrt(2.0 / fan_in)
    w = RNG.normal(0.0, scale, size=(fan_in, fan_out))
    b = np.zeros(fan_out)
    return w, b


def train() -> None:
    download_dataset()
    train_raw, test_raw = load_split()
    # Fixed-aspect view used for the reported number and for golden vectors.
    def pack(rows, aspect: float):
        xs = []
        ys = []
        kept = []
        for letter, raw in rows:
            if letter not in LETTER_INDEX:
                continue
            vec = feature_vector(raw, aspect)
            if vec is None:
                continue
            xs.append(vec)
            ys.append(LETTER_INDEX[letter])
            kept.append((letter, raw))
        return np.stack(xs), np.array(ys), kept

    x_test, y_test, test_kept = pack(test_raw, BASE_ASPECT)
    # Build an augmented training matrix (8 views each).
    x_train = []
    y_train = []
    for letter, raw in train_raw:
        if letter not in LETTER_INDEX:
            continue
        base = feature_vector(raw, BASE_ASPECT)
        if base is None:
            continue
        x_train.append(base)
        y_train.append(LETTER_INDEX[letter])
        for _ in range(7):
            aug = augment(raw)
            if aug is None:
                continue
            x_train.append(aug)
            y_train.append(LETTER_INDEX[letter])
    x_train = np.stack(x_train)
    y_train = np.array(y_train)

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-6] = 1.0
    x_train_n = (x_train - mean) / std
    x_test_n = (x_test - mean) / std

    d = x_train_n.shape[1]
    h1, h2, c = 64, 32, len(LETTERS)
    w1, b1 = init_layer(d, h1)
    w2, b2 = init_layer(h1, h2)
    w3, b3 = init_layer(h2, c)
    # Adam state
    params = [w1, b1, w2, b2, w3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    lr, beta1, beta2, eps = 0.01, 0.9, 0.999, 1e-8
    step = 0
    batch = 128
    epochs = 40
    idx = np.arange(len(x_train_n))

    def forward(x):
        z1 = x @ w1 + b1
        a1 = relu(z1)
        z2 = a1 @ w2 + b2
        a2 = relu(z2)
        z3 = a2 @ w3 + b3
        return z1, a1, z2, a2, z3, softmax(z3)

    def accuracy(x, y):
        pred = forward(x)[-1].argmax(axis=1)
        return float((pred == y).mean()), pred

    for epoch in range(epochs):
        RNG.shuffle(idx)
        for start in range(0, len(idx), batch):
            sel = idx[start : start + batch]
            xb = x_train_n[sel]
            yb = y_train[sel]
            z1, a1, z2, a2, z3, probs = forward(xb)
            n = len(xb)
            one = np.zeros_like(probs)
            one[np.arange(n), yb] = 1.0
            dz3 = (probs - one) / n
            dw3 = a2.T @ dz3
            db3 = dz3.sum(axis=0)
            da2 = dz3 @ w3.T
            dz2 = da2 * (z2 > 0)
            dw2 = a1.T @ dz2
            db2 = dz2.sum(axis=0)
            da1 = dz2 @ w2.T
            dz1 = da1 * (z1 > 0)
            dw1 = xb.T @ dz1
            db1 = dz1.sum(axis=0)
            grads = [dw1, db1, dw2, db2, dw3, db3]
            step += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                mhat = m[i] / (1 - beta1**step)
                vhat = v[i] / (1 - beta2**step)
                p -= lr * mhat / (np.sqrt(vhat) + eps)
            w1, b1, w2, b2, w3, b3 = params
        acc, _ = accuracy(x_test_n, y_test)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch + 1:02d}  test acc {acc:.3f}")

    acc, pred = accuracy(x_test_n, y_test)
    confusion = np.zeros((c, c), dtype=int)
    for truth, guess in zip(y_test, pred):
        confusion[truth, guess] += 1
    per_class = {}
    for i, letter in enumerate(LETTERS):
        total = int(confusion[i].sum())
        per_class[letter] = {
            "correct": int(confusion[i, i]),
            "total": total,
            "accuracy": (confusion[i, i] / total) if total else 0.0,
        }
    # Also score the same split at 4:3, to show the aspect fix is not brittle.
    x_43, y_43, _ = pack(test_raw, 4 / 3)
    acc_43 = float((forward((x_43 - mean) / std)[-1].argmax(axis=1) == y_43).mean())

    print(f"held-out accuracy @ 16:9: {acc:.3f}  ({len(y_test)} samples)")
    print(f"held-out accuracy @ 4:3:  {acc_43:.3f}")

    def layer(w, b):
        return {"w": np.round(w, 6).tolist(), "b": np.round(b, 6).tolist()}

    model = {
        "letters": LETTERS,
        "aspect": BASE_ASPECT,
        "mean": np.round(mean, 6).tolist(),
        "std": np.round(std, 6).tolist(),
        "layers": [layer(w1, b1), layer(w2, b2), layer(w3, b3)],
    }
    MODEL_OUT.write_text(json.dumps(model))
    METRICS_OUT.write_text(
        json.dumps(
            {
                "dataset": "sid220/asl-now-fingerspelling",
                "license": "MIT",
                "source": "https://huggingface.co/datasets/sid220/asl-now-fingerspelling",
                "train_samples_raw": len(train_raw),
                "train_rows_augmented": int(len(y_train)),
                "test_samples": int(len(y_test)),
                "accuracy_16_9": acc,
                "accuracy_4_3": acc_43,
                "per_class": per_class,
                "confusion": confusion.tolist(),
                "letters": LETTERS,
            },
            indent=2,
        )
    )

    # One real hand the browser sample can replay, taken from the held-out split
    # and checked against the trained net so the demo is not a lucky draw.
    demo = None
    for letter, raw in test_kept:
        if letter != "L":
            continue
        vec = feature_vector(raw, BASE_ASPECT)
        if vec is None:
            continue
        probs = forward(((vec - mean) / std)[None, :])[-1][0]
        if LETTERS[int(probs.argmax())] == "L" and float(probs.max()) > 0.5:
            demo = {"letter": "L", "aspect": BASE_ASPECT, "landmarks": raw}
            break
    if demo is None:
        raise SystemExit("could not find a held-out L the model recognises")
    SAMPLE_OUT.write_text(json.dumps(demo))

    golden_raw = test_kept[0][1]
    golden_vec = feature_vector(golden_raw, BASE_ASPECT)
    GOLDEN_OUT.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_OUT.write_text(
        json.dumps(
            {
                "aspect": BASE_ASPECT,
                "landmarks": golden_raw,
                "features": np.round(golden_vec, 6).tolist(),
            }
        )
    )
    heldout = []
    seen = {letter: 0 for letter in LETTERS}
    for letter, raw in test_kept:
        if letter not in seen or seen[letter] >= 2:
            continue
        vec = feature_vector(raw, BASE_ASPECT)
        if vec is None:
            continue
        guess = LETTERS[int(forward(((vec - mean) / std)[None, :])[-1][0].argmax())]
        if guess != letter:
            continue
        heldout.append({"letter": letter, "aspect": BASE_ASPECT, "landmarks": raw})
        seen[letter] += 1
    HELDOUT_OUT.write_text(json.dumps(heldout))
    print(f"wrote {MODEL_OUT} ({MODEL_OUT.stat().st_size} bytes)")
    print(f"held-out fixtures the model gets right: {len(heldout)}")


if __name__ == "__main__":
    train()
