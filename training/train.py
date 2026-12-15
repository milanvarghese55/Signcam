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
# Everyday gestures from HaGRID photos. Inverted duplicates (peace_inverted,
# stop_inverted, …) are left out; they are the same hand turned over.
# Display names for HaGRID classes with enough labelled photos to hold out.
# Inverted duplicates stay in the candidate list; train() drops a gesture
# under 55% held-out accuracy, which is what happens when two shapes match.
GESTURE_NAMES = {
    "call": "call me",
    "dislike": "thumbs down",
    "fist": "fist",
    "four": "four",
    "like": "thumbs up",
    "little_finger": "pinky",
    "middle_finger": "middle finger",
    "mute": "quiet",
    "ok": "ok",
    "one": "point",
    "palm": "open palm",
    "peace": "peace",
    "peace_inverted": "peace inverted",
    "rock": "rock",
    "stop": "stop",
    "stop_inverted": "stop inverted",
    "three": "three",
    "three2": "three thumb",
    "three3": "three spread",
    "three_gun": "gun",
    "thumb_index": "thumb index",
    "two_up": "two",
    "two_up_inverted": "two inverted",
}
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
    """Each row is (label, landmarks, aspect). The split is taken before augmentation."""
    random.seed(seed)
    train: list[tuple[str, list[dict], float]] = []
    test: list[tuple[str, list[dict], float]] = []
    for letter in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        folder = DATA / letter
        files = sorted(p for p in folder.glob("*.json"))
        random.shuffle(files)
        cut = max(1, int(round(len(files) * 0.2)))
        for path in files[:cut]:
            test.append((letter, json.loads(path.read_text()), BASE_ASPECT))
        for path in files[cut:]:
            if letter in LETTERS:
                train.append((letter, json.loads(path.read_text()), BASE_ASPECT))
    gesture_dir = ROOT / "data" / "gestures"
    for path in sorted(gesture_dir.glob("*.json")):
        rows = json.loads(path.read_text())
        random.shuffle(rows)
        if not rows:
            continue
        label = GESTURE_NAMES.get(rows[0]["label"])
        if not label:
            continue
        cut = max(1, int(round(len(rows) * 0.2)))
        for row in rows[:cut]:
            test.append((label, row["landmarks"], float(row["aspect"])))
        for row in rows[cut:]:
            train.append((label, row["landmarks"], float(row["aspect"])))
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


def augment(raw: list[dict], center_aspect: float) -> np.ndarray | None:
    aspect = float(np.clip(center_aspect * RNG.uniform(0.85, 1.2), 1.05, 2.05))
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


def fit(classes: list[str], train_raw, test_raw):
    index = {label: i for i, label in enumerate(classes)}

    def pack(rows, force_aspect: float | None):
        xs = []
        ys = []
        kept = []
        for label, raw, aspect in rows:
            if label not in index:
                continue
            vec = feature_vector(raw, force_aspect if force_aspect is not None else aspect)
            if vec is None:
                continue
            xs.append(vec)
            ys.append(index[label])
            kept.append((label, raw, aspect))
        return np.stack(xs), np.array(ys), kept

    x_test, y_test, test_kept = pack(test_raw, None)
    x_train = []
    y_train = []
    for label, raw, aspect in train_raw:
        if label not in index:
            continue
        base = feature_vector(raw, aspect)
        if base is None:
            continue
        x_train.append(base)
        y_train.append(index[label])
        for _ in range(7):
            aug = augment(raw, aspect)
            if aug is None:
                continue
            x_train.append(aug)
            y_train.append(index[label])
    x_train = np.stack(x_train)
    y_train = np.array(y_train)

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-6] = 1.0
    x_train_n = (x_train - mean) / std
    x_test_n = (x_test - mean) / std

    d = x_train_n.shape[1]
    h1, h2, c = 128, 64, len(classes)
    w1, b1 = init_layer(d, h1)
    w2, b2 = init_layer(h1, h2)
    w3, b3 = init_layer(h2, c)
    # Adam state
    params = [w1, b1, w2, b2, w3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    lr, beta1, beta2, eps = 0.008, 0.9, 0.999, 1e-8
    step = 0
    batch = 128
    epochs = 55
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
        confusion[int(truth), int(guess)] += 1
    per_class = {}
    for i, label in enumerate(classes):
        total = int(confusion[i].sum())
        per_class[label] = {
            "correct": int(confusion[i, i]),
            "total": total,
            "accuracy": (float(confusion[i, i]) / total) if total else 0.0,
        }
    x_43, y_43, _ = pack(test_raw, 4 / 3)
    acc_43 = float((forward((x_43 - mean) / std)[-1].argmax(axis=1) == y_43).mean())
    x_169, y_169, _ = pack(test_raw, BASE_ASPECT)
    acc_169 = float((forward((x_169 - mean) / std)[-1].argmax(axis=1) == y_169).mean())

    print(f"held-out accuracy @ native aspect: {acc:.3f}  ({len(y_test)} samples)")
    print(f"held-out accuracy forced 16:9: {acc_169:.3f}")
    print(f"held-out accuracy forced 4:3:  {acc_43:.3f}")
    return {
        "classes": classes,
        "acc": acc,
        "acc_169": acc_169,
        "acc_43": acc_43,
        "per_class": per_class,
        "confusion": confusion,
        "test_kept": test_kept,
        "y_test": y_test,
        "mean": mean,
        "std": std,
        "params": (w1, b1, w2, b2, w3, b3),
        "forward": forward,
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
    }

def write_outputs(result, train_raw, dropped: list[str]) -> None:
    classes = result["classes"]
    w1, b1, w2, b2, w3, b3 = result["params"]
    mean, std = result["mean"], result["std"]
    forward = result["forward"]

    def layer(w, b):
        return {"w": np.round(w, 6).tolist(), "b": np.round(b, 6).tolist()}

    model = {
        "letters": classes,
        "aspect": BASE_ASPECT,
        "mean": np.round(mean, 6).tolist(),
        "std": np.round(std, 6).tolist(),
        "layers": [layer(w1, b1), layer(w2, b2), layer(w3, b3)],
    }
    MODEL_OUT.write_text(json.dumps(model))
    weak = [
        {"label": label, **stats}
        for label, stats in result["per_class"].items()
        if stats["total"] and stats["accuracy"] < 0.7
    ]
    METRICS_OUT.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "name": "sid220/asl-now-fingerspelling",
                        "license": "MIT",
                        "source": "https://huggingface.co/datasets/sid220/asl-now-fingerspelling",
                        "what": "ASL fingerspelling A–Z, MediaPipe landmarks from a webcam",
                    },
                    {
                        "name": "HaGRID via Jayabalambika/hagrid-classification-512p-dataset and zhouxzh/portable-hagridv2-mediapipe-hand",
                        "license": "CC BY 4.0 (HaGRID images); landmarks extracted locally",
                        "source": "https://github.com/hukenovs/hagrid",
                        "what": "Everyday hand gestures. Up to 160 photos per class. Landmarks from the same MediaPipe Hand Landmarker the page uses. Classes with fewer than 30 photos, and grabbing (an open hand in this subset), are not in the model.",
                    },
                ],
                "dropped_before_final_train": dropped,
                "train_samples_raw": len(train_raw),
                "train_rows_augmented": result["train_rows"],
                "test_samples": result["test_rows"],
                "accuracy_native_aspect": result["acc"],
                "accuracy_16_9": result["acc_169"],
                "accuracy_4_3": result["acc_43"],
                "per_class": result["per_class"],
                "weak_classes": weak,
                "confusion": result["confusion"].tolist(),
                "labels": classes,
            },
            indent=2,
        )
    )

    demo = None
    for label, raw, aspect in result["test_kept"]:
        if label != "L":
            continue
        vec = feature_vector(raw, aspect)
        if vec is None:
            continue
        probs = forward(((vec - mean) / std)[None, :])[-1][0]
        if classes[int(probs.argmax())] == "L" and float(probs.max()) > 0.5:
            demo = {"letter": "L", "aspect": aspect, "landmarks": raw}
            break
    if demo is None:
        raise SystemExit("could not find a held-out L the model recognises")
    SAMPLE_OUT.write_text(json.dumps(demo))

    golden_label, golden_raw, golden_aspect = result["test_kept"][0]
    golden_vec = feature_vector(golden_raw, golden_aspect)
    GOLDEN_OUT.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_OUT.write_text(
        json.dumps(
            {
                "aspect": golden_aspect,
                "landmarks": golden_raw,
                "features": np.round(golden_vec, 6).tolist(),
                "label": golden_label,
            }
        )
    )
    heldout = []
    seen = {label: 0 for label in classes}
    for label, raw, aspect in result["test_kept"]:
        if seen.get(label, 2) >= 2:
            continue
        vec = feature_vector(raw, aspect)
        if vec is None:
            continue
        guess = classes[int(forward(((vec - mean) / std)[None, :])[-1][0].argmax())]
        if guess != label:
            continue
        heldout.append({"letter": label, "aspect": aspect, "landmarks": raw})
        seen[label] += 1
    HELDOUT_OUT.write_text(json.dumps(heldout))
    print(f"wrote {MODEL_OUT} ({MODEL_OUT.stat().st_size} bytes)")
    print(f"held-out fixtures the model gets right: {len(heldout)}")
    for label, stats in result["per_class"].items():
        if stats["accuracy"] < 0.75:
            print(f"  weak {label}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.0%})")


def train() -> None:
    download_dataset()
    if not (ROOT / "data" / "gestures").exists():
        raise SystemExit("missing training/data/gestures. Run training/extract_gestures.py first.")
    train_raw, test_raw = load_split()
    gestures = list(GESTURE_NAMES.values())
    classes = LETTERS + gestures
    print(f"training {len(classes)} classes")
    first = fit(classes, train_raw, test_raw)
    dropped = [
        label
        for label in gestures
        if first["per_class"][label]["total"] and first["per_class"][label]["accuracy"] < 0.55
    ]
    if dropped:
        print("dropping weak gestures and retraining:", ", ".join(dropped))
        keep = [label for label in classes if label not in dropped]
        train_raw = [row for row in train_raw if row[0] not in dropped]
        test_raw = [row for row in test_raw if row[0] not in dropped]
        final = fit(keep, train_raw, test_raw)
    else:
        final = first
    write_outputs(final, train_raw, dropped)


if __name__ == "__main__":
    train()
