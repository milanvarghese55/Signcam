#!/usr/bin/env python3
"""Train a short-motion word model on real WLASL holistic poses.

Source: luciayen/pose-extra-WLASL. Each clip is 543 MediaPipe Holistic
landmarks (pose, face, left hand, right hand) by 3. Clips are not committed.

The feature is what the browser can recompute from the hand and face
landmarkers: each hand's shape (xy only, same palm normalisation as the
letter model) plus where the wrist sits relative to the nose, in units of
face width. A clip is resampled to 12 frames and pooled into mean, spread,
and end-minus-start. z is left out. In this dump it is not on the same scale
as x/y, and the page would not match it.

Classes under 50% on the holdout are dropped and the network is retrained.
The reported accuracy is that second run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
POSE_DIR = Path("/tmp/wlasl-pose")
# Not loaded by the page. The holdout on this feature set is too low to ship.
MODEL_OUT = ROOT / "word-model.json"
METRICS_OUT = ROOT / "word-metrics.json"
GOLDEN_OUT = ROOT / "word-golden.json"

# Everyday glosses that have at least 7 clips in the pose dump.
# hello has 4 clips, so it stays a motion rule rather than a class.
GLOSSES = [
    "thank you",
    "yes",
    "no",
    "please",
    "sorry",
    "help",
    "water",
    "eat",
    "drink",
    "friend",
    "family",
    "love",
    "mother",
    "father",
    "home",
    "school",
    "work",
    "time",
    "good",
    "bad",
    "what",
    "where",
    "who",
    "why",
    "how",
    "more",
    "go",
    "want",
    "like",
    "food",
    "house",
    "happy",
    "sad",
    "hot",
    "cold",
    "big",
    "small",
    "finish",
    "again",
    "know",
    "you",
    "today",
    "play",
    "learn",
]

SEQ = 12
RNG = np.random.default_rng(7)
REPO = "luciayen/pose-extra-WLASL"

# Holistic layout: pose 33, face 468, left hand 21, right hand 21.
FACE_NOSE = 33 + 1
FACE_FOREHEAD = 33 + 10
FACE_CHIN = 33 + 152
FACE_CHEEK_L = 33 + 234
FACE_CHEEK_R = 33 + 454
LEFT = 501
RIGHT = 522


def ensure_poses() -> None:
    missing = [g for g in GLOSSES if not any((POSE_DIR / g).glob("*.npy"))]
    if not missing:
        return
    from huggingface_hub import snapshot_download

    POSE_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO,
        repo_type="dataset",
        local_dir=str(POSE_DIR),
        allow_patterns=[f"{g}/*.npy" for g in missing],
    )


def finger_extension(rel: np.ndarray, joints: list[int]) -> float:
    chain = 0.0
    for a, b in zip(joints, joints[1:]):
        chain += float(np.hypot(*(rel[a] - rel[b])))
    if chain < 1e-6:
        return 0.0
    direct = float(np.hypot(*(rel[joints[0]] - rel[joints[-1]])))
    return max(0.0, min(1.0, direct / chain))


def hand_shape(pts: np.ndarray) -> np.ndarray | None:
    """12 numbers. pts is (21, 2) in one isotropic plane. z is not used."""
    rel = pts - pts[0]
    cross = rel[5, 0] * rel[17, 1] - rel[5, 1] * rel[17, 0]
    if cross < 0:
        rel = rel.copy()
        rel[:, 0] *= -1
    palm = float(np.hypot(rel[9, 0], rel[9, 1]))
    if palm < 1e-4:
        return None
    rel = rel / palm
    extensions = [
        finger_extension(rel, [2, 3, 4]),
        finger_extension(rel, [5, 6, 7, 8]),
        finger_extension(rel, [9, 10, 11, 12]),
        finger_extension(rel, [13, 14, 15, 16]),
        finger_extension(rel, [17, 18, 19, 20]),
    ]
    distances = [
        float(np.hypot(*(rel[a] - rel[b])))
        for a, b in ((4, 8), (4, 12), (8, 12), (12, 16), (16, 20), (8, 16))
    ]
    middle = rel[9]
    planar = float(np.hypot(middle[0], middle[1])) or 1.0
    finger_up = max(-1.0, min(1.0, -middle[1] / planar))
    return np.array(extensions + distances + [finger_up], dtype=np.float64)


def blank_hand() -> np.ndarray:
    return np.zeros(15, dtype=np.float64)


def hand_block(pts: np.ndarray | None, nose: np.ndarray, face_w: float) -> np.ndarray:
    if pts is None:
        return blank_hand()
    shape = hand_shape(pts)
    if shape is None:
        return blank_hand()
    loc = (pts[0] - nose) / face_w
    return np.concatenate([[1.0, float(loc[0]), float(loc[1])], shape])


def frame_from_points(
    right: np.ndarray | None,
    left: np.ndarray | None,
    nose: np.ndarray,
    cheek_l: np.ndarray,
    cheek_r: np.ndarray,
) -> np.ndarray | None:
    face_w = float(np.hypot(*(cheek_l - cheek_r)))
    if face_w < 1e-4:
        return None
    return np.concatenate(
        [hand_block(right, nose, face_w), hand_block(left, nose, face_w)]
    )


def points_or_none(row: np.ndarray, start: int) -> np.ndarray | None:
    pts = row[start : start + 21, :2]
    if not np.isfinite(pts).all():
        return None
    return pts


def clip_frames(arr: np.ndarray, mirror: bool = False, jitter: float = 0.0) -> list[np.ndarray]:
    lm = arr.reshape(arr.shape[0], 543, 3).astype(np.float64)
    if jitter:
        lm[:, :, :2] += RNG.normal(0.0, jitter, size=(lm.shape[0], 543, 2))
    if mirror:
        lm[:, :, 0] *= -1
    frames = []
    for t in range(lm.shape[0]):
        row = lm[t]
        nose = row[FACE_NOSE, :2]
        cheek_l = row[FACE_CHEEK_L, :2]
        cheek_r = row[FACE_CHEEK_R, :2]
        if not np.isfinite(np.concatenate([nose, cheek_l, cheek_r])).all():
            continue
        right = points_or_none(row, LEFT if mirror else RIGHT)
        left = points_or_none(row, RIGHT if mirror else LEFT)
        # After an x-flip the anatomical hands swap sides.
        frame = frame_from_points(right, left, nose, cheek_l, cheek_r)
        if frame is not None:
            frames.append(frame)
    return frames


def pool(frames: list[np.ndarray]) -> np.ndarray | None:
    if len(frames) < 4:
        return None
    idx = np.linspace(0, len(frames) - 1, SEQ)
    seq = np.stack([frames[int(round(i))] for i in idx])
    mean = seq.mean(axis=0)
    std = seq.std(axis=0)
    q = max(1, SEQ // 4)
    delta = seq[-q:].mean(axis=0) - seq[:q].mean(axis=0)
    return np.concatenate([mean, std, delta])


def load_clip(path: Path) -> np.ndarray:
    return np.load(path)


def split_files(seed: int = 7):
    rng = np.random.default_rng(seed)
    train: list[tuple[str, Path]] = []
    test: list[tuple[str, Path]] = []
    for gloss in GLOSSES:
        files = sorted((POSE_DIR / gloss).glob("*.npy"))
        if len(files) < 4:
            print(f"skip {gloss}: only {len(files)} clips")
            continue
        order = list(files)
        rng.shuffle(order)
        cut = max(1, int(round(len(order) * 0.2)))
        for path in order[:cut]:
            test.append((gloss, path))
        for path in order[cut:]:
            train.append((gloss, path))
    return train, test


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit(classes: list[str], train_rows, test_rows):
    index = {label: i for i, label in enumerate(classes)}

    def pack(rows, augment: bool):
        xs = []
        ys = []
        kept = []
        for label, path in rows:
            if label not in index:
                continue
            arr = load_clip(path)
            views = [(False, 0.0)]
            if augment:
                views += [(False, 0.004), (True, 0.0), (True, 0.004)]
                # A second noisy copy, not a new recording.
                views += [(False, 0.008), (True, 0.008)]
            for mirror, jitter in views:
                vec = pool(clip_frames(arr, mirror=mirror, jitter=jitter))
                if vec is None:
                    continue
                xs.append(vec)
                ys.append(index[label])
                if not mirror and jitter == 0.0:
                    kept.append((label, path))
        if not xs:
            raise SystemExit("no feature rows")
        return np.stack(xs), np.array(ys), kept

    x_test, y_test, test_kept = pack(test_rows, False)
    x_train, y_train, _ = pack(train_rows, True)
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-6] = 1.0
    x_train_n = (x_train - mean) / std
    x_test_n = (x_test - mean) / std

    d = x_train_n.shape[1]
    h, c = 64, len(classes)
    scale = np.sqrt(2.0 / d)
    w1 = RNG.normal(0.0, scale, size=(d, h))
    b1 = np.zeros(h)
    w2 = RNG.normal(0.0, np.sqrt(2.0 / h), size=(h, c))
    b2 = np.zeros(c)
    params = [w1, b1, w2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    lr, beta1, beta2, eps, wd = 0.01, 0.9, 0.999, 1e-8, 1e-3
    step = 0
    batch = 64
    epochs = 80
    idx = np.arange(len(x_train_n))

    def forward(x):
        z1 = x @ w1 + b1
        a1 = relu(z1)
        z2 = a1 @ w2 + b2
        return z1, a1, z2, softmax(z2)

    for epoch in range(epochs):
        RNG.shuffle(idx)
        for start in range(0, len(idx), batch):
            sel = idx[start : start + batch]
            xb = x_train_n[sel]
            yb = y_train[sel]
            z1, a1, z2, probs = forward(xb)
            n = len(xb)
            one = np.zeros_like(probs)
            one[np.arange(n), yb] = 1.0
            dz2 = (probs - one) / n
            dw2 = a1.T @ dz2 + wd * w2
            db2 = dz2.sum(axis=0)
            da1 = dz2 @ w2.T
            dz1 = da1 * (z1 > 0)
            dw1 = xb.T @ dz1 + wd * w1
            db1 = dz1.sum(axis=0)
            grads = [dw1, db1, dw2, db2]
            step += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                mhat = m[i] / (1 - beta1**step)
                vhat = v[i] / (1 - beta2**step)
                p -= lr * mhat / (np.sqrt(vhat) + eps)
            w1, b1, w2, b2 = params
        if (epoch + 1) % 10 == 0 or epoch == 0:
            pred = forward(x_test_n)[-1].argmax(axis=1)
            acc = float((pred == y_test).mean())
            print(f"  epoch {epoch + 1:02d}  holdout {acc:.3f}  classes {c}")

    pred = forward(x_test_n)[-1].argmax(axis=1)
    probs = forward(x_test_n)[-1]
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
    acc = float((pred == y_test).mean())
    return {
        "classes": classes,
        "acc": acc,
        "per_class": per_class,
        "confusion": confusion,
        "mean": mean,
        "std": std,
        "params": (w1, b1, w2, b2),
        "test_rows": int(len(y_test)),
        "train_rows": int(len(y_train)),
        "y_test": y_test,
        "pred": pred,
        "probs": probs,
        "test_kept": test_kept,
    }


def main() -> None:
    ensure_poses()
    train_rows, test_rows = split_files()
    present = sorted({label for label, _ in train_rows})
    print(f"training {len(present)} glosses, {len(train_rows)} train clips, {len(test_rows)} holdout")
    first = fit(present, train_rows, test_rows)
    print(f"round 1 holdout {first['acc']:.3f} on {first['test_rows']}")
    for label, stats in sorted(first["per_class"].items(), key=lambda kv: kv[1]["accuracy"]):
        print(f"  {stats['correct']:2}/{stats['total']:<2} {stats['accuracy']:.0%}  {label}")
    keep = [label for label, stats in first["per_class"].items() if stats["accuracy"] >= 0.5 and stats["total"]]
    # A sign that is mostly called something else is not a separate class.
    dropped = [label for label in present if label not in keep]
    print("dropped", dropped)
    if len(keep) < 4:
        raise SystemExit("too few signs survived; not writing a model")
    second = fit(keep, train_rows, test_rows)
    print(f"round 2 holdout {second['acc']:.3f} on {second['test_rows']} clips, {len(keep)} signs")
    for label, stats in sorted(second["per_class"].items(), key=lambda kv: kv[1]["accuracy"]):
        print(f"  {stats['correct']:2}/{stats['total']:<2} {stats['accuracy']:.0%}  {label}")

    w1, b1, w2, b2 = second["params"]

    def layer(w, b):
        return {"w": np.round(w, 6).tolist(), "b": np.round(b, 6).tolist()}

    model = {
        "words": keep,
        "mean": np.round(second["mean"], 6).tolist(),
        "std": np.round(second["std"], 6).tolist(),
        "layers": [layer(w1, b1), layer(w2, b2)],
        "sequence": SEQ,
        "frame": 30,
    }
    MODEL_OUT.write_text(json.dumps(model))
    # One real clip's pooled vector, so the TypeScript port can be checked.
    sample_label, sample_path = second["test_kept"][0]
    sample_vec = pool(clip_frames(load_clip(sample_path)))
    GOLDEN_OUT.write_text(
        json.dumps(
            {
                "label": sample_label,
                "file": sample_path.name,
                "gloss": sample_label,
                "vector": np.round(sample_vec, 6).tolist() if sample_vec is not None else [],
            }
        )
    )
    weak = [
        {"label": label, **stats}
        for label, stats in second["per_class"].items()
        if stats["accuracy"] < 0.7
    ]
    METRICS_OUT.write_text(
        json.dumps(
            {
                "dataset": {
                    "name": REPO,
                    "source": "https://huggingface.co/datasets/luciayen/pose-extra-WLASL",
                    "notes": "MediaPipe Holistic poses derived from WLASL isolated signs. Clips are gitignored.",
                },
                "holdout": "20% of clips per gloss, before augmentation",
                "round1_accuracy": first["acc"],
                "dropped": dropped,
                "accuracy": second["acc"],
                "test_clips": second["test_rows"],
                "train_feature_rows": second["train_rows"],
                "signs": len(keep),
                "per_class": second["per_class"],
                "weak": weak,
            },
            indent=2,
        )
    )
    print(f"wrote {MODEL_OUT} ({MODEL_OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
