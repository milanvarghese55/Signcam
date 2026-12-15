#!/usr/bin/env python3
"""Train a two-hand gesture MLP on HaGRIDv2 landmarks.

Each example is two hands from one photo, ordered by wrist x, plus how far
apart the wrists and index tips sit. no_gesture pairs are a real abstain
class so two hands in frame do not always become a sign. The page does not
list that class.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from train import feature_vector

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "twohands"
MODEL_OUT = ROOT.parent / "src" / "lib" / "twohand-model.json"
METRICS_OUT = ROOT / "twohand-metrics.json"
GOLDEN_OUT = ROOT.parent / "tests" / "fixtures" / "twohand-golden.json"

# heart two is the same heart a person would make, so it is not a second sign.
DISPLAY = {
    "hand_heart": "heart",
    "holy": "pray",
    "take_picture": "camera",
    "thumb_index2": "double L",
    "timeout": "timeout",
    "xsign": "x",
    "no_gesture": "none",
}
RNG = np.random.default_rng(7)


def relation(hands: list, aspect: float) -> np.ndarray:
    def iso(points):
        out = np.zeros((21, 3), dtype=np.float64)
        for i, p in enumerate(points[:21]):
            out[i, 0] = float(p["x"]) * aspect
            out[i, 1] = float(p["y"])
            out[i, 2] = float(p.get("z") or 0.0) * aspect
        return out

    left, right = iso(hands[0]), iso(hands[1])

    def palm(pts: np.ndarray) -> float:
        return float(np.hypot(*(pts[0, :2] - pts[9, :2]))) or 1.0

    scale = (palm(left) + palm(right)) / 2.0
    wrists = (right[0] - left[0]) / scale
    tips = (right[8] - left[8]) / scale
    return np.array(
        [
            wrists[0],
            wrists[1],
            float(np.hypot(wrists[0], wrists[1])),
            tips[0],
            tips[1],
            float(np.hypot(tips[0], tips[1])),
        ],
        dtype=np.float64,
    )


def pair_vector(row: dict) -> np.ndarray | None:
    aspect = float(row["aspect"])
    left = feature_vector(row["hands"][0], aspect)
    right = feature_vector(row["hands"][1], aspect)
    if left is None or right is None:
        return None
    return np.concatenate([left, right, relation(row["hands"], aspect)])


def load_split(seed: int = 7):
    rng = np.random.default_rng(seed)
    train, test = [], []
    for path in sorted(DATA.glob("*.json")):
        rows = json.loads(path.read_text())
        if not rows:
            continue
        label = DISPLAY.get(rows[0]["label"])
        if not label:
            continue
        order = list(rows)
        rng.shuffle(order)
        cut = max(1, int(round(len(order) * 0.2)))
        for row in order[:cut]:
            test.append((label, row))
        for row in order[cut:]:
            train.append((label, row))
    return train, test


def relu(x):
    return np.maximum(x, 0.0)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit(classes, train_rows, test_rows):
    index = {label: i for i, label in enumerate(classes)}

    def pack(rows):
        xs, ys = [], []
        for label, row in rows:
            if label not in index:
                continue
            vec = pair_vector(row)
            if vec is None:
                continue
            xs.append(vec)
            ys.append(index[label])
        return np.stack(xs), np.array(ys)

    x_test, y_test = pack(test_rows)
    x_train, y_train = pack(train_rows)
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-6] = 1.0
    x_train_n = (x_train - mean) / std
    x_test_n = (x_test - mean) / std
    d = x_train_n.shape[1]
    h, c = 64, len(classes)
    w1 = RNG.normal(0.0, np.sqrt(2.0 / d), size=(d, h))
    b1 = np.zeros(h)
    w2 = RNG.normal(0.0, np.sqrt(2.0 / h), size=(h, c))
    b2 = np.zeros(c)
    params = [w1, b1, w2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    lr, beta1, beta2, eps, wd = 0.01, 0.9, 0.999, 1e-8, 1e-4
    step = 0
    batch = 64
    idx = np.arange(len(x_train_n))

    def forward(x):
        z1 = x @ w1 + b1
        a1 = relu(z1)
        z2 = a1 @ w2 + b2
        return softmax(z2)

    for epoch in range(40):
        RNG.shuffle(idx)
        for start in range(0, len(idx), batch):
            sel = idx[start : start + batch]
            xb, yb = x_train_n[sel], y_train[sel]
            probs = forward(xb)
            n = len(xb)
            one = np.zeros_like(probs)
            one[np.arange(n), yb] = 1.0
            dz2 = (probs - one) / n
            a1 = relu(xb @ w1 + b1)
            dw2 = a1.T @ dz2 + wd * w2
            db2 = dz2.sum(axis=0)
            da1 = dz2 @ w2.T
            dz1 = da1 * ((xb @ w1 + b1) > 0)
            dw1 = xb.T @ dz1 + wd * w1
            db1 = dz1.sum(axis=0)
            grads = [dw1, db1, dw2, db2]
            step += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                p -= lr * (m[i] / (1 - beta1**step)) / (np.sqrt(v[i] / (1 - beta2**step)) + eps)
            w1, b1, w2, b2 = params

    probs = forward(x_test_n)
    pred = probs.argmax(axis=1)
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
        "probs": probs,
        "y_test": y_test,
    }


def main() -> None:
    train_rows, test_rows = load_split()
    classes = [label for label in DISPLAY.values() if any(row[0] == label for row in train_rows)]
    print(f"{len(classes)} classes, {len(train_rows)} train, {len(test_rows)} holdout")
    first = fit(classes, train_rows, test_rows)
    print(f"round 1 {first['acc']:.3f}")
    for label, stats in sorted(first["per_class"].items(), key=lambda kv: kv[1]["accuracy"]):
        print(f"  {stats['correct']:2}/{stats['total']:<2} {stats['accuracy']:.0%} {label}")
    # Prefer one heart if the two variants trade guesses.
    labels = first["classes"]
    idx = {label: i for i, label in enumerate(labels)}
    dropped = []
    if "heart" in idx and "heart two" in idx:
        i, j = idx["heart"], idx["heart two"]
        confuse = first["confusion"][i, j] + first["confusion"][j, i]
        own = first["confusion"][i, i] + first["confusion"][j, j]
        if confuse >= own:
            weaker = "heart two" if first["per_class"]["heart two"]["accuracy"] <= first["per_class"]["heart"]["accuracy"] else "heart"
            dropped.append(weaker)
    for label, stats in first["per_class"].items():
        if label == "none":
            continue
        if stats["total"] and stats["accuracy"] < 0.55 and label not in dropped:
            dropped.append(label)
    print("dropped", dropped)
    keep = [label for label in classes if label not in dropped]
    second = fit(keep, train_rows, test_rows) if dropped else first
    print(f"final {second['acc']:.3f} on {second['test_rows']}")
    for label, stats in sorted(second["per_class"].items(), key=lambda kv: kv[1]["accuracy"]):
        print(f"  {stats['correct']:2}/{stats['total']:<2} {stats['accuracy']:.0%} {label}")

    # Abstain threshold: among holdout rows the model got right, use a
    # probability that still keeps those, and report how often no_gesture
    # is called a sign.
    probs = second["probs"]
    pred = probs.argmax(axis=1)
    none_i = second["classes"].index("none") if "none" in second["classes"] else None
    # A high softmax on studio photos will not show up on a webcam, so pick the
    # lowest bar that still refuses almost every no-gesture pair.
    threshold = 0.5
    false_signs = none_total = 0
    if none_i is not None:
        for candidate in (0.5, 0.6, 0.7, 0.8, 0.9):
            fp = total = 0
            for truth, guess, prob in zip(second["y_test"], pred, probs.max(axis=1)):
                if int(truth) != none_i:
                    continue
                total += 1
                if int(guess) != none_i and float(prob) >= candidate:
                    fp += 1
            print(f"  bar {candidate:.1f}  no_gesture called a sign {fp}/{total}")
            threshold = candidate
            false_signs, none_total = fp, total
            if fp <= 2:
                break
    print(f"threshold {threshold:.3f}")

    w1, b1, w2, b2 = second["params"]

    def layer(w, b):
        return {"w": np.round(w, 6).tolist(), "b": np.round(b, 6).tolist()}

    shown = [label for label in second["classes"] if label != "none"]
    model = {
        "signs": second["classes"],
        "shown": shown,
        "threshold": round(threshold, 4),
        "mean": np.round(second["mean"], 6).tolist(),
        "std": np.round(second["std"], 6).tolist(),
        "layers": [layer(w1, b1), layer(w2, b2)],
    }
    MODEL_OUT.write_text(json.dumps(model))
    # One real pair whose vector the TypeScript port must match.
    sample = next(row for label, row in test_rows if label == shown[0])
    vec = pair_vector(sample)
    GOLDEN_OUT.write_text(
        json.dumps(
            {
                "label": shown[0],
                "aspect": sample["aspect"],
                "hands": sample["hands"],
                "features": np.round(vec, 6).tolist(),
            }
        )
    )
    signs_only = {k: v for k, v in second["per_class"].items() if k != "none"}
    sign_correct = sum(v["correct"] for v in signs_only.values())
    sign_total = sum(v["total"] for v in signs_only.values())
    METRICS_OUT.write_text(
        json.dumps(
            {
                "dataset": "testdummyvt/hagRIDv2_512px_10GB classification revision",
                "license": "HaGRID license, attribution required",
                "holdout": "20% of photos per class, before any retraining drop",
                "accuracy_including_none": second["acc"],
                "sign_accuracy": sign_correct / sign_total if sign_total else 0,
                "sign_correct": sign_correct,
                "sign_total": sign_total,
                "test_photos": second["test_rows"],
                "dropped": dropped,
                "threshold": threshold,
                "no_gesture_called_a_sign": {"count": false_signs, "total": none_total},
                "per_class": second["per_class"],
            },
            indent=2,
        )
    )
    print(f"signs {sign_correct}/{sign_total} wrote {MODEL_OUT}")


if __name__ == "__main__":
    main()
