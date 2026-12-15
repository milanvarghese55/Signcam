#!/usr/bin/env python3
"""Add HaGRIDv2 gestures that the first 13-class extract did not cover.

Reads zhouxzh/portable-hagridv2-mediapipe-hand (already downloaded under
/tmp/hagridv2). Each row is a real HaGRID photo. Landmarks are recomputed
with the same Hand Landmarker the page uses, so z matches the webcam path.
Images are not saved. Classes with fewer than 40 photos in this subset
(grip, grabbing, little_finger, middle_finger, no_gesture) are skipped:
a 20% holdout would be a handful of hands.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import mediapipe as mp
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "gestures"
MODEL = Path("/tmp/models/hand_landmarker.task")
PARQUET = Path("/tmp/hagridv2")
WANTED = (
    "peace_inverted",
    "stop_inverted",
    "two_up_inverted",
    "three2",
    "three3",
    "three_gun",
    "thumb_index",
    "mute",
    "little_finger",
    "middle_finger",
    "grabbing",
)
PER_CLASS = 160


def landmarker():
    if not MODEL.exists():
        raise SystemExit(f"missing hand landmarker model at {MODEL}")
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    detector = landmarker()
    kept: dict[str, list[dict]] = {}
    seen = {name: 0 for name in WANTED}
    missed = {name: 0 for name in WANTED}
    for name in WANTED:
        dest = OUT / f"{name}.json"
        if dest.exists():
            rows = json.loads(dest.read_text())
            if len(rows) >= 20:
                print(f"{name}: already {len(rows)}")
                continue
        kept[name] = []
    if not kept:
        print("nothing to extract")
        return
    files = sorted(PARQUET.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files in {PARQUET}")
    for path in files:
        if all(len(rows) >= PER_CLASS for rows in kept.values()):
            break
        print(f"scanning {path.name}", flush=True)
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=16, columns=["gesture_label", "image"]):
            labels = batch.column("gesture_label").to_pylist()
            images = batch.column("image").to_pylist()
            for lab, image in zip(labels, images):
                if lab not in kept or len(kept[lab]) >= PER_CLASS:
                    continue
                seen[lab] += 1
                blob = image["bytes"] if isinstance(image, dict) else None
                if not blob:
                    missed[lab] += 1
                    continue
                im = Image.open(io.BytesIO(blob)).convert("RGB")
                arr = np.asarray(im)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
                result = detector.detect(mp_image)
                if not result.hand_landmarks:
                    missed[lab] += 1
                    continue
                hand = result.hand_landmarks[0]
                width, height = im.size
                kept[lab].append(
                    {
                        "label": lab,
                        "aspect": width / height if height else 1.0,
                        "landmarks": [{"x": p.x, "y": p.y, "z": p.z} for p in hand],
                    }
                )
            if all(len(rows) >= PER_CLASS for rows in kept.values()):
                break
    for name, rows in kept.items():
        dest = OUT / f"{name}.json"
        dest.write_text(json.dumps(rows))
        print(f"{name}: kept {len(rows)} missed {missed[name]} of {seen[name]}")


if __name__ == "__main__":
    main()
