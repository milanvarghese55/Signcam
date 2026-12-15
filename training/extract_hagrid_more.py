#!/usr/bin/env python3
"""Landmark the HaGRIDv2 classes that the portable export barely had.

Reads the classification parquets of testdummyvt/hagRIDv2_512px_10GB from
/tmp/hagrid10 (not committed). Keeps up to 160 hands per class, using the
same Hand Landmarker as the page. Two-hand signs keep both hands, ordered
by wrist x. Images are not saved.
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
PARQUET = Path("/tmp/hagrid10/data/train")
MODEL = Path("/tmp/models/hand_landmarker.task")
ONE_OUT = ROOT / "data" / "gestures"
TWO_OUT = ROOT / "data" / "twohands"
PER_CLASS = 160
# Stop scanning a class after this many photos if the landmarker keeps missing.
MAX_SEEN = 280

# Class ids match the parquet ClassLabel order.
ONE_HAND = {
    4: "grabbing",
    5: "grip",
    10: "little_finger",
    11: "middle_finger",
    19: "point",
}
TWO_HAND = {
    6: "hand_heart",
    7: "hand_heart2",
    8: "holy",
    23: "take_picture",
    29: "thumb_index2",
    30: "timeout",
    33: "xsign",
}
NAMES = {**ONE_HAND, **TWO_HAND}


def landmarker():
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        num_hands=2,
        min_hand_detection_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def pack_hand(hand) -> list[dict]:
    return [{"x": p.x, "y": p.y, "z": p.z} for p in hand]


def main() -> None:
    if not MODEL.exists():
        raise SystemExit(f"missing {MODEL}")
    ONE_OUT.mkdir(parents=True, exist_ok=True)
    TWO_OUT.mkdir(parents=True, exist_ok=True)
    detector = landmarker()
    kept: dict[str, list] = {name: [] for name in NAMES.values()}
    seen = {name: 0 for name in kept}
    missed = {name: 0 for name in kept}
    for path in sorted(PARQUET.glob("*.parquet")):
        if all(len(rows) >= PER_CLASS or seen[name] >= MAX_SEEN for name, rows in kept.items()):
            break
        pf = pq.ParquetFile(path)
        # Peek labels so a shard with nothing we still need is skipped.
        labels_here = set()
        for batch in pf.iter_batches(batch_size=8000, columns=["label"]):
            labels_here.update(batch.column("label").to_pylist())
        needed = [
            lab
            for lab, name in NAMES.items()
            if lab in labels_here and len(kept[name]) < PER_CLASS and seen[name] < MAX_SEEN
        ]
        if not needed:
            continue
        print(f"{path.name}: {', '.join(NAMES[i] for i in needed)}", flush=True)
        for batch in pf.iter_batches(batch_size=8, columns=["label", "image"]):
            labs = batch.column("label").to_pylist()
            images = batch.column("image").to_pylist()
            for lab, image in zip(labs, images):
                name = NAMES.get(lab)
                if name is None or len(kept[name]) >= PER_CLASS or seen[name] >= MAX_SEEN:
                    continue
                seen[name] += 1
                blob = image["bytes"] if isinstance(image, dict) else None
                if not blob:
                    missed[name] += 1
                    continue
                im = Image.open(io.BytesIO(blob)).convert("RGB")
                arr = np.asarray(im)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
                result = detector.detect(mp_image)
                hands = result.hand_landmarks or []
                need = 2 if name in TWO_HAND.values() else 1
                if len(hands) < need:
                    missed[name] += 1
                    continue
                width, height = im.size
                aspect = width / height if height else 1.0
                ordered = sorted(hands, key=lambda hand: hand[0].x)
                if need == 2:
                    kept[name].append(
                        {
                            "label": name,
                            "aspect": aspect,
                            "hands": [pack_hand(hand) for hand in ordered[:2]],
                        }
                    )
                else:
                    kept[name].append(
                        {
                            "label": name,
                            "aspect": aspect,
                            "landmarks": pack_hand(ordered[0]),
                        }
                    )
            if all(len(kept[NAMES[i]]) >= PER_CLASS or seen[NAMES[i]] >= MAX_SEEN for i in needed):
                break
    for name, rows in kept.items():
        dest = (TWO_OUT if name in TWO_HAND.values() else ONE_OUT) / f"{name}.json"
        dest.write_text(json.dumps(rows))
        print(f"{name}: kept {len(rows)} missed {missed[name]} of {seen[name]}")


if __name__ == "__main__":
    main()
