#!/usr/bin/env python3
"""Turn a sample of HaGRID photos into MediaPipe hand landmarks.

HaGRID (CC BY 4.0) labels everyday gestures. The full image set is hundreds of
gigabytes, so this reads one parquet shard per class from
Jayabalambika/hagrid-classification-512p-dataset, runs the same Hand Landmarker
the browser uses, and keeps up to 160 hands per class. Images are not saved.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import mediapipe as mp
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import hf_hub_download
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "gestures"
MODEL = Path("/tmp/models/hand_landmarker.task")
REPO = "Jayabalambika/hagrid-classification-512p-dataset"
NAMES = {
    0: "call",
    1: "dislike",
    2: "fist",
    3: "four",
    4: "like",
    6: "ok",
    7: "one",
    8: "palm",
    9: "peace",
    11: "rock",
    12: "stop",
    14: "three",
    16: "two_up",
}
PER_CLASS = 160
# Shard indexes that contain each class, from a scan of the 26 training files.
SHARDS = {
    0: 0,
    1: 1,
    2: 2,
    3: 4,
    4: 5,
    6: 8,
    7: 10,
    8: 11,
    9: 14,
    11: 15,
    12: 17,
    14: 20,
    16: 23,
}


def landmarker():
    if not MODEL.exists():
        raise SystemExit(f"missing hand landmarker model at {MODEL}")
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def shard_path(index: int) -> Path:
    folder = ROOT / "data" / "hagrid-parquet"
    # Reuse a download if a previous run left the file under /tmp/hagrid.
    cached = list(Path("/tmp/hagrid/data").glob(f"train-{index:05d}-of-*.parquet"))
    if cached:
        return cached[0]
    info_names = list(Path("/tmp/hagrid/data").glob("train-*.parquet"))
    # Fall back to the hub. The exact hashed filename is resolved by the hub.
    raise SystemExit(f"missing local shard {index}; have {[p.name for p in info_names[:3]]}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    detector = landmarker()
    summary = {}
    for label, name in NAMES.items():
        dest = OUT / f"{name}.json"
        if dest.exists():
            rows = json.loads(dest.read_text())
            if len(rows) >= PER_CLASS:
                summary[name] = len(rows)
                print(f"{name}: already {len(rows)}")
                continue
        path = shard_path(SHARDS[label])
        pf = pq.ParquetFile(path)
        kept = []
        seen = 0
        missed = 0
        for batch in pf.iter_batches(batch_size=32):
            labels = batch.column("label").to_pylist()
            images = batch.column("image").to_pylist()
            for lab, image in zip(labels, images):
                if lab != label:
                    continue
                if len(kept) >= PER_CLASS:
                    break
                seen += 1
                blob = image["bytes"]
                im = Image.open(io.BytesIO(blob)).convert("RGB")
                arr = np.asarray(im)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
                result = detector.detect(mp_image)
                if not result.hand_landmarks:
                    missed += 1
                    continue
                hand = result.hand_landmarks[0]
                width, height = im.size
                kept.append(
                    {
                        "label": name,
                        "aspect": width / height,
                        "landmarks": [{"x": p.x, "y": p.y, "z": p.z} for p in hand],
                    }
                )
            if len(kept) >= PER_CLASS:
                break
        dest.write_text(json.dumps(kept))
        summary[name] = {"kept": len(kept), "seen": seen, "missed": missed}
        print(f"{name}: kept {len(kept)} missed {missed} of {seen}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
