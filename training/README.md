# Training the sign network

Static letters and everyday gestures share one multilayer perceptron. J, Z, hello, thank you, and yes stay motion heuristics in the browser.

## Datasets

Letters: [sid220/asl-now-fingerspelling](https://huggingface.co/datasets/sid220/asl-now-fingerspelling), MIT. Each file is 21 MediaPipe hand landmarks from a person fingerspelling into a webcam. About 2,100 examples, A–Z. Not committed. `train.py` downloads them into `training/data/`.

Gestures: [HaGRID](https://github.com/hukenovs/hagrid) (CC BY 4.0), via the Hugging Face mirror `Jayabalambika/hagrid-classification-512p-dataset`. `extract_gestures.py` reads one parquet shard per class, runs the same Hand Landmarker the page uses, and keeps 160 hands for call, dislike, fist, four, like, ok, one, palm, peace, rock, stop, three, and two_up. Photos are not saved. The landmark JSON under `training/data/gestures/` is gitignored.

Inverted HaGRID classes (peace_inverted, stop_inverted, two_up_inverted, three2) and mute are not in the model.

## Run

```bash
pip install -r training/requirements.txt
pip install mediapipe pillow pyarrow
# Hand Landmarker task file, same weights the browser downloads:
# https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
python training/extract_gestures.py
python training/train.py
```

`extract_gestures.py` expects the task file at `/tmp/models/hand_landmarker.task` and the parquet shards already downloaded under `/tmp/hagrid/data/` (see the shard index in the script). `train.py` only needs `training/data/`.

That writes:

- `src/lib/letter-model.json` — weights, class list, mean and standard deviation
- `training/metrics.json` — held-out accuracy and the per-class counts
- `tests/fixtures/letter-golden.json` — one real hand, so the TypeScript features match this script
- `tests/fixtures/letter-heldout.json` — up to two held-out hands per class that the network got right
- `src/demo/sample-letter.json` — the L the Play sample button replays

A gesture class below 55% held-out accuracy would be dropped and the network retrained. None were, on this split.

## What the last run measured

20% held out before augmentation. 792 samples. Accuracy when each sample is read at the aspect it was captured with:

- **94.9%** overall
- **92.8%** letters only (349/376). Letters are the webcam set, scored at 16:9.
- **96.9%** gestures only (403/416). Gestures are the HaGRID photos, scored at each photo's own aspect.

Weakest letter: **C, 8/11 (73%)**. Also under 90%: B 11/14, F 10/12, M 16/18, P 12/14, R 13/15, W 13/15.

Weakest gesture: **two, 27/32 (84%)**. Every other gesture in the split was at or above 90%.

Forcing every sample through a 16:9 correction, including photos that were not 16:9, scores **76.0%**. Forcing 4:3 scores **81.4%**. Those numbers misuse the aspect of the gesture photos. The browser passes the live frame's width/height, which is the native-aspect case.

## Features

Same function as `src/lib/model-features.ts`. See the previous notes in this file's history for the four steps: aspect correction, wrist origin, chirality from the landmark cross product, then the 73-number vector. Training augments with rotation, jitter, and a small stretch of the sample's own aspect.
