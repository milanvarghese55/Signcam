# Training the sign network

Static letters and everyday gestures share one multilayer perceptron. J, Z, hello, thank you, and yes stay motion heuristics in the browser.

## Datasets

Letters: [sid220/asl-now-fingerspelling](https://huggingface.co/datasets/sid220/asl-now-fingerspelling), MIT. Each file is 21 MediaPipe hand landmarks from a person fingerspelling into a webcam. About 2,100 examples, A–Z. Not committed. `train.py` downloads them into `training/data/`.

Gestures: [HaGRID](https://github.com/hukenovs/hagrid) (CC BY 4.0). `extract_gestures.py` reads one parquet shard per class from `Jayabalambika/hagrid-classification-512p-dataset` and keeps 160 hands for call, dislike, fist, four, like, ok, one, palm, peace, rock, stop, three, and two_up. `extract_hagrid_v2.py` reads `zhouxzh/portable-hagridv2-mediapipe-hand` (files under `/tmp/hagridv2`) and adds peace_inverted, stop_inverted, two_up_inverted, three2, three3, three_gun, thumb_index, mute, and little_finger, plus middle_finger (12 photos). Both scripts run the same Hand Landmarker the page uses. Photos are not saved. The landmark JSON under `training/data/gestures/` is gitignored.

Grabbing is extracted but not trained. In this subset the fingers are extended, so it is an open hand, not a separate shape. Grip (9 photos) and no_gesture (3) are not used.

Word signs such as please and sorry: `train_words.py` trains on `luciayen/pose-extra-WLASL` (Holistic poses, not committed). The page does not load that model. See the measured section below.

## Run

```bash
pip install -r training/requirements.txt
pip install mediapipe pillow pyarrow
# Hand Landmarker task file, same weights the browser downloads:
# https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
python training/extract_gestures.py
python training/extract_hagrid_v2.py
python training/train.py
```

`extract_gestures.py` expects the task file at `/tmp/models/hand_landmarker.task` and the parquet shards already downloaded under `/tmp/hagrid/data/` (see the shard index in the script). `extract_hagrid_v2.py` expects the same task file and parquet files under `/tmp/hagridv2/`. `train.py` only needs `training/data/`.

That writes:

- `src/lib/letter-model.json` — weights, class list, mean and standard deviation
- `training/metrics.json` — held-out accuracy and the per-class counts
- `tests/fixtures/letter-golden.json` — one real hand, so the TypeScript features match this script
- `tests/fixtures/letter-heldout.json` — up to two held-out hands per class that the network got right
- `src/demo/sample-letter.json` — the L the Play sample button replays

A gesture class below 55% held-out accuracy would be dropped and the network retrained. None were, on this split.

## What the last run measured

20% held out before augmentation. 995 samples. Accuracy when each sample is read at the aspect it was captured with:

- **96.2%** overall (957/995)
- **95.5%** letters only (359/376). Letters are the webcam set, scored at 16:9.
- **96.6%** gestures only (598/619). Gestures are the HaGRID photos, scored at each photo's own aspect.

Weakest letter: **R, 12/15 (80%)**. Also under 90%: D 12/14, S 14/17, W 13/15.

Weakest gestures: **pinky, 4/5 (80%)** and **point, 26/32 (81%)**. Every other gesture in the split was at or above 90%. Middle finger is 2/2 on 12 photos, quiet is 7/7 on 35 photos, and pinky is 23 photos. Those counts are the whole class, not a large test.

Forcing every sample through a 16:9 correction, including photos that were not 16:9, scores **82.0%** (816/995). Forcing 4:3 scores **86.3%** (859/995). Those numbers misuse the aspect of the gesture photos. The browser passes the live frame's width/height, which is the native-aspect case.

### Word poses that did not make the library

`train_words.py` on 44 WLASL glosses (thank you, yes, no, please, sorry, help, water, eat, drink, and 35 more): **25/81 (31%)** holdout before any class was dropped. Please, thank you, yes, no, mother, and eat were 0 on the clips held out for them. Details are in `training/word-metrics.json`. The page keeps the five motion rules instead of this network.

## Features

Same function as `src/lib/model-features.ts`. See the previous notes in this file's history for the four steps: aspect correction, wrist origin, chirality from the landmark cross product, then the 73-number vector. Training augments with rotation, jitter, and a small stretch of the sample's own aspect.
