# Training the sign network

Static letters and everyday gestures share one multilayer perceptron. J, Z, hello, thank you, and yes stay motion heuristics in the browser.

## Datasets

Letters: [sid220/asl-now-fingerspelling](https://huggingface.co/datasets/sid220/asl-now-fingerspelling), MIT. Each file is 21 MediaPipe hand landmarks from a person fingerspelling into a webcam. About 2,100 examples, A–Z. Not committed. `train.py` downloads them into `training/data/`.

Gestures: [HaGRID](https://github.com/hukenovs/hagrid) (CC BY 4.0). `extract_gestures.py` reads one parquet shard per class from `Jayabalambika/hagrid-classification-512p-dataset` and keeps 160 hands for call, dislike, fist, four, like, ok, one, palm, peace, rock, stop, three, and two_up. `extract_hagrid_v2.py` reads `zhouxzh/portable-hagridv2-mediapipe-hand` (files under `/tmp/hagridv2`) and adds peace_inverted, stop_inverted, two_up_inverted, three2, three3, three_gun, thumb_index, mute, and little_finger, plus middle_finger (12 photos). Both scripts run the same Hand Landmarker the page uses. Photos are not saved. The landmark JSON under `training/data/gestures/` is gitignored.

`extract_hagrid_more.py` reads `testdummyvt/hagRIDv2_512px_10GB` (classification revision, files under `/tmp/hagrid10`) and keeps up to 160 photos for grabbing, grip, little_finger, middle_finger, and the two-hand classes. Two-hand JSON goes to `training/data/twohands/`, which is gitignored with the rest of `training/data/`. `train_two.py` trains that pair model. hand_heart2 is not a class: it is the same heart. The HaGRID class `point` is not added on top of `one`.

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

20% held out before augmentation. 1,116 samples. Accuracy when each sample is read at the aspect it was captured with:

- **93.8%** overall (1,047/1,116)
- **92.6%** letters only (348/376). Letters are the webcam set, scored at 16:9.
- **94.5%** one-hand gestures only (699/740). Gestures are the HaGRID photos, scored at each photo's own aspect.

Weakest letter: **C, 8/11 (73%)**. Also under 90%: B 11/14, W 12/15, F 10/12, O 17/20, D 12/14, R 13/15, M 16/18.

Weakest gestures: **grab, 24/32 (75%)** and **grip, 25/32 (78%)**. Also under 90%: quiet 6/7, fist 28/32, pinky 28/32. Quiet is 35 photos. Pinky and middle finger were re-extracted at 160 photos from the 10GB sample.

Forcing every sample through a 16:9 correction, including photos that were not 16:9, scores **81.0%** (904/1,116). Forcing 4:3 scores **85.0%** (949/1,116). Those numbers misuse the aspect of the gesture photos. The browser passes the live frame's width/height, which is the native-aspect case.

### Two-hand signs

`train_two.py`, same 20% split. The six signs are **173/173**. Pray is 13/13 (66 photos had both hands). no_gesture pairs are an abstain class: **1/32** of those holdout photos is called a sign at probability 0.5, which is the bar in `src/lib/twohand-model.json`. Details are in `training/twohand-metrics.json`.

### Word poses that did not make the library

`train_words.py` on 44 WLASL glosses (thank you, yes, no, please, sorry, help, water, eat, drink, and 35 more): **25/81 (31%)** holdout before any class was dropped. Please, thank you, yes, no, mother, and eat were 0 on the clips held out for them. Details are in `training/word-metrics.json`. The page keeps the five motion rules instead of this network.

## Features

Same function as `src/lib/model-features.ts`. See the previous notes in this file's history for the four steps: aspect correction, wrist origin, chirality from the landmark cross product, then the 73-number vector. Training augments with rotation, jitter, and a small stretch of the sample's own aspect.
