# Training the letter network

Static letters (A–Y except J and Z) are a small multilayer perceptron. J and Z stay motion heuristics in the browser.

## Dataset

[sid220/asl-now-fingerspelling](https://huggingface.co/datasets/sid220/asl-now-fingerspelling) on Hugging Face. MIT license. Each file is 21 MediaPipe hand landmarks from a person fingerspelling into a webcam. About 2,100 examples, A–Z. The raw files are not committed; `train.py` downloads them into `training/data/`, which git ignores.

## Run

```bash
pip install -r training/requirements.txt
python training/train.py
```

That writes:

- `src/lib/letter-model.json` — weights, plus the mean and standard deviation used to standardise features
- `training/metrics.json` — held-out accuracy, per-class counts, confusion matrix
- `tests/fixtures/letter-golden.json` — one real hand, so the TypeScript feature code is checked against this script
- `tests/fixtures/letter-heldout.json` — two held-out hands per letter that the network got right
- `src/demo/sample-letter.json` — the L the Play sample button replays

## What the last run measured

On a 20% held-out split (376 samples), after training:

- **96.0%** accuracy when landmarks are interpreted at a 16:9 aspect (a 1280×720 webcam)
- **96.8%** at 4:3

R is the weak class (11/15, about 73%). Crossed fingers are easy to confuse with a plain U or V in one frame. M was 16/18. Every other letter in that split was above 90%.

## Features

Same function as `src/lib/model-features.ts`:

1. Multiply x and z by width/height. MediaPipe divides x by width and y by height, so a wide frame otherwise stretches every angle.
2. Subtract the wrist. Scale by the wrist-to-middle-knuckle distance.
3. Flip x when the index-to-pinky cross product says the hand is the mirrored one. MediaPipe's Left/Right label assumes a mirrored selfie; the page feeds it the raw camera image, so the label is not trusted.
4. The vector is the 20 non-wrist points (x, y, z), five finger-extension ratios, six fingertip distances, how upright the hand is, and whether the index and middle tips have crossed.

Training augments with small rotations, landmark jitter, and aspect ratios from about 1.25 to 1.95, so a 4:3 laptop camera and a 16:9 phone are both in the training distribution.

The browser runs the network as three matrix multiplies. There is no TensorFlow.js runtime.
