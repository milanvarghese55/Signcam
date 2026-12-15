# SignCam

SignCam is a browser app that reads the **ASL fingerspelling alphabet** and a set of **everyday hand gestures** from a webcam. All of the vision runs locally. The camera frames are never uploaded.

It is a portfolio project: a 2nd-year CS piece that is small enough to explain in an interview and tested enough to stand up to questions. The detection code is plain TypeScript, separate from the camera and the page, with unit tests around it.

![Sign mode with the mirrored webcam preview](docs/screenshots/camera-sign.png)

![A sample L, held long enough to be typed](docs/screenshots/sign-sample.png)

## Features

**Sign mode**

- Live hand landmarks from MediaPipe, drawn on a mirrored preview. Distances use the frame's real aspect ratio, and left/right is taken from the hand shape rather than MediaPipe's selfie label.
- Letters and one-hand gestures come from one small network trained on real hand landmarks (93.8% held-out on 1,116 samples; see `training/README.md`). Six two-hand poses use a second network (173/173 on their holdout). The debug panel shows the top three probabilities. A short majority vote stops single-frame flicker, then the sign is typed after it holds for about 0.8s.
- **Teach your hand** records a couple of dozen samples of your own shape. Those stay in this browser and override the network when they are a close match. You can export, import, or clear them.
- Space (open palm) and delete (thumbs down), plus on-screen Space, Delete, Clear, and Copy.
- A few whole-word signs that are easy to separate from the alphabet: hello, thank you, yes, no, and I love you.
- An alphabet chart and a gesture chart. The cell for the sign you are holding lights up, with a one-line hint for how to make it.
- J and Z are called out in the UI. They need a motion (a pinky flick, an index-finger zigzag). A still I is I. A still D is D.
- Thirty-six signs beyond the A–Z alphabet: 25 one-hand gestures, 6 two-hand poses (heart, pray, camera, double L, timeout, x), and five motion signs (hello, thank you, yes, no, I love you). A gesture is typed as a word. Thumbs down also deletes. A fully open hand still types a space, unless both hands are making a two-hand sign. The chart on the page lists every one.

- Landmark overlay toggle, FPS counter, and a feature panel (extensions and the top three signs).
- Clear messages when the camera is missing, blocked, or busy, and when the model files cannot be downloaded.
- A **Play sample** button that runs a canned hand through the real classifier, so the page is demoable without posing.

## Run it

```bash
npm install
npm run dev
```

Open the URL Vite prints. With the default config that is [http://127.0.0.1:5173/signcam/](http://127.0.0.1:5173/signcam/). The `/signcam/` base matches GitHub Pages for this repository.

```bash
npm test
npm run lint
npm run typecheck
npm run build
```

## Tech stack

- Vite and TypeScript. No framework, no backend.
- [MediaPipe Tasks Vision](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) 0.10.21: Hand Landmarker and Face Landmarker. WASM comes from the jsDelivr package; the `.task` models come from Google Cloud Storage.
- Vitest, ESLint, `tsc --noEmit`.
- GitHub Actions: lint, typecheck, test, and build on pull requests. A second workflow deploys `dist/` to GitHub Pages on pushes to `main`.

Pages will not go live until the repository setting **Settings → Pages → Build and deployment → GitHub Actions** is selected. The site URL is `https://milanvarghese55.github.io/signcam/`.

## Privacy

`getUserMedia` keeps the stream in the page. MediaPipe runs in the browser on that stream. There is no account, no analytics, and no server to send frames to.

The page does use the network to load itself, the fonts, the WASM runtime, and the model weights. Those requests are for code and weights, not for video.

## Limitations

Be straight about these. They are the interesting part.

- This is fingerspelling plus still gestures and five motion rules. It is not sign language. There is no grammar and no facial grammar.
- The library beyond A–Z is 36 signs. About 40 was the aim. The HaGRIDv2 classes that are a different pose are in. Please, sorry, help, eat, drink, and water are not. A pose set of those words has about 7 to 15 clips each, and a flat hand at the chest does not separate please from thank you. I did not invent examples. See `training/word-metrics.json`.
- J and Z are motion add-ons on top of I and an index point. Hello, thank you, and yes are motion too. They are not a trajectory model.
- Some gestures are almost a letter: peace and V, point and D, two and U, four and B, ok and F, pinky and I. The held-out numbers are in `training/metrics.json`. On this split the weakest letter is C at 8/11 (73%). Also under 90%: B 11/14, W 12/15, F 10/12, O 17/20, D 12/14, R 13/15, M 16/18. The weakest one-hand gestures are grab at 24/32 (75%) and grip at 25/32 (78%). Also under 90%: quiet 6/7, fist 28/32, pinky 28/32. Combined one-hand accuracy at each sample's own aspect is 93.8% (1,047/1,116). Letters alone are 92.6% (348/376). One-hand gestures alone are 94.5% (699/740).
- The six two-hand signs are a separate network. Their holdout is 173/173. Pray is 13/13, from 66 photos where both hands were found. A no-gesture pair is called a sign on 1/32 holdout photos once the probability is at least 0.5. That count is in `training/twohand-metrics.json`.
- Forcing every one-hand sample, including gesture photos that were not 16:9, through a 16:9 correction drops the combined score to 81.0% (904/1,116). Forcing 4:3 scores 85.0% (949/1,116). The page does not do that. It passes the live frame's aspect.
- Gloves, bad light, and a hand leaving the frame all drop the detection. That is expected.

## Library

One-hand signs share a network with the alphabet. Two-hand signs are a second network. Motion signs are rules on top.

| Kind | Signs |
| --- | --- |
| Letters | A–I, K–Y, and J and Z as motion |
| One hand | call me, thumbs up, thumbs down, fist, point, two, two inverted, three, three thumb, three spread, four, open palm, stop, stop inverted, peace, peace inverted, ok, rock, pinky, middle finger, gun, thumb index, quiet, grab, grip |
| Two hands | heart, pray, camera, double L, timeout, x |
| Motion words | hello, thank you, yes, plus no and I love you as still shapes |

## Layout

```
src/lib/          features, classifier, smoothing, transcript, the gesture list
src/camera/       MediaPipe setup and getUserMedia
src/ui/           canvas drawing
src/demo/         the Play sample clip
training/         download, landmark extraction, and the MLP
tests/            Vitest, no browser and no camera
```

`HOW_IT_WORKS.md` is the interview notes: the pipeline, why the features look like they do, and answers to the questions this project tends to attract.
