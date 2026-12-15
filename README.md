# SignCam

SignCam is a browser app that reads the **ASL fingerspelling alphabet** and a set of **everyday hand gestures** from a webcam. All of the vision runs locally. The camera frames are never uploaded.

It is a portfolio project: a 2nd-year CS piece that is small enough to explain in an interview and tested enough to stand up to questions. The detection code is plain TypeScript, separate from the camera and the page, with unit tests around it.

![Sign mode with the mirrored webcam preview](docs/screenshots/camera-sign.png)

![A sample L, held long enough to be typed](docs/screenshots/sign-sample.png)

## Features

**Sign mode**

- Live hand landmarks from MediaPipe, drawn on a mirrored preview. Distances use the frame's real aspect ratio, and left/right is taken from the hand shape rather than MediaPipe's selfie label.
- Letters and everyday gestures come from one small network trained on real hand landmarks (96.2% held-out on 995 samples; see `training/README.md`). The debug panel shows the top three probabilities. A short majority vote stops single-frame flicker, then the sign is typed after it holds for about 0.8s.
- **Teach your hand** records a couple of dozen samples of your own shape. Those stay in this browser and override the network when they are a close match. You can export, import, or clear them.
- Space (open palm) and delete (thumbs down), plus on-screen Space, Delete, Clear, and Copy.
- A few whole-word signs that are easy to separate from the alphabet: hello, thank you, yes, no, and I love you.
- An alphabet chart and a gesture chart. The cell for the sign you are holding lights up, with a one-line hint for how to make it.
- J and Z are called out in the UI. They need a motion (a pinky flick, an index-finger zigzag). A still I is I. A still D is D.
- Twenty-three still gestures in the same network, plus five motion signs (hello, thank you, yes, no, I love you). That is 28 signs beyond the A–Z alphabet. A gesture is typed as a word. Thumbs down also deletes. A fully open hand still types a space. The chart on the page lists every one.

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
- The library beyond A–Z is 28 signs, not about 40. HaGRID photos cover the 23 still shapes. Please, sorry, help, eat, drink, and water are not in the model. A public pose set of those words (and 38 others) exists, with about 7 to 15 clips each. A two-hand motion network on that set scored 25/81 (31%) on a holdout taken before augmentation. Please, thank you, yes, no, mother, and eat were 0 on their holdout clips. I did not ship that model, and I did not invent examples. See `training/word-metrics.json`.
- J and Z are motion add-ons on top of I and an index point. Hello, thank you, and yes are motion too. They are not a trajectory model.
- Some gestures are almost a letter: peace and V, point and D, two and U, four and B, ok and F, pinky and I. The held-out numbers are in `training/metrics.json`. On this split the weakest letter is R at 12/15 (80%). Also under 90%: D 12/14, S 14/17, W 13/15. The weakest gestures are pinky at 4/5 (80%) and point at 26/32 (81%). Combined accuracy at each sample's own aspect is 96.2% (957/995). Letters alone are 95.5% (359/376). Gestures alone are 96.6% (598/619).
- Pinky, middle finger, and quiet are real HaGRID classes with thin photo counts (23, 12, and 35). Middle finger's holdout is 2/2. That is not a large test.
- Forcing every sample, including gesture photos that were not 16:9, through a 16:9 correction drops the combined score to 82.0% (816/995). Forcing 4:3 scores 86.3% (859/995). The page does not do that. It passes the live frame's aspect.
- Gloves, bad light, and a hand leaving the frame all drop the detection. That is expected.

## Library

Static signs are one network. Motion signs are rules on top.

| Kind | Signs |
| --- | --- |
| Letters | A–I, K–Y, and J and Z as motion |
| Gestures | call me, thumbs up, thumbs down, fist, point, two, two inverted, three, three thumb, three spread, four, open palm, stop, stop inverted, peace, peace inverted, ok, rock, pinky, middle finger, gun, thumb index, quiet |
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
