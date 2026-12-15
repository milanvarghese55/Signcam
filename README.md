# SignCam

SignCam is a browser app that reads the **ASL fingerspelling alphabet** and a set of **everyday hand gestures** from a webcam. All of the vision runs locally. The camera frames are never uploaded.

It is a portfolio project: a 2nd-year CS piece that is small enough to explain in an interview and tested enough to stand up to questions. The detection code is plain TypeScript, separate from the camera and the page, with unit tests around it.

![Sign mode with the mirrored webcam preview](docs/screenshots/camera-sign.png)

![A sample L, held long enough to be typed](docs/screenshots/sign-sample.png)

## Features

**Sign mode**

- Live hand landmarks from MediaPipe, drawn on a mirrored preview. Distances use the frame's real aspect ratio, and left/right is taken from the hand shape rather than MediaPipe's selfie label.
- Letters and everyday gestures come from one small network trained on real hand landmarks (94.9% held-out on 792 samples; see `training/README.md`). The debug panel shows the top three probabilities. A short majority vote stops single-frame flicker, then the sign is typed after it holds for about 0.8s.
- **Teach your hand** records a couple of dozen samples of your own shape. Those stay in this browser and override the network when they are a close match. You can export, import, or clear them.
- Space (open palm) and delete (thumbs down), plus on-screen Space, Delete, Clear, and Copy.
- A few whole-word signs that are easy to separate from the alphabet: hello, thank you, yes, no, and I love you.
- An alphabet chart and a gesture chart. The cell for the sign you are holding lights up, with a one-line hint for how to make it.
- J and Z are called out in the UI. They need a motion (a pinky flick, an index-finger zigzag). A still I is I. A still D is D.
- Thirteen everyday gestures in the same network: call me, thumbs down, fist, four, thumbs up, ok, point, open palm, peace, rock, stop, three, and two. A gesture is typed as a word. Thumbs down also deletes. A fully open hand still types a space.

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

- This is fingerspelling plus a handful of still gestures. It is not sign language. There is no grammar and no facial grammar.
- Please, sorry, help, eat, drink, and water are not in the model. I did not have labelled hand landmarks for those signs. I did not invent examples.
- J and Z are motion add-ons on top of I and an index point. Hello, thank you, and yes are motion too. They are not a trajectory model.
- Some gestures are almost a letter: peace and V, point and D, two and U, four and B, ok and F. The held-out numbers are in `training/metrics.json`. On this split the weakest letter is C at 8/11 (73%). The weakest gesture is two at 27/32 (84%). Combined accuracy at each sample's own aspect is 94.9% on 792 held-out hands. Letters alone are 92.8%. Gestures alone are 96.9%.
- Forcing every sample, including gesture photos that were not 16:9, through a 16:9 correction drops the combined score to 76.0%. The page does not do that. It passes the live frame's aspect.
- Gloves, bad light, and a hand leaving the frame all drop the detection. That is expected.

## Library

Static signs are one network. Motion signs are rules on top.

| Kind | Signs |
| --- | --- |
| Letters | A–I, K–Y, and J and Z as motion |
| Gestures | call me, thumbs down, fist, four, thumbs up, ok, point, open palm, peace, rock, stop, three, two |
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
