# SignCam

SignCam is a browser app that reads the **ASL fingerspelling alphabet** from a webcam and, in a second mode, spots a handful of **meme poses**. All of the vision runs locally. The camera frames are never uploaded.

It is a portfolio project: a 2nd-year CS piece that is small enough to explain in an interview and tested enough to stand up to questions. The detection code is plain TypeScript, separate from the camera and the page, with unit tests around it.

![Sign mode with the mirrored webcam preview](docs/screenshots/camera-sign.png)

![A sample L, held long enough to be typed](docs/screenshots/sign-sample.png)

![Meme mode after the thinking pose](docs/screenshots/meme-pose.png)

## Features

**Sign mode**

- Live hand landmarks from MediaPipe, drawn on a mirrored preview. Distances use the frame's real aspect ratio, and left/right is taken from the hand shape rather than MediaPipe's selfie label.
- Letters come from a small network trained on real webcam landmarks (96% held-out accuracy; see `training/README.md`). The debug panel shows the top three probabilities. A short majority vote stops single-frame flicker, then the letter is typed after it holds for about 0.8s.
- **Teach your hand** records a couple of dozen samples of your own shape. Those stay in this browser and override the network when they are a close match. You can export, import, or clear them.
- Space (open palm) and delete (thumbs down), plus on-screen Space, Delete, Clear, and Copy.
- A few whole-word signs that are easy to separate from the alphabet: hello, thank you, yes, no, and I love you.
- An alphabet chart that highlights the current letter.
- J and Z are called out in the UI. They need a motion (a pinky flick, an index-finger zigzag). A still I is I. A still D is D.

**Meme mode**

- Eight poses: thinking, a turned-away open palm, a downward point, facepalm, hands at the temples, shrug, a sideways point, and crossed arms.
- The matching card pops in after the pose is held for about 0.7s, then the detector cools down so it does not fire every frame.
- The matching card is a real meme still (see credits below). Swap the file if you want a different picture; the detector does not care what the image looks like.
- Snap saves a PNG: the webcam frame on the left, the meme on the right.

**Both**

- Landmark overlay toggle, FPS counter, and a feature panel (extensions, top-three letters, pose scores).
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
- [MediaPipe Tasks Vision](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) 0.10.21: Hand Landmarker, Face Landmarker, and Pose Landmarker (lite). WASM comes from the jsDelivr package; the `.task` models come from Google Cloud Storage.
- Vitest, ESLint, `tsc --noEmit`.
- GitHub Actions: lint, typecheck, test, and build on pull requests. A second workflow deploys `dist/` to GitHub Pages on pushes to `main`.

Pages will not go live until the repository setting **Settings → Pages → Build and deployment → GitHub Actions** is selected. The site URL is `https://milanvarghese55.github.io/signcam/`.

## Privacy

`getUserMedia` keeps the stream in the page. MediaPipe runs in the browser on that stream. There is no account, no analytics, and no server to send frames to.

The page does use the network to load itself, the fonts, the WASM runtime, and the model weights. Those requests are for code and weights, not for video.

## Limitations

Be straight about these. They are the interesting part.

- This is fingerspelling, not sign language. There is no grammar, no facial grammar, and no two-handed signs beyond the meme poses.
- J and Z are motion add-ons on top of I and an index point. They are not a real trajectory model.
- Fist letters (A, E, M, N, S, T) differ mostly by where the thumb sits. MediaPipe's depth is relative and noisy, so a tilted fist can land on the neighbour. The app would rather show nothing than commit a guess that is far from every template.
- Letters assume the palm faces the camera and the fingers are roughly up, sideways, or down. The features are normalised for distance and for left versus right, not for an arbitrary rotation.
- Meme poses are hand-written rules on landmarks. They are not a classifier trained on the meme photos. The picture is only what pops up after the pose matches.
- Gloves, bad light, and a hand leaving the frame all drop the detection. That is expected.

## How to swap a meme image

The registry is `src/lib/memes.ts`. Each pose has a `file` under `public/memes/`. Replace that WebP, or point `file` at a new name. Snap composites whatever the `<img>` has loaded. The pose rules do not read the pixels.

| Pose id | File | What the rule looks for |
| --- | --- | --- |
| `thinking` | `public/memes/thinking.webp` | Index finger on the lips or chin |
| `drake-nah` | `public/memes/drake-nah.webp` | Open palm, face turned away |
| `drake-yes` | `public/memes/drake-yes.webp` | Index pointing downward, face forward |
| `facepalm` | `public/memes/facepalm.webp` | Open hand covering the face |
| `mind-blown` | `public/memes/mind-blown.webp` | Both hands beside the temples |
| `shrug` | `public/memes/shrug.webp` | Shoulders up, elbows bent, hands out |
| `pointing` | `public/memes/pointing.webp` | Index pointing sideways, arm out |
| `crossed-arms` | `public/memes/crossed-arms.webp` | Wrists crossed over the chest |

## Meme credits

These stills are the property of their respective owners. They are included only so this non-commercial student demo can show the meme people expect when a pose matches. They are blank Imgflip templates (no caption baked in), resized to at most 800px and saved as WebP.

| File | What it is | Template |
| --- | --- | --- |
| `thinking.webp` | Thinking chimpanzee, hand at the mouth | [Thinking monkey](https://imgflip.com/meme/130015934/Thinking-monkey) |
| `drake-nah.webp` | Top panel of Drake's Hotline Bling (the dismissive palm) | [Drake Hotline Bling](https://imgflip.com/memetemplate/181913649), left half, top crop |
| `drake-yes.webp` | Bottom panel of the same template (the approving point) | Same template, left half, bottom crop |
| `facepalm.webp` | Captain Picard facepalm, from *Star Trek: The Next Generation* | [Captain Picard Facepalm HD](https://imgflip.com/meme/30541423/Captain-Picard-Facepalm-HD) |
| `mind-blown.webp` | Exploding-head still used as the mind-blown reaction | [Exploding head](https://imgflip.com/meme/39317737/Exploding-head) |
| `shrug.webp` | Steve Harvey shrugging | [shrug](https://imgflip.com/meme/126111574/shrug) |
| `pointing.webp` | Leonardo DiCaprio pointing at the TV in *Once Upon a Time in Hollywood* | [Leonardo Dicaprio pointing at tv](https://imgflip.com/meme/257455447/Leonardo-Dicaprio-pointing-at-tv) |
| `crossed-arms.webp` | Dwayne Johnson with his arms crossed | [The Rock Arms Crossed](https://imgflip.com/meme/310070005/The-Rock-Arms-Crossed) |

## Layout

```
src/lib/          features, classifier, poses, smoothing, transcript
src/camera/       MediaPipe setup and getUserMedia
src/ui/           canvas drawing
src/demo/         the Play sample clip
tests/            Vitest, no browser and no camera
public/memes/     meme stills (WebP), see credits above
```

`HOW_IT_WORKS.md` is the interview notes: the pipeline, why the features look like they do, and answers to the questions this project tends to attract.
