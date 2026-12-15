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

- Nine poses: thinking, a turned-away open palm, a downward point, facepalm, hands at the temples, shrug, a point up or off to the side, crossed arms, and hands clasped at the chest.
- The sensor follows one person: the closest body near the middle of the frame. A hand counts only when its wrist sits on that body, and the face has to sit on that nose. Limbs the pose model marks as hidden are ignored, so a poster or someone behind you does not pose for you.
- The matching card pops in after the pose is held for about 0.7s, then the detector cools down so it does not fire every frame.
- The matching card is a monkey reaction still (see credits below). Swap the file if you want a different picture; the detector does not care what the image looks like.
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

| Pose id | File | Card | What the rule looks for |
| --- | --- | --- | --- |
| `thinking` | `public/memes/thinking.webp` | Thinking | Index finger on the lips or chin |
| `drake-nah` | `public/memes/nope.webp` | Nope | Open palm, face turned away |
| `drake-yes` | `public/memes/yes.webp` | Yes | Index pointing downward, face forward |
| `facepalm` | `public/memes/facepalm.webp` | Facepalm | Open hand covering the face |
| `mind-blown` | `public/memes/mind-blown.webp` | Mind blown | Both hands beside the temples |
| `shrug` | `public/memes/shrug.webp` | Shrug | Shoulders up, elbows bent, hands out |
| `pointing` | `public/memes/pointing.webp` | That's me | Index pointing up, or sideways with the arm out |
| `crossed-arms` | `public/memes/unimpressed.webp` | Unimpressed | Wrists crossed over the chest |
| `clasped` | `public/memes/clasped.webp` | Smirk | Both hands clasped in front of the chest |

## Meme credits

These stills are the property of their respective owners. They are included only so this non-commercial student demo can show a monkey reaction when a pose matches. They are real photos (blank Imgflip templates where one existed, no caption baked in), resized to at most 800px and saved as WebP. The pose id stays the same when the picture changes, so `drake-nah` is still the turned-away palm. Four of the stills were supplied as files for this demo and are stored as converted WebPs of those files. A faint watermark that was already in the file is still in the WebP.

| File | What it is | Source |
| --- | --- | --- |
| `thinking.webp` | Monkey with a finger on its chin | File supplied for this demo |
| `nope.webp` | Monkey holding up both middle fingers | File supplied for this demo |
| `yes.webp` | Young orangutan with a thumb up | [Thumb-up monkey](https://imgflip.com/meme/95444902/Thumb-up-monkey) |
| `facepalm.webp` | Japanese macaque with a hand over its face | Lower half of [monkey facepalm](https://imgflip.com/meme/375984886/monkey-facepalm) |
| `mind-blown.webp` | Young orangutan, mouth open | [Shocked Monkey](https://imgflip.com/meme/18106346/Shocked-Monkey) |
| `shrug.webp` | White monkey with both arms out | Left panel of [Confused white monkey](https://imgflip.com/meme/68452752/Confused-white-monkey) |
| `pointing.webp` | Laughing monkey pointing one index finger up | File supplied for this demo |
| `unimpressed.webp` | White-faced capuchin looking unimpressed | [Grumpy Capuchin](https://imgflip.com/meme/50408715/Grumpy-Capuchin), blank template |
| `clasped.webp` | Smirking monkey with both hands clasped at the chest | File supplied for this demo |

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
