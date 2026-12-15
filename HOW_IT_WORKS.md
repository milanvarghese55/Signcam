# How SignCam works

These are the notes I would want in front of me before explaining the project. The code is the source of truth. This file is the story.

## The shape of it

The page is a camera preview plus two panels. The interesting part is not the page. A frame comes in, landmarks come out, and a few pure functions decide what just happened. The camera code is the only place that touches MediaPipe or the DOM. Everything it calls can be unit-tested with made-up points.

```mermaid
flowchart LR
  cam[Webcam frame] --> mp[MediaPipe Tasks Vision]
  mp --> hand[21 hand points]
  mp --> face[Face mesh]
  hand --> norm[Normalise by palm size and mirror left hands]
  norm --> feat[Geometric features]
  feat --> rules[Rules: space, delete, hello, thank you, yes, J, Z]
  feat --> net[Small MLP trained on real landmarks]
  rules --> hold[Hold timer]
  net --> hold
  hold --> ui[Transcript, library, debug]
```

The page runs the hand landmarker every frame and the face landmarker as well, because hello and thank you need the face. There is no body-pose model and no meme mode. Play sample replays one held-out letter through the same classifier the camera uses.

## Landmarks

MediaPipe's hand model returns 21 points:

| Index | Point |
| --- | --- |
| 0 | Wrist |
| 1–4 | Thumb: CMC, MCP, IP, tip |
| 5–8 | Index: MCP, PIP, DIP, tip |
| 9–12 | Middle |
| 13–16 | Ring |
| 17–20 | Pinky |

Coordinates are normalised to the image: `x` and `y` are about 0–1, `y` grows downward, and `z` is depth relative to the wrist. Smaller `z` is closer to the camera. That last fact is easy to get backwards and it matters for "thumb in front of the fist" (S versus A).

A raw point cloud is a bad feature. Move closer to the camera and every coordinate shrinks. Use the left hand and the thumb flips side. So `normaliseHand` does three things and then stops:

1. Translate so the wrist is the origin.
2. Divide by the palm size, the distance from the wrist to the middle knuckle (landmark 9). After that, a hand at the back of the room and a hand filling the frame look the same size.
3. If the handedness label is Left, flip `x`. Templates are authored for a right hand with the thumb on the negative-x side. A mirrored left hand lands in that same frame.

I do **not** rotate the hand so the fingers always point up. G versus D, and K versus P, are the same shape in different directions. Throwing orientation away would make those pairs identical. `fingerUp` keeps it: 1 is up, 0 is sideways, −1 is down.

What normalisation does not fix: a fist rolled 45 degrees in the plane. Thumb position is measured in image x after the mirror, so a tilt moves "thumb under the ring finger" toward "thumb under the middle finger". M, N, and T are the letters that feel that. I treat that as a known limit rather than pretending the features are rotation-invariant.

## Features

`extractFeatures` turns the 21 normalised points into a small set of numbers, all roughly on a 0–1 scale once they are packed into the vector:

- **Extension** of each finger. The straight-line distance from knuckle to tip, divided by the length of the joints along the way. A straight finger is near 1. A finger that has folded back is near 0.3. This is a ratio, so it does not care how big the hand is.
- **Tip distances**, in palm units: thumb to index, index to middle, and so on. U and V are both "two fingers up". The gap between the tips is the difference. O is "all the tips meet", so the cluster of the five tips is tiny.
- **Index–middle cross.** Positive when the index tip is still on the thumb side of the middle tip. Negative when the fingertips have crossed, which is the R shape.
- **Thumb fold and thumb peek.** How far the thumb tip has travelled from the outside of the index knuckle across toward the pinky. That is most of A versus S versus M versus N versus T.
- **Thumb in front.** Thumb tip closer to the camera than the other fingertips. S uses this. The depth signal is weak, so the templates lean on it only where the shapes were built to disagree.
- **Index hook.** A bend at the index PIP while the finger is neither straight nor shut. That band is X. A closed fist also bends the PIP, which is why the hook is gated on extension. Otherwise every fist looks like X.
- **Thumb down.** The thumb tip below the wrist. Delete is this plus a closed hand. It is not a letter.

The vector is 19 numbers. `FEATURE_WEIGHTS` makes extensions and `fingerUp` count more than a small gap between two fingertips. Distance is a weighted Euclidean distance, divided by the total weight so the number stays in "average feature units". A distance of 0.15 means the hands disagree by about that much per feature.

## Letters

There are two layers, on purpose.

**Rules run first** for things that are not a fingerspelling letter, or that are a letter plus a motion:

| Output | When |
| --- | --- |
| delete | Thumb extended downward, other fingers closed |
| I love you | Thumb, index, and pinky out; middle and ring in |
| no | Thumb, index, and middle tips meet; ring and pinky do not |
| hello | Flat hand waving, or a flat hand at the forehead |
| thank you | Flat hand whose fingertips leave the chin |
| yes | A fist that nods |
| J | An I shape whose pinky tip flicks |
| Z | An index point whose tip zigzags in x |
| space | All five fingers extended, thumb out, hand upright |

If none of those fire, the letter comes from a small MLP trained on real webcam landmarks (see below). J and Z are not outputs of that network. A still pinky-up hand is I. The flick is a separate cue from the motion window: the pinky tip, relative to the wrist, travels a curved path downward. Z is the same idea on the index tip, looking for two reversals in x. A confident letter that is not in the right family (I for J, D or G for Z, B or C for thank you) is not replaced by the word sign. That was a real bug: a loose "leaving the chin" cue was the only thing that ever fired, so the app typed "thank you" and nothing else.

Two guards keep a sloppy hand from typing:

- If the network's top probability is under 0.22, the result is "nothing".
- The debug panel always shows the top three, so a close second is visible instead of being hidden behind a single guess.

Confidence mixes "how close is the winner" and "how far ahead of second place". The hold timer ignores anything under `0.58`, so a weak match can show up in the debug panel without being typed.

J and Z are not templates. A still pinky-up hand is I. The flick is a separate cue from the motion window: the pinky tip, relative to the wrist, travels a curved path downward. Z is the same idea on the index tip, looking for two reversals in x. It is a sketch of the letter, and the UI says so. A real J is a specific hook in space. This will false-positive if someone waves an I around.

## Words and motion

Motion is not inside the letter templates. `makeMotionSample` records the wrist in palm-size units (so a wave is the same gesture at any distance) and the index and pinky tips relative to the wrist. Face distances, when a face is present, are divided by the distance between the outer eye corners.

`readMotion` looks at about the last 900ms:

- A **wave** is a wide change in wrist x, a smaller change in y, and at least two direction changes.
- A **nod** is the same idea on y. Combined with a fist, that is yes. A still fist stays a letter.
- **Leaving the chin** is thank you: the middle fingertip starts near the chin and ends clearly farther away, on a flat hand.
- The forehead check is a single frame, not a path. Flat hand near the forehead is hello, which matches the salute version of the sign as well as the wave.

Rules are ordered so a wave does not also type a space, and a nod does not also type S.

## Gestures

The same network that reads letters also reads thirteen everyday gestures. They are not ASL words such as please or sorry. I did not have a landmark set for those, and I did not want to invent one. The gestures come from [HaGRID](https://github.com/hukenovs/hagrid) photos (CC BY 4.0), via the Hugging Face mirror `Jayabalambika/hagrid-classification-512p-dataset`. `training/extract_gestures.py` runs the same Hand Landmarker the page uses and keeps 160 hands per class. The raw photos are not committed.

| Network label | HaGRID class | Shape |
| --- | --- | --- |
| call me | call | Thumb and pinky out |
| thumbs down | dislike | Fist, thumb down |
| fist | fist | Closed fist |
| four | four | Four fingers up |
| thumbs up | like | Fist, thumb up |
| ok | ok | Thumb and index meet |
| point | one | Index up |
| open palm | palm | Open hand |
| peace | peace | Index and middle apart |
| rock | rock | Index and pinky up |
| stop | stop | Palm toward the camera |
| three | three | Three fingers up |
| two | two_up | Index and middle up |

A gesture is typed as a word, with a space in front of it. A letter is typed as one character. Thumbs down still hits the delete rule before the network, and a very open hand still types a space, so those two shapes do double duty.

Held-out accuracy is in `training/metrics.json`. On the split taken before augmentation, the network is about 94.9% correct when each sample is read at the aspect it was captured with (792 samples). Letters alone are about 92.8%. Gestures alone are about 96.9%. Forcing every sample through a 16:9 correction, including gesture photos that were not 16:9, drops the combined number to about 76%. That is the wrong aspect, not the webcam path. The page passes the live frame's width/height.

## Smoothing

A detector that types on every frame is unusable. `stepHold` is a tiny state machine with a fake clock in the tests:

- The same label has to be present for `holdMs` (about 0.8s) before it commits once.
- The next frames of the same hold do not commit again.
- For letters, keeping the hold going commits a repeat after another 1.3s, so "book" is possible without dropping the hand for every double letter.
- A gap shorter than ~180ms is ignored. A longer gap releases the lock, and the same sign can be made again from scratch.

The transcript is a pure reducer: letter, word (with a space if the text does not already end in whitespace), space, delete, clear.

## Testing

Vitest, node environment, no browser and no webcam. The tests build hands from the same shape descriptions the templates came from, then check the public functions:

- Extension, spread, crossing, and up/down orientation do what the names say.
- Moving, scaling, and mirroring a hand does not change the feature vector.
- Held-out real landmarks classify as the recorded letter, including after a mirror and after an aspect-ratio squash is corrected.
- A little deterministic jitter still reads A, B, L, V, Y, and O.
- A scrambled point cloud is "nothing", not a random letter.
- Space, delete, I love you, no, hello, thank you, yes, J, and Z fire on the cues they should, and a still I or D does not become J or Z.
- Wave, nod, zigzag, flick, and leaving-the-chin are tested as lists of points, including the "not enough frames" case.
- The hold timer is stepped with explicit timestamps: no early commit, no double commit, flicker resets, grace period, repeat, and release.
- Held-out real hands, letters and gestures, are replayed through the browser network. The golden feature vector is checked against Python.
- The sample clip is one held-out L run through the real classifier.

That is the point of keeping detection pure. I can regress a threshold without posing for the camera.

## Trade-offs

- **A small network on real landmarks, not a cartoon template.** The first version's templates were feature vectors of a hand I drew in code. They matched that drawing and failed on a real webcam: almost every letter was unknown or wrong, and a loose "thank you" rule was the only thing that committed. The replacement is a 73-input MLP (64 and 32 ReLU units, 24-way softmax) trained on [sid220/asl-now-fingerspelling](https://huggingface.co/datasets/sid220/asl-now-fingerspelling), MIT licensed, about 2,100 real MediaPipe captures. Held-out accuracy is **96.0%** at a 16:9 aspect (376 samples) and **96.8%** at 4:3. R is the weak one (about 73% on 15 held-out frames) because crossed fingers are subtle in a single view. J and Z are still motion, not classes.
- **Personal k-NN on top.** The network has never seen Milan's hand. Teach mode records about 24 feature vectors per letter into localStorage. If the nearest saved samples agree and sit close in the same standardised space as the network, that label overrides the network. Export and import are a JSON file, so a calibration can move to another browser.
- **Three models on the main thread.** It is simple and the FPS counter makes the cost visible. A worker would keep the UI smoother and would complicate the demo. I would only do that after the number was actually a problem.
- **Gestures share the letter network.** Thirteen HaGRID classes sit in the same MLP as the alphabet. Shapes that are almost a letter (peace and V, point and D, two and U) are where the accuracy dips. I kept a class when its held-out accuracy stayed above 55%. None of the thirteen fell under that line on this split. The weak letters are still C, B, F, P, R, W, and M.

## What I would do next

The ASL alphabet dataset (the Kaggle one of static A–Z photos) is the obvious upgrade, with a catch. A CNN on pixels has to relearn lighting, skin tone, and background. I already have a 19-dimensional feature vector that is somewhat invariant to those. The dataset I would actually want is landmarks, not pixels: run the hand landmarker over that image set, or record my own, and train a small model on the features.

With TensorFlow.js that could be a tiny MLP or even a logistic regression, trained offline and shipped as weights. I would keep the current rules for space, delete, and the word signs, and I would still reject low-confidence outputs. The thing a learned model would buy is the fist letters, where my templates are closest together. J and Z want a short sequence model, even a heuristic on top of an I/D classifier is what I have now; an HMM or a little 1D conv on the fingertip path would be the honest version.

Other smaller steps: let the user save their own template for a letter that I keep getting wrong, run MediaPipe in a worker, and show the runner-up letter in the UI when the margin is thin so the failure is visible.

## Questions I would expect

**Why did the hand-crafted templates fail on a real webcam?**
They were nearest-neighbour against a hand I authored in code. That drawing is internally consistent, so the unit tests passed, and it has almost nothing to do with where MediaPipe puts a real thumb. On top of that, three coordinate bugs made every real frame a different shape from the template: x and y are normalised by width and height separately, so a 16:9 frame stretches distances; MediaPipe's Left/Right label assumes a mirrored selfie and we were feeding it the raw frame, so the mirror into a canonical hand often went the wrong way; and a loose "flat hand leaving the chin" rule fired "thank you" whenever nothing else matched. The fix is aspect correction (`x` and `z` multiplied by width/height), chirality from the landmark cross product instead of the label, a network trained on real landmarks, and word signs that only replace a letter from the same family.

**What is the training pipeline?**
`training/train.py` downloads the dataset (it is gitignored), builds the same 73 features the browser computes, augments with small rotations, jitter, and a range of aspects, and trains the MLP in NumPy. Weights land in `src/lib/letter-model.json`. Inference is three matrix multiplies. No TensorFlow in the page. The held-out numbers are in `training/metrics.json`, including the confusion matrix.

**Why not just use MediaPipe's gesture recognizer?**
It already knows a few shapes, including thumbs up and the I-love-you hand. It does not know the fingerspelling alphabet, and it will not explain a mistake. I use the landmarker and do the classification myself so I can test it and talk through a single letter.

**Why normalise by the middle knuckle?**
It is a stable part of the palm that does not move when a finger curls. The wrist-to-middle-MCP distance tracks how large the hand is in the image. Dividing by it is what makes "closer to the camera" a no-op in the tests.

**What does the mirror actually do?**
The preview is mirrored so it feels like a mirror. Landmarks are drawn with the same flip, or they would float off the hand. Separately, a left hand is flipped in feature space so the thumb is always on the same side of the vector. Those are two different mirrors and mixing them up is a good way to ship a right-hand-only app.

**Why is depth untrustworthy?**
`z` is a relative estimate from a single camera, with the wrist as the origin. It is enough to notice a thumb stuck out toward the lens. It is not enough to build M versus N out of depth alone, so those letters lean on where the thumb sits across the palm.

**Why 1-NN and not a neural net?**
Twenty-four prototypes in 19 dimensions do not need a network, and a network would hide the bugs in the features. 1-NN fails in a way I can plot: if M and N are close, the fix is the feature, not another layer. A learned model is the right next step once I have real landmark data. It is a bad first step when I am still deciding what a "curled finger" is.

**How do you know the network is not just memorising the test hands?**
The 20% split is taken before augmentation, so a test hand is never a rotated copy of a training hand. The TypeScript tests replay a separate handful of those held-out landmarks and check the browser gets the same letter. The golden feature vector is computed in Python and checked in TypeScript, so the two implementations cannot drift quietly.

**What happens on a hand the model has never seen?**
The network still names a letter, and the debug panel shows the top three probabilities so a 40% guess is obvious. Below 0.22 it abstains. The practical answer for a new user is Teach: record that letter for a couple of seconds, and a k-NN over those samples overrides the network when the match is close. That is much faster than retraining.

**Walk through the letter L.**
Index extended, middle, ring, and pinky curled, thumb out to the side. The network's top class is L, often with the next letters far behind, which is what the debug panel is for. A majority of the last few frames has to agree, then the hold timer commits it after about 0.8 seconds.

**Why can J false-positive?**
Because I detect "I, and the pinky moved in a hook-like way", not the letter J. If the hand is an I and the pinky travels because the whole hand moved unevenly, the cue can trip. The hold time makes a one-frame blip survivable. It does not make the cue correct. I would say that out loud rather than call it solved.

**Where did the meme mode go?**
It is gone. The tab, the pose rules, the pose landmarker, and the monkey pictures are not in this build. The page is signs only.

**How is a gesture different from a letter?**
Same hand, same features, same network. A letter is one character in the transcript. A gesture label is longer than one character, so it is inserted as a word with a space in front. Hello, thank you, yes, J, and Z are still motion rules on top of that, because a single still frame cannot show a wave, a nod, or a drawn letter.

**How did you test without a camera?**
Synthetic landmarks and a fake clock. The sample button on the page is the same idea pointed at the UI: it feeds one held-out L through `classifySign`. The webcam path is real MediaPipe, but the bugs I care about in the classifier do not require it.

**What is the privacy story, precisely?**
Frames are processed in the tab. There is no backend in this repo. The network traffic is the page, the font CSS, the WASM files from jsDelivr, and the `.task` weights from Google storage. I should not say "no network". I should say "no frames leave".

**What would you measure if you had a week?**
Record a few dozen examples per letter from more than one person, at two distances, both hands. Report per-letter accuracy and the confusion pairs, not a single percentage. I already know M/N/T and the J/Z motions are where it will hurt. I would also time `detectForVideo` and show the FPS with one, two, and three landmarkers, because "it runs locally" is not the same as "it runs at 30".

**Why is the UI mirrored but the math not rotated?**
Mirroring is so the preview matches the user's left and right. It is a display choice. Not rotating the features is so "pointing down" stays "pointing down". One is about the person looking at the screen. The other is about the difference between K and P.
