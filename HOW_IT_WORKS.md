# How SignCam works

These are the notes I would want in front of me before explaining the project. The code is the source of truth. This file is the story.

## The shape of it

The page is a camera preview plus two panels. The interesting part is not the page. A frame comes in, landmarks come out, and a few pure functions decide what just happened. The camera code is the only place that touches MediaPipe or the DOM. Everything it calls can be unit-tested with made-up points.

```mermaid
flowchart LR
  cam[Webcam frame] --> mp[MediaPipe Tasks Vision]
  mp --> hand[21 hand points]
  mp --> face[Face mesh]
  mp --> pose[33 pose points]
  hand --> norm[Normalise by palm size and mirror left hands]
  norm --> feat[Geometric features]
  feat --> rules[Rules: space, delete, words, J, Z]
  feat --> net[Small MLP trained on real landmarks]
  rules --> hold[Hold timer]
  knn --> hold
  hand --> poses[Pose rules]
  face --> poses
  pose --> poses
  poses --> cool[Hold, then cooldown]
  hold --> ui[Transcript, chart, debug]
  cool --> ui
```

Sign mode runs the hand landmarker every frame and the face landmarker as well, because hello and thank you need the face. Meme mode adds the pose landmarker for shrug and crossed arms. The same feature and pose functions run on the **Play sample** clip, which is just synthetic landmarks, so the demo and the tests share a path.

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

## Meme poses

`evaluatePoses` scores nine poses and returns a winner only when the best score is at least `0.62` and at least `0.1` ahead of the runner-up. Scores are products of evidence, not sums, so a missing piece (no face, fingers not extended, face not turned) drives the score to zero instead of "half a facepalm".

Distances on the face are divided by face width, same idea as the palm size. A finger on the lips is "close" whether the person is near the camera or not.

The three models do not know about each other. Hands, face, and body used to be whatever each model returned first, so a hand at the edge of the room could be scored against the user's mouth, and a low-visibility guess on a poster could look like a shrug. `lockSubject` runs before `evaluatePoses` on a camera frame:

- It keeps the body with the widest shoulders near the middle of the frame. A bigger body is the closer person. A body whose shoulders or mean joint visibility is poor is dropped, which is how clutter loses.
- The face has to land on that body's nose. A face across the room is not the user's face.
- A hand is kept only when its wrist is close to that body's left or right wrist, and it is labelled with that side. Pointing then uses the arm the hand is actually attached to, not whichever elbow in the frame looks straighter.
- If the body model misses the frame entirely, the largest centred face is the fallback, and only hands near that face are kept.
- The nose from the last frame gets a small bonus, so a person walking behind you does not steal the lock for one frame.

Play sample does not go through this. Its landmarks are already one person.

![The skeleton stays on the nearer person. The smaller figure at the edge is ignored.](docs/screenshots/meme-lock.png)

The awkward pairs are separated by construction:

- Thinking requires the **other** fingers to be curled. An open hand on the face is a facepalm, not thinking.
- The turned-away palm needs face yaw. Yaw is how far the nose sits from the midpoint of the eyes, divided by the eye distance. A frontal open palm does not match.
- The downward point and the sideways point both have an extended index. One wants the fingertip below the knuckle, the other wants it out to the side. The straight-arm check uses the elbow angle when pose landmarks exist.
- Shrug is shoulders close to the ears, elbows bent, wrists outside the shoulders. Crossed arms is each wrist closer to the opposite shoulder. Clasped hands is both wrists together in front of the chest, elbows bent, and not crossed. Shrug multiplies by `1 - crossed` so a shrug and crossed arms cannot win together.
- Pointing is an extended index with the other fingers in. Sideways still wants the fingertip out from the knuckle and a reaching arm. Straight up wants the fingertip above the knuckle and away from the mouth, so a finger on the chin stays thinking.
- Elbow angles are measured in the image plane, after `x` is multiplied by width/height. Pose-landmark `z` is not in the same units as `x` and `y` (a wrist can sit near `z = -1.5` while the shoulders only span `0.3` in `x`). Using that depth as a third dimension made a real bent elbow look almost straight, so shrug, crossed arms, and a straight pointing arm scored about zero on a webcam even when the picture was obvious. Hand and face distances were already 2D, which is why thinking could still fire from the sample clip while a live shrug did not.

The picture is a WebP in `public/memes/`, named from the pose id in `src/lib/memes.ts`. Nothing in the detector knows what the image looks like. Sources are listed in the README.

## Smoothing

A detector that types on every frame is unusable. `stepHold` is a tiny state machine with a fake clock in the tests:

- The same label has to be present for `holdMs` (1s for letters, 0.7s for poses) before it commits once.
- The next frames of the same hold do not commit again.
- For letters, keeping the hold going commits a repeat after another 1.3s, so "book" is possible without dropping the hand for every double letter.
- A gap shorter than ~180ms is ignored. A longer gap releases the lock, and the same letter can be signed again from scratch.
- Poses do not repeat in place. After a commit they cool down for 2.2s, and the hold timer restarts when the cooldown ends, so the person has to keep the pose for another 0.7s.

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
- The hold timer is stepped with explicit timestamps: no early commit, no double commit, flicker resets, grace period, repeat, release, and the pose cooldown.
- Each meme pose has a fixture. A neutral stance is null. One hand at the temple is not "mind blown". A frontal palm is not the turned-away pose. Hidden arms are not a shrug.
- A centred body wins over a smaller person at the edge. A low-visibility body is dropped. A hand on the tracked wrist is kept and a hand at the edge is not. The lock sticks to the nose it was already following.
- The sample clip is run through the real classifier and the real pose function.

That is the point of keeping detection pure. I can regress a threshold without posing for the camera.

## Trade-offs

- **A small network on real landmarks, not a cartoon template.** The first version's templates were feature vectors of a hand I drew in code. They matched that drawing and failed on a real webcam: almost every letter was unknown or wrong, and a loose "thank you" rule was the only thing that committed. The replacement is a 73-input MLP (64 and 32 ReLU units, 24-way softmax) trained on [sid220/asl-now-fingerspelling](https://huggingface.co/datasets/sid220/asl-now-fingerspelling), MIT licensed, about 2,100 real MediaPipe captures. Held-out accuracy is **96.0%** at a 16:9 aspect (376 samples) and **96.8%** at 4:3. R is the weak one (about 73% on 15 held-out frames) because crossed fingers are subtle in a single view. J and Z are still motion, not classes.
- **Personal k-NN on top.** The network has never seen Milan's hand. Teach mode records about 24 feature vectors per letter into localStorage. If the nearest saved samples agree and sit close in the same standardised space as the network, that label overrides the network. Export and import are a JSON file, so a calibration can move to another browser.
- **Three models on the main thread.** It is simple and the FPS counter makes the cost visible. A worker would keep the UI smoother and would complicate the demo. I would only do that after the number was actually a problem.
- **Monkey stills, stored in the repo.** The meme cards are reaction photos of monkeys, saved as small WebPs so the page does not hotlink them. Four of them (chin, both middle fingers, pointing up, clasped hands) are the files supplied for this demo. The others are credited Imgflip templates. The README lists each source. Swapping a file does not change detection. The pose id `drake-nah` is still the turned-away palm; its card is the middle-finger monkey.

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

**Why did meme mode mix my hands up with the background?**
Hand, face, and pose each returned their own best guess, and the pose rules trusted all three at once. A hand anywhere in the frame was compared with whichever face came back first. "Pointing" could borrow a straight arm that was not the arm of the pointing hand. Pose points the model itself marked as hidden were still used, so a poster or a chair could look like a shrug or crossed arms. `lockSubject` keeps one body, the face on that nose, and only the hands on those wrists. Hidden limbs score as missing.

**How is a meme pose different from a letter?**
A letter is one hand, a feature vector, and the network (or the user's saved samples). A pose is allowed to use the face and the body, and the decision is a set of geometric predicates with a margin over the other poses. Those predicates use the same width/height correction as the letters, or a 16:9 frame would stretch "near the mouth" differently from "near the chin". Body angles ignore pose depth: MediaPipe's pose `z` is not on the image-plane scale, and folding it into the elbow angle made shrug and crossed arms miss on a real camera. Thinking is "index on the mouth, other fingers in". Pointing up is that same index held up and away from the mouth. Shrug does not look at the hand shape at all; clasped hands is the opposite of a shrug, both wrists together at the chest. They share the hold timer and nothing else. On a camera frame they also share `lockSubject`, so the hand, the face, and the body have to be the same person before any of those rules run. The card that pops up is a monkey photo for that reaction. The README credits each file.

**How did you test without a camera?**
Synthetic landmarks and a fake clock. The sample button on the page is the same idea pointed at the UI: it feeds the clip through `classifySign` and `evaluatePoses`. The webcam path is real MediaPipe, but the bugs I care about in the classifier do not require it.

**What is the privacy story, precisely?**
Frames are processed in the tab. There is no backend in this repo. The network traffic is the page, the font CSS, the WASM files from jsDelivr, and the `.task` weights from Google storage. I should not say "no network". I should say "no frames leave".

**What would you measure if you had a week?**
Record a few dozen examples per letter from more than one person, at two distances, both hands. Report per-letter accuracy and the confusion pairs, not a single percentage. I already know M/N/T and the J/Z motions are where it will hurt. I would also time `detectForVideo` and show the FPS with one, two, and three landmarkers, because "it runs locally" is not the same as "it runs at 30".

**Why is the UI mirrored but the math not rotated?**
Mirroring is so the preview matches the user's left and right. It is a display choice. Not rotating the features is so "pointing down" stays "pointing down". One is about the person looking at the screen. The other is about the difference between K and P.
