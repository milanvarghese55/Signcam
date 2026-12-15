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

Beyond A–Z the library is 36 signs: 25 one-hand gestures, 6 two-hand poses, and hello, thank you, yes, no, and I love you. About 40 was the aim. The gap is at the end of this section.

One-hand gestures share the letter network. Two-hand poses are a second, smaller network that runs only when both hands are in frame, and only if it is more sure than the abstain class. The photos are [HaGRID](https://github.com/hukenovs/hagrid) (CC BY 4.0). The first thirteen use `Jayabalambika/hagrid-classification-512p-dataset`. The portable set `zhouxzh/portable-hagridv2-mediapipe-hand` added the inverted shapes, gun, thumb index, and quiet. Grab, grip, and the two-hand poses come from `testdummyvt/hagRIDv2_512px_10GB` (the classification revision), which is a sample of every HaGRIDv2 class. `training/extract_gestures.py`, `extract_hagrid_v2.py`, and `extract_hagrid_more.py` run the same Hand Landmarker the page uses and keep up to 160 photos per class. The raw photos are not committed.

| Network label | HaGRID class | Photos kept | Shape |
| --- | --- | --- | --- |
| call me | call | 160 | Thumb and pinky out |
| thumbs up | like | 160 | Fist, thumb up |
| thumbs down | dislike | 160 | Fist, thumb down |
| fist | fist | 160 | Closed fist |
| point | one | 160 | Index up |
| two | two_up | 160 | Index and middle together |
| two inverted | two_up_inverted | 132 | Same fingers, hand turned over |
| three | three | 160 | Index, middle, and ring |
| three thumb | three2 | 160 | Thumb, index, and middle |
| three spread | three3 | 120 | Index, middle, and pinky |
| four | four | 160 | Four fingers up |
| open palm | palm | 160 | Open hand |
| stop | stop | 160 | Palm toward the camera |
| stop inverted | stop_inverted | 160 | Same palm, hand turned over |
| peace | peace | 160 | Index and middle apart |
| peace inverted | peace_inverted | 125 | Same fingers, hand turned over |
| ok | ok | 160 | Thumb and index meet |
| rock | rock | 160 | Index and pinky up |
| pinky | little_finger | 160 | Pinky up |
| middle finger | middle_finger | 160 | Middle finger up |
| gun | three_gun | 91 | Index and middle forward, thumb up |
| thumb index | thumb_index | 160 | Thumb and index out |
| quiet | mute | 35 | Index up, other fingers in |
| grab | grabbing | 160 | Fingers closing |
| grip | grip | 160 | Fingers curled, as if holding |

Two-hand signs use both hands, ordered by wrist x, plus the gap between the wrists and the index tips. `training/train_two.py` writes `src/lib/twohand-model.json`.

| Network label | HaGRID class | Photos kept | Shape |
| --- | --- | --- | --- |
| heart | hand_heart | 160 | Both hands form a heart |
| pray | holy | 66 | Palms pressed together |
| camera | take_picture | 160 | Both hands frame a picture |
| double L | thumb_index2 | 160 | Both hands make an L |
| timeout | timeout | 160 | Two flat hands make a T |
| x | xsign | 160 | Hands crossed in front of the chest |

A gesture is typed as a word, with a space in front of it. A letter is typed as one character. Thumbs down still hits the delete rule before the network, and a very open hand still types a space, so those two shapes do double duty. A confident two-hand sign replaces that space, so a T made of two flat hands is timeout rather than space.

One-hand held-out accuracy is in `training/metrics.json`. On the split taken before augmentation, the network is 93.8% correct when each sample is read at the aspect it was captured with (1,047/1,116). Letters alone are 92.6% (348/376). One-hand gestures alone are 94.5% (699/740). Forcing every sample through a 16:9 correction, including gesture photos that were not 16:9, drops the combined number to 81.0% (904/1,116). Forcing 4:3 scores 85.0% (949/1,116). That is the wrong aspect, not the webcam path. The page passes the live frame's width/height.

The weak letter on this split is C at 8/11 (73%). Also under 90%: B 11/14, W 12/15, F 10/12, O 17/20, D 12/14, R 13/15, M 16/18. The weak one-hand gestures are grab at 24/32 (75%) and grip at 25/32 (78%). Also under 90%: quiet 6/7, fist 28/32, pinky 28/32. A class stays in the model when that accuracy is at least 55%. None of the 25 fell under that line.

Two-hand held-out accuracy is in `training/twohand-metrics.json`. The six signs are 173/173. Pray is 13/13 because only 66 prayer photos had both hands found. The network also trains on 160 real two-hand photos labelled no_gesture, so it can abstain. On the holdout, 1/32 of those is called a sign at the 0.5 probability bar the page uses. The other 31 stay silent.

### Why this is not 40 signs

`testdummyvt/hagRIDv2_512px_10GB` has every HaGRIDv2 class, about 2,500 training photos each. I landmarked the ones that were missing. hand_heart2 is a second heart a person would not aim for as its own sign, so it is not in the chart even though a model can tell the photos apart. The HaGRID class named point is the same idea as the point already trained from class one, so it is not a second sign. no_gesture is the abstain class, not a sign.

`luciayen/pose-extra-WLASL` still has the word poses, 4 to 15 clips for a common gloss. The 44-word motion network scored 25/81 (31%). On the peak frame, please, water, and thank you are all a flat hand below the face, so a rule would not separate them either. That model is not in the page. The numbers are in `training/word-metrics.json`.

Those two blocks are why the library stops at 36.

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

- **A small network on real landmarks, not a cartoon template.** The first version's templates were feature vectors of a hand I drew in code. They matched that drawing and failed on a real webcam: almost every letter was unknown or wrong, and a loose "thank you" rule was the only thing that committed. The replacement is a 73-input MLP (128 and 64 ReLU units, then a softmax over the letters and the 25 one-hand gestures) trained on [sid220/asl-now-fingerspelling](https://huggingface.co/datasets/sid220/asl-now-fingerspelling), MIT licensed, about 2,100 real MediaPipe captures, plus HaGRID hand photos. Held-out accuracy at each sample's own aspect is **93.8%** (1,047/1,116). C is the weak letter (8/11) because the curve is subtle in a single view. J and Z are still motion, not classes. A second network reads the six two-hand poses.
- **Personal k-NN on top.** The network has never seen Milan's hand. Teach mode records about 24 feature vectors per letter into localStorage. If the nearest saved samples agree and sit close in the same standardised space as the network, that label overrides the network. Export and import are a JSON file, so a calibration can move to another browser.
- **Three models on the main thread.** It is simple and the FPS counter makes the cost visible. A worker would keep the UI smoother and would complicate the demo. I would only do that after the number was actually a problem.
- **Gestures share the letter network.** Twenty-five HaGRID classes sit in the same MLP as the alphabet. Shapes that are almost a letter (peace and V, point and D, two and U, four and B, ok and F, pinky and I) are where the accuracy dips. I kept a class when its held-out accuracy stayed above 55%. None of the twenty-five fell under that line on this split. The weak letter is C (8/11). The weak gestures are grab (24/32) and grip (25/32). Two-hand poses are a separate 152-input network, because a heart is not a property of either hand alone.

## What I would do next

The ASL alphabet dataset (the Kaggle one of static A–Z photos) is the obvious upgrade, with a catch. A CNN on pixels has to relearn lighting, skin tone, and background. I already have a 19-dimensional feature vector that is somewhat invariant to those. The dataset I would actually want is landmarks, not pixels: run the hand landmarker over that image set, or record my own, and train a small model on the features.

With TensorFlow.js that could be a tiny MLP or even a logistic regression, trained offline and shipped as weights. I would keep the current rules for space, delete, and the word signs, and I would still reject low-confidence outputs. The thing a learned model would buy is the fist letters, where my templates are closest together. J and Z want a short sequence model, even a heuristic on top of an I/D classifier is what I have now; an HMM or a little 1D conv on the fingertip path would be the honest version.

Other smaller steps: let the user save their own template for a letter that I keep getting wrong, run MediaPipe in a worker, and show the runner-up letter in the UI when the margin is thin so the failure is visible.

## Questions I would expect

**Why did the hand-crafted templates fail on a real webcam?**
They were nearest-neighbour against a hand I authored in code. That drawing is internally consistent, so the unit tests passed, and it has almost nothing to do with where MediaPipe puts a real thumb. On top of that, three coordinate bugs made every real frame a different shape from the template: x and y are normalised by width and height separately, so a 16:9 frame stretches distances; MediaPipe's Left/Right label assumes a mirrored selfie and we were feeding it the raw frame, so the mirror into a canonical hand often went the wrong way; and a loose "flat hand leaving the chin" rule fired "thank you" whenever nothing else matched. The fix is aspect correction (`x` and `z` multiplied by width/height), chirality from the landmark cross product instead of the label, a network trained on real landmarks, and word signs that only replace a letter from the same family.

**What is the training pipeline?**
`training/train.py` downloads the fingerspelling set (it is gitignored), reads the HaGRID landmark JSON, builds the same 73 features the browser computes, augments with small rotations, jitter, and a range of aspects, and trains the MLP in NumPy. Weights land in `src/lib/letter-model.json`. Inference is three matrix multiplies. No TensorFlow in the page. The held-out numbers are in `training/metrics.json`, including the confusion matrix. `training/train_two.py` does the same for both hands and writes `src/lib/twohand-model.json`. `training/train_words.py` is the WLASL pose experiment. Its holdout was 31%, so the page does not load that model.

**Why is the library 36 signs and not about 40?**
Thirty-one still poses come from HaGRID photos I could landmark, and five motion signs are the rules above. The second heart class is the same gesture. The extra HaGRID point class is the point I already have. Please, sorry, help, eat, drink, and water are in a pose dump with about 7 to 15 clips each, and please does not separate from a flat hand at the chest. I would rather stop at 36 measured signs than add a word the holdout misses.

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
