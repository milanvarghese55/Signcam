import { personalVote, type CalibrationSample } from './calibration';
import type { Landmark } from './geometry';
import { extractFeatures, type HandFeatures, type Handedness } from './hand';
import { predictLetters } from './mlp';
import { modelFeatureVector } from './model-features';
import { STILL_CUES, type MotionCues } from './motion';

export type SignKind = 'letter' | 'word' | 'space' | 'delete' | 'none';

export interface Neighbour {
  label: string;
  /** 1 − probability, kept so older debug reads still sort "lower is better". */
  distance: number;
  probability: number;
}

export interface SignHit {
  kind: SignKind;
  /** Letter, word, or empty when nothing is recognised. */
  label: string;
  confidence: number;
  features: HandFeatures;
  nearest: Neighbour[];
}

export interface SignContext {
  motion?: MotionCues;
  /** Middle-knuckle to forehead, divided by face width. */
  foreheadDist?: number | null;
  /** Image width / height. Fixes MediaPipe's width-vs-height normalisation. */
  aspect?: number;
  personal?: CalibrationSample[];
}

const FIST_LETTERS = new Set(['A', 'E', 'M', 'N', 'S', 'T']);
const FLAT_LETTERS = new Set(['B', 'C']);

const ext = (features: HandFeatures) => ({
  thumb: features.extension[0],
  index: features.extension[1],
  middle: features.extension[2],
  ring: features.extension[3],
  pinky: features.extension[4],
});

function fourUp(features: HandFeatures, min = 0.72): boolean {
  return features.extension.slice(1).every((value) => value >= min);
}

function fourDown(features: HandFeatures, max = 0.48): boolean {
  return features.extension.slice(1).every((value) => value <= max);
}

function hit(
  kind: SignKind,
  label: string,
  confidence: number,
  features: HandFeatures,
  nearest: Neighbour[],
): SignHit {
  return { kind, label, confidence, features, nearest };
}

function asNeighbours(ranking: { label: string; probability: number }[]): Neighbour[] {
  return ranking.slice(0, 3).map((row) => ({
    label: row.label,
    probability: row.probability,
    distance: 1 - row.probability,
  }));
}

/**
 * A whole-word sign may replace a letter only when the network already thinks
 * the hand is that family of shapes, or when it is not confident. That stops
 * "thank you" from swallowing every other letter.
 */
function allowsWord(
  top: { label: string; probability: number } | undefined,
  compatible: Set<string>,
): boolean {
  if (!top || top.probability < 0.55) return true;
  return compatible.has(top.label);
}

/**
 * Classify one hand. Static letters come from the trained network, optionally
 * overridden by this user's saved samples. J and Z stay motion heuristics.
 */
export function classifySign(
  landmarks: Landmark[],
  handedness: Handedness,
  context: SignContext = {},
): SignHit {
  const aspect = context.aspect ?? 1;
  const features = extractFeatures(landmarks, handedness, aspect);
  const ranking = predictLetters(landmarks, aspect) ?? [];
  const nearest = asNeighbours(ranking);
  const motion = context.motion ?? STILL_CUES;
  const fingers = ext(features);
  const top = ranking[0];
  const none = hit('none', '', 0, features, nearest);

  if (
    features.thumbDown > 0.8 &&
    fingers.thumb > 0.8 &&
    fourDown(features, 0.5) &&
    features.fingerUp > 0.55
  ) {
    return hit('delete', 'delete', 0.9, features, nearest);
  }

  if (
    fingers.thumb > 0.88 &&
    fingers.index > 0.88 &&
    fingers.middle < 0.48 &&
    fingers.ring < 0.48 &&
    fingers.pinky > 0.88 &&
    features.fingerUp > 0.55
  ) {
    return hit('word', 'I love you', 0.92, features, nearest);
  }

  if (
    features.thumbIndex < 0.2 &&
    features.thumbMiddle < 0.22 &&
    features.indexMiddle < 0.16 &&
    features.middleRing > 0.28 &&
    features.tipCluster > 0.15 &&
    fingers.ring < 0.5 &&
    fingers.pinky < 0.5 &&
    features.fingerUp > 0.4
  ) {
    return hit('word', 'no', 0.88, features, nearest);
  }

  const flat = fourUp(features, 0.72) && features.fingerUp > 0.4;
  const atForehead = context.foreheadDist != null && context.foreheadDist < 0.5;
  if (flat && (motion.wave || atForehead) && allowsWord(top, FLAT_LETTERS)) {
    return hit('word', 'hello', 0.86, features, nearest);
  }
  if (flat && motion.leavingChin && allowsWord(top, FLAT_LETTERS)) {
    return hit('word', 'thank you', 0.86, features, nearest);
  }
  if (
    fourDown(features) &&
    features.thumbDown < 0.55 &&
    features.fingerUp > 0.45 &&
    motion.nod &&
    allowsWord(top, FIST_LETTERS)
  ) {
    return hit('word', 'yes', 0.84, features, nearest);
  }

  const iShape =
    fingers.pinky > 0.85 &&
    fingers.index < 0.48 &&
    fingers.middle < 0.48 &&
    fingers.ring < 0.55 &&
    fingers.thumb < 0.82 &&
    features.fingerUp > 0.45;
  if ((iShape || top?.label === 'I') && motion.pinkyFlick) {
    return hit('letter', 'J', 0.8, features, nearest);
  }

  const indexPoint =
    fingers.index > 0.85 &&
    fingers.middle < 0.5 &&
    fingers.ring < 0.5 &&
    fingers.pinky < 0.5 &&
    features.fingerUp > 0.45;
  if ((indexPoint || top?.label === 'D' || top?.label === 'G') && motion.indexZigzag) {
    return hit('letter', 'Z', 0.78, features, nearest);
  }

  if (
    fourUp(features, 0.9) &&
    fingers.thumb > 0.9 &&
    features.thumbFold < 0.25 &&
    features.fingerUp > 0.7 &&
    features.indexMiddle > 0.45
  ) {
    return hit('space', 'space', 0.9, features, nearest);
  }

  const vector = modelFeatureVector(landmarks, aspect);
  const personal = vector && context.personal?.length ? personalVote(vector, context.personal) : null;
  if (personal) {
    return hit('letter', personal.label, personal.probability, features, [
      { label: personal.label, probability: personal.probability, distance: personal.distance },
      ...nearest.filter((row) => row.label !== personal.label),
    ].slice(0, 3));
  }

  if (!top || top.probability < 0.22) return none;
  return hit('letter', top.label, top.probability, features, nearest);
}
