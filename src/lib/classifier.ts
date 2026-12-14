import { clamp } from './geometry';
import {
  extractFeatures,
  toVector,
  weightedDistance,
  type HandFeatures,
  type Handedness,
} from './hand';
import type { Landmark } from './geometry';
import { STILL_CUES, type MotionCues } from './motion';
import { LETTER_TEMPLATES, type LetterTemplate } from './templates';

export type SignKind = 'letter' | 'word' | 'space' | 'delete' | 'none';

export interface Neighbour {
  label: string;
  distance: number;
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
}

/** Farther than this from every template, the hand is "unknown" rather than a wild guess. */
export const REJECT_DISTANCE = 0.2;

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

export function nearestLetters(
  vector: number[],
  templates: readonly LetterTemplate[] = LETTER_TEMPLATES,
): Neighbour[] {
  return templates
    .map((template) => ({
      label: template.label,
      distance: weightedDistance(vector, template.vector),
    }))
    .sort((a, b) => a.distance - b.distance);
}

function letterConfidence(best: number, second: number): number {
  const closeness = clamp(1 - best / REJECT_DISTANCE, 0, 1);
  const separation = clamp((second - best) / 0.08, 0, 1);
  return closeness * 0.55 + separation * 0.45;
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

/**
 * Classify one hand. Static gestures and a few motion words are rules;
 * the 24 static letters are weighted 1-NN against `LETTER_TEMPLATES`.
 * J and Z are the I and the index-point shapes plus a motion cue.
 */
export function classifySign(
  landmarks: Landmark[],
  handedness: Handedness,
  context: SignContext = {},
): SignHit {
  const features = extractFeatures(landmarks, handedness);
  const nearest = nearestLetters(toVector(features));
  const motion = context.motion ?? STILL_CUES;
  const fingers = ext(features);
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
  if (flat && (motion.wave || atForehead)) {
    return hit('word', 'hello', 0.86, features, nearest);
  }
  if (flat && motion.leavingChin) {
    return hit('word', 'thank you', 0.86, features, nearest);
  }
  if (fourDown(features) && features.thumbDown < 0.55 && features.fingerUp > 0.45 && motion.nod) {
    return hit('word', 'yes', 0.84, features, nearest);
  }

  const iShape =
    fingers.pinky > 0.85 &&
    fingers.index < 0.48 &&
    fingers.middle < 0.48 &&
    fingers.ring < 0.55 &&
    fingers.thumb < 0.82 &&
    features.fingerUp > 0.45;
  if (iShape && motion.pinkyFlick) {
    return hit('letter', 'J', 0.8, features, nearest);
  }

  const indexPoint =
    fingers.index > 0.85 &&
    fingers.middle < 0.5 &&
    fingers.ring < 0.5 &&
    fingers.pinky < 0.5 &&
    features.fingerUp > 0.45;
  if (indexPoint && motion.indexZigzag) {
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

  const best = nearest[0];
  const second = nearest[1];
  if (!best || !second) return none;
  if (best.distance > REJECT_DISTANCE || second.distance - best.distance < 0.03) return none;
  return hit('letter', best.label, letterConfidence(best.distance, second.distance), features, nearest);
}
