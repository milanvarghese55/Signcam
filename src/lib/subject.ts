import type { Landmark } from './geometry';
import type { Handedness } from './hand';
import type { ObservedHand, PoseObservation } from './poses';

const NOSE = 0;
const LEFT_SHOULDER = 11;
const RIGHT_SHOULDER = 12;
const LEFT_ELBOW = 13;
const RIGHT_ELBOW = 14;
const LEFT_WRIST = 15;
const RIGHT_WRIST = 16;
const FACE_NOSE = 1;
const FACE_LEFT_EYE = 33;
const FACE_RIGHT_EYE = 263;
const WRIST = 0;

export interface RawHand {
  landmarks: Landmark[];
  handedness: Handedness;
}

export interface SubjectInput {
  poses: Landmark[][];
  faces: Landmark[][];
  hands: RawHand[];
  /** Image width / height. Distances use it so a 16:9 frame is not squashed. */
  aspect?: number;
  /** Nose of the person we followed last frame, in raw image coordinates. */
  prefer?: { x: number; y: number } | null;
}

function aspectOf(value: number | undefined): number {
  return value && value > 0.2 ? value : 1;
}

function visible(point: Landmark | undefined): boolean {
  if (!point) return false;
  return point.visibility === undefined || point.visibility >= 0.5;
}

function gap(a: Landmark, b: Landmark, aspect: number): number {
  return Math.hypot((a.x - b.x) * aspect, a.y - b.y);
}

function shoulderWidth(pose: Landmark[], aspect: number): number {
  const left = pose[LEFT_SHOULDER];
  const right = pose[RIGHT_SHOULDER];
  if (!left || !right) return 0;
  return gap(left, right, aspect);
}

function meanVisibility(pose: Landmark[]): number {
  const indexes = [NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST];
  let total = 0;
  let count = 0;
  for (const index of indexes) {
    const point = pose[index];
    if (!point) continue;
    total += point.visibility ?? 1;
    count += 1;
  }
  return count ? total / count : 0;
}

/**
 * How much this body looks like the person holding the camera.
 * Bigger shoulders mean closer. Centred beats someone at the edge.
 * A low-visibility ghost (a poster, a chair, a bad guess) scores 0.
 */
function poseQuality(pose: Landmark[], aspect: number, prefer: SubjectInput['prefer']): number {
  if (pose.length < 17) return 0;
  const left = pose[LEFT_SHOULDER];
  const right = pose[RIGHT_SHOULDER];
  if (!visible(left) || !visible(right)) return 0;
  const width = shoulderWidth(pose, aspect);
  if (width < 0.04) return 0;
  const midX = (left.x + right.x) / 2;
  const center = 1 - Math.min(1, Math.abs(midX - 0.5) / 0.5);
  const visibility = meanVisibility(pose);
  if (visibility < 0.4) return 0;
  let stick = 1;
  const nose = pose[NOSE];
  if (prefer && nose) {
    const drift = Math.hypot((nose.x - prefer.x) * aspect, nose.y - prefer.y);
    if (drift < Math.max(0.08, width * 0.45)) stick = 1.35;
  }
  return width * (0.35 + 0.65 * center) * visibility * stick;
}

function faceWidth(face: Landmark[], aspect: number): number {
  const left = face[FACE_LEFT_EYE];
  const right = face[FACE_RIGHT_EYE];
  if (!left || !right) return 0;
  return gap(left, right, aspect);
}

function faceQuality(face: Landmark[], aspect: number): number {
  const nose = face[FACE_NOSE] ?? face[0];
  if (!nose) return 0;
  const width = faceWidth(face, aspect);
  if (width < 0.02) return 0;
  const center = 1 - Math.min(1, Math.abs(nose.x - 0.5) / 0.5);
  return width * (0.35 + 0.65 * center);
}

function attachHands(
  pose: Landmark[],
  hands: RawHand[],
  aspect: number,
): ObservedHand[] {
  const width = shoulderWidth(pose, aspect);
  if (width < 0.04) return [];
  const limit = Math.max(0.07, width * 0.55);
  const wrists: { side: 'left' | 'right'; point: Landmark }[] = [];
  if (visible(pose[LEFT_WRIST])) wrists.push({ side: 'left', point: pose[LEFT_WRIST] });
  if (visible(pose[RIGHT_WRIST])) wrists.push({ side: 'right', point: pose[RIGHT_WRIST] });
  const pairs: { hand: number; side: 'left' | 'right'; distance: number }[] = [];
  hands.forEach((hand, index) => {
    const wrist = hand.landmarks[WRIST];
    if (!wrist) return;
    for (const target of wrists) {
      const distance = gap(wrist, target.point, aspect);
      if (distance <= limit) pairs.push({ hand: index, side: target.side, distance });
    }
  });
  pairs.sort((a, b) => a.distance - b.distance);
  const usedHands = new Set<number>();
  const usedSides = new Set<string>();
  const kept: ObservedHand[] = [];
  for (const pair of pairs) {
    if (usedHands.has(pair.hand) || usedSides.has(pair.side)) continue;
    usedHands.add(pair.hand);
    usedSides.add(pair.side);
    kept.push({ ...hands[pair.hand], bodySide: pair.side });
  }
  return kept;
}

function matchFace(pose: Landmark[], faces: Landmark[][], aspect: number): Landmark[] | null {
  const nose = pose[NOSE];
  if (!nose || !visible(nose)) return null;
  const width = shoulderWidth(pose, aspect);
  const limit = Math.max(0.08, width * 0.7);
  let best: { face: Landmark[]; distance: number } | null = null;
  for (const face of faces) {
    const faceNose = face[FACE_NOSE] ?? face[0];
    if (!faceNose) continue;
    const distance = gap(faceNose, nose, aspect);
    if (distance <= limit && (!best || distance < best.distance)) best = { face, distance };
  }
  return best?.face ?? null;
}

function handsNearFace(face: Landmark[], hands: RawHand[], aspect: number): ObservedHand[] {
  const nose = face[FACE_NOSE] ?? face[0];
  const width = faceWidth(face, aspect);
  if (!nose || width < 0.02) return [];
  const limit = width * 1.8;
  return hands
    .filter((hand) => {
      const wrist = hand.landmarks[WRIST];
      return wrist ? gap(wrist, nose, aspect) <= limit : false;
    })
    .map((hand) => ({ ...hand }));
}

/**
 * One person per frame: the closest body near the middle of the picture.
 * Their face is the one on that nose. Their hands are the ones whose wrists
 * land on that body's wrists. Everyone else, and any limb the pose model
 * marks as hidden, is dropped before the meme rules run.
 */
export function lockSubject(input: SubjectInput): PoseObservation {
  const aspect = aspectOf(input.aspect);
  const ranked = input.poses
    .map((pose) => ({ pose, score: poseQuality(pose, aspect, input.prefer) }))
    .filter((row) => row.score > 0)
    .sort((a, b) => b.score - a.score);
  const pose = ranked[0]?.pose ?? null;
  if (pose) {
    return {
      pose,
      face: matchFace(pose, input.faces, aspect),
      hands: attachHands(pose, input.hands, aspect),
      aspect: input.aspect,
    };
  }
  const faces = input.faces
    .map((face) => ({ face, score: faceQuality(face, aspect) }))
    .filter((row) => row.score > 0)
    .sort((a, b) => b.score - a.score);
  const face = faces[0]?.face ?? null;
  return {
    pose: null,
    face,
    hands: face ? handsNearFace(face, input.hands, aspect) : [],
    aspect: input.aspect,
  };
}
