import { clamp, dist, dist2d, type Landmark } from './geometry';

/** MediaPipe hand topology: 21 landmarks. */
export const LM = {
  WRIST: 0,
  THUMB_CMC: 1,
  THUMB_MCP: 2,
  THUMB_IP: 3,
  THUMB_TIP: 4,
  INDEX_MCP: 5,
  INDEX_PIP: 6,
  INDEX_DIP: 7,
  INDEX_TIP: 8,
  MIDDLE_MCP: 9,
  MIDDLE_PIP: 10,
  MIDDLE_DIP: 11,
  MIDDLE_TIP: 12,
  RING_MCP: 13,
  RING_PIP: 14,
  RING_DIP: 15,
  RING_TIP: 16,
  PINKY_MCP: 17,
  PINKY_PIP: 18,
  PINKY_DIP: 19,
  PINKY_TIP: 20,
} as const;

export const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export type Handedness = 'Left' | 'Right';

export function readHandedness(label: string | undefined): Handedness {
  return label?.toLowerCase().startsWith('left') ? 'Left' : 'Right';
}

/**
 * Put a hand into a right-hand, palm-sized frame.
 *
 * MediaPipe's x and z are divided by image width and y by image height, so a
 * 16:9 frame stretches every horizontal distance. `aspect` is width/height and
 * undoes that before any angle or distance is computed.
 *
 * Chirality comes from the landmark cross product, not from MediaPipe's
 * Left/Right label. That label is predicted as if the frame were a mirrored
 * selfie, and this app feeds it the raw camera image, so the label is often
 * swapped. The label is only a fallback when the fingers are stacked and the
 * cross product is ~0.
 */
export function normaliseHand(raw: Landmark[], handedness: Handedness, aspect = 1): Landmark[] {
  if (raw.length < 21) {
    throw new Error(`Expected 21 hand landmarks, received ${raw.length}`);
  }
  const safeAspect = Number.isFinite(aspect) && aspect > 0.2 ? aspect : 1;
  const scaled = raw.map((p) => ({
    x: p.x * safeAspect,
    y: p.y,
    z: (p.z ?? 0) * safeAspect,
  }));
  const wrist = scaled[LM.WRIST];
  const rel = scaled.map((p) => ({
    x: p.x - wrist.x,
    y: p.y - wrist.y,
    z: (p.z ?? 0) - (wrist.z ?? 0),
  }));
  const index = rel[LM.INDEX_MCP];
  const pinky = rel[LM.PINKY_MCP];
  const cross = index.x * pinky.y - index.y * pinky.x;
  const mirror = Math.abs(cross) < 1e-4 ? (handedness === 'Left' ? -1 : 1) : cross < 0 ? -1 : 1;
  const palm = Math.max(dist2d({ x: 0, y: 0 }, rel[LM.MIDDLE_MCP]), 1e-6);
  return rel.map((p) => ({
    x: (p.x / palm) * mirror,
    y: p.y / palm,
    z: (p.z ?? 0) / palm,
  }));
}

export interface HandFeatures {
  /** Straightness, thumb → pinky. 1 is fully extended. */
  extension: [number, number, number, number, number];
  thumbIndex: number;
  thumbMiddle: number;
  thumbRing: number;
  thumbPinky: number;
  indexMiddle: number;
  middleRing: number;
  ringPinky: number;
  /**
   * Positive when the index fingertip sits to the thumb side of the middle
   * fingertip. Negative when those fingertips have crossed (the R shape).
   */
  indexMiddleCross: number;
  /** 0 thumb out to the side, 1 thumb laid across the palm toward the pinky. */
  thumbFold: number;
  /** 1 fingers point up, 0 sideways, −1 fingers point down. */
  fingerUp: number;
  /** 1 when the index is bent at the PIP but not closed into a fist (X). */
  indexHook: number;
  /** Mean distance of the five fingertips from their centroid, in palm units. */
  tipCluster: number;
  /** 0 thumb tip near the index side, 1 near the pinky. */
  thumbPeek: number;
  /** 1 when the thumb tip is closer to the camera than the other fingertips. */
  thumbInFront: number;
  /** 1 when the thumb tip points below the wrist. */
  thumbDown: number;
  /** Mean gap between adjacent fingertips, in palm units. */
  spread: number;
}

function fingerExtension(lm: Landmark[], joints: number[]): number {
  let chain = 0;
  for (let i = 0; i < joints.length - 1; i++) {
    chain += dist(lm[joints[i]], lm[joints[i + 1]]);
  }
  if (chain < 1e-6) return 0;
  const direct = dist(lm[joints[0]], lm[joints[joints.length - 1]]);
  return clamp(direct / chain, 0, 1);
}

function jointBend(a: Landmark, b: Landmark, c: Landmark): number {
  const v1 = { x: a.x - b.x, y: a.y - b.y, z: (a.z ?? 0) - (b.z ?? 0) };
  const v2 = { x: c.x - b.x, y: c.y - b.y, z: (c.z ?? 0) - (b.z ?? 0) };
  const n1 = Math.hypot(v1.x, v1.y, v1.z);
  const n2 = Math.hypot(v2.x, v2.y, v2.z);
  if (n1 < 1e-6 || n2 < 1e-6) return 0;
  const cos = clamp((v1.x * v2.x + v1.y * v2.y + v1.z * v2.z) / (n1 * n2), -1, 1);
  return Math.acos(cos);
}

export function featuresFromNormalised(lm: Landmark[]): HandFeatures {
  const extension: [number, number, number, number, number] = [
    fingerExtension(lm, [LM.THUMB_MCP, LM.THUMB_IP, LM.THUMB_TIP]),
    fingerExtension(lm, [LM.INDEX_MCP, LM.INDEX_PIP, LM.INDEX_DIP, LM.INDEX_TIP]),
    fingerExtension(lm, [LM.MIDDLE_MCP, LM.MIDDLE_PIP, LM.MIDDLE_DIP, LM.MIDDLE_TIP]),
    fingerExtension(lm, [LM.RING_MCP, LM.RING_PIP, LM.RING_DIP, LM.RING_TIP]),
    fingerExtension(lm, [LM.PINKY_MCP, LM.PINKY_PIP, LM.PINKY_DIP, LM.PINKY_TIP]),
  ];

  const thumbTip = lm[LM.THUMB_TIP];
  const indexTip = lm[LM.INDEX_TIP];
  const middleTip = lm[LM.MIDDLE_TIP];
  const ringTip = lm[LM.RING_TIP];
  const pinkyTip = lm[LM.PINKY_TIP];
  const indexMcp = lm[LM.INDEX_MCP];
  const pinkyMcp = lm[LM.PINKY_MCP];

  const thumbIndex = dist(thumbTip, indexTip);
  const thumbMiddle = dist(thumbTip, middleTip);
  const thumbRing = dist(thumbTip, ringTip);
  const thumbPinky = dist(thumbTip, pinkyTip);
  const indexMiddle = dist(indexTip, middleTip);
  const middleRing = dist(middleTip, ringTip);
  const ringPinky = dist(ringTip, pinkyTip);

  const indexMiddleCross = middleTip.x - indexTip.x;

  const span = pinkyMcp.x - indexMcp.x;
  const outside = indexMcp.x - Math.max(0.2, Math.abs(span) * 0.25);
  const foldDen = pinkyMcp.x - outside || 1;
  const thumbFold = clamp((thumbTip.x - outside) / foldDen, 0, 1);
  const thumbPeek = clamp(span === 0 ? 0 : (thumbTip.x - indexMcp.x) / span, 0, 1);

  const middleMcp = lm[LM.MIDDLE_MCP];
  const planar = Math.hypot(middleMcp.x, middleMcp.y) || 1;
  const fingerUp = clamp(-middleMcp.y / planar, -1, 1);

  const pipAngle = jointBend(lm[LM.INDEX_MCP], lm[LM.INDEX_PIP], lm[LM.INDEX_DIP]);
  const bend01 = clamp((Math.PI - pipAngle) / 1.5, 0, 1);
  // Fists bend the index too. A hook sits in a mid-extension band: not straight, not shut.
  const indexExt = extension[1];
  const band = indexExt < 0.46 || indexExt > 0.74 ? 0 : 1 - Math.abs(indexExt - 0.58) / 0.16;
  const indexHook = clamp(band * (0.25 + 0.75 * bend01), 0, 1);

  const tips = [thumbTip, indexTip, middleTip, ringTip, pinkyTip];
  const centroid = {
    x: tips.reduce((s, p) => s + p.x, 0) / tips.length,
    y: tips.reduce((s, p) => s + p.y, 0) / tips.length,
    z: tips.reduce((s, p) => s + (p.z ?? 0), 0) / tips.length,
  };
  const tipCluster = tips.reduce((s, p) => s + dist(p, centroid), 0) / tips.length;

  const otherZ =
    ((indexTip.z ?? 0) + (middleTip.z ?? 0) + (ringTip.z ?? 0) + (pinkyTip.z ?? 0)) / 4;
  const thumbInFront = clamp((otherZ - (thumbTip.z ?? 0)) / 0.35, 0, 1);
  const thumbDown = clamp((thumbTip.y - 0.05) / 0.7, 0, 1);
  const spread = (indexMiddle + middleRing + ringPinky) / 3;

  return {
    extension,
    thumbIndex,
    thumbMiddle,
    thumbRing,
    thumbPinky,
    indexMiddle,
    middleRing,
    ringPinky,
    indexMiddleCross,
    thumbFold,
    fingerUp,
    indexHook,
    tipCluster,
    thumbPeek,
    thumbInFront,
    thumbDown,
    spread,
  };
}

export function extractFeatures(raw: Landmark[], handedness: Handedness, aspect = 1): HandFeatures {
  return featuresFromNormalised(normaliseHand(raw, handedness, aspect));
}

/** Map features into a 0–1 vector for the nearest-neighbour classifier. */
export function toVector(f: HandFeatures): number[] {
  const unit = (value: number, cap = 1.15) => clamp(value / cap, 0, 1);
  return [
    f.extension[0],
    f.extension[1],
    f.extension[2],
    f.extension[3],
    f.extension[4],
    unit(f.thumbIndex),
    unit(f.thumbMiddle),
    unit(f.indexMiddle),
    unit(f.middleRing, 0.9),
    unit(f.ringPinky, 0.9),
    clamp(f.indexMiddleCross * 0.85 + 0.5, 0, 1),
    f.thumbFold,
    f.fingerUp * 0.5 + 0.5,
    f.indexHook,
    unit(f.tipCluster, 1.05),
    f.thumbPeek,
    f.thumbInFront,
    f.thumbDown,
    unit(f.spread, 0.95),
  ];
}

/**
 * Extensions dominate, then orientation, crossing, and the thumb.
 * Distance features break ties between otherwise similar fists.
 */
export const FEATURE_WEIGHTS: readonly number[] = [
  1.35, 1.55, 1.55, 1.45, 1.45,
  1.15, 1.05, 1.25, 0.85, 0.85,
  1.45,
  1.25,
  1.65,
  1.2,
  1.05,
  1.35,
  1.15,
  1.1,
  0.75,
];

export function weightedDistance(a: number[], b: number[], weights = FEATURE_WEIGHTS): number {
  const n = Math.min(a.length, b.length, weights.length);
  let sum = 0;
  let weight = 0;
  for (let i = 0; i < n; i++) {
    const d = a[i] - b[i];
    sum += weights[i] * d * d;
    weight += weights[i];
  }
  if (weight <= 0) return 0;
  return Math.sqrt(sum / weight);
}
