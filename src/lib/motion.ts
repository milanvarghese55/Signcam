import { dist2d, type Landmark } from './geometry';
import { LM } from './hand';

export interface MotionSample {
  t: number;
  /** Wrist in palm-size units, so a wave means the same thing at any distance. */
  wrist: { x: number; y: number };
  /** Tips relative to the wrist, in palm units. */
  indexTip: { x: number; y: number };
  pinkyTip: { x: number; y: number };
  /** Middle fingertip to chin, divided by face width. Null when the face is missing. */
  chinDist: number | null;
  foreheadDist: number | null;
}

export interface MotionCues {
  wave: boolean;
  nod: boolean;
  pinkyFlick: boolean;
  indexZigzag: boolean;
  leavingChin: boolean;
}

export const STILL_CUES: MotionCues = {
  wave: false,
  nod: false,
  pinkyFlick: false,
  indexZigzag: false,
  leavingChin: false,
};

const FACE_UPPER_LIP = 13;
const FACE_CHIN = 152;
const FACE_FOREHEAD = 10;
const FACE_LEFT_EYE = 33;
const FACE_RIGHT_EYE = 263;

export function faceWidth(face: Landmark[] | null): number | null {
  if (!face || face.length <= FACE_RIGHT_EYE) return null;
  const width = dist2d(face[FACE_LEFT_EYE], face[FACE_RIGHT_EYE]);
  return width >= 0.02 ? width : null;
}

function isotropic(point: Landmark, aspect: number): Landmark {
  return { x: point.x * aspect, y: point.y, z: (point.z ?? 0) * aspect };
}

export function makeMotionSample(
  raw: Landmark[],
  t: number,
  face: Landmark[] | null,
  aspect = 1,
): MotionSample {
  const safeAspect = Number.isFinite(aspect) && aspect > 0.2 ? aspect : 1;
  const hand = raw.map((point) => isotropic(point, safeAspect));
  const faceIso = face?.map((point) => isotropic(point, safeAspect)) ?? null;
  const wrist = hand[LM.WRIST];
  const palm = Math.max(dist2d(wrist, hand[LM.MIDDLE_MCP]), 1e-6);
  const rel = (index: number) => ({
    x: (hand[index].x - wrist.x) / palm,
    y: (hand[index].y - wrist.y) / palm,
  });
  let chinDist: number | null = null;
  let foreheadDist: number | null = null;
  const width = faceWidth(faceIso);
  if (faceIso && width) {
    const middle = hand[LM.MIDDLE_TIP];
    chinDist = dist2d(middle, faceIso[FACE_CHIN]) / width;
    foreheadDist = dist2d(hand[LM.MIDDLE_MCP], faceIso[FACE_FOREHEAD]) / width;
    if (faceIso.length <= FACE_CHIN) {
      chinDist = null;
      foreheadDist = null;
    }
  }
  if (faceIso && width && faceIso.length > FACE_UPPER_LIP && chinDist == null) {
    chinDist = dist2d(hand[LM.MIDDLE_TIP], faceIso[FACE_UPPER_LIP]) / width;
  }
  return {
    t,
    wrist: { x: wrist.x / palm, y: wrist.y / palm },
    indexTip: rel(LM.INDEX_TIP),
    pinkyTip: rel(LM.PINKY_TIP),
    chinDist,
    foreheadDist,
  };
}

function directionChanges(values: number[], minStep: number): number {
  let changes = 0;
  let prev = 0;
  for (let i = 1; i < values.length; i++) {
    const delta = values[i] - values[i - 1];
    if (Math.abs(delta) < minStep) continue;
    const sign = Math.sign(delta);
    if (prev !== 0 && sign !== prev) changes += 1;
    prev = sign;
  }
  return changes;
}

function range(values: number[]): number {
  if (values.length === 0) return 0;
  let lo = values[0];
  let hi = values[0];
  for (const value of values) {
    lo = Math.min(lo, value);
    hi = Math.max(hi, value);
  }
  return hi - lo;
}

function pathLength(points: { x: number; y: number }[]): number {
  let total = 0;
  for (let i = 1; i < points.length; i++) {
    total += Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
  }
  return total;
}

export function readMotion(samples: MotionSample[]): MotionCues {
  if (samples.length < 5) return { ...STILL_CUES };
  const duration = samples[samples.length - 1].t - samples[0].t;
  if (duration < 280) return { ...STILL_CUES };

  const xs = samples.map((s) => s.wrist.x);
  const ys = samples.map((s) => s.wrist.y);
  const xRange = range(xs);
  const yRange = range(ys);
  const wave =
    xRange > 0.28 &&
    yRange < xRange * 0.85 &&
    directionChanges(xs, 0.012) >= 2;
  const nod =
    yRange > 0.16 &&
    xRange < yRange * 0.9 &&
    directionChanges(ys, 0.01) >= 2;

  const pinky = samples.map((s) => s.pinkyTip);
  const pinkyFlick =
    pathLength(pinky) > 0.5 &&
    directionChanges(pinky.map((p) => p.y), 0.015) >= 1 &&
    pinky[pinky.length - 1].y > pinky[0].y + 0.18;

  const index = samples.map((s) => s.indexTip);
  const indexZigzag =
    pathLength(index) > 0.55 && directionChanges(index.map((p) => p.x), 0.02) >= 2;

  const chin = samples.map((s) => s.chinDist).filter((d): d is number => d != null);
  let leavingChin = false;
  if (chin.length >= 4) {
    const min = Math.min(...chin);
    const last = chin[chin.length - 1];
    // A still letter near the face is not "thank you". The hand has to start
    // on the chin and travel a clear distance away.
    leavingChin = min < 0.35 && last > min + 0.35;
  }

  return { wave, nod, pinkyFlick, indexZigzag, leavingChin };
}

export function currentForeheadDist(samples: MotionSample[]): number | null {
  for (let i = samples.length - 1; i >= 0; i--) {
    if (samples[i].foreheadDist != null) return samples[i].foreheadDist;
  }
  return null;
}
