import { add, lerpLm, normalize, rotateZ, scale, type Landmark } from './geometry';
import type { Handedness } from './hand';

export type Pinch = 'none' | 'ok' | 'three' | 'circle' | 'pad';

/**
 * A hand-authored static shape in the right-hand, palm-to-camera frame.
 * Curl is 0 (straight) to 1 (closed). The wrist is the origin and the palm
 * is about one unit tall, before any test applies scale or translation.
 */
export interface HandSpec {
  curl: [number, number, number, number, number];
  thumbOut?: number;
  thumbAcross?: number;
  thumbForward?: number;
  /** Radians from fingers-up. π/2 points to the pinky side, π points down. */
  orientation?: number;
  crossed?: boolean;
  indexHook?: number;
  /** Extra finger abduction. Negative pulls fingertips together. */
  spread?: number;
  pinch?: Pinch;
  thumbDown?: boolean;
}

export function shape(partial: Partial<HandSpec> & Pick<HandSpec, 'curl'>): HandSpec {
  return {
    thumbOut: 0.45,
    thumbAcross: 0,
    thumbForward: 0,
    orientation: 0,
    crossed: false,
    indexHook: 0,
    spread: 0,
    pinch: 'none',
    thumbDown: false,
    ...partial,
  };
}

const FINGER_MCP: Landmark[] = [
  { x: -0.36, y: -0.9, z: 0 },
  { x: -0.02, y: -1, z: 0 },
  { x: 0.3, y: -0.93, z: 0 },
  { x: 0.56, y: -0.76, z: 0 },
];

function direction(sideAngle: number): Landmark {
  const c = Math.cos(sideAngle);
  const s = Math.sin(sideAngle);
  return { x: s, y: -c, z: 0 };
}

/**
 * Curl 0 keeps the finger straight. Curl 1 folds the tip back to its knuckle
 * while the PIP stays out, so the 3D chain is long and the extension ratio drops.
 * The X hook is a PIP bend with the tip only part-way back.
 */
function buildFinger(mcp: Landmark, dir: Landmark, curl: number, hook: number): Landmark[] {
  const palm: Landmark = { x: 0, y: 0, z: -1 };
  if (hook > 0.45) {
    const pip = add(add(mcp, scale(dir, 0.4)), scale(palm, 0.26 * hook));
    const dip = add(pip, { x: dir.x * 0.04, y: 0.18 * hook, z: -0.05 });
    // Far enough from the knuckle to read as a hook, not a closed fist.
    const tip = add(mcp, { x: dir.x * 0.16, y: dir.y * 0.5, z: -0.2 });
    return [pip, dip, tip];
  }
  const pip = add(add(mcp, scale(dir, 0.36 * (1 - curl * 0.15))), scale(palm, 0.04 + curl * 0.2));
  const straight = add(mcp, scale(dir, 0.86));
  const tucked: Landmark = {
    x: mcp.x * 0.82 + dir.x * 0.05,
    y: mcp.y + 0.2,
    z: -0.22,
  };
  const tip = lerpLm(straight, tucked, curl);
  const dip = add(lerpLm(pip, tip, 0.45), scale(palm, curl * 0.08));
  return [pip, dip, tip];
}

function buildThumb(spec: HandSpec): Landmark[] {
  if (spec.thumbDown) {
    return [
      { x: -0.22, y: 0.02, z: 0 },
      { x: -0.12, y: 0.26, z: -0.04 },
      { x: -0.04, y: 0.48, z: -0.08 },
      { x: 0.02, y: 0.72, z: -0.1 },
    ];
  }
  const curl = spec.curl[0];
  const out = spec.thumbOut ?? 0.45;
  const cmc: Landmark = { x: -0.3, y: -0.18, z: 0.02 };
  const dir = normalize({
    x: -0.15 - out * 1.15,
    y: -0.9 + out * 0.45,
    z: -0.05,
  });
  const reach = 0.7 * (1 - curl * 0.62);
  const mcp = add(cmc, scale(dir, 0.24));
  const ip = add(mcp, scale(dir, 0.2 * (1 - curl * 0.35)));
  let tip = add(mcp, scale(dir, Math.max(0.12, reach)));
  const across = spec.thumbAcross ?? 0;
  const tucked: Landmark = { x: -0.05 + across * 0.62, y: -0.38, z: -0.06 - (spec.thumbForward ?? 0) * 0.5 };
  tip = lerpLm(tip, tucked, Math.min(1, curl * 0.35 + across));
  const forward = spec.thumbForward ?? 0;
  if (forward > 0) {
    tip = { ...tip, z: Math.min(tip.z ?? 0, -0.08) - forward * 0.48 };
  }
  return [cmc, mcp, ip, tip];
}

const PINCH_INDEX: Record<Exclude<Pinch, 'none'>, number[]> = {
  ok: [4, 8],
  three: [4, 8, 12],
  circle: [4, 8, 12, 16, 20],
  pad: [4, 12, 16, 20],
};

/** Build 21 landmarks for a right hand, wrist at the origin. */
export function buildHand(spec: HandSpec): Landmark[] {
  const lm: Landmark[] = Array.from({ length: 21 }, () => ({ x: 0, y: 0, z: 0 }));
  const thumb = buildThumb(spec);
  lm[1] = thumb[0];
  lm[2] = thumb[1];
  lm[3] = thumb[2];
  lm[4] = thumb[3];

  const extra = spec.spread ?? 0;
  const side = [-0.12 - extra, extra * 0.15, 0.1 + extra * 0.35, 0.22 + extra * 0.45];
  for (let f = 0; f < 4; f++) {
    const mcp = FINGER_MCP[f];
    const base = 5 + f * 4;
    lm[base] = mcp;
    const hook = f === 0 ? (spec.indexHook ?? 0) : 0;
    const [pip, dip, tip] = buildFinger(mcp, direction(side[f]), spec.curl[f + 1], hook);
    lm[base + 1] = pip;
    lm[base + 2] = dip;
    lm[base + 3] = tip;
  }

  if (spec.crossed) {
    const indexTip = lm[8];
    const middleTip = lm[12];
    lm[8] = { ...indexTip, x: middleTip.x + 0.08, z: (indexTip.z ?? 0) - 0.04 };
    lm[12] = { ...middleTip, x: indexTip.x - 0.02, z: (middleTip.z ?? 0) + 0.02 };
  }

  if (spec.pinch && spec.pinch !== 'none') {
    const meet: Landmark = { x: -0.04, y: -0.55, z: -0.22 };
    const amount = 0.88;
    for (const index of PINCH_INDEX[spec.pinch]) {
      lm[index] = lerpLm(lm[index], meet, amount);
    }
  }

  const orientation = spec.orientation ?? 0;
  if (orientation !== 0) {
    for (let i = 0; i < lm.length; i++) lm[i] = rotateZ(lm[i], orientation);
  }
  return lm;
}

/** Move the hand so landmark `index` lands on `target`. */
export function placeLandmarkAt(
  spec: HandSpec,
  index: number,
  target: { x: number; y: number },
  size = 0.16,
): Landmark[] {
  const local = buildHand(spec);
  const point = local[index];
  return placeHand(spec, {
    x: target.x - point.x * size,
    y: target.y - point.y * size,
    size,
  });
}

export function placeHand(
  spec: HandSpec,
  at: { x: number; y: number; size?: number },
): Landmark[] {
  const size = at.size ?? 0.18;
  return buildHand(spec).map((p) => ({
    x: at.x + p.x * size,
    y: at.y + p.y * size,
    z: (p.z ?? 0) * size,
  }));
}

/** Reflect through the wrist so a right-hand shape becomes a left hand. */
export function mirrorAboutWrist(lm: Landmark[]): Landmark[] {
  const wristX = lm[0].x;
  return lm.map((p) => ({ x: wristX - (p.x - wristX), y: p.y, z: p.z }));
}

export function transformHand(
  lm: Landmark[],
  opts: { scale?: number; translate?: Landmark },
): Landmark[] {
  const s = opts.scale ?? 1;
  const t = opts.translate ?? { x: 0, y: 0, z: 0 };
  return lm.map((p) => ({
    x: p.x * s + t.x,
    y: p.y * s + t.y,
    z: (p.z ?? 0) * s + (t.z ?? 0),
  }));
}

/** Deterministic jitter in landmark units. `amount` is the half-width. */
export function jitterHand(lm: Landmark[], amount: number, seed: number): Landmark[] {
  let state = seed % 2147483647;
  if (state <= 0) state += 2147483646;
  const next = () => {
    state = (state * 16807) % 2147483647;
    return (state / 2147483647) * 2 - 1;
  };
  return lm.map((p) => ({
    x: p.x + next() * amount,
    y: p.y + next() * amount,
    z: (p.z ?? 0) + next() * amount * 0.4,
  }));
}

export interface PlacedHand {
  landmarks: Landmark[];
  handedness: Handedness;
}

const c = (thumb: number, index: number, middle: number, ring: number, pinky: number) =>
  [thumb, index, middle, ring, pinky] as [number, number, number, number, number];

/** Canonical fingerspelling shapes. J and Z are motion on top of I and a point. */
export const SHAPES = {
  A: shape({ curl: c(0.25, 1, 1, 1, 1), thumbOut: 0.95, thumbAcross: 0.05, thumbForward: 0.05 }),
  B: shape({ curl: c(0.85, 0.02, 0.02, 0.04, 0.06), thumbOut: 0.15, thumbAcross: 0.82, thumbForward: 0.55, spread: -0.08 }),
  C: shape({ curl: c(0.38, 0.58, 0.6, 0.62, 0.66), thumbOut: 0.85, spread: 0.22 }),
  D: shape({ curl: c(0.35, 0.04, 0.9, 0.92, 0.94), thumbOut: 0.35, pinch: 'pad' }),
  E: shape({ curl: c(0.92, 0.82, 0.84, 0.86, 0.88), thumbOut: 0.08, thumbAcross: 0.1, thumbForward: 0 }),
  F: shape({ curl: c(0.35, 0.42, 0.04, 0.05, 0.08), thumbOut: 0.4, pinch: 'ok', spread: 0.05 }),
  G: shape({ curl: c(0.15, 0.05, 0.92, 0.94, 0.96), thumbOut: 0.85, orientation: Math.PI / 2 }),
  H: shape({ curl: c(0.8, 0.05, 0.06, 0.94, 0.96), thumbOut: 0.2, thumbAcross: 0.7, spread: -0.06, orientation: Math.PI / 2 }),
  I: shape({ curl: c(0.7, 0.95, 0.95, 0.9, 0.04), thumbOut: 0.25, thumbAcross: 0.45 }),
  K: shape({ curl: c(0.12, 0.05, 0.08, 0.94, 0.96), thumbOut: 0.72, spread: 0.42 }),
  L: shape({ curl: c(0.08, 0.04, 0.96, 0.96, 0.96), thumbOut: 1, spread: 0.02 }),
  M: shape({ curl: c(0.62, 1, 1, 1, 1), thumbOut: 0.05, thumbAcross: 0.96, thumbForward: 0.05 }),
  N: shape({ curl: c(0.58, 1, 1, 1, 1), thumbOut: 0.12, thumbAcross: 0.62, thumbForward: 0 }),
  O: shape({ curl: c(0.5, 0.55, 0.55, 0.58, 0.6), thumbOut: 0.35, pinch: 'circle' }),
  P: shape({ curl: c(0.12, 0.05, 0.08, 0.94, 0.96), thumbOut: 0.72, spread: 0.42, orientation: Math.PI }),
  Q: shape({ curl: c(0.15, 0.05, 0.92, 0.94, 0.96), thumbOut: 0.85, orientation: Math.PI }),
  R: shape({ curl: c(0.75, 0.06, 0.06, 0.94, 0.96), thumbOut: 0.25, thumbAcross: 0.55, spread: -0.02, crossed: true }),
  S: shape({ curl: c(0.4, 1, 1, 1, 1), thumbOut: 0.2, thumbAcross: 0.72, thumbForward: 0.95 }),
  T: shape({ curl: c(0.42, 1, 1, 1, 1), thumbOut: 0.05, thumbAcross: 0.08, thumbForward: 0.9 }),
  U: shape({ curl: c(0.8, 0.04, 0.04, 0.94, 0.96), thumbOut: 0.15, thumbAcross: 0.75, spread: -0.1, thumbForward: 0.4 }),
  V: shape({ curl: c(0.78, 0.04, 0.05, 0.94, 0.96), thumbOut: 0.15, thumbAcross: 0.72, spread: 0.62, thumbForward: 0.35 }),
  W: shape({ curl: c(0.8, 0.04, 0.04, 0.05, 0.94), thumbOut: 0.15, thumbAcross: 0.7, spread: 0.28, thumbForward: 0.35 }),
  X: shape({ curl: c(0.7, 0.35, 0.96, 0.96, 0.96), thumbOut: 0.3, thumbAcross: 0.4, indexHook: 0.95 }),
  Y: shape({ curl: c(0.08, 0.96, 0.96, 0.94, 0.05), thumbOut: 1 }),
  space: shape({ curl: c(0.05, 0.02, 0.02, 0.04, 0.06), thumbOut: 1, spread: 0.38 }),
  delete: shape({ curl: c(0.05, 1, 1, 1, 1), thumbDown: true, thumbOut: 0.2 }),
  ily: shape({ curl: c(0.08, 0.05, 0.96, 0.96, 0.06), thumbOut: 1 }),
  no: shape({ curl: c(0.42, 0.5, 0.52, 0.84, 0.88), thumbOut: 0.3, pinch: 'three' }),
} satisfies Record<string, HandSpec>;

export type ShapeName = keyof typeof SHAPES;
