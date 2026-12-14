import type { Landmark } from './geometry';

/**
 * The 73 numbers the letter network sees. This is a line-by-line port of
 * `feature_vector` in training/train.py. Tests lock the two together with a
 * golden vector from a real hand.
 *
 * `aspect` is image width / height. MediaPipe's x (and z) are divided by
 * width and y by height, so distances are wrong until x and z are scaled.
 */
export function modelFeatureVector(raw: Landmark[], aspect: number): number[] | null {
  if (raw.length < 21 || !Number.isFinite(aspect) || aspect < 0.2) return null;
  const pts = raw.map((p) => ({
    x: p.x * aspect,
    y: p.y,
    z: (p.z ?? 0) * aspect,
  }));
  const wrist = pts[0];
  const rel = pts.map((p) => ({ x: p.x - wrist.x, y: p.y - wrist.y, z: p.z - wrist.z }));
  const index = rel[5];
  const pinky = rel[17];
  const crossHand = index.x * pinky.y - index.y * pinky.x;
  if (crossHand < 0) {
    for (const p of rel) p.x = -p.x;
  }
  const palm = Math.hypot(rel[9].x, rel[9].y);
  if (palm < 1e-4) return null;
  for (const p of rel) {
    p.x /= palm;
    p.y /= palm;
    p.z /= palm;
  }

  const vec: number[] = [];
  for (let i = 1; i < 21; i++) vec.push(rel[i].x, rel[i].y, rel[i].z);
  vec.push(
    fingerExtension(rel, [2, 3, 4]),
    fingerExtension(rel, [5, 6, 7, 8]),
    fingerExtension(rel, [9, 10, 11, 12]),
    fingerExtension(rel, [13, 14, 15, 16]),
    fingerExtension(rel, [17, 18, 19, 20]),
  );
  for (const [a, b] of [
    [4, 8],
    [4, 12],
    [8, 12],
    [12, 16],
    [16, 20],
    [8, 16],
  ] as const) {
    vec.push(Math.hypot(rel[a].x - rel[b].x, rel[a].y - rel[b].y, rel[a].z - rel[b].z));
  }
  const middle = rel[9];
  const planar = Math.hypot(middle.x, middle.y) || 1;
  vec.push(Math.max(-1, Math.min(1, -middle.y / planar)));
  vec.push(rel[12].x - rel[8].x);
  return vec;
}

function fingerExtension(rel: { x: number; y: number; z: number }[], joints: number[]): number {
  let chain = 0;
  for (let i = 0; i < joints.length - 1; i++) {
    const a = rel[joints[i]];
    const b = rel[joints[i + 1]];
    chain += Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  }
  if (chain < 1e-6) return 0;
  const a = rel[joints[0]];
  const b = rel[joints[joints.length - 1]];
  const direct = Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  return Math.max(0, Math.min(1, direct / chain));
}
