import type { Landmark } from '../lib/geometry';
import type { PoseObservation } from '../lib/poses';
import { placeHand, placeLandmarkAt, shape, SHAPES } from '../lib/synthetic';

export type DemoMode = 'sign' | 'meme';

function demoFace(yaw = 0): Landmark[] {
  const cx = 0.5;
  const cy = 0.4;
  const width = 0.22;
  const points = Array.from({ length: 478 }, () => ({ x: 0, y: 0, z: 0 }));
  points[33] = { x: cx - width / 2, y: cy - 0.02, z: 0 };
  points[263] = { x: cx + width / 2, y: cy - 0.02, z: 0 };
  points[1] = { x: cx + yaw * width, y: cy + 0.02, z: 0 };
  points[13] = { x: cx + yaw * width * 0.4, y: cy + 0.07, z: 0 };
  points[152] = { x: cx, y: cy + 0.14, z: 0 };
  points[10] = { x: cx, y: cy - 0.12, z: 0 };
  points[234] = { x: cx - width * 0.62, y: cy + 0.01, z: 0 };
  points[454] = { x: cx + width * 0.62, y: cy + 0.01, z: 0 };
  return points;
}

function shrugPose(): Landmark[] {
  const pose = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0 }));
  pose[7] = { x: 0.64, y: 0.28, z: 0 };
  pose[8] = { x: 0.36, y: 0.28, z: 0 };
  pose[11] = { x: 0.66, y: 0.36, z: 0 };
  pose[12] = { x: 0.34, y: 0.36, z: 0 };
  pose[13] = { x: 0.8, y: 0.5, z: 0 };
  pose[14] = { x: 0.2, y: 0.5, z: 0 };
  pose[15] = { x: 0.92, y: 0.36, z: 0 };
  pose[16] = { x: 0.08, y: 0.36, z: 0 };
  return pose;
}

/**
 * A short canned performance so the UI can be tried without posing.
 * Returns null when the clip is over.
 */
export function sampleObservation(mode: DemoMode, elapsedMs: number): PoseObservation | null {
  if (mode === 'sign') {
    const spec = elapsedMs < 1700 ? SHAPES.L : elapsedMs < 3000 ? SHAPES.space : elapsedMs < 4600 ? SHAPES.Y : null;
    if (!spec) return null;
    return {
      hands: [{ landmarks: placeHand(spec, { x: 0.52, y: 0.66, size: 0.3 }), handedness: 'Right' }],
      face: null,
      pose: null,
    };
  }

  if (elapsedMs < 2400) {
    const seen = demoFace(0);
    const finger = shape({ curl: [0.5, 0.02, 0.96, 0.96, 0.96], thumbOut: 0.3 });
    return {
      hands: [{ landmarks: placeLandmarkAt(finger, 8, seen[13], 0.11), handedness: 'Right' }],
      face: seen,
      pose: null,
    };
  }
  if (elapsedMs < 4800) {
    return { hands: [], face: demoFace(0), pose: shrugPose() };
  }
  return null;
}
