import type { Landmark } from '../lib/geometry';
import type { PoseObservation } from '../lib/poses';
import recorded from './sample-letter.json';
import { placeLandmarkAt, shape } from '../lib/synthetic';

export type DemoMode = 'sign' | 'meme';

export interface SampleClip {
  observation: PoseObservation;
  /** Aspect the recorded hand was classified with. Synthetic clips use 1. */
  aspect: number;
}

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
export function sampleObservation(mode: DemoMode, elapsedMs: number): SampleClip | null {
  if (mode === 'sign') {
    if (elapsedMs > 4000) return null;
    return {
      aspect: recorded.aspect,
      observation: {
        hands: [{ landmarks: recorded.landmarks, handedness: 'Right' }],
        face: null,
        pose: null,
      },
    };
  }

  if (elapsedMs < 2400) {
    const seen = demoFace(0);
    const finger = shape({ curl: [0.5, 0.02, 0.96, 0.96, 0.96], thumbOut: 0.3 });
    return {
      aspect: 1,
      observation: {
        hands: [{ landmarks: placeLandmarkAt(finger, 8, seen[13], 0.11), handedness: 'Right' }],
        face: seen,
        pose: null,
      },
    };
  }
  if (elapsedMs < 4800) {
    return { aspect: 1, observation: { hands: [], face: demoFace(0), pose: shrugPose() } };
  }
  return null;
}
