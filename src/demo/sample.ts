import recorded from './sample-letter.json';
import type { Landmark } from '../lib/geometry';
import type { Handedness } from '../lib/hand';

export interface SampleFrame {
  hands: { landmarks: Landmark[]; handedness: Handedness }[];
  face: Landmark[] | null;
}

export interface SampleClip {
  frame: SampleFrame;
  aspect: number;
}

/** A short canned letter so the page can be tried without a camera. */
export function sampleObservation(elapsedMs: number): SampleClip | null {
  if (elapsedMs > 4000) return null;
  return {
    aspect: recorded.aspect,
    frame: {
      hands: [{ landmarks: recorded.landmarks, handedness: 'Right' }],
      face: null,
    },
  };
}
