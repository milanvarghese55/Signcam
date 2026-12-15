import { describe, expect, it } from 'vitest';
import heldout from './fixtures/letter-heldout.json';
import { personalVote, type CalibrationSample } from '../src/lib/calibration';
import { classifySign } from '../src/lib/classifier';
import { modelFeatureVector } from '../src/lib/model-features';
import { STILL_CUES, type MotionCues } from '../src/lib/motion';
import { majorityLabel } from '../src/lib/smoothing';
import { buildHand, SHAPES } from '../src/lib/synthetic';

const real = (letter: string) => heldout.find((row) => row.letter === letter)!;

describe('real hands', () => {
  it('reads held-out webcam landmarks for every letter we kept a fixture for', () => {
    let correct = 0;
    for (const row of heldout) {
      const hit = classifySign(row.landmarks, 'Right', { aspect: row.aspect });
      if (hit.label === row.letter) correct += 1;
    }
    expect(correct / heldout.length).toBeGreaterThan(0.9);
  });

  it('still reads L after a mirror, even if the handedness label is wrong', () => {
    const row = real('L');
    const mirrored = row.landmarks.map((point) => ({ ...point, x: -point.x }));
    const hit = classifySign(mirrored, 'Right', { aspect: row.aspect });
    expect(hit.label).toBe('L');
    expect(hit.nearest[0]?.probability).toBeGreaterThan(0);
  });

  it('undoes a 16:9 squash when the caller passes the aspect', () => {
    const row = real('L');
    // The fixture is already MediaPipe-normalised (x divided by width). Reading it
    // as if the frame were square lands on a neighbour. Passing the real aspect
    // puts x back in the same units as y.
    expect(classifySign(row.landmarks, 'Left', { aspect: 1 }).label).not.toBe('L');
    expect(classifySign(row.landmarks, 'Left', { aspect: row.aspect }).label).toBe('L');
  });

  it('shows a top-3 ranking', () => {
    const row = real('B');
    const hit = classifySign(row.landmarks, 'Right', { aspect: row.aspect });
    expect(hit.nearest.length).toBeGreaterThanOrEqual(3);
    expect(hit.nearest[0].label).toBe('B');
    expect(hit.nearest[0].probability).toBeGreaterThan(hit.nearest[1].probability);
  });
});

describe('words should not swallow letters', () => {
  it('does not turn a confident L into thank you just because the chin cue is set', () => {
    const row = real('L');
    const leaving: MotionCues = { ...STILL_CUES, leavingChin: true };
    expect(classifySign(row.landmarks, 'Right', { aspect: row.aspect, motion: leaving }).label).toBe('L');
  });

  it('does not turn a still I into J or a still point into Z', () => {
    const eye = real('I');
    expect(classifySign(eye.landmarks, 'Right', { aspect: eye.aspect, motion: STILL_CUES }).label).not.toBe('J');
    const dee = real('D');
    expect(classifySign(dee.landmarks, 'Right', { aspect: dee.aspect, motion: STILL_CUES }).label).not.toBe('Z');
  });

  it('promotes I plus a pinky flick to J', () => {
    const eye = real('I');
    const flick: MotionCues = { ...STILL_CUES, pinkyFlick: true };
    expect(classifySign(eye.landmarks, 'Right', { aspect: eye.aspect, motion: flick }).label).toBe('J');
  });

  it('still has an open-palm space and a thumbs-down delete on the synthetic shapes', () => {
    expect(classifySign(buildHand(SHAPES.space), 'Right').kind).toBe('space');
    expect(classifySign(buildHand(SHAPES.delete), 'Right').kind).toBe('delete');
  });
});

describe('personal calibration', () => {
  it('overrides the general model when the saved samples are this hand', () => {
    const row = real('Y');
    const features = modelFeatureVector(row.landmarks, row.aspect)!;
    const samples: CalibrationSample[] = Array.from({ length: 8 }, () => ({
      label: 'Y',
      features: features.map((value) => value + 0.01),
    }));
    const vote = personalVote(features, samples);
    expect(vote?.label).toBe('Y');
    const hit = classifySign(row.landmarks, 'Right', { aspect: row.aspect, personal: samples });
    expect(hit.label).toBe('Y');
  });

  it('ignores a far-away calibration when the hand is a different shape', () => {
    const y = real('Y');
    const bee = real('B');
    const features = modelFeatureVector(y.landmarks, y.aspect)!;
    const samples: CalibrationSample[] = [{ label: 'Y', features }];
    expect(personalVote(modelFeatureVector(bee.landmarks, bee.aspect)!, samples)).toBeNull();
  });
});

describe('frame smoothing', () => {
  it('waits for a majority instead of trusting one flicker', () => {
    const history = ['A', 'B', 'A', 'A', 'B', 'A', 'A', 'B'];
    expect(majorityLabel(history)).toBe('A');
    expect(majorityLabel(['L', null, null, null])).toBe('L');
  });
});
