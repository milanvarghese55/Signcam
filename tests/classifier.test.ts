import { describe, expect, it } from 'vitest';
import { classifySign, nearestLetters, REJECT_DISTANCE } from '../src/lib/classifier';
import { extractFeatures, toVector, weightedDistance } from '../src/lib/hand';
import { STILL_CUES, type MotionCues } from '../src/lib/motion';
import { buildHand, jitterHand, mirrorAboutWrist, SHAPES, transformHand } from '../src/lib/synthetic';
import { LETTER_TEMPLATES } from '../src/lib/templates';

const LETTERS = ['A','B','C','D','E','F','G','H','I','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y'] as const;

describe('letter classifier', () => {
  it.each(LETTERS)('reads a canonical %s', (letter) => {
    const hit = classifySign(buildHand(SHAPES[letter]), 'Right');
    expect(hit.kind).toBe('letter');
    expect(hit.label).toBe(letter);
    expect(hit.confidence).toBeGreaterThan(0.7);
  });

  it('keeps every template nearer to itself than to the runner-up', () => {
    for (const template of LETTER_TEMPLATES) {
      const ranked = nearestLetters(template.vector);
      expect(ranked[0].label).toBe(template.label);
      expect(ranked[0].distance).toBeLessThan(0.02);
      expect(ranked[1].distance - ranked[0].distance).toBeGreaterThan(0.12);
    }
  });

  it('still reads L after a move, a zoom, and a mirror', () => {
    const scaled = transformHand(buildHand(SHAPES.L), {
      scale: 3,
      translate: { x: 40, y: 15, z: 0 },
    });
    expect(classifySign(scaled, 'Right').label).toBe('L');
    expect(classifySign(mirrorAboutWrist(buildHand(SHAPES.L)), 'Left').label).toBe('L');
  });

  it('tolerates a little landmark noise on several letters', () => {
    for (const letter of ['A', 'B', 'L', 'V', 'Y', 'O'] as const) {
      const noisy = jitterHand(buildHand(SHAPES[letter]), 0.01, 7 + letter.charCodeAt(0));
      expect(classifySign(noisy, 'Right').label).toBe(letter);
    }
  });

  it('would rather say nothing than invent a letter for a scrambled hand', () => {
    const scrambled = buildHand(SHAPES.A).map((_point, index) => ({
      x: (index % 5) * 0.02,
      y: (index % 3) * -0.01,
      z: 0.3,
    }));
    // Keep a real palm size so normalisation is defined, then fold the fingers randomly.
    scrambled[0] = { x: 0, y: 0, z: 0 };
    scrambled[9] = { x: 0.2, y: -1, z: 0.4 };
    const hit = classifySign(scrambled, 'Right');
    expect(hit.kind).toBe('none');
  });

  it('rejects matches that are farther than the cutoff', () => {
    const far = LETTER_TEMPLATES[0].vector.map((value, index) => (index % 2 === 0 ? 1 - value : value * 0.1));
    const nearest = nearestLetters(far)[0];
    expect(nearest.distance).toBeGreaterThan(REJECT_DISTANCE);
    expect(weightedDistance(far, LETTER_TEMPLATES[0].vector)).toBeGreaterThan(0.2);
  });
});

describe('gestures and word signs', () => {
  it('uses an open palm as space and a thumbs-down fist as delete', () => {
    expect(classifySign(buildHand(SHAPES.space), 'Right')).toMatchObject({ kind: 'space', label: 'space' });
    expect(classifySign(buildHand(SHAPES.delete), 'Right')).toMatchObject({ kind: 'delete', label: 'delete' });
  });

  it('reads I love you as a word rather than Y or L', () => {
    const hit = classifySign(buildHand(SHAPES.ily), 'Right');
    expect(hit.kind).toBe('word');
    expect(hit.label).toBe('I love you');
  });

  it('reads the three-finger pinch as no, and a full circle as O', () => {
    expect(classifySign(buildHand(SHAPES.no), 'Right').label).toBe('no');
    expect(classifySign(buildHand(SHAPES.O), 'Right').label).toBe('O');
  });

  it('does not turn a still I into J or a still D into Z', () => {
    expect(classifySign(buildHand(SHAPES.I), 'Right', { motion: STILL_CUES }).label).toBe('I');
    expect(classifySign(buildHand(SHAPES.D), 'Right', { motion: STILL_CUES }).label).toBe('D');
  });

  it('promotes an I with a pinky flick to J and a point that zigzags to Z', () => {
    const flick: MotionCues = { ...STILL_CUES, pinkyFlick: true };
    const zigzag: MotionCues = { ...STILL_CUES, indexZigzag: true };
    expect(classifySign(buildHand(SHAPES.I), 'Right', { motion: flick }).label).toBe('J');
    expect(classifySign(buildHand(SHAPES.D), 'Right', { motion: zigzag }).label).toBe('Z');
  });

  it('reads a wave or a hand at the forehead as hello, not space', () => {
    const wave: MotionCues = { ...STILL_CUES, wave: true };
    expect(classifySign(buildHand(SHAPES.space), 'Right', { motion: wave }).label).toBe('hello');
    expect(
      classifySign(buildHand(SHAPES.B), 'Right', { foreheadDist: 0.3 }).label,
    ).toBe('hello');
  });

  it('reads a flat hand leaving the chin as thank you', () => {
    const leaving: MotionCues = { ...STILL_CUES, leavingChin: true };
    expect(classifySign(buildHand(SHAPES.B), 'Right', { motion: leaving }).label).toBe('thank you');
  });

  it('reads a nodding fist as yes and a still fist as a letter', () => {
    const nod: MotionCues = { ...STILL_CUES, nod: true };
    expect(classifySign(buildHand(SHAPES.S), 'Right', { motion: nod }).label).toBe('yes');
    expect(classifySign(buildHand(SHAPES.S), 'Right').label).toBe('S');
  });

  it('exposes the feature vector it actually classified', () => {
    const hit = classifySign(buildHand(SHAPES.L), 'Right');
    expect(hit.features.extension[1]).toBeGreaterThan(0.9);
    expect(toVector(extractFeatures(buildHand(SHAPES.L), 'Right'))).toHaveLength(19);
    expect(hit.nearest[0].label).toBe('L');
  });
});
