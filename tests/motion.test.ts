import { describe, expect, it } from 'vitest';
import { makeMotionSample, readMotion, type MotionSample } from '../src/lib/motion';
import { buildHand, SHAPES } from '../src/lib/synthetic';

function frames(partials: Partial<MotionSample>[]): MotionSample[] {
  return partials.map((partial, index) => ({
    t: index * 70,
    wrist: { x: 0, y: 0 },
    indexTip: { x: 0, y: -1.4 },
    pinkyTip: { x: 0.4, y: -1 },
    chinDist: null,
    foreheadDist: null,
    ...partial,
  }));
}

describe('motion cues', () => {
  it('detects a side-to-side wave and ignores a still hand', () => {
    const xs = [0, 0.08, 0.18, 0.26, 0.14, 0.02, -0.08, 0.06, 0.16];
    const wave = readMotion(frames(xs.map((x) => ({ wrist: { x, y: 0.02 } }))));
    expect(wave.wave).toBe(true);
    expect(wave.nod).toBe(false);
    const still = readMotion(frames(xs.map(() => ({ wrist: { x: 0.4, y: 0.2 } }))));
    expect(still.wave).toBe(false);
    expect(still.nod).toBe(false);
  });

  it('detects a nod from vertical wrist travel', () => {
    const ys = [0, -0.06, -0.12, -0.05, 0.04, 0.1, 0.02, -0.08];
    const nod = readMotion(frames(ys.map((y) => ({ wrist: { x: 0.01, y } }))));
    expect(nod.nod).toBe(true);
    expect(nod.wave).toBe(false);
  });

  it('detects an index zigzag and a pinky flick', () => {
    const xs = [0, 0.12, 0.22, 0.08, -0.06, 0.1, 0.24];
    const zigzag = readMotion(frames(xs.map((x) => ({ indexTip: { x, y: -1.3 } }))));
    expect(zigzag.indexZigzag).toBe(true);

    const flick = readMotion(
      frames([
        { pinkyTip: { x: 0.3, y: -1.2 } },
        { pinkyTip: { x: 0.34, y: -1.05 } },
        { pinkyTip: { x: 0.42, y: -0.8 } },
        { pinkyTip: { x: 0.55, y: -0.62 } },
        { pinkyTip: { x: 0.7, y: -0.7 } },
        { pinkyTip: { x: 0.78, y: -0.9 } },
      ]),
    );
    expect(flick.pinkyFlick).toBe(true);
  });

  it('detects a flat hand moving away from the chin', () => {
    const chin = [0.3, 0.28, 0.34, 0.48, 0.62, 0.8];
    const leaving = readMotion(frames(chin.map((chinDist) => ({ chinDist }))));
    expect(leaving.leavingChin).toBe(true);
    const parked = readMotion(frames(chin.map(() => ({ chinDist: 0.3 }))));
    expect(parked.leavingChin).toBe(false);
  });

  it('needs several frames before it will call a gesture', () => {
    expect(readMotion(frames([{ wrist: { x: 0, y: 0 } }, { wrist: { x: 1, y: 0 } }])).wave).toBe(false);
  });

  it('measures chin distance from raw landmarks and a face', () => {
    const hand = buildHand(SHAPES.B).map((point) => ({
      x: 0.5 + point.x * 0.15,
      y: 0.6 + point.y * 0.15,
      z: point.z,
    }));
    const face = Array.from({ length: 478 }, () => ({ x: 0, y: 0, z: 0 }));
    face[33] = { x: 0.4, y: 0.4, z: 0 };
    face[263] = { x: 0.6, y: 0.4, z: 0 };
    face[152] = { x: 0.5, y: 0.55, z: 0 };
    face[10] = { x: 0.5, y: 0.3, z: 0 };
    const sample = makeMotionSample(hand, 0, face);
    expect(sample.chinDist).not.toBeNull();
    expect(sample.foreheadDist).not.toBeNull();
    expect(sample.wrist.x).toBeGreaterThan(0);
  });
});
