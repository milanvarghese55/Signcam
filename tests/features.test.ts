import { describe, expect, it } from 'vitest';
import { extractFeatures, FEATURE_WEIGHTS, toVector } from '../src/lib/hand';
import { buildHand, mirrorAboutWrist, SHAPES, transformHand } from '../src/lib/synthetic';

function vectorOf(name: keyof typeof SHAPES, handedness: 'Left' | 'Right' = 'Right') {
  return toVector(extractFeatures(buildHand(SHAPES[name]), handedness));
}

describe('hand features', () => {
  it('scores an extended finger much higher than a curled one', () => {
    const open = extractFeatures(buildHand(SHAPES.space), 'Right');
    const fist = extractFeatures(buildHand(SHAPES.A), 'Right');
    expect(open.extension[1]).toBeGreaterThan(0.9);
    expect(fist.extension[1]).toBeLessThan(0.45);
  });

  it('spreads V farther than U', () => {
    const v = extractFeatures(buildHand(SHAPES.V), 'Right');
    const u = extractFeatures(buildHand(SHAPES.U), 'Right');
    expect(v.indexMiddle).toBeGreaterThan(u.indexMiddle + 0.3);
  });

  it('marks crossed fingertips as negative and parallel ones as positive', () => {
    const crossed = extractFeatures(buildHand(SHAPES.R), 'Right');
    const together = extractFeatures(buildHand(SHAPES.U), 'Right');
    expect(crossed.indexMiddleCross).toBeLessThan(0);
    expect(together.indexMiddleCross).toBeGreaterThan(0);
  });

  it('tells an upright hand from a downward one', () => {
    const up = extractFeatures(buildHand(SHAPES.K), 'Right');
    const down = extractFeatures(buildHand(SHAPES.P), 'Right');
    const side = extractFeatures(buildHand(SHAPES.G), 'Right');
    expect(up.fingerUp).toBeGreaterThan(0.8);
    expect(down.fingerUp).toBeLessThan(-0.8);
    expect(Math.abs(side.fingerUp)).toBeLessThan(0.2);
  });

  it('raises the hook feature for X and not for a straight index', () => {
    const hook = extractFeatures(buildHand(SHAPES.X), 'Right');
    const straight = extractFeatures(buildHand(SHAPES.D), 'Right');
    expect(hook.indexHook).toBeGreaterThan(0.7);
    expect(straight.indexHook).toBeLessThan(0.2);
  });

  it('is unchanged when the hand moves or the camera zooms', () => {
    const base = toVector(extractFeatures(buildHand(SHAPES.L), 'Right'));
    const moved = toVector(
      extractFeatures(
        transformHand(buildHand(SHAPES.L), { scale: 4.5, translate: { x: 120, y: -30, z: 2 } }),
        'Right',
      ),
    );
    base.forEach((value, index) => expect(moved[index]).toBeCloseTo(value, 5));
  });

  it('mirrors a left hand back onto the right-hand feature vector', () => {
    const right = vectorOf('Y', 'Right');
    const left = toVector(extractFeatures(mirrorAboutWrist(buildHand(SHAPES.Y)), 'Left'));
    right.forEach((value, index) => expect(left[index]).toBeCloseTo(value, 5));
  });

  it('packs a vector with one weight per component', () => {
    expect(vectorOf('B')).toHaveLength(FEATURE_WEIGHTS.length);
    expect(vectorOf('B').every((value) => value >= 0 && value <= 1)).toBe(true);
  });
});
