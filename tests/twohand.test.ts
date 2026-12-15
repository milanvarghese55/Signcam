import { describe, expect, it } from 'vitest';
import golden from './fixtures/twohand-golden.json';
import { twoHandFeatureVector } from '../src/lib/twohand-features';
import { predictTwoHands } from '../src/lib/twohand';

describe('two-hand gestures', () => {
  it('matches the python pair vector on a held-out photo', () => {
    const [left, right] = golden.hands;
    const features = twoHandFeatureVector(left, right, golden.aspect);
    expect(features).not.toBeNull();
    features!.forEach((value, index) => expect(value).toBeCloseTo(golden.features[index], 4));
  });

  it('names that held-out pair', () => {
    const [left, right] = golden.hands;
    expect(predictTwoHands(left, right, golden.aspect)?.label).toBe(golden.label);
  });
});
