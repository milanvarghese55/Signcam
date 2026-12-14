import { describe, expect, it } from 'vitest';
import golden from './fixtures/letter-golden.json';
import heldout from './fixtures/letter-heldout.json';
import { predictLetters } from '../src/lib/mlp';
import { modelFeatureVector } from '../src/lib/model-features';

describe('letter network', () => {
  it('matches the Python feature vector on a real hand', () => {
    const features = modelFeatureVector(golden.landmarks, golden.aspect);
    expect(features).not.toBeNull();
    features!.forEach((value, index) => expect(value).toBeCloseTo(golden.features[index], 4));
  });

  it('reads held-out real hands from the test split', () => {
    let correct = 0;
    for (const row of heldout) {
      const ranked = predictLetters(row.landmarks, row.aspect);
      expect(ranked).not.toBeNull();
      if (ranked![0].label === row.letter) correct += 1;
      const sum = ranked!.reduce((total, item) => total + item.probability, 0);
      expect(sum).toBeCloseTo(1, 5);
    }
    expect(correct / heldout.length).toBeGreaterThan(0.9);
  });

  it('is unchanged by a square aspect on already-isotropic coordinates stretched back', () => {
    const stretched = golden.landmarks.map((point) => ({
      ...point,
      x: point.x / 2,
      z: (point.z ?? 0) / 2,
    }));
    const original = modelFeatureVector(golden.landmarks, golden.aspect);
    const corrected = modelFeatureVector(stretched, golden.aspect * 2);
    corrected!.forEach((value, index) => expect(value).toBeCloseTo(original![index], 4));
  });
});
