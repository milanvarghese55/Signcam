import { describe, expect, it } from 'vitest';
import { classifySign } from '../src/lib/classifier';
import { sampleObservation } from '../src/demo/sample';

describe('sample clip', () => {
  it('feeds an L the letter classifier can read', () => {
    const frame = sampleObservation(400);
    expect(frame?.frame.hands).toHaveLength(1);
    const hand = frame!.frame.hands[0];
    expect(classifySign(hand.landmarks, hand.handedness, { aspect: frame!.aspect }).label).toBe('L');
  });

  it('ends after four seconds', () => {
    expect(sampleObservation(6000)).toBeNull();
  });
});
