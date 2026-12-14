import { describe, expect, it } from 'vitest';
import { classifySign } from '../src/lib/classifier';
import { sampleObservation } from '../src/demo/sample';
import { evaluatePoses } from '../src/lib/poses';

describe('sample clip', () => {
  it('feeds an L the letter classifier can read', () => {
    const frame = sampleObservation('sign', 400);
    expect(frame?.observation.hands).toHaveLength(1);
    const hand = frame!.observation.hands[0];
    expect(classifySign(hand.landmarks, hand.handedness, { aspect: frame!.aspect }).label).toBe('L');
  });

  it('feeds a thinking pose and then a shrug', () => {
    const thinking = sampleObservation('meme', 500);
    expect(evaluatePoses(thinking!.observation).best?.id).toBe('thinking');
    const shrug = sampleObservation('meme', 3000);
    expect(evaluatePoses(shrug!.observation).best?.id).toBe('shrug');
    expect(sampleObservation('meme', 6000)).toBeNull();
  });
});
