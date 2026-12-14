import { describe, expect, it } from 'vitest';
import { reduceTranscript } from '../src/lib/transcript';

describe('transcript', () => {
  it('appends letters', () => {
    const text = ['H', 'I'].reduce((current, value) => reduceTranscript(current, { type: 'letter', value }), '');
    expect(text).toBe('HI');
  });

  it('inserts a single space', () => {
    expect(reduceTranscript('HI', { type: 'space' })).toBe('HI ');
    expect(reduceTranscript('HI ', { type: 'space' })).toBe('HI ');
  });

  it('deletes one character and can clear everything', () => {
    expect(reduceTranscript('HI', { type: 'delete' })).toBe('H');
    expect(reduceTranscript('', { type: 'delete' })).toBe('');
    expect(reduceTranscript('hello', { type: 'clear' })).toBe('');
  });

  it('puts a gap before a word but not at the start or after a space', () => {
    expect(reduceTranscript('', { type: 'word', value: 'hello' })).toBe('hello');
    expect(reduceTranscript('A', { type: 'word', value: 'hello' })).toBe('A hello');
    expect(reduceTranscript('A ', { type: 'word', value: 'yes' })).toBe('A yes');
  });

  it('keeps internal spaces in a multi-word sign', () => {
    expect(reduceTranscript('well', { type: 'word', value: 'thank you' })).toBe('well thank you');
  });
});
