import { describe, expect, it } from 'vitest';
import { EMPTY_HOLD, MEME_HOLD, SIGN_HOLD, stepHold, type HoldState } from '../src/lib/smoothing';

function holdFor(label: string, ms: number, options = SIGN_HOLD) {
  let state: HoldState = { ...EMPTY_HOLD };
  let commit: string | null = null;
  let progress = 0;
  const steps = ms / 50;
  for (let i = 0; i <= steps; i++) {
    const step = stepHold(state, { label, confidence: 0.9 }, i * 50, options);
    state = step.state;
    commit = step.commit ?? commit;
    progress = step.progress;
    if (step.commit) return { commit: step.commit, at: i * 50, state, progress };
  }
  return { commit, at: ms, state, progress };
}

describe('hold-to-commit', () => {
  it('commits a letter once it has been steady for the hold window', () => {
    const early = holdFor('L', 750);
    expect(early.commit).toBeNull();
    expect(early.progress).toBeGreaterThan(0.9);
    expect(early.progress).toBeLessThan(1);
    const done = holdFor('L', 800);
    expect(done.commit).toBe('L');
    expect(done.at).toBe(800);
  });

  it('does not commit again on the next frames of the same hold', () => {
    let state: HoldState = { ...EMPTY_HOLD };
    const commits: number[] = [];
    for (let t = 0; t <= 1600; t += 50) {
      const step = stepHold(state, { label: 'A', confidence: 0.9 }, t, SIGN_HOLD);
      state = step.state;
      if (step.commit) commits.push(t);
    }
    expect(commits).toEqual([800]);
  });

  it('can repeat a letter when the hold continues', () => {
    let state: HoldState = { ...EMPTY_HOLD };
    const commits: number[] = [];
    for (let t = 0; t <= 2400; t += 50) {
      const step = stepHold(state, { label: 'E', confidence: 0.9 }, t, SIGN_HOLD);
      state = step.state;
      if (step.commit) commits.push(t);
    }
    expect(commits).toEqual([800, 1900]);
  });

  it('drops a flicker instead of typing it', () => {
    let state: HoldState = { ...EMPTY_HOLD };
    const labels = ['A', 'A', 'B', 'A', 'A', 'A', 'A'];
    const commits: string[] = [];
    labels.forEach((label, index) => {
      const step = stepHold(state, { label, confidence: 0.95 }, index * 200, SIGN_HOLD);
      state = step.state;
      if (step.commit) commits.push(step.commit);
    });
    expect(commits).toEqual([]);
  });

  it('ignores a brief dropout shorter than the grace period', () => {
    let state: HoldState = { ...EMPTY_HOLD };
    const stepAt = (label: string | null, t: number) => {
      const step = stepHold(state, { label, confidence: label ? 0.9 : 0 }, t, SIGN_HOLD);
      state = step.state;
      return step;
    };
    stepAt('V', 0);
    stepAt('V', 400);
    const gap = stepAt(null, 500);
    expect(gap.display).toBe('V');
    expect(gap.commit).toBeNull();
    const back = stepAt('V', 800);
    expect(back.commit).toBe('V');
  });

  it('releases the lock after the hand goes away, so the letter can be signed again', () => {
    let state: HoldState = { ...EMPTY_HOLD };
    const run = (label: string | null, t: number) => {
      const step = stepHold(state, { label, confidence: label ? 0.9 : 0 }, t, SIGN_HOLD);
      state = step.state;
      return step;
    };
    expect(run('K', 0).commit).toBeNull();
    expect(run('K', 1000).commit).toBe('K');
    run(null, 1200);
    run(null, 1500);
    expect(run('K', 1600).commit).toBeNull();
    expect(run('K', 2600).commit).toBe('K');
  });

  it('refuses low-confidence samples', () => {
    const step = stepHold(EMPTY_HOLD, { label: 'A', confidence: 0.2 }, 2000, SIGN_HOLD);
    expect(step.commit).toBeNull();
    expect(step.display).toBeNull();
  });

  it('triggers a pose at 0.7s and then cools down before it can fire again', () => {
    let state: HoldState = { ...EMPTY_HOLD };
    const commits: number[] = [];
    let cooling = false;
    for (let t = 0; t <= 4000; t += 50) {
      const step = stepHold(state, { label: 'thinking', confidence: 0.9 }, t, MEME_HOLD);
      state = step.state;
      cooling = step.cooling || cooling;
      if (step.commit) commits.push(t);
    }
    expect(commits[0]).toBe(700);
    expect(cooling).toBe(true);
    expect(commits[1]).toBeGreaterThanOrEqual(700 + MEME_HOLD.cooldownMs + MEME_HOLD.holdMs);
    expect(commits[1] - commits[0]).toBeGreaterThan(2200);
  });
});
