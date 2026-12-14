export interface HoldState {
  label: string | null;
  since: number;
  gapStart: number | null;
  locked: string | null;
  lockedAt: number;
  cooldownUntil: number;
}

export const EMPTY_HOLD: HoldState = {
  label: null,
  since: 0,
  gapStart: null,
  locked: null,
  lockedAt: 0,
  cooldownUntil: 0,
};

export interface HoldOptions {
  /** How long the same label must be held before it commits. */
  holdMs: number;
  /** While the label stays locked, commit it again after this interval. 0 disables repeat. */
  repeatMs: number;
  /** Brief dropouts shorter than this do not reset the hold. */
  graceMs: number;
  minConfidence: number;
  /** After a commit, suppress the next one until this elapses, then require a fresh hold. */
  cooldownMs: number;
}

export const SIGN_HOLD: HoldOptions = {
  holdMs: 1000,
  repeatMs: 1300,
  graceMs: 180,
  minConfidence: 0.58,
  cooldownMs: 0,
};

export const MEME_HOLD: HoldOptions = {
  holdMs: 700,
  repeatMs: 0,
  graceMs: 160,
  minConfidence: 0.62,
  cooldownMs: 2200,
};

export interface HoldStep {
  state: HoldState;
  display: string | null;
  /** 0–1 progress toward the next commit. Frozen during a short gap. */
  progress: number;
  commit: string | null;
  cooling: boolean;
}

function progressBetween(since: number, until: number, holdMs: number): number {
  if (holdMs <= 0) return 1;
  return Math.min(1, Math.max(0, (until - since) / holdMs));
}

/**
 * Debounce a stream of labels. A commit fires once when a label has been
 * stable for `holdMs`. The same label does not commit on every frame.
 */
export function stepHold(
  prev: HoldState,
  sample: { label: string | null; confidence: number },
  now: number,
  options: HoldOptions,
): HoldStep {
  let state = prev;
  if (state.cooldownUntil > 0 && now >= state.cooldownUntil && state.locked) {
    state = { ...state, locked: null, cooldownUntil: 0 };
  }

  const confident = Boolean(sample.label) && sample.confidence >= options.minConfidence;
  if (!confident) {
    const gapStart = state.gapStart ?? now;
    if (state.label && now - gapStart <= options.graceMs) {
      return {
        state: { ...state, gapStart },
        display: state.label,
        progress: progressBetween(state.since, gapStart, options.holdMs),
        commit: null,
        cooling: now < state.cooldownUntil,
      };
    }
    return {
      state: { ...EMPTY_HOLD },
      display: null,
      progress: 0,
      commit: null,
      cooling: false,
    };
  }

  const label = sample.label as string;
  if (label !== state.label) {
    state = {
      ...state,
      label,
      since: Math.max(now, state.cooldownUntil),
      gapStart: null,
    };
  } else {
    state = { ...state, gapStart: null };
  }

  const cooling = now < state.cooldownUntil;
  const progress = cooling ? 0 : progressBetween(state.since, now, options.holdMs);
  let commit: string | null = null;
  if (!cooling && now - state.since >= options.holdMs) {
    const fresh = label !== state.locked;
    const repeated =
      options.repeatMs > 0 && state.locked === label && now - state.lockedAt >= options.repeatMs;
    if (fresh || repeated) commit = label;
  }

  if (commit) {
    const cooldownUntil = options.cooldownMs > 0 ? now + options.cooldownMs : 0;
    state = {
      ...state,
      locked: label,
      lockedAt: now,
      cooldownUntil,
      since: options.cooldownMs > 0 ? cooldownUntil : state.since,
    };
  }

  return {
    state,
    display: label,
    progress: commit && options.cooldownMs > 0 ? 0 : progress,
    commit,
    cooling: now < state.cooldownUntil,
  };
}
