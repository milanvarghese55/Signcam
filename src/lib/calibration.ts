import { standardiseFeatures } from './mlp';

export interface CalibrationSample {
  label: string;
  /** Raw model feature vector, before standardising. */
  features: number[];
}

export interface PersonalVote {
  label: string;
  probability: number;
  distance: number;
}

const OVERRIDE_DISTANCE = 3.2;

function distance(a: number[], b: number[]): number {
  let sum = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

/**
 * k-NN over samples the user recorded on this machine. A close, agreeing
 * neighbourhood overrides the general model, which has never seen this hand.
 */
export function personalVote(features: number[], samples: CalibrationSample[]): PersonalVote | null {
  if (samples.length === 0) return null;
  const query = standardiseFeatures(features);
  const ranked = samples
    .map((sample) => ({
      label: sample.label,
      distance: distance(query, standardiseFeatures(sample.features)),
    }))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, 5);
  const nearest = ranked[0];
  if (!nearest || nearest.distance > OVERRIDE_DISTANCE) return null;
  const votes = new Map<string, number>();
  for (const row of ranked) votes.set(row.label, (votes.get(row.label) ?? 0) + 1);
  let label = nearest.label;
  let count = 0;
  for (const [name, n] of votes) {
    if (n > count) {
      label = name;
      count = n;
    }
  }
  if (count < Math.ceil(ranked.length / 2)) return null;
  const probability = Math.max(0, Math.min(1, 1 - nearest.distance / (OVERRIDE_DISTANCE * 1.4)));
  return { label, probability: Math.max(probability, 0.7), distance: nearest.distance };
}
