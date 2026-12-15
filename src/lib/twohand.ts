import type { Landmark } from './geometry';
import model from './twohand-model.json';
import { twoHandFeatureVector } from './twohand-features';

export interface TwoHandScore {
  label: string;
  probability: number;
}

interface Layer {
  w: number[][];
  b: number[];
}

interface TwoHandModel {
  signs: string[];
  shown: string[];
  threshold: number;
  mean: number[];
  std: number[];
  layers: Layer[];
}

const net = model as TwoHandModel;

function relu(values: number[]): number[] {
  return values.map((value) => (value > 0 ? value : 0));
}

function softmax(values: number[]): number[] {
  const peak = Math.max(...values);
  const exps = values.map((value) => Math.exp(value - peak));
  const sum = exps.reduce((total, value) => total + value, 0) || 1;
  return exps.map((value) => value / sum);
}

function dense(input: number[], layer: Layer, activate: boolean): number[] {
  const out = layer.b.slice();
  for (let j = 0; j < layer.b.length; j++) {
    let sum = layer.b[j];
    const column = layer.w;
    for (let i = 0; i < input.length; i++) sum += input[i] * column[i][j];
    out[j] = sum;
  }
  return activate ? relu(out) : out;
}

/**
 * Read a two-hand pose. Returns nothing when the winning class is the
 * no-gesture abstain, or the probability is under the training threshold.
 * Hands must already be ordered by wrist x.
 */
export function predictTwoHands(
  left: Landmark[],
  right: Landmark[],
  aspect: number,
): TwoHandScore | null {
  const features = twoHandFeatureVector(left, right, aspect);
  if (!features || features.length !== net.mean.length) return null;
  const normed = features.map((value, index) => (value - net.mean[index]) / net.std[index]);
  const hidden = dense(normed, net.layers[0], true);
  const probs = softmax(dense(hidden, net.layers[1], false));
  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
  const label = net.signs[best];
  const probability = probs[best];
  if (!label || label === 'none' || probability < net.threshold) return null;
  return { label, probability };
}
