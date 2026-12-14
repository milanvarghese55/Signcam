import type { Landmark } from './geometry';
import model from './letter-model.json';
import { modelFeatureVector } from './model-features';

export interface LetterScore {
  label: string;
  probability: number;
}

interface Layer {
  w: number[][];
  b: number[];
}

interface LetterModel {
  letters: string[];
  aspect: number;
  mean: number[];
  std: number[];
  layers: Layer[];
}

const net = model as LetterModel;

export const MODEL_LETTERS = net.letters;
export const MODEL_ASPECT = net.aspect;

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

/** Standardise with the training mean and variance. Calibration k-NN uses this too. */
export function standardiseFeatures(features: number[]): number[] {
  return features.map((value, i) => (value - net.mean[i]) / net.std[i]);
}

export function predictFromFeatures(features: number[]): LetterScore[] {
  const normed = standardiseFeatures(features);
  const hidden1 = dense(normed, net.layers[0], true);
  const hidden2 = dense(hidden1, net.layers[1], true);
  const logits = dense(hidden2, net.layers[2], false);
  const probs = softmax(logits);
  return net.letters
    .map((label, index) => ({ label, probability: probs[index] }))
    .sort((a, b) => b.probability - a.probability);
}

export function predictLetters(landmarks: Landmark[], aspect: number): LetterScore[] | null {
  const features = modelFeatureVector(landmarks, aspect);
  if (!features) return null;
  return predictFromFeatures(features);
}
