import type { Landmark } from './geometry';
import { modelFeatureVector } from './model-features';

/**
 * 152 numbers for a pair of hands: each hand's 73-d letter features, then
 * wrist and index-tip offsets from the image-left hand to the image-right
 * hand, in units of palm size. This matches `pair_vector` in training/train_two.py.
 * The caller orders the hands by wrist x.
 */
export function twoHandFeatureVector(
  left: Landmark[],
  right: Landmark[],
  aspect: number,
): number[] | null {
  if (!Number.isFinite(aspect) || aspect < 0.2) return null;
  const leftFeatures = modelFeatureVector(left, aspect);
  const rightFeatures = modelFeatureVector(right, aspect);
  const between = pairOffset(left, right, aspect);
  if (!leftFeatures || !rightFeatures || !between) return null;
  return [...leftFeatures, ...rightFeatures, ...between];
}

function pairOffset(left: Landmark[], right: Landmark[], aspect: number): number[] | null {
  if (left.length < 21 || right.length < 21) return null;
  const scalePoint = (point: Landmark) => ({
    x: point.x * aspect,
    y: point.y,
  });
  const a = left.map(scalePoint);
  const b = right.map(scalePoint);
  const palm = (points: { x: number; y: number }[]) =>
    Math.hypot(points[0].x - points[9].x, points[0].y - points[9].y) || 1;
  const scale = (palm(a) + palm(b)) / 2;
  const dx = (b[0].x - a[0].x) / scale;
  const dy = (b[0].y - a[0].y) / scale;
  const ix = (b[8].x - a[8].x) / scale;
  const iy = (b[8].y - a[8].y) / scale;
  return [dx, dy, Math.hypot(dx, dy), ix, iy, Math.hypot(ix, iy)];
}
