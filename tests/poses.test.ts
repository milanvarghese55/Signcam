import { describe, expect, it } from 'vitest';
import type { Landmark } from '../src/lib/geometry';
import { evaluatePoses, type ObservedHand, type PoseObservation } from '../src/lib/poses';
import { placeHand, placeLandmarkAt, shape, SHAPES, type HandSpec } from '../src/lib/synthetic';

function face(opts: { yaw?: number; cx?: number; cy?: number; width?: number } = {}): Landmark[] {
  const cx = opts.cx ?? 0.5;
  const cy = opts.cy ?? 0.42;
  const width = opts.width ?? 0.22;
  const yaw = opts.yaw ?? 0;
  const points = Array.from({ length: 478 }, () => ({ x: 0, y: 0, z: 0 }));
  points[33] = { x: cx - width / 2, y: cy - 0.02, z: 0 };
  points[263] = { x: cx + width / 2, y: cy - 0.02, z: 0 };
  points[1] = { x: cx + yaw * width, y: cy + 0.02, z: 0 };
  points[13] = { x: cx + yaw * width * 0.4, y: cy + 0.07, z: 0 };
  points[152] = { x: cx, y: cy + 0.14, z: 0 };
  points[10] = { x: cx, y: cy - 0.12, z: 0 };
  points[234] = { x: cx - width * 0.62, y: cy + 0.01, z: 0 };
  points[454] = { x: cx + width * 0.62, y: cy + 0.01, z: 0 };
  return points;
}

function hand(spec: HandSpec, at: { x: number; y: number; size?: number }): ObservedHand {
  return { landmarks: placeHand(spec, at), handedness: 'Right' };
}

function pointAt(spec: HandSpec, index: number, target: { x: number; y: number }, size = 0.12): ObservedHand {
  return { landmarks: placeLandmarkAt(spec, index, target, size), handedness: 'Right' };
}

function body(points: Record<number, { x: number; y: number; z: number; visibility?: number }>): Landmark[] {
  const pose = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0 }));
  for (const [index, point] of Object.entries(points)) pose[Number(index)] = point;
  return pose;
}

function observe(partial: Partial<PoseObservation>): PoseObservation {
  return { hands: [], face: null, pose: null, ...partial };
}

const pointDown = shape({
  curl: [0.7, 0.04, 0.96, 0.96, 0.96],
  thumbOut: 0.2,
  thumbAcross: 0.4,
  orientation: Math.PI,
});

const pointSide = shape({
  curl: [0.4, 0.04, 0.96, 0.96, 0.96],
  thumbOut: 0.3,
  orientation: Math.PI / 2,
});

describe('meme poses', () => {
  it('sees a finger on the lips as thinking', () => {
    const seen = face();
    const result = evaluatePoses(
      observe({
        face: seen,
        hands: [pointAt(shape({ curl: [0.5, 0.02, 0.96, 0.96, 0.96], thumbOut: 0.3 }), 8, seen[13], 0.1)],
      }),
    );
    expect(result.best?.id).toBe('thinking');
    expect(result.best?.confidence).toBeGreaterThan(0.62);
  });

  it('sees an open hand over the nose as a facepalm, not thinking', () => {
    const seen = face();
    const result = evaluatePoses(
      observe({
        face: seen,
        hands: [pointAt(SHAPES.space, 9, seen[1], 0.11)],
      }),
    );
    expect(result.best?.id).toBe('facepalm');
    const thinking = result.scores.find((score) => score.id === 'thinking')?.score ?? 0;
    expect(thinking).toBeLessThan(0.4);
  });

  it('sees both hands at the temples as mind blown', () => {
    const seen = face();
    const result = evaluatePoses(
      observe({
        face: seen,
        hands: [
          hand(SHAPES.space, { x: seen[234].x, y: seen[33].y, size: 0.08 }),
          hand(SHAPES.space, { x: seen[454].x, y: seen[263].y, size: 0.08 }),
        ],
      }),
    );
    expect(result.best?.id).toBe('mind-blown');
  });

  it('does not call one hand at the temple mind blown', () => {
    const seen = face();
    const result = evaluatePoses(
      observe({
        face: seen,
        hands: [hand(SHAPES.space, { x: seen[234].x, y: seen[33].y, size: 0.08 })],
      }),
    );
    expect(result.best?.id).not.toBe('mind-blown');
  });

  it('sees a raised palm and a turned face as the dismissive pose', () => {
    const seen = face({ yaw: 0.34 });
    const result = evaluatePoses(
      observe({
        face: seen,
        hands: [hand(SHAPES.space, { x: 0.86, y: 0.4, size: 0.1 })],
      }),
    );
    expect(result.best?.id).toBe('drake-nah');
  });

  it('does not treat a frontal open palm as that dismissive pose', () => {
    const result = evaluatePoses(
      observe({
        face: face({ yaw: 0 }),
        hands: [hand(SHAPES.space, { x: 0.86, y: 0.4, size: 0.1 })],
      }),
    );
    expect(result.best?.id).not.toBe('drake-nah');
  });

  it('sees a downward point at a frontal face as the approving point', () => {
    const seen = face({ yaw: 0 });
    const result = evaluatePoses(
      observe({
        face: seen,
        hands: [pointAt(pointDown, 8, { x: 0.52, y: 0.78 }, 0.12)],
      }),
    );
    expect(result.best?.id).toBe('drake-yes');
  });

  it('sees a sideways point with a straight arm as the "that\'s me" point', () => {
    const seen = face({ yaw: 0.02 });
    const pose = body({
      0: { x: 0.5, y: 0.4, z: 0 },
      11: { x: 0.62, y: 0.52, z: 0 },
      12: { x: 0.4, y: 0.52, z: 0 },
      13: { x: 0.78, y: 0.52, z: 0 },
      14: { x: 0.28, y: 0.7, z: 0 },
      15: { x: 0.92, y: 0.52, z: 0 },
      16: { x: 0.32, y: 0.84, z: 0 },
    });
    const result = evaluatePoses(
      observe({
        face: seen,
        pose,
        hands: [pointAt(pointSide, 8, { x: 0.96, y: 0.52 }, 0.1)],
      }),
    );
    expect(result.best?.id).toBe('pointing');
  });

  it('sees an index finger pointed up, away from the mouth, as the pointing pose', () => {
    const seen = face({ yaw: 0 });
    const result = evaluatePoses(
      observe({
        face: seen,
        hands: [pointAt(shape({ curl: [0.4, 0.04, 0.96, 0.96, 0.96], thumbOut: 0.3 }), 8, { x: 0.72, y: 0.16 }, 0.12)],
      }),
    );
    expect(result.best?.id).toBe('pointing');
  });

  it('sees raised shoulders and bent elbows as a shrug', () => {
    const pose = body({
      7: { x: 0.64, y: 0.28, z: 0 },
      8: { x: 0.36, y: 0.28, z: 0 },
      11: { x: 0.66, y: 0.36, z: 0 },
      12: { x: 0.34, y: 0.36, z: 0 },
      13: { x: 0.8, y: 0.5, z: 0 },
      14: { x: 0.2, y: 0.5, z: 0 },
      15: { x: 0.92, y: 0.36, z: 0 },
      16: { x: 0.08, y: 0.36, z: 0 },
    });
    const result = evaluatePoses(observe({ pose }));
    expect(result.best?.id).toBe('shrug');
  });

  it('does not treat hidden arms as a shrug', () => {
    const pose = body({
      7: { x: 0.64, y: 0.28, z: 0, visibility: 0.1 },
      8: { x: 0.36, y: 0.28, z: 0, visibility: 0.1 },
      11: { x: 0.66, y: 0.36, z: 0, visibility: 0.2 },
      12: { x: 0.34, y: 0.36, z: 0, visibility: 0.2 },
      13: { x: 0.8, y: 0.5, z: 0, visibility: 0.1 },
      14: { x: 0.2, y: 0.5, z: 0, visibility: 0.1 },
      15: { x: 0.92, y: 0.36, z: 0, visibility: 0.1 },
      16: { x: 0.08, y: 0.36, z: 0, visibility: 0.1 },
    });
    const result = evaluatePoses(observe({ pose }));
    expect(result.best?.id).not.toBe('shrug');
  });

  it('still sees that shrug when pose depth is large and the frame is 16:9', () => {
    // Real pose landmarks carry a per-joint z that is not in x/y units.
    // A 3D elbow angle then reads as nearly straight and the meme never fires.
    const depth: Record<number, number> = {
      7: -0.6, 8: -0.55, 11: -0.5, 12: -0.3, 13: -0.95, 14: -0.7, 15: -1.55, 16: -1.3,
    };
    const pose = body({
      7: { x: 0.64, y: 0.28, z: depth[7] },
      8: { x: 0.36, y: 0.28, z: depth[8] },
      11: { x: 0.66, y: 0.36, z: depth[11] },
      12: { x: 0.34, y: 0.36, z: depth[12] },
      13: { x: 0.8, y: 0.5, z: depth[13] },
      14: { x: 0.2, y: 0.5, z: depth[14] },
      15: { x: 0.92, y: 0.36, z: depth[15] },
      16: { x: 0.08, y: 0.36, z: depth[16] },
    });
    const aspect = 16 / 9;
    const camera = pose.map((point) => ({
      x: point.x / aspect,
      y: point.y,
      z: (point.z ?? 0) / aspect,
    }));
    const result = evaluatePoses(observe({ pose: camera, aspect }));
    expect(result.best?.id).toBe('shrug');
    expect(result.best?.confidence).toBeGreaterThan(0.8);
  });

  it('sees wrists swapped across the chest as crossed arms', () => {
    const pose = body({
      7: { x: 0.66, y: 0.24, z: 0 },
      8: { x: 0.34, y: 0.24, z: 0 },
      11: { x: 0.64, y: 0.46, z: 0 },
      12: { x: 0.36, y: 0.46, z: 0 },
      13: { x: 0.78, y: 0.58, z: 0 },
      14: { x: 0.22, y: 0.58, z: 0 },
      15: { x: 0.4, y: 0.62, z: 0 },
      16: { x: 0.6, y: 0.66, z: 0 },
    });
    const result = evaluatePoses(observe({ pose }));
    expect(result.best?.id).toBe('crossed-arms');
  });

  it('sees both wrists together at the chest as clasped hands, not crossed arms', () => {
    const pose = body({
      7: { x: 0.62, y: 0.22, z: 0 },
      8: { x: 0.38, y: 0.22, z: 0 },
      11: { x: 0.64, y: 0.42, z: 0 },
      12: { x: 0.36, y: 0.42, z: 0 },
      13: { x: 0.76, y: 0.56, z: 0 },
      14: { x: 0.24, y: 0.56, z: 0 },
      15: { x: 0.52, y: 0.58, z: 0 },
      16: { x: 0.48, y: 0.58, z: 0 },
    });
    const result = evaluatePoses(observe({ pose }));
    expect(result.best?.id).toBe('clasped');
    const crossed = result.scores.find((score) => score.id === 'crossed-arms')?.score ?? 1;
    expect(crossed).toBeLessThan(0.2);
  });

  it('stays quiet for a neutral stance', () => {
    const seen = face({ yaw: 0 });
    const pose = body({
      7: { x: 0.64, y: 0.22, z: 0 },
      8: { x: 0.36, y: 0.22, z: 0 },
      11: { x: 0.64, y: 0.48, z: 0 },
      12: { x: 0.36, y: 0.48, z: 0 },
      13: { x: 0.7, y: 0.64, z: 0 },
      14: { x: 0.3, y: 0.64, z: 0 },
      15: { x: 0.68, y: 0.82, z: 0 },
      16: { x: 0.32, y: 0.82, z: 0 },
    });
    const result = evaluatePoses(
      observe({
        face: seen,
        pose,
        hands: [hand(SHAPES.A, { x: 0.7, y: 0.84, size: 0.08 })],
      }),
    );
    expect(result.best).toBeNull();
  });
});
