import { describe, expect, it } from 'vitest';
import type { Landmark } from '../src/lib/geometry';
import { evaluatePoses } from '../src/lib/poses';
import { lockSubject, type RawHand } from '../src/lib/subject';
import { placeLandmarkAt, shape } from '../src/lib/synthetic';

function pose(points: Record<number, Partial<Landmark>>, visibility = 0.95): Landmark[] {
  const body = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility }));
  for (const [index, point] of Object.entries(points)) {
    body[Number(index)] = { ...body[Number(index)], ...point, visibility: point.visibility ?? visibility };
  }
  return body;
}

function faceAt(x: number, y: number, width = 0.2): Landmark[] {
  const points = Array.from({ length: 478 }, () => ({ x, y, z: 0 }));
  points[1] = { x, y, z: 0 };
  points[33] = { x: x - width / 2, y: y - 0.02, z: 0 };
  points[263] = { x: x + width / 2, y: y - 0.02, z: 0 };
  points[13] = { x, y: y + 0.06, z: 0 };
  return points;
}

function handAt(x: number, y: number): RawHand {
  const landmarks = Array.from({ length: 21 }, () => ({ x, y, z: 0 }));
  return { landmarks, handedness: 'Right' };
}

describe('subject lock', () => {
  const user = pose({
    0: { x: 0.5, y: 0.32 },
    7: { x: 0.58, y: 0.34 },
    8: { x: 0.42, y: 0.34 },
    11: { x: 0.66, y: 0.5 },
    12: { x: 0.34, y: 0.5 },
    13: { x: 0.74, y: 0.68 },
    14: { x: 0.26, y: 0.68 },
    15: { x: 0.7, y: 0.62 },
    16: { x: 0.3, y: 0.62 },
  });
  const bystander = pose({
    0: { x: 0.9, y: 0.28 },
    11: { x: 0.94, y: 0.4 },
    12: { x: 0.86, y: 0.4 },
    15: { x: 0.95, y: 0.55 },
    16: { x: 0.85, y: 0.55 },
  });

  it('follows the large centred person and drops the background face and hand', () => {
    const locked = lockSubject({
      poses: [bystander, user],
      faces: [faceAt(0.9, 0.28, 0.08), faceAt(0.5, 0.32)],
      hands: [handAt(0.95, 0.55), handAt(0.7, 0.62)],
      aspect: 16 / 9,
    });
    expect(locked.pose?.[11].x).toBeCloseTo(0.66);
    expect(locked.face?.[1].x).toBeCloseTo(0.5);
    expect(locked.hands).toHaveLength(1);
    expect(locked.hands[0].landmarks[0].x).toBeCloseTo(0.7);
    expect(locked.hands[0].bodySide).toBe('left');
  });

  it('ignores a low-visibility body guessed onto the background', () => {
    const ghost = pose(
      {
        0: { x: 0.15, y: 0.4 },
        11: { x: 0.22, y: 0.55 },
        12: { x: 0.08, y: 0.55 },
        15: { x: 0.24, y: 0.7 },
        16: { x: 0.06, y: 0.7 },
      },
      0.15,
    );
    const locked = lockSubject({
      poses: [ghost],
      faces: [faceAt(0.5, 0.34), faceAt(0.15, 0.4, 0.06)],
      hands: [handAt(0.08, 0.8), handAt(0.52, 0.42)],
      aspect: 16 / 9,
    });
    expect(locked.pose).toBeNull();
    expect(locked.face?.[1].x).toBeCloseTo(0.5);
    expect(locked.hands).toHaveLength(1);
    expect(locked.hands[0].landmarks[0].x).toBeCloseTo(0.52);
  });

  it('sticks with the person it was already following when a similar body appears beside them', () => {
    const held = pose({
      0: { x: 0.62, y: 0.3 },
      11: { x: 0.76, y: 0.48 },
      12: { x: 0.48, y: 0.48 },
    });
    const other = pose({
      0: { x: 0.42, y: 0.3 },
      11: { x: 0.56, y: 0.48 },
      12: { x: 0.28, y: 0.48 },
    });
    const locked = lockSubject({
      poses: [other, held],
      faces: [],
      hands: [],
      prefer: { x: 0.62, y: 0.3 },
    });
    expect(locked.pose?.[0].x).toBeCloseTo(0.62);
  });

  it('keeps a thinking hand on the tracked face and ignores a hand at the edge', () => {
    const seen = faceAt(0.5, 0.4, 0.22);
    const finger = placeLandmarkAt(shape({ curl: [0.5, 0.02, 0.96, 0.96, 0.96], thumbOut: 0.3 }), 8, seen[13], 0.11);
    const wrist = finger[0];
    const body = pose({
      0: { x: seen[1].x, y: seen[1].y },
      11: { x: 0.68, y: 0.58 },
      12: { x: 0.32, y: 0.58 },
      13: { x: wrist.x + 0.08, y: wrist.y + 0.08 },
      14: { x: 0.28, y: 0.72 },
      15: { x: wrist.x, y: wrist.y },
      16: { x: 0.3, y: 0.86 },
    });
    const locked = lockSubject({
      poses: [body],
      faces: [faceAt(0.08, 0.2, 0.08), seen],
      hands: [handAt(0.05, 0.85), { landmarks: finger, handedness: 'Right' }],
      aspect: 16 / 9,
    });
    expect(locked.hands).toHaveLength(1);
    expect(evaluatePoses({ ...locked, aspect: 1 }).best?.id).toBe('thinking');
  });
});
