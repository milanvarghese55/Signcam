import { describe, expect, it } from 'vitest';
import { angleBetween, clamp, dist, rotateZ } from '../src/lib/geometry';

describe('geometry', () => {
  it('measures 3D distance, including depth', () => {
    expect(dist({ x: 0, y: 0, z: 0 }, { x: 3, y: 4, z: 0 })).toBeCloseTo(5);
    expect(dist({ x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: -2 })).toBeCloseTo(2);
  });

  it('clamps into a closed interval', () => {
    expect(clamp(2, 0, 1)).toBe(1);
    expect(clamp(-1, 0, 1)).toBe(0);
    expect(clamp(0.4, 0, 1)).toBeCloseTo(0.4);
  });

  it('reports a right angle between perpendicular vectors', () => {
    expect(angleBetween({ x: 1, y: 0 }, { x: 0, y: 1 })).toBeCloseTo(Math.PI / 2);
  });

  it('rotates the up direction onto +x after a quarter turn', () => {
    const turned = rotateZ({ x: 0, y: -1, z: 0.2 }, Math.PI / 2);
    expect(turned.x).toBeCloseTo(1);
    expect(turned.y).toBeCloseTo(0);
    expect(turned.z).toBeCloseTo(0.2);
  });
});
