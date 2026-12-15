export interface Landmark {
  x: number;
  y: number;
  z?: number;
  /** Pose-model likelihood the joint is visible. Missing means "trust this point". */
  visibility?: number;
}

export function dist(a: Landmark, b: Landmark): number {
  return Math.hypot(a.x - b.x, a.y - b.y, (a.z ?? 0) - (b.z ?? 0));
}

export function dist2d(a: Landmark, b: Landmark): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function sub(a: Landmark, b: Landmark): Landmark {
  return { x: a.x - b.x, y: a.y - b.y, z: (a.z ?? 0) - (b.z ?? 0) };
}

export function add(a: Landmark, b: Landmark): Landmark {
  return { x: a.x + b.x, y: a.y + b.y, z: (a.z ?? 0) + (b.z ?? 0) };
}

export function scale(a: Landmark, s: number): Landmark {
  return { x: a.x * s, y: a.y * s, z: (a.z ?? 0) * s };
}

export function dot(a: Landmark, b: Landmark): number {
  return a.x * b.x + a.y * b.y + (a.z ?? 0) * (b.z ?? 0);
}

export function cross(a: Landmark, b: Landmark): Landmark {
  const az = a.z ?? 0;
  const bz = b.z ?? 0;
  return {
    x: a.y * bz - az * b.y,
    y: az * b.x - a.x * bz,
    z: a.x * b.y - a.y * b.x,
  };
}

export function norm(a: Landmark): number {
  return Math.hypot(a.x, a.y, a.z ?? 0);
}

export function normalize(a: Landmark): Landmark {
  const n = norm(a);
  if (n < 1e-8) return { x: 0, y: 0, z: 0 };
  return scale(a, 1 / n);
}

export function clamp(value: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, value));
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function lerpLm(a: Landmark, b: Landmark, t: number): Landmark {
  return {
    x: lerp(a.x, b.x, t),
    y: lerp(a.y, b.y, t),
    z: lerp(a.z ?? 0, b.z ?? 0, t),
  };
}

/** Angle between two vectors, in radians, in [0, π]. */
export function angleBetween(a: Landmark, b: Landmark): number {
  const na = norm(a);
  const nb = norm(b);
  if (na < 1e-8 || nb < 1e-8) return 0;
  const c = clamp(dot(a, b) / (na * nb), -1, 1);
  return Math.acos(c);
}

/** Rotate `v` toward `axis` by `angle` radians (Rodrigues). */
export function rotateAround(v: Landmark, axis: Landmark, angle: number): Landmark {
  const a = normalize(axis);
  if (norm(a) < 1e-8) return v;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const dv = dot(a, v);
  return add(add(scale(v, c), scale(cross(a, v), s)), scale(a, dv * (1 - c)));
}

/**
 * Rotate the direction `from` toward `to` by at most `radians`.
 * Both vectors are treated as directions.
 */
export function rotateTowards(from: Landmark, to: Landmark, radians: number): Landmark {
  const a = normalize(from);
  const b = normalize(to);
  const axis = cross(a, b);
  if (norm(axis) < 1e-6) return a;
  const max = angleBetween(a, b);
  return rotateAround(a, axis, Math.min(Math.max(radians, 0), max));
}

/** Rotate in the image plane. Positive angles move +x toward +y (clockwise on screen). */
export function rotateZ(p: Landmark, radians: number): Landmark {
  const c = Math.cos(radians);
  const s = Math.sin(radians);
  return {
    x: p.x * c - p.y * s,
    y: p.x * s + p.y * c,
    z: p.z ?? 0,
  };
}

export function midpoint(a: Landmark, b: Landmark): Landmark {
  return scale(add(a, b), 0.5);
}

export function average(points: Landmark[]): Landmark {
  if (points.length === 0) return { x: 0, y: 0, z: 0 };
  const sum = points.reduce((acc, p) => add(acc, { x: p.x, y: p.y, z: p.z ?? 0 }), {
    x: 0,
    y: 0,
    z: 0,
  });
  return scale(sum, 1 / points.length);
}
