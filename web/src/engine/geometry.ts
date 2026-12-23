// Shared shapes and the joint maths. Pure functions, no browser needed.

export interface Landmark { x: number; y: number; z: number; visibility: number }

/** One camera frame. `image` is in pixels for the overlay, `world` is in metres with the hips at the origin and y down. */
export interface Frame { t: number; image: Landmark[]; world: Landmark[]; /** The picture's width and height, when it's known. */ size?: [number, number];
  /** How clearly the camera saw your left and right hand, 0 to 1. Without it the hand points are taken as they are. */
  hands?: [number, number];
  /** How far each hand is closed: 0 is open and 1 is a fist. */
  curl?: [number, number] }

/** MediaPipe Pose numbering. */
export const J = {
  nose: 0,
  shoulder: [11, 12], elbow: [13, 14], wrist: [15, 16],
  hip: [23, 24], knee: [25, 26], ankle: [27, 28], heel: [29, 30], toe: [31, 32],
} as const;

type V = { x: number; y: number; z: number };
export const sub = (a: V, b: V): V => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
export const mid = (a: V, b: V): V => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 });
export const len = (a: V): number => Math.hypot(a.x, a.y, a.z);
const dot = (a: V, b: V) => a.x * b.x + a.y * b.y + a.z * b.z;
export const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const deg = (r: number) => (r * 180) / Math.PI;

/** Angle at b in degrees, 0 to 180, in 3D. */
export function angleAt(a: V, b: V, c: V): number {
  const u = sub(a, b), v = sub(c, b), n = len(u) * len(v);
  return n === 0 ? 0 : deg(Math.acos(Math.max(-1, Math.min(1, dot(u, v) / n))));
}

/** How far the trunk tips away from vertical, in degrees. Assumes the camera is roughly level. */
export function trunkLean(w: Landmark[]): number {
  const up = sub(mid(w[J.shoulder[0]], w[J.shoulder[1]]), mid(w[J.hip[0]], w[J.hip[1]]));
  return angleAt(up, { x: 0, y: 0, z: 0 }, { x: 0, y: -1, z: 0 });
}

/** 0 when you face the camera (or face away), 90 when you stand side-on. */
export function turnedAway(w: Landmark[]): number {
  const across = sub(w[J.hip[0]], w[J.hip[1]]);
  return deg(Math.atan2(Math.abs(across.z), Math.abs(across.x)));
}

/** Gap between the knees divided by the gap between the ankles. It falls when the knees cave in. */
export function kneeGap(w: Landmark[]): number {
  const ankles = len(sub(w[J.ankle[0]], w[J.ankle[1]]));
  return ankles < 0.05 ? 1 : len(sub(w[J.knee[0]], w[J.knee[1]])) / ankles;
}

/** The angle at a joint, averaged over both sides and weighted towards the side the camera sees better. */
export function bothSides(w: Landmark[], a: readonly number[], b: readonly number[], c: readonly number[]): number {
  let sum = 0, weight = 0;
  for (const s of [0, 1]) {
    const seen = Math.min(w[a[s]].visibility, w[b[s]].visibility, w[c[s]].visibility) ** 2 + 1e-6;
    sum += seen * angleAt(w[a[s]], w[b[s]], w[c[s]]);
    weight += seen;
  }
  return sum / weight;
}
