// Works out which way a hand points from 21 spots in a close-up. The body tracker only gives three rough points a hand.
import { Quaternion, Vector3 } from 'three';
import type { Frame, Landmark } from './geometry';

export interface Box { x: number; y: number; size: number }
/** 21 spots in picture pixels, each with how sure the tracker is. 0 is the wrist, then four a finger from the thumb on. */
export interface Spots { at: [number, number][]; sure: number[] }
export interface Turn { along: Vector3; across: Vector3 }

/** From the wrist to the middle knuckle, in metres. */
const PALM = 0.093;
/** The knuckles in palm lengths: along the hand, and across it towards the thumb. */
const KNUCKLES: [number, number, number][] = [[5, 0.95, 0.27], [9, 1, 0.02], [13, 0.94, -0.2], [17, 0.85, -0.4]];
const flat = (a: Landmark, b: Landmark) => Math.hypot(a.x - b.x, a.y - b.y), dir = (a: Landmark, b: Landmark) => new Vector3(b.x - a.x, b.y - a.y, b.z - a.z).normalize();
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));

/** Where to cut the close-up of a hand: past the wrist, the way the forearm points. `side` 0 is your left. */
export function boxOf(image: Landmark[], side: 0 | 1): Box | null {
  const elbow = image[13 + side], wrist = image[15 + side]; if (wrist.visibility < 0.5) return null;
  const trunk = Math.hypot((image[11].x + image[12].x - image[23].x - image[24].x) / 2, (image[11].y + image[12].y - image[23].y - image[24].y) / 2), size = Math.max(0.95 * flat(elbow, wrist), 0.62 * trunk);
  if (size < 40) return null; // too far away to tell a hand from a blob
  return { x: wrist.x + (wrist.x - elbow.x) * 0.28 - size / 2, y: wrist.y + (wrist.y - elbow.y) * 0.28 - size / 2, size };
}

/** Whether these spots are a hand at all. The tracker always answers, even when a plate hides the hand. The limits come from 80 close-ups of
 *  real people judged by eye; on 148 others it kept 34, and 31 of those were right. */
export function isHand({ at, sure }: Spots, box: Box, image: Landmark[], side: 0 | 1, [w, h]: [number, number]): boolean {
  const base = [0, 5, 9, 13, 17], s = base.map(i => sure[i]), wrist = image[15 + side], elbow = image[13 + side], away = (a: [number, number], x: number, y: number) => Math.hypot(a[0] - x, a[1] - y) / box.size;
  if (s.reduce((a, b) => a + b, 0) / 5 < 0.3 || Math.min(...s) < 0.2 || at.some(([x, y]) => x < 1 || y < 1 || x > w - 2 || y > h - 2)) return false;
  const palm = away(at[9], ...at[0]), dx = (at[5][0] + at[9][0] + at[13][0] + at[17][0]) / 4 - at[0][0], dy = (at[5][1] + at[9][1] + at[13][1] + at[17][1]) / 4 - at[0][1], ux = wrist.x - elbow.x, uy = wrist.y - elbow.y;
  return palm > 0.1 && palm < 0.42 && away(at[0], wrist.x, wrist.y) < 0.3 && Math.abs(Math.atan2(dx * uy - dy * ux, dx * ux + dy * uy)) < 1.66;
}

/** The hand's direction in the camera's space. A flat picture allows two answers, tipped towards you or away, so it takes the one a wrist
 *  would rather do. `scale` is picture pixels per metre, and `before` is the last answer. */
export function turnOf({ at }: Spots, forearm: Vector3, scale: number, before: Turn | null): Turn {
  let aa = 0, ab = 0, bb = 0; const u = [0, 0], v = [0, 0];
  for (const [i, a, b] of KNUCKLES) { aa += a * a; ab += a * b; bb += b * b; for (const k of [0, 1]) { const d = at[i][k] - at[0][k]; u[k] += a * d; v[k] += b * d; } }
  const det = aa * bb - ab * ab, A = [0, 1].map(k => (bb * u[k] - ab * v[k]) / det), B = [0, 1].map(k => (aa * v[k] - ab * u[k]) / det);
  // The size that makes both directions fit one flat, square palm, kept near what the arm says.
  const a2 = A[0] ** 2 + A[1] ** 2, b2 = B[0] ** 2 + B[1] ** 2, dot = A[0] * B[0] + A[1] * B[1], own = Math.sqrt((a2 + b2 + Math.sqrt((a2 - b2) ** 2 + 4 * dot * dot)) / 2), arm = PALM * scale, size = clamp(own, arm * 0.9, Math.max(own, arm * 1.2));
  const za = Math.sqrt(Math.max(0, 1 - a2 / size ** 2)), zb = Math.sqrt(Math.max(0, 1 - b2 / size ** 2)), same = dot > 0 ? -1 : 1;
  const tries = [1, -1].map(s => { const along = new Vector3(A[0] / size, A[1] / size, s * za).normalize(), across = new Vector3(B[0] / size, B[1] / size, s * same * zb); across.addScaledVector(along, -across.dot(along)).normalize(); return { along, across }; });
  const cost = (t: Turn) => t.along.angleTo(forearm) ** 2 + (before ? 0.35 * (t.along.angleTo(before.along) ** 2 + t.across.angleTo(before.across) ** 2) : 0);
  return cost(tries[0]) <= cost(tries[1]) ? tries[0] : tries[1];
}

/** 0 for an open hand, 1 for a fist: how far the fingertips reach past the knuckles. */
export function curlOf({ at }: Spots): number {
  const far = (i: number) => Math.hypot(at[i][0] - at[0][0], at[i][1] - at[0][1]), reach = [[8, 5], [12, 9], [16, 13], [20, 17]].map(([tip, k]) => far(tip) / Math.max(1, far(k))).sort((a, b) => a - b);
  return clamp((1.75 - (reach[1] + reach[2]) / 2) / 0.6, 0, 1);
}

const middle = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
/** Decides how long the hand tracker rests between close-ups, so the body tracker keeps its speed. It compares how long the body takes while
 *  a hand is being looked at with how long it takes otherwise. */
export class Pace {
  private with: number[] = []; private without: number[] = [];
  /** Rest after each close-up, as a share of the time it took. */
  rest = 0.6;
  body(took: number, busy: boolean) {
    const v = busy ? this.with : this.without; v.push(took); if (v.length > 40) v.shift();
    if (this.with.length < 15 || this.without.length < 15) return;
    const slower = middle(this.with) - middle(this.without), much = Math.max(3, 0.2 * middle(this.without));
    if (slower > much) this.set(Math.min(6, this.rest * 2)); else if (slower < much / 3) this.set(Math.max(0.6, this.rest / 1.5));
  }
  private set(rest: number) { if (rest !== this.rest) { this.rest = rest; this.with = []; this.without = []; } }
}

interface Kept { curl: number; turn: Turn; fore: Vector3; at: number; trust: number }
/** Keeps each hand turning with its forearm between close-ups, and lets go of one that hasn't been clear for a while. */
export class Wrists {
  private last: [Kept | null, Kept | null] = [null, null]; private doubt: [{ turn: Turn; at: number } | null, { turn: Turn; at: number } | null] = [null, null]; private shown: [Turn | null, Turn | null] = [null, null]; private sure: [number, number] = [0, 0]; private curl: [number, number] = [0, 0]; private t = 0;

  /** A close-up of the frame `f`. `spots` is null when no hand was clear. */
  see(f: Frame, side: 0 | 1, spots: Spots | null, scale: number) {
    const was = this.last[side]; if (!spots) { if (was) was.trust = Math.max(0, was.trust - 0.34); return; }
    const fore = dir(f.world[13 + side], f.world[15 + side]), before = was && f.t - was.at < 0.8 ? this.carry(was, fore) : null, turn = turnOf(spots, fore, scale, before);
    // A palm that suddenly faces the other way is usually a mistake. Believe it when the next look says the same.
    const odd = (a: Turn) => Math.max(turn.along.angleTo(a.along), turn.across.angleTo(a.across)) > 1.2, doubt = this.doubt[side]; this.doubt[side] = null;
    if (was && before && odd(before) && !(doubt && f.t - doubt.at < 0.8 && !odd(doubt.turn))) { this.doubt[side] = { turn, at: f.t }; was.trust = Math.max(0, was.trust - 0.25); return; }
    this.last[side] = { curl: curlOf(spots), turn, fore, at: f.t, trust: Math.min(1, (before && was ? was.trust : 0) + 0.5) }; // one clear look could be luck
  }
  private carry({ turn, fore }: Kept, now: Vector3): Turn { const q = new Quaternion().setFromUnitVectors(fore, now); return { along: turn.along.clone().applyQuaternion(q), across: turn.across.clone().applyQuaternion(q) }; }

  /** The frame with its hand points put where the close-ups say, and how far to trust each. */
  apply(f: Frame): Frame {
    const world = [...f.world], dt = clamp(f.t - this.t, 0, 0.2); this.t = f.t;
    for (const s of [0, 1] as const) {
      const k = this.last[s], good = k ? k.trust * clamp(1 - (f.t - k.at - 0.35) / 0.35, 0, 1) : 0; this.sure[s] += (good - this.sure[s]) * (1 - Math.exp(-dt / 0.12));
      if (!k || this.sure[s] < 0.02) { this.shown[s] = null; continue; }
      this.curl[s] += (k.curl - this.curl[s]) * (1 - Math.exp(-dt / 0.12));
      const goal = this.carry(k, dir(f.world[13 + s], f.world[15 + s])), now = this.shown[s], step = 1 - Math.exp(-dt / 0.08);
      if (now) { now.along.lerp(goal.along, step).normalize(); now.across.lerp(goal.across, step); now.across.addScaledVector(now.along, -now.across.dot(now.along)).normalize(); } else this.shown[s] = goal;
      const { along, across } = this.shown[s]!, w = f.world[15 + s], put = (a: number, b: number): Landmark => ({ x: w.x + PALM * (along.x * a + across.x * b), y: w.y + PALM * (along.y * a + across.y * b), z: w.z + PALM * (along.z * a + across.z * b), visibility: w.visibility });
      world[17 + s] = put(0.85, -0.4); world[19 + s] = put(0.95, 0.27); world[21 + s] = put(0.55, 0.45);
    }
    return { ...f, world, hands: [this.sure[0], this.sure[1]], curl: [this.curl[0] * this.sure[0], this.curl[1] * this.sure[1]] };
  }
}
