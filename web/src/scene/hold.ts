// Puts the weight where the exercise carries it, keeps it outside the body, and closes the hands around it.
import { Quaternion, Vector3 } from 'three';
import { facing, turnTo, type Part, type Solid, type Surface } from '../engine/contact';
import type { Hold } from '../engine/exercises';
import { len, mid, sub, type Landmark } from '../engine/geometry';
import { fingers, type BoneName, type Grip, type Posture, type Side, type Skeleton } from '../engine/skeleton';

export type { Hold };
export const paired = (how: Hold) => how.startsWith('each');
export interface Held { at: Vector3; turn: Quaternion }
/** What the hands and the body need to know about the weight. */
export interface Around {
  /** The skin the weight has to stay outside of. */
  skin?: Surface | null;
  /** From the middle of the bar to each hand. It's chosen once a set, so the hands never slide. */
  wide?: number;
  /** How high the weight's middle is when it lies on the floor. */
  floor?: number;
  /** Draw the bar in against the legs, the way a deadlift should go. */
  close?: boolean;
  /** The hands were tracked, so the wrists bend round the weight as far as yours do. Otherwise they stay straight. */
  bent?: boolean;
  /** How far empty hands are closed. */
  curl?: Record<Side, number>;
  /** One dumbbell's size: how thick its ends are, and how far their middles are from the hand. */
  ends?: { size: number; out: number };
}

const SIDES: Side[] = ['L', 'R'], BAR = 0.0146;
/** Where the bar rests on the upper back, from the base of the neck in the starting pose. */
const SHELF = new Vector3(0, -0.055, -0.128);
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
/** `way`, but square to `axis`. */
const square = (way: Vector3, axis: Vector3) => way.clone().addScaledVector(axis, -way.dot(axis)).normalize();
/** A bar isn't perfectly level, but nobody holds it steeper than this. */
const TILT = Math.sin((10 * Math.PI) / 180);
/** On your back it stays closer to level still, whatever the camera makes of your shoulders. */
const TIP = (4 * Math.PI) / 180;
/** And nobody swings it further round than this. */
const TURN = (35 * Math.PI) / 180;

/** How far apart the hands are, from the middle of the bar to each. */
export function spread(p: Posture): number { const across = facing(p).left; return clamp(Math.abs(p.at['hand.L'].clone().sub(p.at['hand.R']).dot(across)) / 2, 0.2, 0.44); }

/** Whether these hands could be carrying that weight, going by the camera's landmarks. Nobody holds a bar behind them or lying down here. */
export function carries(w: Landmark[], how: Hold): boolean {
  if (paired(how)) return true;
  const [ls, rs, lw, rw] = [w[11], w[12], w[15], w[16]], gap = len(sub(ls, lw)), other = len(sub(rs, rw));
  if (how === 'back') return (ls.visibility > 0.3 && lw.y < ls.y + 0.2 && gap < 0.5) || (rs.visibility > 0.3 && rw.y < rs.y + 0.2 && other < 0.5);
  const neck = mid(ls, rs), left = sub(ls, rs), up = sub(neck, mid(w[23], w[24])), front = { x: left.y * up.z - left.z * up.y, y: left.z * up.x - left.x * up.z, z: left.x * up.y - left.y * up.x }, long = len(front) || 1;
  const ahead = (h: Landmark) => { const o = sub(h, neck); return (o.x * front.x + o.y * front.y + o.z * front.z) / long; }, over = -up.y / (len(up) || 1);
  return Math.abs(lw.y - rw.y) < 0.24 && over > -0.2 && front.y / long > -0.6 && Math.min(ahead(lw), ahead(rw)) > (Math.max(lw.y, rw.y) < neck.y ? -0.35 : -0.16);
}

const ARMS = SIDES.flatMap(s => (['upperArm', 'foreArm', 'hand'] as const).map(n => `${n}.${s}` as BoneName));
/** When the camera loses your hands for a moment, the arms stay as they were around the weight. */
export class Steady {
  private kept: Quaternion[] | null = null; private away = 0;
  /** `ok`: these hands could be holding the weight. Turns the arms in place. */
  apply(sk: Skeleton, p: Posture, ok: boolean, dt: number) {
    const back = p.turn.chest.clone().invert(); this.away = clamp(this.away + (ok ? -dt / 0.25 : dt / 0.06), 0, 1);
    if (!this.kept) { if (ok) this.kept = ARMS.map(b => back.clone().multiply(p.turn[b])); return; }
    const k = this.away * this.away * (3 - 2 * this.away);
    ARMS.forEach((b, i) => { const seen = back.clone().multiply(p.turn[b]); if (k > 0) p.turn[b] = p.turn.chest.clone().multiply(seen.clone().slerp(this.kept![i], k)); if (ok && k === 0) this.kept![i] = seen; });
    if (k > 0) sk.place(p.at, p.turn, p.stretch, sk.shape, p.at.hips.clone());
  }
  reset() { this.kept = null; this.away = 0; }
}

export function hold(sk: Skeleton, p: Posture, how: Hold, { skin, wide = 0.27, floor = 0, close = false, bent = false, curl, ends = { size: 0.07, out: 0.09 } }: Around = {}): Held[] {
  if (how === 'none') { SIDES.forEach(s => fingers(sk, p, s, sk.pressing(p, s) ? -1 : 0.12 + 0.8 * (curl?.[s] ?? 0))); return []; }
  if (how === 'back') sk.level(p, TIP);
  const { chest, ahead, left } = facing(p); let out: Held[];
  skin?.follow(p);
  if (paired(how)) {
    // The palms face in with the dumbbells pointing ahead, or the dumbbells lie across like a bar.
    const across = how !== 'each', grips = Object.fromEntries(SIDES.map(s => {
      const fore = p.at[`hand.${s}`].clone().sub(p.at[`foreArm.${s}`]).normalize(), level = square(ahead, left); // a dumbbell tips a little with the forearm that carries it
      const along = across ? left : level.clone().lerp(square(level, fore), 0.5).normalize(); return [s, { along, under: across ? how === 'eachUnder' : s === 'L', bend: bent ? bendOf(sk, p, s, along) : 0 }];
    })) as Record<Side, Grip>;
    sk.grasp(p, grips);
    const spots = Object.fromEntries(SIDES.map(s => [s, sk.held(p, s)])) as Record<Side, Vector3>;
    const bone = (a: BoneName, b: BoneName) => sk.rest[a].distanceTo(sk.rest[b]), arm = Object.fromEntries(SIDES.map(s => [s, bone(`upperArm.${s}`, `foreArm.${s}`) * sk.shape.upperArm + bone(`foreArm.${s}`, `hand.${s}`) * sk.shape.foreArm + 0.9 * sk.held(p, s).distanceTo(p.at[`hand.${s}`])])) as Record<Side, number>;
    for (let pass = 0; pass < 5; pass++) {
      if (across) { const gap = spots.L.clone().sub(spots.R).dot(left), least = 2 * (ends.out + ends.size * 0.5) + 0.012, near = spots.L.distanceTo(spots.R); if (gap < least && near < least + 0.1) for (const [i, s] of SIDES.entries()) spots[s].addScaledVector(left, (i ? -1 : 1) * (least - gap) / 2); }
      for (const [i, s] of SIDES.entries()) {
        // Outwards first. Between bent knees there's no room that way, so after that it's whichever way out is shortest.
        const from = spots[s].clone(), away = outward(p, from, i ? -1 : 1, chest, ahead, left), tries = pass < 2 ? [away] : [away, new Vector3(0, 1, 0), ahead, ahead.clone().add(new Vector3(0, 1, 0)).normalize(), ahead.clone().negate().add(new Vector3(0, 1, 0)).normalize(), left.clone().multiplyScalar(i ? 1 : -1)];
        const out = (way: Vector3) => { const at = from.clone(); if (skin) for (const k of [-1, 1]) for (const part of ['legs', 'trunk', 'head'] as Part[]) at.addScaledVector(way, skin.push({ at: at.clone().addScaledVector(grips[s].along, k * ends.out), size: ends.size }, way, part)); return at; };
        const shoulder = p.at[`upperArm.${s}`], cost = (at: Vector3) => at.distanceTo(from) + 4 * Math.max(0, at.distanceTo(shoulder) - arm[s]); // a way out that the arm can't reach is no way out
        spots[s] = tries.map(out).reduce((x, y) => (cost(y) < cost(x) ? y : x));
        spots[s].y = Math.max(spots[s].y, floor);
      }
      sk.reach(p, spots, grips);
      let off = 0; for (const s of SIDES) { const to = lift(sk, p, s, spots[s]); off = Math.max(off, to.distanceTo(spots[s])); spots[s] = to; }
      if (off < 5e-4) break;
    }
    sk.reach(p, spots, grips);
    out = SIDES.map(s => ({ at: sk.held(p, s), turn: turnTo(grips[s].along) }));
  } else {
    const back = how === 'back', hand = p.at['hand.L'].clone().sub(p.at['hand.R']), along = back ? left.clone() : hand.normalize().lerp(left, 0.35).normalize();
    if (!back) { const flat = left.clone().setY(0).normalize(); along.y = clamp(along.y, -TILT, TILT); along.normalize(); const turned = along.angleTo(flat); if (turned > TURN) along.copy(flat.lerp(square(along, flat), Math.tan(TURN) / (1 + Math.tan(TURN)))).normalize(); }
    const grip = Object.fromEntries(SIDES.map(s => [s, { along, under: how === 'under', bend: bent && !back ? bendOf(sk, p, s, along) : 0 }])) as Record<Side, Grip>;
    if (!back) sk.grasp(p, grip);
    const centre = back ? p.at.neck.clone().add(SHELF.clone().applyQuaternion(p.turn.chest)) : sk.held(p, 'L').add(sk.held(p, 'R')).multiplyScalar(0.5);
    const front = square(chest, along), level = square(ahead, along), solid: Solid = { at: centre, axis: along, size: BAR }, half = back ? sk.rest['upperArm.L'].x * 1.95 : wide;
    const spots = () => ({ L: centre.clone().addScaledVector(along, half), R: centre.clone().addScaledVector(along, -half) });
    const clear = () => { // out of the trunk the way the chest faces, and out of the legs and past the face along the floor
      if (!skin) return;
      if (back) { centre.addScaledVector(front, -Math.max(0, skin.push(solid, front.clone().negate(), 'trunk') - 0.004)); return; }
      for (let k = 0; k < 6; k++) { // folded over, chest and thighs push it at each other: then the only way out is straight ahead
        const a = skin.push(solid, k < 2 ? front : level, 'trunk'); centre.addScaledVector(k < 2 ? front : level, a); const b = Math.max(skin.push(solid, level, 'legs'), skin.push(solid, level, 'head')); centre.addScaledVector(level, b); if (a + b < 5e-4) return;
      }
    };
    if (close && skin) centre.addScaledVector(level, -0.35);
    for (let pass = 0; pass < 10; pass++) {
      clear(); centre.y = Math.max(centre.y, floor);
      const to = spots(); if (!pass) for (const s of SIDES) sk.stack(p, s, to[s].clone().add(p.at[`hand.${s}`]).sub(sk.held(p, s)), along);
      sk.reach(p, to, grip);
      if (back) break;
      // Arms that are too short pull the bar to their own height, not through the body. If height alone won't do, it comes to where both can hold it.
      const [l, r] = SIDES.map(s => lift(sk, p, s, to[s]).y - to[s].y), up = Math.abs(l) > Math.abs(r) ? l : r, off = SIDES.map(s => sk.held(p, s).sub(to[s]));
      skin?.follow(p); // the arms take the skin around the shoulders with them
      if (Math.max(...off.map(o => o.length())) < 2e-3) { const from = centre.clone(); clear(); if (centre.distanceTo(from) < 2e-3) { centre.copy(from); break; } continue; }
      if (pass === 9) break;
      if (pass < 4) centre.y += up; else centre.add(off[0].add(off[1]).multiplyScalar(0.5));
    }
    out = [{ at: centre, turn: turnTo(along) }];
  }
  SIDES.forEach(s => fingers(sk, p, s, 0.92, 0));
  return out;
}

/** How far this wrist is bent round a bar, against one that carries straight on from its forearm. */
function bendOf(sk: Skeleton, p: Posture, s: Side, along: Vector3): number {
  const reach = sk.rest[`finger21.${s}`].clone().add(sk.rest[`finger51.${s}`]).multiplyScalar(0.5).sub(sk.rest[`hand.${s}`]), [a, b] = [`foreArm.${s}`, `hand.${s}`].map(n => { const v = reach.clone().applyQuaternion(p.turn[n as BoneName]); return v.addScaledVector(along, -v.dot(along)); });
  if (Math.min(a.length(), b.length()) < 0.4 * reach.length()) return 0; // pointing along the bar, there's nothing to go by
  return clamp(Math.atan2(along.dot(a.clone().cross(b)), a.dot(b)), -0.7, 0.7);
}

/** Away from the middle of the body, for a dumbbell beside it or in front of it. */
function outward(p: Posture, at: Vector3, side: number, chest: Vector3, ahead: Vector3, left: Vector3): Vector3 {
  const { at: b } = p, knees = b['shin.L'].clone().add(b['shin.R']).multiplyScalar(0.5), upper = at.clone().sub(b.hips).dot(b.neck.clone().sub(b.hips)) > 0, [from, to] = upper ? [b.hips, b.neck] : [knees, b.hips];
  const line = to.clone().sub(from), k = clamp(at.clone().sub(from).dot(line) / line.lengthSq(), 0, 1), off = at.clone().sub(from.clone().addScaledVector(line, k)), front = upper ? chest : ahead;
  const x = Math.max(0.02, off.dot(left) * side), z = Math.max(0, off.dot(front));
  return left.clone().multiplyScalar((side * x) / 0.19 ** 2).addScaledVector(front, z / 0.13 ** 2).normalize();
}

/** The nearest spot straight above or below `spot` that this arm can reach. */
function lift(sk: Skeleton, p: Posture, s: Side, spot: Vector3): Vector3 {
  const got = sk.held(p, s), short = spot.distanceTo(got); if (short < 5e-4) return spot;
  const from = p.at[`upperArm.${s}`], long = got.distanceTo(from), flat = Math.hypot(spot.x - from.x, spot.z - from.z), up = spot.clone();
  if (flat >= long) return up.lerp(got, 0.7);
  const high = Math.sqrt(long * long - flat * flat); up.y = spot.y < from.y ? Math.max(spot.y, from.y - high) : Math.min(spot.y, from.y + high);
  return up;
}
