// The right way: takes your own pose and changes only what's wrong. Every fix works on any moment of the rep, so a whole
// rep can be replayed next to its corrected self.
import { Vector3 } from 'three';
import type { Exercise, FaultId, Rep } from './exercises';
import { measure } from './exercises';
import type { Landmark } from './geometry';
import { joint, type BoneName, type Points } from './skeleton';

export type View = 'front' | 'side';
/** Where the mistake shows: the joints to mark, and the side to look from. */
export const SHOW: Record<FaultId, { marks: BoneName[]; view: View }> = {
  shallow: { marks: ['thigh.L', 'thigh.R'], view: 'side' }, knees: { marks: ['shin.L', 'shin.R'], view: 'front' }, lean: { marks: ['spine', 'chest'], view: 'side' },
  hinge: { marks: ['thigh.L', 'thigh.R'], view: 'side' }, stand: { marks: ['thigh.L', 'thigh.R'], view: 'side' }, away: { marks: ['hand.L', 'hand.R'], view: 'side' },
  lockout: { marks: ['foreArm.L', 'foreArm.R'], view: 'front' }, arch: { marks: ['spine', 'hips'], view: 'side' }, short: { marks: ['foreArm.L', 'foreArm.R'], view: 'side' }, swing: { marks: ['spine', 'hips'], view: 'side' }, elbows: { marks: ['foreArm.L', 'foreArm.R'], view: 'side' },
  pull: { marks: ['foreArm.L', 'foreArm.R'], view: 'side' }, rise: { marks: ['spine', 'chest'], view: 'side' }, raise: { marks: ['foreArm.L', 'foreArm.R'], view: 'front' },
  chest: { marks: ['foreArm.L', 'foreArm.R'], view: 'side' }, sag: { marks: ['hips', 'spine'], view: 'side' }, pike: { marks: ['hips', 'spine'], view: 'side' },
  reach: { marks: ['hand.L', 'hand.R'], view: 'front' }, wide: { marks: ['foot.L', 'foot.R'], view: 'front' }, sit: { marks: ['spine', 'chest'], view: 'side' }, drive: { marks: ['hips', 'spine'], view: 'side' },
};

const rad = (d: number) => (d * Math.PI) / 180, deg = (r: number) => (r * 180) / Math.PI, clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x)), UP = new Vector3(0, 1, 0);
const middle = (a: Vector3, b: Vector3) => a.clone().add(b).multiplyScalar(0.5);
const UPPER = Array.from({ length: 23 }, (_, i) => i), ARM = [13, 15, 17, 19, 21], SIDES = [0, 1];
export const toWorld = (p: Points): Landmark[] => p.map(v => ({ x: v.x, y: -v.y, z: -v.z, visibility: 1 }));

class Body {
  readonly p: Points;
  constructor(points: Points) { this.p = points.map(v => v.clone()); }
  copy() { return new Body(this.p); }
  get read() { return measure(toWorld(this.p)); }
  get hips() { return middle(this.p[23], this.p[24]); }
  get shoulders() { return middle(this.p[11], this.p[12]); }
  /** To the body's left, level with the floor. */
  get left() { const a = this.p[23].clone().sub(this.p[24]).setY(0); return a.lengthSq() < 1e-6 ? new Vector3(1, 0, 0) : a.normalize(); }
  get ahead() { return this.left.cross(UP); }
  /** Trunk lean with a sign: positive tips forward. */
  get lean() { const t = this.shoulders.sub(this.hips); return deg(Math.atan2(t.dot(this.ahead), t.y)); }
  turn(which: number[], about: Vector3, axis: Vector3, angle: number) { for (const i of which) this.p[i].sub(about).applyAxisAngle(axis, rad(angle)).add(about); return this; }
  shift(which: number[], by: Vector3) { for (const i of which) this.p[i].add(by); return this; }
  /** Tips the trunk to this lean. With `hang`, the arms keep pointing the way they did. */
  tip(to: number, hang = false) {
    const by = to - this.lean, axis = this.left;
    this.turn(UPPER, this.hips, axis, by);
    if (hang) for (const s of SIDES) this.turn(ARM.map(i => i + s), this.p[11 + s], axis, -by);
    return this;
  }
  /** Moves the hips and everything above them, leaving the feet where they are. */
  carry(by: Vector3, way?: (s: number) => Vector3) {
    const bends = SIDES.map(s => this.pole(23 + s, 25 + s, 27 + s)), long = SIDES.map(s => this.long(23 + s, 25 + s, 27 + s));
    this.shift([...UPPER, 23, 24], by);
    for (const s of SIDES) this.p[25 + s] = joint(this.p[23 + s], this.p[27 + s], ...long[s], way?.(s) ?? (bends[s].bend > 0.2 ? bends[s].way : this.ahead));
    return this;
  }
  long(a: number, b: number, c: number): [number, number] { return [this.p[a].distanceTo(this.p[b]), this.p[b].distanceTo(this.p[c])]; }
  pole(a: number, b: number, c: number) {
    const [A, B, C] = [this.p[a], this.p[b], this.p[c]], line = C.clone().sub(A), way = B.clone().sub(A);
    way.addScaledVector(line, -way.dot(line) / Math.max(1e-9, line.lengthSq()));
    return { way: way.lengthSq() < 1e-8 ? this.ahead.negate() : way.normalize(), bend: Math.PI - A.clone().sub(B).angleTo(C.clone().sub(B)) };
  }
  /** Moves a hand and re-bends the arm to reach it. */
  hand(s: number, to: Vector3) {
    const long = this.long(11 + s, 13 + s, 15 + s), { way } = this.pole(11 + s, 13 + s, 15 + s), by = to.clone().sub(this.p[15 + s]);
    this.shift([15 + s, 17 + s, 19 + s, 21 + s], by); this.p[13 + s] = joint(this.p[11 + s], this.p[15 + s], ...long, way);
  }
  elbow(s: number) { return deg(this.p[11 + s].clone().sub(this.p[13 + s]).angleTo(this.p[15 + s].clone().sub(this.p[13 + s]))); }
}

/** Finds the smallest change that gives the wanted reading. */
function until(body: Body, most: number, want: number, change: (b: Body, x: number) => void, read: (b: Body) => number): Body {
  const at = (x: number) => { const b = body.copy(); change(b, x); return b; }, from = read(body), up = want > from, steps = 24;
  if (Math.abs(want - from) < 0.5) return body;
  // Too much of a change can bring the reading back again, so walk up to the first place that reaches it.
  let lo = 0, hi = 0, best = from, bestAt = 0;
  for (let i = 1; i <= steps && !hi; i++) { const x = (most * i) / steps, r = read(at(x)); if (r > want === up) hi = x; else { lo = x; if (up ? r > best : r < best) { best = r; bestAt = x; } } }
  if (!hi) return at(bestAt);
  for (let i = 0; i < 12; i++) { const x = (lo + hi) / 2; if (read(at(x)) > want === up) hi = x; else lo = x; }
  return at(hi);
}

/** What the fix needs to know about the rep it's fixing. `usual` is your normal lean at the far end. */
export interface About { ex: Exercise; rep: Rep; usual: number }

/** Your pose with one fault put right. */
export function right(points: Points, fault: FaultId, { ex, rep, usual }: About): Points {
  let b = new Body(points);
  const now = b.read, a = now[ex.drive], goal = ex.full + ex.dir * 7;
  /** Stretches the movement so that its far end reaches the target. The start stays where it was. Your next rep may go further than the one it puts right,
   *  so it waits at the target until you pass it, and then does what you do. */
  const further = () => {
    const more = Math.max(1, (goal - ex.rest) / (rep.extreme - ex.rest || 1)), to = ex.rest + (a - ex.rest) * more; if ((a - ex.rest) * ex.dir <= 0) return a;
    return ex.dir > 0 ? Math.max(a, Math.min(to, goal)) : Math.min(a, Math.max(to, goal));
  };
  /** 0 at the start of the rep and 1 at the far end. */
  const along = clamp((a - ex.rest) / (rep.extreme - ex.rest || 1), 0, 1);
  const limit = Number.isFinite(usual) ? usual + 2 : ex.id === 'lunge' ? 10 : 44;

  switch (fault) {
    case 'shallow': {
      const want = further(), back = ex.id === 'squat';
      if (Math.abs(want - a) < 0.5) break;
      // In a squat the hips go back as well as down. In a lunge they drop straight.
      const way = UP.clone().negate().addScaledVector(b.ahead, back ? -0.45 : 0).normalize();
      b = until(b, 0.6, want, (c, x) => c.carry(way.clone().multiplyScalar(x)), c => c.read[ex.drive]);
      if (back) b.tip(Math.min(Math.max(b.lean, 48), b.lean + 0.35 * (a - want)));
      break;
    }
    case 'knees': b.carry(new Vector3(), s => { const out = s ? -1 : 1, toe = b.p[31 + s].clone().sub(b.p[29 + s]).setY(0).normalize(), least = b.ahead.addScaledVector(b.left, out * 0.36).normalize(); return toe.dot(b.left) * out > least.dot(b.left) * out && toe.dot(b.ahead) > 0.5 ? toe : least; }); break;
    case 'lean': if (b.lean > limit) b.tip(limit); break;
    case 'hinge': {
      const want = further();
      b = until(b, 1, want, (c, x) => c.carry(c.ahead.multiplyScalar(-0.22 * x).addScaledVector(UP, -0.1 * x)).tip(c.lean + 60 * x, true), c => c.read.hip);
      break;
    }
    case 'stand': {
      const k = clamp((now.hip - rep.extreme) / (Math.max(rep.back.hip, rep.first.hip) - rep.extreme || 1), 0, 1) ** 2, feet = middle(b.p[27], b.p[28]), legs = b.long(23, 25, 27), tall = new Vector3(feet.x, feet.y + (legs[0] + legs[1]) * 0.995, feet.z);
      const to = tall.sub(b.hips).multiplyScalar(k); b.carry(to); b.tip(b.lean * (1 - k) + 1 * k, true);
      break;
    }
    case 'away': for (const s of SIDES) { const arm = b.p[15 + s].clone().sub(b.p[11 + s]), swing = deg(Math.atan2(arm.dot(b.ahead), -arm.y)); if (Math.abs(swing) > 6) b.turn(ARM.map(i => i + s), b.p[11 + s], b.left, swing - 6 * Math.sign(swing)); } break;
    case 'lockout': {
      const want = further();
      for (const s of SIDES) { const from = b.p[15 + s].clone().sub(b.p[11 + s]), way = from.clone().normalize(), long = b.long(11 + s, 13 + s, 15 + s); way.lerp(UP.clone().addScaledVector(b.left, s ? -0.12 : 0.12).normalize(), along * 0.7).normalize(); b.hand(s, b.p[11 + s].clone().addScaledVector(way, Math.sqrt(long[0] ** 2 + long[1] ** 2 - 2 * long[0] * long[1] * Math.cos(rad(Math.min(176, want + b.elbow(s) - a)))))); }
      break;
    }
    case 'arch': if (Math.abs(b.lean) > 5) b.tip(5 * Math.sign(b.lean), true); break;
    case 'swing': { const most = Math.min(8, rep.first.lean + 4); if (Math.abs(b.lean) > most) b.tip(most * Math.sign(b.lean)); break; }
    case 'short': {
      const want = further();
      for (const s of SIDES) { const to = b.p[11 + s].clone().sub(b.p[13 + s]), fore = b.p[15 + s].clone().sub(b.p[13 + s]), axis = fore.clone().cross(to); b.turn([15 + s, 17 + s, 19 + s, 21 + s], b.p[13 + s].clone(), axis.lengthSq() < 1e-6 ? b.left.negate() : axis.normalize(), a - want); }
      break;
    }
    case 'elbows': if (now.arm > 14) for (const s of SIDES) b.turn(ARM.map(i => i + s), b.p[11 + s], b.left, now.arm - 14); break;
    case 'pull': { const want = further(); b = until(b, 0.5, want, (c, x) => { for (const s of SIDES) c.hand(s, c.p[15 + s].clone().addScaledVector(UP, x).addScaledVector(c.ahead, -0.35 * x)); }, c => c.read.elbow); break; }
    case 'rise': if (b.lean < rep.first.lean - 2) b.tip(rep.first.lean - 2, true); break;
    case 'raise': case 'reach': { const want = further(); for (const s of SIDES) b.turn(ARM.map(i => i + s), b.p[11 + s], b.ahead, (s ? -1 : 1) * (want - a)); break; }
    case 'chest': {
      const want = further(), feet = middle(b.p[27], b.p[28]), hands = SIDES.map(s => b.p[15 + s].clone()), whole = [...UPPER.filter(i => i < 15), 23, 24, 25, 26], down = Math.sign(b.shoulders.sub(feet).dot(b.ahead)) || 1;
      b = until(b, 25, want, (c, x) => { const bends = SIDES.map(s => c.pole(11 + s, 13 + s, 15 + s).way), long = SIDES.map(s => c.long(11 + s, 13 + s, 15 + s)); c.turn(whole, feet, c.left, down * x); for (const s of SIDES) c.p[13 + s] = joint(c.p[11 + s], hands[s], ...long[s], bends[s]); }, c => c.read.elbow);
      break;
    }
    case 'sag': case 'pike': {
      const top = b.shoulders, feet = middle(b.p[27], b.p[28]), line = feet.clone().sub(top), on = top.clone().addScaledVector(line, b.hips.sub(top).dot(line) / line.lengthSq()), by = on.sub(b.hips);
      b.shift([23, 24], by);
      for (const s of SIDES) { const [l1, l2] = b.long(23 + s, 25 + s, 27 + s); b.p[25 + s] = b.p[23 + s].clone().lerp(b.p[27 + s], l1 / (l1 + l2)); }
      break;
    }
    case 'wide': { const leg = b.long(23, 25, 27), want = 0.62 * (leg[0] + leg[1]), gap = b.p[27].clone().sub(b.p[28]).dot(b.left), more = Math.max(0, want - gap) * along; for (const s of SIDES) { const by = b.left.multiplyScalar((s ? -0.5 : 0.5) * more); b.shift([27 + s, 29 + s, 31 + s], by); b.shift([25 + s], by.multiplyScalar(0.5)); } break; }
    case 'sit': b.tip(b.lean + Math.sign(b.lean || -1) * (further() - a)); break;
    case 'drive': { const want = further(); b = until(b, 0.35, want, (c, x) => { const bends = SIDES.map(s => c.pole(23 + s, 25 + s, 27 + s).way), long = SIDES.map(s => c.long(23 + s, 25 + s, 27 + s)); c.shift([23, 24], UP.clone().multiplyScalar(x)); for (const s of SIDES) c.p[25 + s] = joint(c.p[23 + s], c.p[27 + s], ...long[s], bends[s]); }, c => c.read.hip); break; }
  }
  return b.p;
}
