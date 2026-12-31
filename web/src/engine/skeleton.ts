// Turns tracked points into a whole body: every bone's place and rotation, with limb lengths that never change and
// feet that stay on the floor. Pure maths, so the tests can run it without a screen.
import { Matrix4, Quaternion, Vector3 } from 'three';
import { type Landmark } from './geometry';
import rigs from './rig.json';

export type Build = keyof typeof rigs;
export type Side = 'L' | 'R';
export type BoneName = keyof (typeof rigs)['man'];
export const BONES = Object.keys(rigs.man) as BoneName[];

/** x to the lifter's left, y up, z the way they face. Metres. */
export type Points = Vector3[];

export interface Shape { trunk: number; shoulders: number; upperArm: number; foreArm: number; thigh: number; shin: number }
export const AVERAGE: Shape = { trunk: 1, shoulders: 1, upperArm: 1, foreArm: 1, thigh: 1, shin: 1 };

/** Where every bone is and how it is turned from its starting pose. `stretch` makes a limb longer or shorter along itself. */
export interface Posture { at: Record<BoneName, Vector3>; turn: Record<BoneName, Quaternion>; stretch: Record<BoneName, number> }
export const copyPosture = (p: Posture): Posture => ({
  at: Object.fromEntries(Object.entries(p.at).map(([b, v]) => [b, v.clone()])) as Posture['at'], turn: Object.fromEntries(Object.entries(p.turn).map(([b, q]) => [b, q.clone()])) as Posture['turn'], stretch: { ...p.stretch },
});

const v = (x = 0, y = 0, z = 0) => new Vector3(x, y, z);
const UP = v(0, 1, 0), FRONT = v(0, 0, 1), LEFT = v(1, 0, 0);
export const REST = Object.fromEntries(Object.entries(rigs).map(([build, bones]) => [build, Object.fromEntries(Object.entries(bones).map(([b, p]) => [b, v(...(p as [number, number, number]))]))])) as Record<Build, Record<BoneName, Vector3>>;

const between = (a: Vector3, b: Vector3) => b.clone().sub(a);
const middle = (a: Vector3, b: Vector3) => a.clone().add(b).multiplyScalar(0.5);
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
const smooth = (x: number, lo: number, hi: number) => { const k = clamp((x - lo) / (hi - lo), 0, 1); return k * k * (3 - 2 * k); };

/** The rotation whose first axis is `main`, with `hint` as close as possible to its second. */
function frame(main: Vector3, hint: Vector3): Quaternion {
  const a = main.clone().normalize(), b = hint.clone().addScaledVector(a, -hint.dot(a));
  if (b.lengthSq() < 1e-8) b.copy(Math.abs(a.y) < 0.9 ? UP : FRONT).addScaledVector(a, -(Math.abs(a.y) < 0.9 ? a.y : a.z));
  b.normalize();
  return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(a, b, a.clone().cross(b)));
}
/** Turns `main0` onto `main` and `hint0` as near to `hint` as it can go. */
const aim = (main0: Vector3, hint0: Vector3, main: Vector3, hint: Vector3) => frame(main, hint).multiply(frame(main0, hint0).invert());
const blend = (a: Quaternion, b: Quaternion, k: number) => a.clone().slerp(b, k);

/** The wrist joint's height with the palm flat on the floor. */
const PALM = 0.03;
/** How far the body reaches past its joints, in metres: behind and in front of the hips and chest, and the ends of the shoes from the ankle. Measured on the bodies themselves. */
const BULK: Record<Build, { hips: [number, number]; chest: [number, number]; heel: number; tip: number }> = {
  man: { hips: [0.12, 0.13], chest: [0.1, 0.15], heel: -0.07, tip: 0.205 }, woman: { hips: [0.135, 0.1], chest: [0.13, 0.1], heel: -0.05, tip: 0.175 },
};

/** Somebody looking straight ahead: the tracker puts the nose about 7 degrees below the ears (the middle value over 100 filmed sets). */
const LEVEL = frame(LEFT, v(0, 0.993, 0.12));

/** Which way the middle joint of a limb points: out from the straight line between its ends. */
function pole(a: Vector3, b: Vector3, c: Vector3): { way: Vector3; bend: number } {
  const line = between(a, c), way = between(a, b).addScaledVector(line, -between(a, b).dot(line) / Math.max(1e-9, line.lengthSq()));
  const bend = Math.PI - between(b, a).angleTo(between(b, c));
  return { way: way.lengthSq() < 1e-10 ? v() : way.normalize(), bend };
}

/** The middle joint of a limb with ends `a` and `c` and lengths `l1` and `l2`, bent towards `way`. */
export function joint(a: Vector3, c: Vector3, l1: number, l2: number, way: Vector3): Vector3 {
  const line = between(a, c), d = clamp(line.length(), Math.abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4), u = line.normalize(), k = (l1 * l1 - l2 * l2 + d * d) / (2 * d);
  const side = way.clone().addScaledVector(u, -way.dot(u));
  return a.clone().addScaledVector(u, k).addScaledVector(side.lengthSq() < 1e-9 ? v(0, 0, 1) : side.normalize(), Math.sqrt(Math.max(0, l1 * l1 - k * k)));
}

/** How far joints go before it can only be a mistake, in radians. Among 25,000 pictures of real workouts where the tracker was sure,
 *  99 in 100 stay well inside these: knees within 45 degrees of straight ahead, thighs 14 behind the body, chests 25 round. */
export const LIMIT = { knee: 1.22, behind: 0.7, chest: 0.87 };
/** An angle past its limit means the tracker mixed up near and far, so it's folded back: the further past, the closer to the middle. No jump anywhere. */
const fold = (a: number, most: number) => (Math.abs(a) <= most ? a : (Math.sign(a) * most * (Math.PI - Math.abs(a))) / (Math.PI - most));

/** Reads camera landmarks into lifter space. `mirror` flips them, so the figure moves like your reflection. */
export function toPoints(world: Landmark[], mirror = false): Points {
  const swap = (i: number) => (i === 0 ? 0 : i <= 3 ? i + 3 : i <= 6 ? i - 3 : i % 2 ? i + 1 : i - 1);
  return world.map((_, i) => { const p = world[mirror ? swap(i) : i]; return v(mirror ? -p.x : p.x, -p.y, -p.z); });
}

/** How a hand holds something: `along` is the direction of the bar through it, and `under` turns the palm the other way (a curl). */
export interface Grip { along: Vector3; under?: boolean; /** How far the wrist bends round the bar, in radians. */ bend?: number }

export class Skeleton {
  readonly rest: Record<BoneName, Vector3>;
  shape: Shape = { ...AVERAGE };
  /** How thick the body is around each joint, for resting on the floor. */
  private sole: number;
  /** Which way each foot points, in the starting pose. */
  private ahead: Record<Side, Vector3>;
  /** From between the hips to between the shoulders, in the starting pose. It leans a little, as people do. */
  private trunk: Vector3;
  constructor(readonly build: Build = 'man') {
    this.rest = REST[build];
    this.sole = this.rest['foot.L'].y;
    this.ahead = { L: between(this.rest['foot.L'], this.rest['toes.L']).setY(0).normalize(), R: between(this.rest['foot.R'], this.rest['toes.R']).setY(0).normalize() };
    this.trunk = between(this.rest['thigh.L'], this.rest['upperArm.L']).setX(0).normalize().add(UP).normalize(); // half of it is posture and half is where this body keeps its joints
  }

  /** The angles come from `p`. The lengths come from this body, adjusted by `shape`. */
  /** `hands` says how far to trust each hand's points. A hand nobody saw carries on from its forearm, with a straight wrist. */
  solve(p: Points, grip?: Partial<Record<Side, Grip>>, hands: Record<Side, number> = { L: 1, R: 1 }): Posture {
    const { shape } = this, turn = {} as Posture['turn'], at = {} as Posture['at'], stretch = Object.fromEntries(BONES.map(b => [b, 1])) as Posture['stretch'];
    const [sl, sr, hl, hr] = [p[11], p[12], p[23], p[24]], hips = middle(hl, hr), chestTop = middle(sl, sr), up = between(hips, chestTop).normalize();

    // Trunk. The camera only sees shoulders and hips, so the spine shares out the difference between them.
    let chest = aim(LEFT, this.trunk, between(sr, sl), up); const thighs = between(hl, p[25]).normalize().add(between(hr, p[26]).normalize());
    // A back only twists so far. Hips are narrow and harder to see, so they give way more than the shoulders do.
    const across = between(hr, hl), level = (q: Vector3) => q.addScaledVector(up, -q.dot(up)).normalize(), a = level(across.clone()), b = level(between(sr, sl)), twisted = Math.atan2(a.clone().cross(b).dot(up), a.dot(b)), past = twisted - clamp(twisted, -LIMIT.chest, LIMIT.chest);
    if (past) { across.applyAxisAngle(up, past * 0.6); chest = new Quaternion().setFromAxisAngle(up, -past * 0.4).multiply(chest); }
    const facing = across.clone().cross(up).normalize(); // the way the hips face
    const tuck = clamp(up.clone().multiplyScalar(-1).angleTo(thighs.lengthSq() > 1e-6 ? thighs.clone() : up.clone().negate()), 0, 2.4);
    const pelvisUp = up.clone().addScaledVector(facing, -0.16 * smooth(tuck, 1.3, 2.4)); // the pelvis rolls under a little at the bottom of a squat
    turn.hips = aim(this.trunk, LEFT, pelvisUp, across);
    turn.chest = blend(turn.hips, chest, 1);
    turn.spine = blend(turn.hips, turn.chest, 0.5);

    // Head: the ears give its tilt and the nose its direction, kept within what a neck can do.
    const ears = between(p[8], p[7]), ear = middle(p[7], p[8]), nose = between(ear, p[0]);
    const look = ears.lengthSq() > 1e-6 && nose.lengthSq() > 1e-6 ? frame(ears, ears.clone().cross(nose).negate()).multiply(LEVEL.clone().invert()) : turn.chest.clone();
    const twist = turn.chest.angleTo(look);
    turn.head = twist > 0.9 ? blend(turn.chest, look, 0.9 / twist) : look;
    turn.neck = blend(turn.chest, turn.head, 0.45);

    for (const [i, s] of (['L', 'R'] as Side[]).entries()) {
      this.leg(p, i, s, turn, facing);
      this.arm(p, i, s, turn, grip?.[s], hands[s]);
    }
    this.place(at, turn, stretch, shape);

    // The collarbones carry the shoulders along with the arms, and the camera saw them where they ended up. Turn the spine so both agree.
    for (let pass = 0; pass < 2; pass++) {
      const line = between(middle(at['thigh.L'], at['thigh.R']), middle(at['upperArm.L'], at['upperArm.R'])).normalize(), off = line.angleTo(up);
      if (off < 0.01) break;
      const fix = new Quaternion().slerp(new Quaternion().setFromUnitVectors(line, up), Math.min(1, 0.2 / off));
      turn.chest = fix.clone().multiply(turn.chest); turn.spine = fix.multiply(turn.spine); turn.neck = blend(turn.chest, turn.head, 0.45);
      for (const [i, s] of (['L', 'R'] as Side[]).entries()) this.arm(p, i, s, turn, grip?.[s], hands[s]);
      this.place(at, turn, stretch, shape);
    }
    return { at, turn, stretch };
  }

  private arm(p: Points, i: number, s: Side, turn: Posture['turn'], hold?: Grip, seen = 1) {
      const { rest } = this, out = i === 0 ? 1 : -1, b = (n: string) => `${n}.${s}` as BoneName;
      // The collarbone rises with the arm, as a real shoulder blade does.
      const [shoulder, elbow, wrist] = [p[11 + i], p[13 + i], p[15 + i]], upper = between(shoulder, elbow).normalize(), fore = between(elbow, wrist).normalize();
      const local = upper.clone().applyQuaternion(turn.chest.clone().invert()), lift = Math.acos(clamp(-local.y, -1, 1));
      const shrug = new Quaternion().setFromAxisAngle(FRONT, out * 0.5 * smooth(lift, 0.9, 2.9)).multiply(new Quaternion().setFromAxisAngle(UP, -out * 0.35 * clamp(local.z, -0.6, 1) * smooth(lift, 0.6, 1.6)));
      turn[b('clavicle')] = turn.chest.clone().multiply(shrug);
      const r0 = [rest[b('upperArm')], rest[b('foreArm')], rest[b('hand')]], p0 = pole(r0[0], r0[1], r0[2]), now = pole(shoulder, elbow, wrist);
      // Hand: around the bar when there is one, otherwise from the knuckles.
      const knuckles0 = between(rest[b('finger51')], rest[b('finger21')]), reach0 = between(rest[b('hand')], middle(rest[b('finger21')], rest[b('finger51')]));
      let hand: Quaternion | null = null;
      if (hold) {
        // A bar lies a little across the palm, not square to the fingers, which leaves the wrist straighter.
        const lies = knuckles0.clone().addScaledVector(reach0, (-0.85 * knuckles0.dot(reach0)) / reach0.lengthSq());
        const palm0 = this.palm(s), across = hold.along, palm = fore.clone().cross(across).multiplyScalar(hold.under ? 1 : -1);
        const reach = fore.clone().addScaledVector(across, -0.5 * fore.dot(across)).normalize().applyAxisAngle(across, hold.bend ?? 0); // the hand meets the bar and the forearm half way
        const a = frame(reach0, lies), c1 = frame(reach, across), c2 = frame(reach, across.clone().negate());
        const o1 = c1.multiply(a.clone().invert()), o2 = c2.multiply(a.invert());
        hand = palm0.clone().applyQuaternion(o1).dot(palm) > palm0.applyQuaternion(o2).dot(palm) ? o1 : o2;
      }
      // A straight arm has no elbow direction of its own: use where an elbow would naturally point. A hand on a bar turns the whole forearm with it.
      const natural = v(out * 0.35, -0.25 - 0.5 * smooth(lift, 1.2, 2.6), -1).applyQuaternion(turn.chest).normalize();
      if (hand) natural.lerp(p0.way.clone().applyQuaternion(hand), 0.35 + 0.45 * smooth(lift, 1.2, 2.4)).normalize();
      const way = natural.lerp(now.way, smooth(now.bend, 0.2, 0.7));
      const full = aim(between(r0[0], r0[1]), p0.way, upper, way), lazy = new Quaternion().setFromUnitVectors(between(r0[0], r0[1]).normalize().applyQuaternion(turn[b('clavicle')]), upper).multiply(turn[b('clavicle')]);
      turn[b('upperArm')] = blend(lazy, full, 0.55);
      turn[b('upperArm2')] = full;
      turn[b('foreArm')] = aim(between(r0[1], r0[2]), p0.way, fore, way);

      if (!hand) {
        hand = turn[b('foreArm')].clone();
        const knuckles = between(p[17 + i], p[19 + i]), reach = between(wrist, middle(p[17 + i], p[19 + i]));
        if (seen > 0 && knuckles.lengthSq() > 1e-5 && reach.lengthSq() > 1e-5) {
          // A wrist bends about 80 degrees, and the forearm turns the hand over by about 90 either way. Anything past that is a mistake.
          const level = reach0.clone().normalize().applyQuaternion(hand), bent = new Quaternion().setFromUnitVectors(level, reach.clone().normalize()), bend = 2 * Math.acos(Math.min(1, bent.w)), there = aim(reach0, knuckles0, reach, knuckles);
          const over = bent.clone().multiply(hand).angleTo(there), rolled = new Quaternion().slerp(there.multiply(bent.clone().multiply(hand).invert()), Math.min(1, 1.6 / Math.max(over, 1e-3)));
          hand = blend(hand, rolled.multiply(new Quaternion().slerp(bent, Math.min(1, 1.4 / Math.max(bend, 1e-3)))).multiply(hand), seen);
        }
      }
      turn[b('hand')] = hand;
      // The forearm twists gradually, from none at the elbow to all of it at the wrist.
      const plain = turn[b('foreArm')], back = new Quaternion().setFromUnitVectors(reach0.clone().normalize().applyQuaternion(hand), reach0.clone().normalize().applyQuaternion(plain));
      turn[b('foreArm2')] = blend(plain, back.multiply(hand), 0.55);
  }

  /** A knee bends one way only, and a thigh goes just a little behind the body. */
  private possible(hip: Vector3, knee: Vector3, ankle: Vector3, hips: Quaternion): [Vector3, Vector3] {
    const down = UP.clone().negate().applyQuaternion(hips), front = FRONT.clone().applyQuaternion(hips), line = between(hip, ankle), now = pole(hip, knee, ankle);
    if (line.lengthSq() > 1e-6 && now.way.lengthSq() > 0) {
      const ahead = front.clone().applyQuaternion(new Quaternion().setFromUnitVectors(down, line.normalize())), side = line.clone().cross(ahead), a = Math.atan2(now.way.dot(side), now.way.dot(ahead)), to = fold(a, LIMIT.knee);
      if (to !== a) knee = joint(hip, ankle, hip.distanceTo(knee), knee.distanceTo(ankle), ahead.multiplyScalar(Math.cos(to)).addScaledVector(side, Math.sin(to)));
    }
    const thigh = between(hip, knee), back = Math.atan2(-thigh.dot(front), thigh.dot(down)), most = LIMIT.behind;
    if (back > most && back < (Math.PI + most) / 1.5) { const q = new Quaternion().setFromAxisAngle(LEFT.clone().applyQuaternion(hips), most - back); knee = thigh.applyQuaternion(q).add(hip); ankle = between(hip, ankle).applyQuaternion(q).add(hip); }
    return [knee, ankle];
  }

  private leg(p: Points, i: number, s: Side, turn: Posture['turn'], facing: Vector3) {
    const { rest } = this, b = (n: string) => `${n}.${s}` as BoneName, hip = p[23 + i], [heel, toe] = [p[29 + i], p[31 + i]], [knee, ankle] = this.possible(hip, p[25 + i], p[27 + i], turn.hips);
    const foot = between(heel, toe), now = pole(hip, knee, ankle);
    const flat = foot.clone().normalize();
    const natural = facing.clone().addScaledVector(flat.lengthSq() ? flat : facing, 0.8).normalize();
    const way = natural.lerp(now.way, smooth(now.bend, 0.25, 0.8));
    const thigh0 = between(rest[b('thigh')], rest[b('shin')]), shin0 = between(rest[b('shin')], rest[b('foot')]), thigh = between(hip, knee), shin = between(knee, ankle);
    const full = aim(thigh0, FRONT, thigh, way), lazy = new Quaternion().setFromUnitVectors(thigh0.clone().normalize().applyQuaternion(turn.hips), thigh.clone().normalize()).multiply(turn.hips);
    turn[b('thigh')] = blend(lazy, full, 0.6);
    turn[b('thigh2')] = full;
    turn[b('shin')] = aim(shin0, FRONT, shin, way);
    // A level foot under a leaning shin keeps its whole sole on the floor. The ankle can only bend so far from the shin.
    const up = shin.clone().negate().normalize(), level = smooth(Math.abs(flat.y), 0.6, 0.2) * smooth(up.y, 0.15, 0.45);
    const f = foot.lengthSq() > 1e-6 ? aim(this.ahead[s], UP, foot, up.lerp(UP, level)) : turn[b('shin')].clone(), bent = turn[b('shin')].angleTo(f);
    turn[b('foot')] = bent > 1.3 ? blend(turn[b('shin')], f, 1.3 / bent) : f;
    turn[b('shin2')] = blend(turn[b('shin')], new Quaternion().setFromUnitVectors(shin0.clone().normalize().applyQuaternion(turn[b('foot')]), shin.clone().normalize()).multiply(turn[b('foot')]), 0.35);
    // On tiptoe the toes stay flat on the floor.
    const ahead = this.ahead[s].clone().applyQuaternion(turn[b('foot')]), dip = Math.asin(clamp(-ahead.y, -1, 1));
    turn[b('toes')] = new Quaternion().setFromAxisAngle(UP.clone().cross(this.ahead[s]).applyQuaternion(turn[b('foot')]), -clamp(dip, 0, 1.1)).multiply(turn[b('foot')]);
  }

  /** Moves a posture this far towards another one, from 0 to 1. */
  glide(p: Posture, to: Posture, k: number) {
    for (const b of Object.keys(to.turn) as BoneName[]) { p.turn[b].slerp(to.turn[b], k); p.stretch[b] += (to.stretch[b] - p.stretch[b]) * k; }
    this.place(p.at, p.turn, p.stretch, this.shape, p.at.hips.clone().lerp(to.at.hips, k));
  }
  /** Walks out from the hips, one bone at a time, using this body's own lengths. The hips start at the origin. */
  place(at: Posture['at'], turn: Posture['turn'], stretch: Posture['stretch'], shape = this.shape, from = v()) {
    const { rest } = this, step = (to: BoneName, by: BoneName, size = 1) => { at[to] = between(rest[by], rest[to]).multiplyScalar(size).applyQuaternion(turn[by]).add(at[by]); };
    at.hips = from.clone();
    step('spine', 'hips', shape.trunk); step('chest', 'spine', shape.trunk); step('neck', 'chest', shape.trunk); step('head', 'neck');
    stretch.hips = stretch.spine = stretch.chest = shape.trunk;
    for (const s of ['L', 'R'] as Side[]) {
      const b = (n: string) => `${n}.${s}` as BoneName;
      step(b('clavicle'), 'chest', shape.shoulders); step(b('upperArm'), b('clavicle'), shape.shoulders);
      step(b('upperArm2'), b('upperArm'), shape.upperArm);
      // Both halves of a limb lie on one line, so the joint after them is measured from the first half.
      at[b('foreArm')] = between(rest[b('upperArm')], rest[b('foreArm')]).multiplyScalar(shape.upperArm).applyQuaternion(turn[b('upperArm2')]).add(at[b('upperArm')]);
      step(b('foreArm2'), b('foreArm'), shape.foreArm);
      at[b('hand')] = between(rest[b('foreArm')], rest[b('hand')]).multiplyScalar(shape.foreArm).applyQuaternion(turn[b('foreArm')]).add(at[b('foreArm')]);
      step(b('thigh'), 'hips'); step(b('thigh2'), b('thigh'), shape.thigh);
      at[b('shin')] = between(rest[b('thigh')], rest[b('shin')]).multiplyScalar(shape.thigh).applyQuaternion(turn[b('thigh2')]).add(at[b('thigh')]);
      step(b('shin2'), b('shin'), shape.shin);
      at[b('foot')] = between(rest[b('shin')], rest[b('foot')]).multiplyScalar(shape.shin).applyQuaternion(turn[b('shin')]).add(at[b('shin')]);
      step(b('toes'), b('foot'));
      stretch[b('upperArm')] = stretch[b('upperArm2')] = shape.upperArm; stretch[b('foreArm')] = stretch[b('foreArm2')] = shape.foreArm;
      stretch[b('thigh')] = stretch[b('thigh2')] = shape.thigh; stretch[b('shin')] = stretch[b('shin2')] = shape.shin;
    }
  }

  /** Out of the palm, in the starting pose. */
  palm(s: Side): Vector3 {
    const r = (n: string) => this.rest[`${n}.${s}` as BoneName];
    return middle(r('finger21'), r('finger51')).sub(r('hand')).cross(between(r('finger51'), r('finger21'))).multiplyScalar(s === 'L' ? 1 : -1).normalize();
  }
  /** Where a held bar's centre sits, measured from the wrist in the starting pose. */
  private hollow(s: Side): Vector3 {
    const r = (n: string) => this.rest[`${n}.${s}` as BoneName];
    return middle(r('finger21'), r('finger51')).sub(r('hand')).multiplyScalar(0.92).addScaledVector(this.palm(s), 0.03);
  }
  /** How far a foot points up (or, negative, down): the sine of the angle. */
  slope({ turn }: Posture, s: Side): number { return this.ahead[s].clone().applyQuaternion(turn[`foot.${s}`]).y; }
  /** Whether this hand is flat on the floor. The floor is at 0. */
  pressing({ at, turn }: Posture, s: Side): boolean { return at[`hand.${s}`].y < 0.16 && this.palm(s).applyQuaternion(turn[`hand.${s}`]).y < -0.6; }
  /** The middle of each closed hand. */
  held({ at, turn }: Posture, s: Side): Vector3 { return this.hollow(s).applyQuaternion(turn[`hand.${s}` as BoneName]).add(at[`hand.${s}` as BoneName]); }

  /** Brings the shoulders nearly level, as a bar lying across them does. The arms come along, and the head stays as it is. `most` is in radians. */
  level({ at, turn, stretch }: Posture, most: number) {
    const now = LEFT.clone().applyQuaternion(turn.chest), slope = most * Math.tanh(Math.asin(clamp(now.y, -1, 1)) / most), flat = now.clone().setY(0); if (flat.lengthSq() < 1e-6) return;
    const fix = new Quaternion().setFromUnitVectors(now, flat.setLength(Math.cos(slope)).setY(Math.sin(slope)));
    turn.spine = new Quaternion().slerp(fix, 0.5).multiply(turn.spine); turn.chest = fix.clone().multiply(turn.chest); turn.neck = blend(turn.chest, turn.head, 0.45);
    for (const s of ['L', 'R'] as Side[]) for (const n of ['clavicle', 'upperArm', 'upperArm2', 'foreArm', 'foreArm2', 'hand']) { const b = `${n}.${s}` as BoneName; turn[b] = fix.clone().multiply(turn[b]); }
    this.place(at, turn, stretch, this.shape, at.hips.clone());
  }

  /** Turns the hands to grip something without moving the arms. */
  grasp(posture: Posture, grip: Partial<Record<Side, Grip>>) {
    const { at, turn, stretch } = posture;
    for (const [i, s] of (['L', 'R'] as Side[]).entries()) if (grip[s]) {
      const b = (n: string) => `${n}.${s}` as BoneName, p: Points = Array.from({ length: 33 }, () => v());
      p[11 + i] = at[b('upperArm')].clone(); p[13 + i] = at[b('foreArm')].clone(); p[15 + i] = at[b('hand')].clone(); p[17 + i] = p[19 + i] = p[15 + i];
      this.arm(p, i, s, turn, grip[s]);
    }
    this.place(at, turn, stretch, this.shape, at.hips.clone());
  }

  /** Swings the elbow round until the forearm stands square to the bar, as far as that's natural. Call it before `reach`. */
  stack({ at }: Posture, s: Side, wrist: Vector3, along: Vector3) {
    const b = (n: string) => `${n}.${s}` as BoneName, { rest, shape } = this, from = at[b('upperArm')], now = pole(from, at[b('foreArm')], at[b('hand')]);
    if (now.bend < 0.15) return;
    const l1 = between(rest[b('upperArm')], rest[b('foreArm')]).length() * shape.upperArm, l2 = between(rest[b('foreArm')], rest[b('hand')]).length() * shape.foreArm, axis = between(from, wrist).normalize();
    const elbow = (a: number) => joint(from, wrist, l1, l2, now.way.clone().applyAxisAngle(axis, a)), cost = (a: number) => { const lean = Math.asin(clamp(between(elbow(a), wrist).normalize().dot(along), -1, 1)); return lean * lean + 0.4 * a * a; };
    let best = 0, step = 0.2; // walk downhill, so the elbow never jumps to a different answer
    for (let k = 0; k < 14 && step > 0.01; k++) { const [l, m, r] = [cost(best - step), cost(best), cost(best + step)]; if (l < m && l <= r) best -= step; else if (r < m) best += step; else step /= 2.5; best = clamp(best, -0.7, 0.7); }
    at[b('foreArm')] = elbow(best * smooth(now.bend, 0.15, 0.5));
  }

  /** Moves the hands to exact spots by re-bending the arms. With a grip, the spot is where the bar runs through the hand. */
  reach(posture: Posture, to: Partial<Record<Side, Vector3>>, grip?: Partial<Record<Side, Grip>>) {
    const { at, turn, stretch } = posture, { rest, shape } = this;
    for (const [i, s] of (['L', 'R'] as Side[]).entries()) if (to[s]) {
      const b = (n: string) => `${n}.${s}` as BoneName, p: Points = Array.from({ length: 33 }, () => v());
      const l1 = between(rest[b('upperArm')], rest[b('foreArm')]).length() * shape.upperArm, l2 = between(rest[b('foreArm')], rest[b('hand')]).length() * shape.foreArm;
      const way = pole(at[b('upperArm')], at[b('foreArm')], at[b('hand')]).way, hand = turn[b('hand')].clone(), knuckle = (n: string) => between(rest[b('hand')], rest[b(n)]).applyQuaternion(hand).add(to[s]!); // an empty hand keeps pointing the way it did
      const palm = grip?.[s] ? this.hollow(s).applyQuaternion(turn[b('hand')]) : null; let miss = 9, part = 0.6;
      for (let pass = 0; pass < 14; pass++) { // the collarbone and wrist move with the arm, so each pass lands closer
        const from = at[b('upperArm')], wrist = to[s]!.clone();
        if (palm) wrist.sub(palm);
        p[11 + i] = from.clone(); p[15 + i] = wrist; p[13 + i] = joint(from, wrist, l1, l2, way); p[17 + i] = knuckle('finger51'); p[19 + i] = knuckle('finger21');
        this.arm(p, i, s, turn, grip?.[s]);
        this.place(at, turn, stretch, shape, at.hips);
        // Near the shoulder a turn of the hand swings the wrist, which turns the hand again. Going part of the way each time settles that.
        const off = (palm ? this.held(posture, s) : at[b('hand')]).distanceTo(to[s]!); if (off < 8e-4 || (pass > 3 && Math.abs(off - miss) < 1e-4)) break;
        if (pass > 1 && off > miss * 0.6) part = Math.max(0.12, part * 0.7);
        if (palm) palm.lerp(this.hollow(s).applyQuaternion(turn[b('hand')]), pass ? part : 1);
        miss = off;
      }
    }
  }

  /** Moves the ankles to exact spots by re-bending the legs. */
  stand(posture: Posture, to: Partial<Record<Side, Vector3>>) {
    const { at, turn, stretch } = posture, { rest, shape } = this, facing = FRONT.clone().applyQuaternion(turn.hips);
    for (const [i, s] of (['L', 'R'] as Side[]).entries()) if (to[s]) {
      const b = (n: string) => `${n}.${s}` as BoneName, p: Points = Array.from({ length: 33 }, () => v()), foot = turn[b('foot')];
      const l1 = between(rest[b('thigh')], rest[b('shin')]).length() * shape.thigh, l2 = between(rest[b('shin')], rest[b('foot')]).length() * shape.shin, now = pole(at[b('thigh')], at[b('shin')], at[b('foot')]);
      const way = now.bend > 0.12 ? now.way : facing;
      p[23 + i] = at[b('thigh')].clone(); p[27 + i] = to[s]!.clone(); p[25 + i] = joint(p[23 + i], p[27 + i], l1, l2, way);
      p[29 + i] = v(); p[31 + i] = this.ahead[s].clone().applyQuaternion(foot);
      this.leg(p, i, s, turn, facing);
    }
    this.place(at, turn, stretch, shape, at.hips);
  }

  /** The posture as tracked points again, but with this body's own lengths. */
  points({ at, turn }: Posture): Points {
    const p: Points = Array.from({ length: 33 }, () => v()), head = (x: number, y: number, z: number) => v(x, y, z).applyQuaternion(turn.head).add(at.head);
    p[0] = head(0, 0.06, 0.12);
    for (const i of [1, 2, 3]) { p[i] = head(0.035, 0.09, 0.1); p[i + 3] = head(-0.035, 0.09, 0.1); }
    p[7] = head(0.075, 0.07, 0.01); p[8] = head(-0.075, 0.07, 0.01); p[9] = head(0.025, 0.02, 0.1); p[10] = head(-0.025, 0.02, 0.1);
    for (const [i, s] of (['L', 'R'] as Side[]).entries()) {
      const b = (n: string) => `${n}.${s}` as BoneName, hand = (n: string) => between(this.rest[b('hand')], this.rest[b(n)]).applyQuaternion(turn[b('hand')]).add(at[b('hand')]), foot = (z: number) => this.ahead[s].clone().multiplyScalar(z).setY(-this.sole).applyQuaternion(turn[b('foot')]).add(at[b('foot')]);
      p[11 + i] = at[b('upperArm')].clone(); p[13 + i] = at[b('foreArm')].clone(); p[15 + i] = at[b('hand')].clone();
      p[17 + i] = hand('finger51'); p[19 + i] = hand('finger21'); p[21 + i] = hand('finger11');
      p[23 + i] = at[b('thigh')].clone(); p[25 + i] = at[b('shin')].clone(); p[27 + i] = at[b('foot')].clone(); p[29 + i] = foot(-0.055); p[31 + i] = foot(0.16);
    }
    return p;
  }

  /** Where a shoe touches the floor: heel, ball and tip. */
  under({ at, turn }: Posture, s: Side): Vector3[] {
    const b = (n: string) => `${n}.${s}` as BoneName, { heel, tip } = BULK[this.build], ball = between(this.rest[b('foot')], this.rest[b('toes')]).setY(0).length(), way = this.ahead[s];
    return [heel, ball].map(z => way.clone().multiplyScalar(z).setY(-this.sole).applyQuaternion(turn[b('foot')]).add(at[b('foot')])).concat(way.clone().multiplyScalar(tip - ball).setY(-this.rest[b('toes')].y).applyQuaternion(turn[b('toes')]).add(at[b('toes')]));
  }

  /** The lowest point of the body, allowing for how thick it is there. */
  lowest(p: Posture): number { return Math.min(this.trunkLow(p), this.limbsLow(p)); }
  private trunkLow({ at, turn }: Posture): number {
    // The body is thicker in front than behind, so it matters which way it faces.
    const thick = (b: BoneName, back: number, front: number, round = 0) => { const up = FRONT.clone().applyQuaternion(turn[b]).y; return at[b].y - Math.max(round, up > 0 ? up * back : -up * front); };
    const skull = v(0, 0.11, 0).applyQuaternion(turn.head).add(at.head), { hips, chest } = BULK[this.build];
    return Math.min(thick('hips', ...hips, 0.09), thick('chest', ...chest), at['upperArm.L'].y - 0.09, at['upperArm.R'].y - 0.09, skull.y - 0.105);
  }
  private limbsLow({ at, turn }: Posture): number {
    return Math.min(...(['L', 'R'] as Side[]).flatMap(s => {
      const b = (n: string) => `${n}.${s}` as BoneName;
      return [...this.under({ at, turn } as Posture, s).map(p => p.y), at[b('shin')].y - 0.06, at[b('hand')].y - PALM, at[b('foreArm')].y - 0.05];
    }));
  }

  /** Brings a body that's lying down onto the floor: the back when it faces up, the hands or elbows when it faces down. Then whatever is close to the floor rests on it. */
  lie(p: Posture, feet: Partial<Record<Side, Vector3>> = {}) {
    const { at, turn, stretch } = p, front = FRONT.clone().applyQuaternion(turn.chest).y, ankles = middle(at['foot.L'], at['foot.R']), away = Math.hypot(at.hips.x - ankles.x, at.hips.z - ankles.z);
    const back = Math.max(smooth(front, 0.35, 0.7), smooth(away, 0.24, 0.38) * (1 - smooth(at.hips.y, 0.28, 0.42)) * smooth(front, -0.3, 0)), down = smooth(-front, 0.45, 0.75) * (1 - smooth(at.hips.y, 0.6, 0.8));
    if (back > 0) {
      const gap = this.trunkLow(p), by = gap * back * (1 - smooth(Math.abs(gap), 0.18, 0.3));
      const spots = { L: feet.L ?? at['foot.L'].clone(), R: feet.R ?? at['foot.R'].clone() };
      if (Math.abs(by) > 1e-4) { at.hips.y -= by; this.place(at, turn, stretch, this.shape, at.hips.clone()); this.stand(p, spots); }
      this.settle(p, back, !feet.L);
    } else if (down > 0) {
      for (let pass = 0; pass < 2; pass++) {
        const gap = Math.min(...(['L', 'R'] as Side[]).flatMap(s => [at[`hand.${s}`].y - PALM, at[`foreArm.${s}`].y - 0.05])), tips = middle(at['toes.L'], at['toes.R']), reach = middle(at['hand.L'], at['hand.R']).sub(tips).setY(0), long = reach.length();
        if (long < 0.5) return;
        const by = 0.7 * gap * down * (1 - smooth(Math.abs(gap), 0.2, 0.35)), q = new Quaternion().setFromAxisAngle(v(0, 1, 0).cross(reach.normalize()), Math.asin(clamp(by / long, -0.4, 0.4)));
        const hips = at.hips.clone().sub(tips).applyQuaternion(q).add(tips);
        for (const b of BONES) if (turn[b] && !/^(foot|toes)/.test(b)) turn[b] = q.clone().multiply(turn[b]);
        this.place(at, turn, stretch, this.shape, hips);
      }
      this.settle(p, down, false);
    }
  }
  /** Hands and feet within a few centimetres of the floor go all the way, and the back of the head stays above it. */
  settle(p: Posture, k = 1, feet = true) {
    const { at } = p, near = (gap: number) => gap * k * (1 - smooth(Math.abs(gap), 0.06, 0.13)), hands: Partial<Record<Side, Vector3>> = {}, soles: Partial<Record<Side, Vector3>> = {};
    for (const s of ['L', 'R'] as Side[]) {
      const hand = at[`hand.${s}`], foot = at[`foot.${s}`];
      hands[s] = hand.clone().setY(hand.y - near(hand.y - PALM));
      const palm = this.palm(s).applyQuaternion(p.turn[`hand.${s}`]), flat = k * (1 - smooth(hand.y, 0.1, 0.18)) * smooth(-palm.y, 0.5, 0.8);
      if (flat > 0) p.turn[`hand.${s}`].premultiply(new Quaternion().slerp(new Quaternion().setFromUnitVectors(palm, v(0, -1, 0)), flat));
      if (feet) soles[s] = foot.clone().setY(foot.y - near(Math.min(...this.under(p, s).map(q => q.y))));
    }
    if (feet) this.stand(p, soles);
    this.reach(p, hands);
    // A chin tucked a little keeps the back of the head, hair included, out of the floor.
    const behind = v(0, 0.13, -(this.build === 'woman' ? 0.15 : 0.1)).applyQuaternion(p.turn.head).add(at.head).y;
    if (behind < 0) { const q = new Quaternion().setFromAxisAngle(LEFT.clone().applyQuaternion(p.turn.head), clamp(-behind / 0.17, 0, 0.5)); p.turn.head = q.multiply(p.turn.head); p.turn.neck = blend(p.turn.chest, p.turn.head, 0.45); this.place(at, p.turn, p.stretch, this.shape, at.hips.clone()); }
  }
}

/** Curls the fingers. 0 is an open hand, 1 is closed around a bar and -1 is flat on the floor. */
export function fingers(sk: Skeleton, { at, turn }: Posture, s: Side, close: number, spread = 1) {
  const { rest } = sk, r = (n: string) => rest[`${n}.${s}` as BoneName], hand = turn[`hand.${s}` as BoneName], out = s === 'L' ? 1 : -1, flat = Math.max(0, -close); close = Math.max(0, close);
  const knuckles = between(r('finger51'), r('finger21')).normalize(), palm = sk.palm(s), reach = palm.clone().cross(knuckles).multiplyScalar(-out).normalize();
  /** Turns a finger bone from the way it points at rest to the way it should point, `k` of the way there. */
  const point = (from: Vector3, to: Vector3, k: number) => new Quaternion().slerp(new Quaternion().setFromUnitVectors(from.clone().normalize(), to.normalize()), k);
  for (let f = 1; f <= 5; f++) {
    let before = hand, was = `hand.${s}` as BoneName;
    const along = between(r('hand'), r(`finger${f}1`)).normalize(), level = along.clone().addScaledVector(palm, -along.dot(palm)).lerp(reach, 0.6);
    for (let k = 1; k <= 3; k++) {
      const name = `finger${f}${k}.${s}` as BoneName, own = between(r(`finger${f}${Math.min(k, 2)}`), r(`finger${f}${Math.min(k, 2) + 1}`));
      at[name] = between(rest[was], rest[name]).applyQuaternion(before).add(at[was]);
      if (f === 1) { // the thumb comes across the palm and lies over the fingers, on the far side of the bar
        const [r1, p1, k1] = [[0.62, 0.78, 0.1], [0.72, 0.25, -0.64], [0.2, -0.3, -0.93]][k - 1];
        const grip = reach.clone().multiplyScalar(r1).addScaledVector(palm, p1).addScaledVector(knuckles, k1);
        turn[name] = hand.clone().multiply(flat ? point(own, reach.clone().multiplyScalar(0.7).addScaledVector(knuckles, 0.7), flat) : point(own, grip, close));
      } else if (flat) turn[name] = hand.clone().multiply(point(own, level.clone(), flat));
      else turn[name] = before.clone().multiply(new Quaternion().setFromAxisAngle(knuckles, -out * ([1.0, 1.4, 0.75][k - 1] * close + 0.1 * spread)));
      before = turn[name]; was = name;
    }
  }
}

const lines = new Map<string, Vector3>();
/** The direction a limb runs in the starting pose. */
export function along(name: BoneName, rest: Record<BoneName, Vector3>): Vector3 {
  const [part, side] = name.split('.'), key = name + rest['hips'].y;
  if (!lines.has(key)) {
    const ends: Record<string, [string, string]> = { upperArm: ['upperArm', 'foreArm'], upperArm2: ['upperArm', 'foreArm'], foreArm: ['foreArm', 'hand'], foreArm2: ['foreArm', 'hand'], thigh: ['thigh', 'shin'], thigh2: ['thigh', 'shin'], shin: ['shin', 'foot'], shin2: ['shin', 'foot'] };
    const e = ends[part];
    lines.set(key, e ? rest[`${e[1]}.${side}` as BoneName].clone().sub(rest[`${e[0]}.${side}` as BoneName]).normalize() : new Vector3(0, 1, 0));
  }
  return lines.get(key)!;
}
