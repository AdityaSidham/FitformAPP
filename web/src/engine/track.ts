// The athlete who copies you: turns each camera frame into a posture that moves smoothly and stands on its feet.
import { Vector3 } from 'three';
import { angleAt, len, mid, sub, type Frame, type Landmark } from './geometry';
import { scaleOf } from './features';
import { BONES, Skeleton, toPoints, type BoneName, type Build, type Posture, type Shape, type Side } from './skeleton';

const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x)), SIDES: Side[] = ['L', 'R'];
const ease = (x: number, a: number, b: number) => { const k = clamp((x - a) / (b - a), 0, 1); return k * k * (3 - 2 * k); };

/** Which tracked points each bone depends on. */
const NEEDS: Partial<Record<string, number[]>> = { upperArm: [11, 13], upperArm2: [11, 13], foreArm: [13, 15], foreArm2: [13, 15], hand: [15], thigh: [23, 25], thigh2: [23, 25], shin: [25, 27], shin2: [25, 27], foot: [27], toes: [27] };

/** A foot on the floor: its place in the room, and where the camera saw it then. */
interface Planted { at: Vector3; seen: { x: number; y: number }; flat: boolean; /** Seconds the picture has shown it somewhere else. */ off: number }

/** The camera often thinks a flat foot is on tiptoe. The legs say more: when both knees bend together with the feet side by side, the feet are flat. */
function stanceOf(w: Landmark[]): 'squat' | 'split' | 'other' | 'down' {
  const across = sub(w[23], w[24]), wide = Math.hypot(across.x, across.z) || 1, feet = sub(w[27], w[28]), apart = Math.abs(feet.x * -across.z + feet.z * across.x) / wide;
  if (mid(w[23], w[24]).y - mid(w[11], w[12]).y < 0.15) return 'down'; // lying down, or on hands and toes
  if (apart > 0.28) return 'split';
  return Math.max(angleAt(w[23], w[25], w[27]), angleAt(w[24], w[26], w[28])) < 155 ? 'squat' : 'other';
}

export class Mirror {
  readonly sk: Skeleton;
  /** What's on screen now, and where it's heading. */
  shown: Posture | null = null; target: Posture | null = null;
  /** The landmarks behind `target`, straightened and smoothed. */
  frame: Frame | null = null;
  /** How far each hand is closed. */
  curl: Record<Side, number> = { L: 0, R: 0 };
  /** 1 when the camera sees a bone clearly, 0 when it's guessing. */
  sure = Object.fromEntries(BONES.map(b => [b, 1])) as Record<BoneName, number>;
  private clear: Record<string, boolean> = {};
  private root = new Vector3(); private planted: Partial<Record<Side, Planted>> = {}; private still: Record<Side, number> = { L: 0, R: 0 };
  private was: Frame | null = null; private scale = 0; private prone = false;
  private sizes: Record<keyof Shape, { sum: number; n: number }> = { trunk: { sum: 0, n: 0 }, shoulders: { sum: 0, n: 0 }, upperArm: { sum: 0, n: 0 }, foreArm: { sum: 0, n: 0 }, thigh: { sum: 0, n: 0 }, shin: { sum: 0, n: 0 } };

  constructor(build: Build = 'man') { this.sk = new Skeleton(build); }

  /** Takes a camera frame that has already been smoothed and levelled. */
  update(f: Frame) {
    const { sk } = this, seen = (i: number) => f.world[i ? (i % 2 ? i + 1 : i - 1) : 0].visibility; // the reflection swaps sides
    this.frame = f;
    this.measure(f.world);
    const p = toPoints(f.world, true);
    // Heels and toes jitter. A foot that's nearly flat is flat.
    const stance = stanceOf(f.world);
    const floor = Math.min(p[27].y, p[28].y);
    for (const i of [0, 1]) {
      const heel = p[29 + i], toe = p[31 + i], long = Math.max(0.05, Math.hypot(toe.x - heel.x, toe.z - heel.z)), pitch = Math.atan2(toe.y - heel.y, long);
      const down = stance === 'squat' || this.planted[i ? 'R' : 'L']?.flat, near = stance === 'other' && p[27 + i].y < floor + 0.12;
      toe.y = heel.y + (down ? 0 : long * Math.tan(clamp(pitch * (near ? ease(-pitch, 0.6, 0.95) : ease(Math.abs(pitch), 0.25, 0.75)), -1.45, 1.45)));
    }
    if (f.curl) this.curl = { L: f.curl[1], R: f.curl[0] };
    const next = sk.solve(p, undefined, f.hands && { L: f.hands[1], R: f.hands[0] }); // the reflection swaps sides
    this.place(f, next, seen);
    this.target = next;
    for (const b of BONES) { const need = NEEDS[b.split('.')[0]]; if (need) { const i = b.endsWith('.R') ? 1 : 0, v = Math.min(...need.map(k => seen(k + i))); this.clear[b] = v > (this.clear[b] === false ? 0.55 : 0.35); } }
    this.was = f;
  }

  /** Learns your proportions while it can see them. Only the ratios matter: the athlete keeps the same height. */
  private measure(w: Landmark[]) {
    const { rest } = this.sk, bone = (a: BoneName, b: BoneName) => rest[a].distanceTo(rest[b]), d = (a: number, b: number) => len(sub(w[a], w[b])), add = (k: keyof Shape, value: number, ...by: number[]) => { if (Math.min(...by.map(i => w[i].visibility)) > 0.75 && this.sizes[k].n < 400) { this.sizes[k].sum += value; this.sizes[k].n++; } };
    const torso = (rest['upperArm.L'].y - rest['thigh.L'].y);
    add('trunk', len(sub(mid(w[11], w[12]), mid(w[23], w[24]))) / torso, 11, 12, 23, 24); add('shoulders', d(11, 12) / (2 * rest['upperArm.L'].x), 11, 12);
    for (const s of [0, 1]) { add('upperArm', d(11 + s, 13 + s) / bone('upperArm.L', 'foreArm.L'), 11 + s, 13 + s); add('foreArm', d(13 + s, 15 + s) / bone('foreArm.L', 'hand.L'), 13 + s, 15 + s); add('thigh', d(23 + s, 25 + s) / bone('thigh.L', 'shin.L'), 23 + s, 25 + s); add('shin', d(25 + s, 27 + s) / bone('shin.L', 'foot.L'), 25 + s, 27 + s); }
    const keys = Object.keys(this.sizes) as (keyof Shape)[], known = keys.filter(k => this.sizes[k].n > 25);
    if (known.length < 4) return;
    const mean = known.reduce((s, k) => s + this.sizes[k].sum / this.sizes[k].n, 0) / known.length;
    for (const k of known) { const want = 1 + 0.6 * (clamp(this.sizes[k].sum / this.sizes[k].n / mean, 0.82, 1.2) - 1); this.sk.shape[k] += (want - this.sk.shape[k]) * 0.05; }
  }

  /** Puts the body on the floor and keeps planted feet where they are. The camera is much better at seeing whether a foot
   *  moved than at guessing how far away it is, so once a foot is down it stays until the picture shows it moving. */
  private place(f: Frame, p: Posture, seen: (i: number) => number) {
    const { sk, was } = this, scale = scaleOf(f.image, f.world), dt = was ? clamp(f.t - was.t, 1e-3, 0.5) : 0.04, sole = sk.rest['foot.L'].y;
    this.scale = this.scale && was && f.t - was.t < 1 ? this.scale + (scale - this.scale) * 0.08 : scale;
    p.at.hips.y = -sk.lowest(p); sk.place(p.at, p.turn, p.stretch, sk.shape, p.at.hips);
    const drift = was ? -(mid(f.image[23], f.image[24]).x - mid(was.image[23], was.image[24]).x) / this.scale : 0, votes: Vector3[] = [];
    SIDES.forEach((s, i) => {
      const now = f.image[i ? 27 : 28], down = this.planted[s], foot = p.at[`foot.${s}`]; // the reflection swaps sides
      const speed = was ? Math.hypot(now.x - was.image[i ? 27 : 28].x, now.y - was.image[i ? 27 : 28].y) / this.scale / dt : 0;
      this.still[s] = speed < 0.45 && seen(27 + i) > 0.4 ? this.still[s] + dt : 0;
      if (down) { const away = Math.hypot(now.x - down.seen.x, now.y - down.seen.y) / this.scale; down.off = away > 0.1 ? down.off + dt : 0; if (away > 0.25 || down.off > 0.1) delete this.planted[s]; }
      if (this.planted[s]) votes.push(this.planted[s]!.at.clone().sub(foot));
    });
    if (votes.length) { const to = votes.reduce((a, b) => a.add(b), new Vector3()).divideScalar(votes.length); this.root.x = to.x; this.root.z = to.z; p.at.hips.y += to.y; }
    else { const home = Math.exp(-dt * 0.5); this.root.x = clamp(this.root.x + drift, -0.9, 0.9) * home; this.root.z *= home; } // drift home, or many small errors would walk him off the platform
    p.at.hips.x = this.root.x; p.at.hips.z = this.root.z;
    sk.place(p.at, p.turn, p.stretch, sk.shape, p.at.hips);
    const spots: Partial<Record<Side, Vector3>> = {}, stance = stanceOf(f.world);
    SIDES.forEach((s, i) => {
      const slope = sk.slope(p, s), level = stance === 'squat' || slope > (stance === 'other' ? -0.66 : -0.5);
      const foot = p.at[`foot.${s}`], now = f.image[i ? 27 : 28];
      if (!this.planted[s] && this.still[s] >= 0.12 && foot.y < sole + 0.1) {
        this.planted[s] = { at: new Vector3(foot.x, level ? sole : foot.y, foot.z), seen: { x: now.x, y: now.y }, flat: level, off: 0 };
      }
      const down = this.planted[s];
      if (!down) return;
      if (level && !down.flat && (stance === 'squat' || stance === 'other')) { down.flat = true; down.at.y = sole; }
      const off = Math.hypot(foot.x - down.at.x, foot.z - down.at.z);
      if (off > 0.12) down.at.lerp(new Vector3(foot.x, down.at.y, foot.z), clamp(dt * 0.4 * (off / 0.12 - 1), 0, 0.1)); // if the depth guess keeps disagreeing, give way slowly
      spots[s] = down.at.clone();
    });
    // Both feet have to be within reach of the hips.
    const leg = 0.997 * (sk.rest['thigh.L'].distanceTo(sk.rest['shin.L']) * sk.shape.thigh + sk.rest['shin.L'].distanceTo(sk.rest['foot.L']) * sk.shape.shin);
    for (let pass = 0; pass < 3; pass++) for (const s of SIDES) if (spots[s]) { const to = spots[s]!.clone().sub(p.at[`thigh.${s}`]), over = to.length() - leg; if (over > 0) { p.at.hips.addScaledVector(to.normalize(), over); sk.place(p.at, p.turn, p.stretch, sk.shape, p.at.hips); } }
    // Face down you stand on your toes, so the legs stay as straight as they are. Otherwise they bend to reach the feet's places.
    const prone = (this.prone = new Vector3(0, 0, 1).applyQuaternion(p.turn.chest).y < -0.85 && p.at.hips.y < 0.6), stand = Object.keys(spots).length > 0 && !prone;
    if (stand) sk.stand(p, spots);
    sk.lie(p, stand ? spots : {});
    const low = sk.lowest(p);
    if (low < -0.005) { p.at.hips.y -= low; sk.place(p.at, p.turn, p.stretch, sk.shape, p.at.hips); if (stand) sk.stand(p, spots); }
  }

  /** Moves what's on screen towards the latest frame. Call it once for every picture drawn. */
  step(dt: number): Posture | null {
    const { sk, target } = this;
    if (!target) return null;
    if (!this.shown) this.shown = { at: { ...target.at }, turn: Object.fromEntries(Object.entries(target.turn).map(([b, q]) => [b, q.clone()])) as Posture['turn'], stretch: { ...target.stretch } };
    const p = this.shown, k = 1 - Math.exp(-dt * 22), feet = SIDES.map(s => p.at[`foot.${s}`].clone().lerp(target.at[`foot.${s}`], k));
    for (const b of Object.keys(target.turn) as BoneName[]) {
      // A hidden forearm can flip right over from one frame to the next. Nobody turns that fast.
      const far = p.turn[b].angleTo(target.turn[b]), most = (/hand|foreArm|finger/.test(b) ? 9 : 13) * dt;
      p.turn[b] = p.turn[b].clone().slerp(target.turn[b], Math.min(k, most / Math.max(far, 1e-6)));
    }
    p.at.hips = p.at.hips.clone().lerp(target.at.hips, k);
    sk.place(p.at, p.turn, p.stretch, sk.shape, p.at.hips);
    if (!this.prone) sk.stand(p, { L: feet[0], R: feet[1] });
    for (const b of BONES) this.sure[b] += ((this.clear[b] === false ? 0 : 1) - this.sure[b]) * (1 - Math.exp(-dt * 5));
    return p;
  }

  /** Forget where the feet were, for example after a break. */
  recentre() { this.root.set(0, 0, 0); this.planted = {}; this.still = { L: 0, R: 0 }; this.was = null; this.shown = null; this.target = null; }
}
