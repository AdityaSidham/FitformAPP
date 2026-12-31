// Directs everything on the stage: the athlete performing an exercise, copying you, being corrected, and replaying a rep.
import { DoubleSide, Group, Mesh, MeshBasicMaterial, MeshPhysicalMaterial, Quaternion, Vector3 } from 'three';
import { EXERCISES, type ExerciseId, type FaultId, type Rep } from '../engine/exercises';
import { PEAK, partway, pose } from '../engine/figure';
import { LOW, type Joints } from '../engine/loads';
import { right, SHOW } from '../engine/correct';
import { together, type Beats } from '../engine/review';
import { fingers, Skeleton, type BoneName, type Build, type Points, type Posture } from '../engine/skeleton';
import type { Mirror } from '../engine/track';
import { Athlete, type Mark } from './athlete';
import type { Surface } from '../engine/contact';
import { Barbell, makeDumbbell, rimOf, sizeOf } from './bar';
import { Steady, carries, hold, paired, spread, type Around, type Held, type Hold } from './hold';
import { Marks } from './points';
import { GLOW, RISE } from './rise';
import { Trail } from './trail';
import { Stage, type Quality, type Room, type View, frame } from './stage';

const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x)), smooth = (k: number) => { const x = clamp(k, 0, 1); return x * x * (3 - 2 * x); };
const near = (rate: number, dt: number) => 1 - Math.exp(-rate * dt), LYING = new Set<ExerciseId>(['pushup', 'situp', 'bridge', 'plank']);
export const lying = (ex: ExerciseId) => LYING.has(ex);

/** The point on the floor under the middle of a body, over a few postures. */
export function middle(all: Posture[]): { x: number; z: number } { const each = (k: 'x' | 'z') => { const v = all.flatMap(p => Object.values(p.at).map(q => q[k])); return (Math.min(...v) + Math.max(...v)) / 2; }; return { x: each('x'), z: each('z') }; }

/** A rep that's directed from outside, like the home page does as you scroll. `k` is how far down the athlete is; the rest goes from 0, hidden, to 1. */
export interface Scene { k: number; /** Points on the joints, how clear they are, and whether they're all there is. */ found: number; clear?: number; bare?: boolean; /** Hips marked as wrong. */ red: number; /** The blue body, at the bottom of the rep. */ blue: number }
export interface Levels { hip: number; knee: number; left: number }
/** One moment of a rep that has been kept for the replay. */
export interface Moment { t: number; p: Posture }
export interface Fix { fault: FaultId; exercise: ExerciseId; rep: Rep; usual: number }
/** Another rep to do alongside, usually your best, and how the two films line up. */
export interface Beside { moments: Moment[]; mine: Beats; other: Beats; /** How far to turn it so both face the same way. */ turn?: number }
export type Angle = 'front' | 'side' | 'top' | 'mirror';
interface Load { how: Hold; kg: number }

/** The posture a share of the way through a film, from 0 to 1. */
export function during(film: Moment[], at: number): Posture {
  const first = film[0].t, t = first + clamp(at, 0, 1) * (film[film.length - 1].t - first), next = film.findIndex(m => m.t >= t), i = Math.max(1, next < 0 ? film.length - 1 : next), [a, b] = [film[i - 1], film[i]], k = clamp((t - a.t) / Math.max(1e-3, b.t - a.t), 0, 1), p = copyPosture(a.p);
  for (const n of Object.keys(p.turn) as BoneName[]) { p.turn[n].slerp(b.p.turn[n], k); p.at[n].lerp(b.p.at[n], k); } return p;
}
/** Which way a body faces, in degrees around the room. */
export function facing(p: Posture): number { const q = p.turn.hips, f = new Vector3(0, 0, 1).applyQuaternion(q), l = new Vector3(1, 0, 0).applyQuaternion(q); return Math.abs(f.y) > 0.75 ? (Math.atan2(-l.z, l.x) * 180) / Math.PI : (Math.atan2(f.x, f.z) * 180) / Math.PI; }
/** Turns a whole body around the room, on the spot. */
export function turnedBy(p: Posture, deg: number): Posture { const q = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), (deg * Math.PI) / 180); for (const b of Object.keys(p.turn) as BoneName[]) { p.turn[b].premultiply(q); p.at[b].applyQuaternion(q); } return p; }
/** How far a body is from how it started at every moment of a rep, where 1 is the furthest it gets. */
export function bends(film: Moment[]): number[] { const from = film[0].p.turn, off = film.map(m => (Object.keys(from) as BoneName[]).reduce((n, b) => n + m.p.turn[b].angleTo(from[b]), 0)), most = Math.max(1e-6, ...off); return off.map(o => o / most); }
/** When that was, for reps nobody timed the turn of. */
export function furthest(film: Moment[]): number { const all = bends(film); return film[all.indexOf(Math.max(...all))].t; }
/** The lines a weight draws in the air have this many places, and the first. */
const MOMENTS = 56;

export const copyPosture = (p: Posture): Posture => ({
  at: Object.fromEntries(Object.entries(p.at).map(([b, v]) => [b, v.clone()])) as Posture['at'], turn: Object.fromEntries(Object.entries(p.turn).map(([b, q]) => [b, q.clone()])) as Posture['turn'], stretch: { ...p.stretch },
});

/** The weight in the athlete's hands. It drops in from above, and lifts away again. */
class Weight {
  readonly group = new Group();
  readonly bar = new Barbell();
  private pair: Group[] = []; private kg = 0;
  /** 0 out of sight, 1 in the hands. */
  grip = 0; private speed = 0; private at: Held[] = []; private how: Hold = 'none';
  landed: (at: Vector3, wide: number) => void = () => {};

  constructor() { this.group.add(this.bar.group); this.bar.group.visible = false; }

  set({ how, kg }: Load, quick = false) {
    if (paired(how)) { if (kg !== this.kg || !this.pair.length) { this.group.remove(...this.pair); this.pair = [makeDumbbell(kg), makeDumbbell(kg)]; this.group.add(...this.pair); } }
    else if (how !== 'none') this.bar.load(kg, quick || !this.bar.group.visible);
    if (how !== 'none') this.how = how;
    this.kg = kg;
  }
  get kind() { return this.how; }
  get size() { return this.kg; }

  tick(dt: number, wanted: boolean, held: Held[], quick: boolean) {
    const was = this.grip, step = Math.min(dt, 0.05);
    if (quick) this.grip = wanted ? 1 : 0;
    else if (wanted) { this.speed += 9 * step; this.grip = Math.min(1, this.grip + this.speed * step); } // it falls
    else { this.speed = 0; this.grip = Math.max(0, this.grip - (0.35 + 2.4 * (1 - this.grip)) * 1.5 * step); }
    if (this.grip >= 1) this.speed = 0;
    const each = paired(this.how), off = (1 - this.grip) * 2.6;
    this.bar.group.visible = !each && this.grip > 0; this.pair.forEach(d => { d.visible = each && this.grip > 0; });
    if (!held.length) held = this.at;
    if (this.at.length !== held.length || was === 0) this.at = held.map(h => ({ at: h.at.clone(), turn: h.turn.clone() }));
    else { const k = quick || was >= 1 && this.at.every((a, i) => a.at.distanceTo(held[i].at) < 0.12) ? 1 : near(14, dt); this.at.forEach((a, i) => { a.at.lerp(held[i].at, k); a.turn.slerp(held[i].turn, k); }); }
    (each ? this.pair : [this.bar.group]).forEach((g, i) => { const h = this.at[i]; if (h) { g.position.copy(h.at).y += off; g.quaternion.copy(h.turn); g.scale.setScalar(1); } });
    if (was < 1 && this.grip >= 1 && !quick && this.at[0]) this.landed(this.at[0].at, each ? 0.4 : 0.9);
    this.bar.tick(dt);
  }
}

const BLUE = new MeshPhysicalMaterial({ color: '#2f74ea', roughness: 0.35, transparent: true, opacity: 0.55, depthWrite: false, side: DoubleSide });
/** A see-through blue copy of the weight, for the body that shows the right way. */
export function blueprint(source: Pick<Weight, 'kind' | 'group' | 'bar'>): Group {
  const g = new Group();
  const copies = paired(source.kind) ? source.group.children.filter(c => c !== source.bar.group).map(c => c.clone(true)) : [source.bar.copy()];
  for (const k of copies) { k.position.set(0, 0, 0); k.quaternion.identity(); k.visible = true; k.traverse(o => { if (o instanceof Mesh) { o.material = o.material instanceof MeshBasicMaterial ? o.material : BLUE; o.castShadow = o.receiveShadow = false; o.renderOrder = 3; } }); g.add(k); }
  return g;
}

type Act = { kind: 'perform'; exercise: ExerciseId; depth?: number; load: Load; t: number; /** Stopped this far into a rep. */ at?: number; /** Standing like this instead. */ like?: Points } | { kind: 'mirror'; mirror: Mirror; exercise: ExerciseId | null; load: Load } | { kind: 'replay'; moments: Moment[]; exercise: ExerciseId; load: Load; at: number; playing: boolean };

export class Show {
  readonly stage: Stage;
  private hero!: Athlete; private ghost: Athlete | null = null; private sk!: Skeleton; private ghostSk!: Skeleton;
  readonly weight = new Weight(); private blue = new Group(); private dots = new Marks(); private trail = new Trail();
  private scene: Scene | null = null; private guided: { key: string; at: Posture; held: Held[] } | null = null;
  private act: Act = { kind: 'perform', exercise: 'squat', load: { how: 'none', kg: 0 }, t: 0 };
  private now: Posture | null = null;
  /** The athlete's skin, which the weight stays outside of. */
  private skin!: Surface;
  /** Where on the bar your hands are. It's learned while you get ready and kept for the whole set. */
  private grip: { seen: number[]; wide: number | null } = { seen: [], wide: null };
  /** The correction being shown, how far the blue body has stepped out, and which way. */
  private fix: Fix | null = null; private beside: Beside | null = null; private out = 0; private ghostAt: Posture | null = null; private ghostGoal: Posture | null = null; private from: Posture | null = null;
  private red = 0; private marks: BoneName[] = [];
  private spin = 0; private tiltBy = 0; private base: Partial<View> = {}; private angle: Angle = 'mirror'; private squeeze = 0;
  /** Holds the athlete at the bottom while you drag the depth slider. */
  private dwell = 0;
  /** Runs the opening, once a picture. Returns false when it's done. */
  script: ((dt: number) => boolean) | null = null;
  /** Seconds the athlete waits, standing, before the first rep. */
  wait = 0;
  /** The scrubber follows the replay through this. */
  onReplay: (at: number) => void = () => {};
  /** How quickly the athlete glides from one posture to the next. */
  private glide = 11;
  /** The page moves the athlete and the view itself, and smoothly already. So after a soft start they go right along. `body` when he has to take it slower. */
  keepUp(dt: number, body = 70) { const k = near(6, dt); this.glide += (body - this.glide) * k; this.stage.glide += (70 - this.stage.glide) * k; }
  /** From now on they glide by themselves again. */
  letGo() { this.glide = 11; this.stage.glide = 3.4; }
  /** Nobody on the platform, only the bar. */
  empty = false;
  private gone = false; private still = false;

  static async make(canvas: HTMLCanvasElement, build: Build, calm: boolean, quality?: Quality, sharp?: boolean, room: Room = 'hall'): Promise<Show> {
    // One thing a frame, so the page can scroll meanwhile.
    await frame(); const stage = new Stage(canvas, quality, sharp, calm); await frame(); stage.resize(canvas.clientWidth || innerWidth, canvas.clientHeight || innerHeight); await frame(); const show = new Show(stage); show.still = calm; await frame(); show.weight.set({ how: 'back', kg: 100 }, true); // a bare bar would leave the plates' shaders for the middle of the first drawing
    await Promise.all([show.cast(build, show.stage.prepare(room)), show.stage.prepare(room)]); show.stage.enter(room, true); await show.stage.warm();
    return show;
  }
  private constructor(stage: Stage) {
    this.stage = stage; stage.floor.add(this.weight.group, this.blue, this.dots.group, this.trail.group);
    this.weight.landed = (at, wide) => stage.puff(at, wide);
  }

  /** Less motion, for people who ask for it. They can change their mind while the page is open. */
  get calm() { return this.still; }
  set calm(on: boolean) { this.still = this.stage.calm = on; }

  private asked: Build | null = null;
  /** Changes who's on stage, once the stage is ready for them. Whoever was asked for last comes. */
  async cast(build: Build, ready?: Promise<void>) {
    this.asked = build; if (this.hero?.build === build) return;
    const next = await Athlete.make({ build, small: this.stage.quality === 'low' }); await (ready ?? this.stage.warm()); // their pictures go to the graphics card while the one before still stands there
    if (this.asked !== build || this.hero?.build === build) return;
    if (this.hero) this.stage.floor.remove(this.hero.group);
    if (this.ghost) { this.stage.floor.remove(this.ghost.group); this.ghost = null; } this.guided = null; this.loading = null;
    this.hero = next; this.skin = next.body(); this.sk = new Skeleton(build); this.ghostSk = new Skeleton(build); this.now = null;
    this.stage.floor.add(next.group);
  }

  /* What's happening on stage */

  room(room: Room, quick = this.calm) { this.stage.enter(room, quick); }
  /** The athlete does this exercise over and over. */
  perform(exercise: ExerciseId, load: Load, depth?: number) {
    const same = this.act.kind === 'perform' && this.act.exercise === exercise; this.grip = { seen: [], wide: null };
    this.scene = null; this.act = { kind: 'perform', exercise, depth, load, t: same ? (this.act as { t: number }).t : 0 };
    this.weight.set(load, this.calm); this.lies = LYING.has(exercise) ? middle([0, 0.5, 1].map(k => this.act_(exercise, k, depth, load.how))) : null; this.correct(null);
  }
  /** Stops the athlete this far into a rep, from 0 to 1. Null lets them go on by themselves. */
  hold(k: number | null) { if (this.act.kind === 'perform') this.act.at = k ?? undefined; }
  /** Hands the rep to someone else, moment by moment. Null takes it back. */
  direct(to: Scene | null) {
    if (this.act.kind !== 'perform') return;
    if (!to && this.scene) { this.blue.visible = false; this.blue.clear(); this.guided = null; if (this.ghost) this.ghost.show = 0; }
    this.scene = to; this.act.at = to?.k; if (to) this.marks = SHOW.shallow.marks;
  }
  /** The athlete stands the way these points do, with that much on the bar, until they get an exercise again. */
  stand(like: Points, kg: number) {
    const a = this.act; if (a.kind !== 'perform') return; a.like = like;
    if (kg !== a.load.kg) { a.load = { ...a.load, kg }; this.weight.set(a.load, this.calm); }
  }
  /** Whether the athlete stands like that now. */
  get posed() { return this.act.kind === 'perform' && !!this.act.like; }
  /** Where the joints on the athlete's right are, for lines drawn over them: as they stand now, or as they would like these points. All the weight is over a
   *  spot `along` the feet, from the heels at 0 to the toes at 1. */
  joints(along: number, like?: Points): Joints | null {
    const p = like ? this.level(like) : this.now; if (!p) return null;
    const { at } = p, middle = (a: Vector3, b: Vector3) => a.clone().add(b).multiplyScalar(0.5), hips = middle(at['thigh.L'], at['thigh.R']), spots = (['L', 'R'] as const).map(s => { const [heel, , tip] = this.sk.under(p, s); return heel.lerp(tip, along); });
    return { ankle: at['foot.R'], knee: at['shin.R'], hip: at['thigh.R'], low: hips.clone().lerp(at.neck, LOW.up), neck: at.neck, bar: this.held[0]?.at ?? at.neck, under: middle(spots[0], spots[1]).setX(hips.x) };
  }
  /** How far down the page the hip and the knee are, from 0 at the top to 1, and how many metres the hip still has to go. A squat is deep enough once the hip is under the knee. */
  get levels(): Levels | null {
    const p = this.now, cam = this.stage.camera; if (!p) return null;
    const between = (a: BoneName, b: BoneName) => p.at[a].clone().add(p.at[b]).multiplyScalar(0.5), hip = between('thigh.L', 'thigh.R'), knee = between('shin.L', 'shin.R'), left = hip.y - knee.y, down = (v: Vector3) => (1 - v.project(cam).y) / 2;
    return { hip: down(hip), knee: down(knee), left };
  }
  /** Sinks to the bottom and waits there a moment, so you can see how deep that is. */
  linger() { this.dwell = 1.4; }
  copy(mirror: Mirror, exercise: ExerciseId | null, load: Load) { this.steady.reset(); this.grip = { seen: [], wide: null }; if (this.act.kind === 'replay') this.correct(null); this.act = { kind: 'mirror', mirror, exercise, load }; this.lies = null; this.weight.set(load, this.calm); }
  /** Plays one rep slowly, over and over. With `fix`, the blue body does it right alongside. With `beside`, it does that other rep. */
  replay(moments: Moment[], exercise: ExerciseId, load: Load, fix: Fix | null, beside: Beside | null = null) {
    this.act = { kind: 'replay', moments, exercise, load, at: 0, playing: !this.calm }; this.weight.set(load, this.calm); this.lies = LYING.has(exercise) ? middle(moments.map(m => m.p)) : null; this.fix = null; this.correct(fix, false);
    if (beside && !fix) { this.beside = { ...beside, turn: facing(moments[0].p) - facing(beside.moments[0].p) }; this.partner(); }
    this.tracing = load.how === 'none' ? null : { mine: [], aim: [], at: 0 };
  }
  /** Has the athlete do a whole set for a video, alone and without lines in the air. Somebody else moves it along with `scrub`. */
  film(moments: Moment[], exercise: ExerciseId, load: Load) { this.replay(moments, exercise, load, null); this.tracing = null; this.play(false); }
  /** Moves the replay to a point from 0 to 1 and stops it there. */
  scrub(at: number) { if (this.act.kind === 'replay') { this.act.at = clamp(at, 0, 1); this.act.playing = false; } }
  play(on: boolean) { if (this.act.kind === 'replay') this.act.playing = on; }
  get playing() { return this.act.kind === 'replay' && this.act.playing; }

  /** Marks what's wrong in red and brings out the blue body. Null puts it away. */
  correct(fix: Fix | null, swing = true) {
    this.beside = this.tracing = null; this.trail.clear(); if (fix) { this.marks = SHOW[fix.fault].marks; this.partner(!this.fix); }
    this.fix = fix;
    if (swing) this.look(fix ? SHOW[fix.fault].view : 'mirror');
  }
  /** Gets the blue body and its weight ready. A new one starts in the athlete's place and steps out from there. */
  private partner(fresh = true) { void this.summon().catch(e => { console.warn('blue body:', e); }); this.blue.clear(); this.blue.add(blueprint(this.weight)); if (fresh) { this.ghostAt = null; this.out = 0; } }
  /** How the two bodies share the picture: metres apart, and how the view makes room for both. */
  pair = { apart: 0.98, aside: -0.1, far: 1.16, up: 0 };
  private loading: Promise<void> | null = null;
  private summon(): Promise<void> {
    const { build } = this.hero;
    return (this.loading ??= Athlete.make({ build, ghost: true }).then(g => { if (this.hero.build !== build) return; this.ghost = g; g.show = 0; this.stage.floor.add(g.group); }).catch(e => { this.loading = null; throw e; }));
  }
  /** Everything the blue body needs, ready before it's first shown. */
  async prepare() {
    const first = !this.ghost; await this.summon(); if (this.scene) this.guide(0, true);
    if (!this.blue.children.length) { this.blue.visible = false; this.blue.add(blueprint(this.weight)); }
    if (first) await this.stage.warm();
  }

  /* Where you see it from */

  /** Where a body that's lying down has its middle, because its feet or its hips may be anywhere. Standing ones are over the middle of the stage. */
  private lies: { x: number; z: number } | null = null;
  /** The usual view for this screen. */
  view(base: Partial<View>, quick = false) { this.base = base; this.spin = this.tiltBy = 0; this.aim(quick || this.calm); }
  /** Follows somebody else's view from moment to moment. Turning by hand still works, and wears off by `fade`. */
  follow(base: Partial<View>, fade: number) { this.base = base; this.spin *= 1 - fade; this.tiltBy *= 1 - fade; this.aim(false); }
  look(angle: Angle) { this.angle = angle; this.spin = this.tiltBy = 0; this.aim(this.calm); }
  /** Turned by hand. */
  orbit(dx: number, dy: number) { this.spin += dx * 0.35; this.tiltBy = clamp(this.tiltBy + dy * 0.2, -6, 55); this.aim(false); }
  /** With no legs to show, the view moves in on the rest of you. */
  private near: { at: number; flat: boolean } | null = null;
  private closer(to: { at: number; flat: boolean } | null) {
    if (!!to === !!this.near && (!to || Math.abs(to.at - this.near!.at) < 0.2 && to.flat === this.near!.flat)) return;
    this.near = to; this.aim(this.calm);
  }
  private aim(quick: boolean) {
    const v: View = { turn: 0, rise: 6, far: 5.6, look: 0.95, aside: 0, up: 0, x: 0, z: 0, ...this.base, ...this.lies };
    if (this.near) { const { at, flat } = this.near; v.far *= flat ? 0.75 : 0.6; v.look = flat ? at : at + 0.12; v.up *= 0.4; }
    if (this.angle !== 'mirror') {
      const facing = this.facing, options = this.angle === 'side' ? [facing + 84, facing - 84] : [facing + 6];
      // Of the two sides, take the one closer to where the camera already is.
      v.turn = options.sort((a, b) => Math.abs(wrap(a - v.turn)) - Math.abs(wrap(b - v.turn)))[0]; if (this.angle === 'top') { v.rise = 62; v.far *= 1.08; }
    }
    if (this.fix || this.beside) { v.far *= this.pair.far; v.aside += this.pair.aside; v.up += this.pair.up; }
    this.stage.see({ ...v, turn: v.turn - this.spin, rise: clamp(v.rise + this.tiltBy, 1, 80) }, quick);
  }
  /** Which way the body is turned, in degrees. In a replay that's the body in the film: the one on stage may still be getting there. */
  private get facing(): number { const p = this.act.kind === 'replay' ? this.act.moments[0].p : this.now; return p ? facing(p) : 0; }

  resize(w: number, h: number) { this.stage.resize(w, h); }
  stop() { this.gone = true; }

  /* Every frame */

  tick(dt: number, took = dt, quick = false) {
    if (this.gone || !this.sk) return;
    if (this.empty) { this.vacate(dt); this.stage.draw(dt, took, quick); return; }
    const goal = this.goal(dt);
    if (goal) {
      // Everything glides from one posture to the next, so a new exercise or a cut never jumps.
      if (!this.now || this.calm && this.act.kind === 'perform') this.now = copyPosture(goal);
      else {
        const k = this.act.kind === 'mirror' ? near(40, dt) : near(this.act.kind === 'replay' ? 26 : this.glide, dt), p = this.now, sk = this.body;
        for (const b of Object.keys(goal.turn) as BoneName[]) { p.turn[b].slerp(goal.turn[b], k); p.stretch[b] += (goal.stretch[b] - p.stretch[b]) * k; }
        const hips = p.at.hips.clone().lerp(goal.at.hips, k);
        sk.place(p.at, p.turn, p.stretch, sk.shape, hips);
        if (this.act.kind === 'perform') { p.at.hips.y -= Math.min(0, sk.lowest(p)); sk.place(p.at, p.turn, p.stretch, sk.shape, p.at.hips.clone()); }
      }
      this.dress(dt, copyPosture(this.now));
    }
    if (this.script && !this.script(dt)) this.script = null;
    this.stage.draw(dt, took, quick);
  }
  /** The bar lies on the platform, waiting for somebody. */
  private vacate(dt: number) {
    const { bar, size } = this.weight, tall = rimOf(size), z = 0.12; bar.tick(dt); bar.group.visible = true; bar.group.position.set(0, tall, z); bar.group.quaternion.identity(); bar.group.scale.setScalar(1);
    this.hero.group.visible = this.blue.visible = this.dots.group.visible = this.trail.group.visible = false; if (this.ghost) this.ghost.show = 0;
    this.stage.ground([-0.78, 0.78].map(x => [new Vector3(x, 0.03, z), 0.12]));
  }
  /** The skeleton with the proportions of whoever is on stage now. */
  private get body(): Skeleton { return this.act.kind === 'mirror' ? this.act.mirror.sk : this.sk; }

  private goal(dt: number): Posture | null {
    const a = this.act;
    if (a.kind === 'mirror') return a.mirror.step(dt) ?? this.now;
    if (a.kind === 'replay') {
      const m = a.moments; if (a.playing) { a.at += (dt * 0.4) / Math.max(0.1, m[m.length - 1].t - m[0].t); if (a.at > 1.18) a.at = -0.12; this.onReplay(clamp(a.at, 0, 1)); }
      this.trace(); this.trail.reach(a.at); return during(m, a.at);
    }
    if (a.like) return this.level(a.like);
    const down = 1.5, up = 1.15, pause = 0.9, all = down + up + pause;
    if (this.wait > 0) { this.wait -= dt; a.t = 0; }
    if (this.dwell > 0) { this.dwell -= dt; a.t += (down - (a.t % all)) * near(9, dt); } else a.t += dt;
    const t = a.t % all, k = a.at ?? (EXERCISES[a.exercise].timed ? 0 : this.calm ? 0.55 : t < down ? smooth(t / down) : t < down + up ? 1 - smooth((t - down) / up) : 0);
    return this.act_(a.exercise, k, a.depth ?? (a.exercise === 'deadlift' ? this.pull(a.load) : undefined), a.load.how);
  }

  /** The drawn athlete, `k` of the way into a rep. */
  private act_(ex: ExerciseId, k: number, depth: number | undefined, how: Hold): Posture {
    const pts = pose(partway(ex, k, { peak: depth ?? DEEP[ex] ?? PEAK[ex], from: FLAT[ex] })).map(p => new Vector3(...p));
    if (ex === 'squat' && how === 'none') for (const s of [0, 1]) { // no bar to hold, so the arms reach forward for balance
      const side = s ? -1 : 1, a = 0.16 + 1.36 * smooth(k * 1.6), dir = new Vector3(side * 0.1, -Math.cos(a), Math.sin(a)).normalize(), sh = pts[11 + s];
      pts[13 + s] = sh.clone().addScaledVector(dir, 0.28).add(new Vector3(side * 0.02, 0, -0.01)); pts[15 + s] = pts[13 + s].clone().addScaledVector(dir, 0.25);
      for (const h of [17, 19, 21]) pts[h + s] = pts[15 + s].clone().addScaledVector(dir, 0.08).add(new Vector3(side * (h === 17 ? 0.03 : -0.03), 0, 0));
    }
    if (ex === 'squat' && paired(how)) for (const s of [0, 1]) { // the dumbbells hang beside you
      const side = s ? -1 : 1; pts[13 + s] = pts[11 + s].clone().add(new Vector3(side * 0.05, -0.285, -0.02)); pts[15 + s] = pts[13 + s].clone().add(new Vector3(side * 0.01, -0.255, 0.05));
      for (const h of [17, 19, 21]) pts[h + s] = pts[15 + s].clone().add(new Vector3(0, -0.07, h === 17 ? -0.03 : 0.03));
    }
    return this.level(pts, ex);
  }
  /** The athlete like these points, on the floor and in the middle of the platform. */
  private level(pts: Points, ex: ExerciseId = 'squat'): Posture {
    const p = this.sk.solve(pts);
    p.at.hips.y -= this.sk.lowest(p); this.sk.place(p.at, p.turn, p.stretch, this.sk.shape, p.at.hips.clone());
    if (LYING.has(ex)) this.sk.lie(p); else if (ex === 'lunge') this.sk.settle(p);
    const mid = LYING.has(ex) ? this.along(p) : p.at['foot.L'].clone().add(p.at['foot.R']).multiplyScalar(0.5);
    p.at.hips.x -= mid.x; p.at.hips.z -= mid.z; this.sk.place(p.at, p.turn, p.stretch, this.sk.shape, p.at.hips.clone());
    return p;
  }
  private pulls = new Map<string, number>();
  /** How far down to go for the plates to touch the floor. */
  private pull({ how, kg }: Load): number {
    const floor = paired(how) ? sizeOf(kg).size : rimOf(kg), key = `${this.hero.build} ${how} ${floor}`; if (this.pulls.has(key)) return this.pulls.get(key)!;
    let low = 58, high = 110;
    for (let i = 0; i < 9; i++) { const mid = (low + high) / 2, p = this.act_('deadlift', 1, mid, how), h = hold(this.sk, p, how, { ...this.around(0, p, this.sk), floor: 0 })[0].at.y; if (h > floor) high = mid; else low = mid; }
    this.pulls.set(key, high); return high;
  }
  /** The middle of a body that's lying down. It doesn't depend on the rep, so the body stays put. */
  private along(p: Posture): Vector3 { const feet = p.at['foot.L'].clone().add(p.at['foot.R']).multiplyScalar(0.5), head = feet.z > p.at.hips.z ? -1 : 1; return feet.add(new Vector3(0, 0, head * 0.62)); }

  /** Where the weight goes in a replay, worked out a few moments a frame, until the lines can be drawn. */
  private tracing: { mine: Held[][]; aim: Held[][]; at: number } | null = null;
  private trace() {
    const a = this.act, job = this.tracing; if (!job || a.kind !== 'replay' || !this.now) return; const until = performance.now() + 3;
    do {
      const at = job.at++ / MOMENTS, p = during(a.moments, at), goal = this.aimed(p, at);
      job.mine.push(hold(this.sk, p, a.load.how, { ...this.around(0, p, this.sk), close: false, bent: true })); if (goal) job.aim.push(hold(this.ghostSk, goal, a.load.how, this.around(0, goal, this.ghostSk)));
    } while (job.at <= MOMENTS && performance.now() < until);
    if (job.at > MOMENTS) { this.trail.draw(job.mine, job.aim, !paired(a.load.how)); this.tracing = null; }
  }
  /** Where the blue body should be next to this posture: the same with the mistake fixed, or the other rep at the same point. Its feet are where yours are. */
  private aimed(p: Posture, at: number, stands = p): Posture | null {
    const sk = this.ghostSk, { fix, beside } = this, ex = fix?.exercise ?? this.act.exercise ?? 'squat'; let goal: Posture; if (!fix && !beside) return null; Object.assign(sk.shape, this.body.shape);
    if (fix) { goal = sk.solve(right(this.body.points(p) as Points, fix.fault, { ex: EXERCISES[fix.exercise], rep: fix.rep, usual: fix.usual })); goal.at.hips.y -= sk.lowest(goal); sk.place(goal.at, goal.turn, goal.stretch, sk.shape, goal.at.hips.clone()); if (LYING.has(ex)) sk.lie(goal); }
    else goal = turnedBy(during(beside!.moments, together(clamp(at, 0, 1), beside!.mine, beside!.other)), beside!.turn ?? 0);
    const mid = (q: Posture) => q.at['foot.L'].clone().add(q.at['foot.R']).multiplyScalar(0.5); goal.at.hips.add(mid(stands).sub(mid(goal)).setY(0)); sk.place(goal.at, goal.turn, goal.stretch, sk.shape, goal.at.hips.clone()); return goal;
  }

  private lids = { next: 2, t: 9 };
  /** Everybody blinks every few seconds, now and then twice. */
  private blink(dt: number): number {
    const l = this.lids; l.t += dt;
    if ((l.next -= dt) <= 0) { l.t = 0; l.next = Math.random() < 0.15 ? 0.32 : 2.2 + Math.random() * 3.6; }
    return l.t < 0.07 ? l.t / 0.07 : Math.max(0, 1 - (l.t - 0.07) / 0.13);
  }

  private dress(dt: number, p: Posture) {
    const a = this.act, sk = this.body, load = a.load, wanted = load.how !== 'none' && (a.kind !== 'mirror' || this.ready(a.mirror, load.how));
    let held: Held[] = [];
    if (load.how !== 'none' && (wanted || this.weight.grip > 0)) {
      // The hands close on the weight as it arrives.
      const k = this.calm ? 1 : smooth((this.weight.grip - 0.45) / 0.5), loose = k < 1 ? copyPosture(p) : null;
      if (a.kind === 'mirror') this.steady.apply(sk, p, this.fits, dt);
      held = hold(sk, p, load.how, this.around(dt, p, sk));
      if (loose) { hold(sk, loose, 'none'); for (const b of Object.keys(p.turn) as BoneName[]) p.turn[b] = loose.turn[b].clone().slerp(p.turn[b], k); sk.place(p.at, p.turn, p.stretch, sk.shape, p.at.hips.clone()); for (const s of ['L', 'R'] as const) fingers(sk, p, s, 0.22 + 0.7 * k, 1 - k); }
    } else hold(sk, p, 'none', a.kind === 'mirror' ? { curl: a.mirror.curl } : {});
    this.weight.tick(dt, wanted, held, this.calm);
    this.held = held;
    this.hero.group.visible = true; this.hero.pose(p); this.hero.eyes = this.calm ? 0 : this.blink(dt);
    this.hero.legs = a.kind === 'mirror' ? a.mirror.legs : 1; if (this.ghost) this.ghost.legs = a.kind === 'mirror' ? a.mirror.legs : 1;
    this.closer(a.kind === 'mirror' && a.mirror.legs < 0.5 ? { at: p.at.chest.y, flat: Math.abs(new Vector3(0, 1, 0).applyQuaternion(p.turn.chest).y) < 0.6 } : null);

    const scene = a.kind === 'perform' ? this.scene : null; this.dots.size = 18 * this.stage.fine; this.dots.update(p, scene?.found ?? 0, scene?.clear, scene?.bare);
    this.red += ((scene ? scene.red : this.fix ? 1 : 0) - this.red) * near(7, dt);
    this.hero.marks = this.red > 0.02 ? this.marks.flatMap((b): Mark[] => { const spot = MARK[b.split('.')[0]] ?? { bone: b, size: 0.15 }, bone = (b.includes('.') ? `${spot.bone}.${b.split('.')[1]}` : spot.bone) as BoneName; return sk.rest[bone] ? [{ at: spot.off ? this.hero_(bone).clone().add(spot.off) : this.hero_(bone), size: spot.size * this.red }] : []; }) : [];
    if (scene) this.guide(scene.blue); else this.shadow(dt, p, held); this.trail.tick(dt, this.stage.camera.position, this.stage.fine, this.calm);

    const spots: [Vector3, number][] = (['foot.L', 'foot.R', 'toes.L', 'toes.R', 'hips', 'chest', 'hand.L', 'hand.R'] as BoneName[]).filter(b => p.at[b].y < (b === 'hips' || b === 'chest' ? 0.6 : 0.3)).sort((x, y) => p.at[x].y - p.at[y].y).slice(0, 5).map(b => [p.at[b].clone().setY(0.03), b === 'hips' || b === 'chest' ? 0.2 : b.startsWith('toes') ? 0.07 : 0.09]);
    this.stage.ground(this.risen > 0 ? spots : []);
  }
  private held: Held[] = [];
  /** Up to here, in metres over the floor, the athlete and the weight are there. `glow` is how bright the edge is. */
  rise(to: number, glow: number) { RISE.value = Math.min(to, 99); GLOW.value = glow; }
  get risen() { return RISE.value; }
  /** What the hands need to know about the weight and the body they carry it past. */
  private around(dt: number, p: Posture, sk: Skeleton): Around {
    const a = this.act, { how, kg } = a.load, own = (WIDE[a.exercise ?? 'row'] ?? 1.35) * sk.rest['upperArm.L'].x, g = this.grip, bar = how === 'over' || how === 'under';
    if (dt > 0 && bar && a.kind === 'mirror' && g.seen.length < 40) { g.seen.push(spread(p)); if (g.seen.length === 40) g.wide = [...g.seen].sort((x, y) => x - y)[20]; }
    return { skin: this.skin, wide: clamp(g.wide ?? own, own * 0.75, own * 1.4), floor: how === 'none' || how === 'back' ? 0 : paired(how) ? sizeOf(kg).size : rimOf(kg), ends: sizeOf(kg), close: a.exercise === 'deadlift' && how === 'over' && (a.kind === 'perform' || dt === 0), bent: a.kind !== 'perform' && dt > 0 };
  }
  private hero_(b: BoneName) { return this.sk.rest[b]; }

  /** The blue body waits at the bottom of the rep, in the athlete's own place, for them to sink into it. */
  private guide(show: number, ready = false) {
    const g = this.ghost, a = this.act; if (!g || a.kind !== 'perform') return;
    g.show = show; this.blue.visible = show > 0.02 && a.load.how !== 'none'; if (show < 0.02 && !ready) return;
    const key = `${this.hero.build} ${a.exercise} ${a.load.how} ${a.load.kg}`;
    if (this.guided?.key !== key) { const at = this.act_(a.exercise, 1, a.depth, a.load.how), held = hold(this.sk, at, a.load.how, this.around(0, at, this.sk)); this.guided = { key, at, held }; this.blue.clear(); this.blue.add(blueprint(this.weight)); }
    g.group.position.set(0, 0, 0); this.blue.position.set(0, 0, 0); g.pose(this.guided.at);
    const kids = this.blue.children[0]?.children ?? []; this.guided.held.forEach((h, i) => { kids[i]?.position.copy(h.at); kids[i]?.quaternion.copy(h.turn); });
  }
  /** The blue body: your own posture with only the mistake fixed, or your best rep. It steps out of yours and moves with you. */
  private shadow(dt: number, p: Posture, held: Held[]) {
    const g = this.ghost, sk = this.ghostSk, a = this.act, two = !!this.fix || !!this.beside;
    this.out += ((two && g ? 1 : 0) - this.out) * near(this.calm ? 60 : 3.6, dt);
    if (!g) { this.blue.visible = false; return; } // it's still on its way
    if (this.out < 0.02 && !two) { g.show = 0; this.blue.visible = false; return; }
    const source = a.kind === 'mirror' ? a.mirror.target : this.now;
    if (two && source && (a.kind !== 'mirror' || source !== this.from)) { this.from = source; this.ghostGoal = this.aimed(source, a.kind === 'replay' ? a.at : 0, p); }
    if (!this.ghostGoal) return;
    if (!this.ghostAt) this.ghostAt = copyPosture(p);
    const q = this.ghostAt, k = near(20, dt);
    for (const b of Object.keys(this.ghostGoal.turn) as BoneName[]) { q.turn[b].slerp(this.ghostGoal.turn[b], k); q.stretch[b] = this.ghostGoal.stretch[b]; }
    sk.place(q.at, q.turn, q.stretch, sk.shape, q.at.hips.clone().lerp(this.ghostGoal.at.hips, k));
    const shown = copyPosture(q), how = held.length ? a.load.how : 'none', mine = hold(sk, shown, how, this.around(0, shown, sk));
    // It steps out to the side as you see it. A body on the floor is too long for that, so it goes behind instead.
    const turn = (this.turned * Math.PI) / 180, flat = LYING.has(this.fix?.exercise ?? a.exercise ?? 'squat'), far = smooth(this.out) * (flat ? 0.8 : this.pair.apart), way = flat ? new Vector3(-Math.sin(turn), 0, -Math.cos(turn)) : new Vector3(Math.cos(turn), 0, -Math.sin(turn));
    g.group.position.copy(way.multiplyScalar(far)); g.show = smooth(this.out * 1.6); g.pose(shown);
    this.blue.visible = mine.length > 0 && this.weight.grip > 0.9 && this.out > 0.3; this.blue.position.copy(g.group.position);
    const kids = this.blue.children[0]?.children ?? []; mine.forEach((h, i) => { kids[i]?.position.copy(h.at); kids[i]?.quaternion.copy(h.turn); });
  }
  /** Where the camera is heading, in degrees around the body. */
  private get turned() { return this.stage.heading; }

  /** Whether your hands are where they'd be with the weight in them. */
  private fits = true; private steady = new Steady();
  private ready(m: Mirror, how: Hold): boolean {
    const w = m.frame?.world; if (!w) return false;
    const ok = this.fits = carries(w, how);
    this.squeeze = clamp(this.squeeze + (ok ? 0.04 : -0.025), 0, 1); return this.squeeze > (this.weight.grip > 0 ? 0.15 : 0.6);
  }

  /** The posture the camera saw, for keeping. */
  static moment(m: Mirror, t: number): Moment | null { return m.target ? { t, p: copyPosture(m.target) } : null; }
}
/** How far each hand is from the middle of the bar, in shoulder widths. */
const WIDE: Partial<Record<ExerciseId, number>> = { press: 1.8, curl: 1.1, deadlift: 1.35, row: 1.35 };
/** On stage the lifter goes a little further than a rep needs: the bar near the floor, the back flat on it. */
const DEEP: Partial<Record<ExerciseId, number>> = { squat: 78 }, FLAT: Partial<Record<ExerciseId, number>> = { situp: 89 };
const wrap = (d: number) => ((d % 360) + 540) % 360 - 180;
/** Where on the body each mark goes. */
const MARK: Record<string, { bone: string; size: number; off?: Vector3 }> = {
  shin: { bone: 'shin', size: 0.17 }, thigh: { bone: 'thigh', size: 0.2 }, foreArm: { bone: 'foreArm', size: 0.14 }, hand: { bone: 'hand', size: 0.13 }, foot: { bone: 'foot', size: 0.15 }, spine: { bone: 'spine', size: 0.2 }, chest: { bone: 'chest', size: 0.2 }, hips: { bone: 'hips', size: 0.22 },
};
