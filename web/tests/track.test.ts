import { Quaternion, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { EXERCISES, measure, type ExerciseId, type Measures } from '../src/engine/exercises';
import { toWorld } from '../src/engine/correct';
import { PEAK, film, perform, still, type ScriptedRep } from '../src/engine/figure';
import { angleAt, type Frame } from '../src/engine/geometry';
import { BONES, copyPosture, type Posture } from '../src/engine/skeleton';
import { Clean } from '../src/engine/clean';
import { Eyes } from '../src/engine/person';
import { Mirror } from '../src/engine/track';
import { VIEW } from './wrong';
import { squatClip } from './clip';

const FPS = 25;
const BODY = BONES.filter(b => !b.startsWith('finger'));
function noise(size: number) { let s = 7; return () => { s = (s * 48271) % 2147483647; return (s / 2147483647 - 0.5) * 2 * size; }; }
function* lift(ex: ExerciseId, n: number, yaw: number, size = 0.008): Generator<Frame> { const reps: ScriptedRep[] = Array.from({ length: n }, () => ({ peak: PEAK[ex], down: 1.2, up: 1 })), c = { yaw, width: 640, height: 720, noise: noise(size) }; for (let t = 0; t < 1.5 + n * 2.9; t += 1 / FPS) yield film(t, (t > 1.5 ? perform(ex, reps, t - 1.5) : null) ?? still(ex), c); }
/** Runs the athlete for real: camera frames in, a picture every 60th of a second out. */
function copy(frames: Iterable<Frame>) {
  const m = new Mirror(), clean = new Clean(), out: { want: Measures; got: Measures; feet: Vector3[]; low: number; hips: Vector3; turns: Quaternion[]; sure: { arms: number; legs: number } }[] = []; let last = 0;
  const sure = (f: Frame, l: number[], r: number[]) => Math.max(...[l, r].map(side => Math.min(...side.map(i => f.world[i].visibility))));
  for (const raw of frames) {
    const x = clean.apply(raw); m.update(x);
    for (let i = 0; i < 2; i++) m.step(1 / 50);
    if (raw.t - last > 0) last = raw.t;
    out.push({ want: measure(x.world), got: measure(toWorld(m.sk.points(m.target!)).map((p, i) => ({ ...p, visibility: x.world[i ? (i % 2 ? i + 1 : i - 1) : 0].visibility }))), feet: [m.shown!.at['foot.L'].clone(), m.shown!.at['foot.R'].clone()], low: m.sk.lowest(m.shown!), hips: m.shown!.at.hips.clone(), turns: BODY.map(b => m.shown!.turn[b]), sure: { arms: sure(raw, [11, 13, 15], [12, 14, 16]), legs: sure(raw, [23, 25, 27], [24, 26, 28]) } });
  }
  return { out, m, level: clean.level };
}
const usual = (v: number[]) => v.sort((a, b) => a - b)[Math.floor(v.length * 0.5)], worst = (v: number[]) => v.sort((a, b) => a - b)[Math.floor(v.length * 0.95)];

/** Somebody squats in front of the camera, with so many pictures a second. How many milliseconds is the athlete on screen behind, and how unevenly does he move? */
function behind(m: Mirror, rate: number) {
  const e = new Eyes(), reps: ScriptedRep[] = Array.from({ length: 4 }, () => ({ peak: 85, down: 1.2, up: 1 })), bend = (t: number) => film(t, (t > 0 ? perform('squat', reps, t) : null) ?? still('squat'), { yaw: 20, width: 640, height: 720 });
  const knee = (f: Frame) => angleAt(f.world[23], f.world[25], f.world[27]), his = ({ at }: Posture) => angleAt(at['thigh.R'], at['shin.R'], at['foot.R']), seen: [number, number][] = []; let now: Posture | null = null, next = -2;
  for (let i = -120; i < 480; i++) {
    const t = i / 60; if (t >= next - 1e-6) { next += 1 / rate; if (e.look(t, bend(t))) m.update(e.fresh!); }
    const p = m.step(1 / 60); if (!p) continue; if (now) m.sk.glide(now, p, 1 - Math.exp(-m.close[1] / 60)); else now = copyPosture(p); if (t > 0.5) seen.push([t, his(now)]);
  }
  let best = Infinity, late = 0; for (let ms = 0; ms < 200; ms++) { const off = seen.map(([t, a]) => a - knee(bend(t - ms / 1000))), mean = off.reduce((a, x) => a + x, 0) / off.length, left = off.reduce((a, x) => a + (x - mean) ** 2, 0); if (left < best) { best = left; late = ms; } }
  const v = seen.slice(1).map(([, a], i) => a - seen[i][1]), sum = (l: number[]) => l.reduce((a, x) => a + Math.abs(x), 0); return { late, uneven: sum(v.slice(1).map((x, i) => x - v[i])) / sum(v) };
}

describe('the athlete who copies you', () => {
  it('is no more than 0.08 s behind you, and 0.04 s behind a drawn person, who never shakes', () => {
    const you = behind(new Mirror(), 30), drawn = behind(new Mirror('man', true), 60);
    expect(you.late).toBeLessThanOrEqual(80); expect(you.uneven).toBeLessThan(0.2); expect(drawn.late).toBeLessThanOrEqual(40); expect(drawn.uneven).toBeLessThan(0.05);
  });
  it.each(Object.keys(EXERCISES) as ExerciseId[])('%s: joints within 5 degrees of the tracker', ex => {
    // The athlete's shoulders are wider than the drawn lifter's, which turns the line from hip to shoulder by a few degrees. In a bridge the hands rest on the floor.
    const most = { knee: 5, elbow: ex === 'bridge' ? 10 : 5, arm: 6.5, hip: 5, lean: 5 };
    const { out } = copy(lift(ex, 2, VIEW[EXERCISES[ex].stand])), use = out.slice(12);
    for (const k of ['knee', 'elbow', 'arm', 'hip', 'lean'] as const) expect(usual(use.map(o => Math.abs(o.got[k] - o.want[k]))), k).toBeLessThan(most[k]);
  });
  it('copies the real squat clip: within 5 degrees where the tracker is sure, feet planted, nothing jumps', () => {
    // It isn't sure of the arms here, holding a bar behind a rack, and its guesses flip several times a second. Copying those is no goal.
    const { out } = copy(squatClip()), use = out.slice(20), PART = { knee: 'legs', hip: 'legs', lean: 'legs', elbow: 'arms', arm: 'arms' } as const, checked: string[] = [];
    for (const k of ['knee', 'hip', 'lean', 'elbow', 'arm'] as const) {
      const off = use.filter(o => o.sure[PART[k]] > 0.9).map(o => Math.abs(o.got[k] - o.want[k])); if (off.length < 20) continue;
      checked.push(k); console.log(`real clip, ${k}: usual/worst degrees off ${usual(off).toFixed(1)}/${worst(off).toFixed(1)} in ${off.length} pictures`); expect(usual(off), k).toBeLessThan(5);
    }
    expect(checked).toEqual(expect.arrayContaining(['knee', 'hip', 'lean']));
    const slides = [0, 1].flatMap(s => use.slice(1).map((o, i) => Math.hypot(o.feet[s].x - use[i].feet[s].x, o.feet[s].z - use[i].feet[s].z)));
    console.log('feet move per frame, usual/worst mm:', (usual(slides) * 1000).toFixed(1), (worst(slides) * 1000).toFixed(1));
    expect(worst(slides)).toBeLessThan(0.008);
    expect(Math.max(...use.map(o => Math.abs(o.low)))).toBeLessThan(0.06);
    const jump = use.slice(1).flatMap((o, i) => o.turns.map((q, b) => ({ bone: BODY[b], at: i, by: q.angleTo(use[i].turns[b]) }))).sort((a, b) => b.by - a.by);
    console.log('biggest turns in one frame:', jump.slice(0, 6).map(j => `${j.bone}@${j.at} ${j.by.toFixed(2)}`).join(', '));
    expect(jump[0].by).toBeLessThan(1.1);
  });
  it('keeps the feet flat in a real squat, wherever it starts and however slow the machine is', () => {
    const all = [...squatClip()];
    for (const from of [0, 20, 40, 60, 80]) for (const every of [1, 3, 6]) {
      const m = new Mirror(), clean = new Clean(), tips: number[] = []; let last = 0;
      for (const raw of all.slice(from).filter((_, i) => i % every === 0)) {
        m.update(clean.apply(raw)); for (let i = 0; i < 4; i++) m.step(last ? (raw.t - last) / 4 : 0.02); last = raw.t;
        for (const s of ['L', 'R'] as const) { const slope = (r: Record<string, Vector3>) => Math.asin((r[`toes.${s}`].y - r[`foot.${s}`].y) / r[`toes.${s}`].distanceTo(r[`foot.${s}`])); tips.push(Math.abs(slope(m.shown!.at) - slope(m.sk.rest)) * 180 / Math.PI); }
      }
      expect(worst(tips.slice(12)), `starting at frame ${from}, every ${every}`).toBeLessThan(8);
    }
  });
  it('stands on its feet through a set of squats', () => {
    const { out } = copy(lift('squat', 4, 30)), use = out.slice(25), first = use[0].feet;
    for (const o of use) for (const s of [0, 1]) expect(Math.hypot(o.feet[s].x - first[s].x, o.feet[s].z - first[s].z)).toBeLessThan(0.035);
    expect(Math.max(...use.map(o => Math.abs(o.low)))).toBeLessThan(0.03);
  });
  it('moves like a reflection', () => {
    const c = { yaw: 0, width: 640, height: 720 }, f = film(0, still('squat'), c), m = new Mirror();
    f.world[15] = { ...f.world[11], y: f.world[11].y - 0.55 }; f.world[13] = { ...f.world[11], y: f.world[11].y - 0.29 }; // your left hand goes up
    m.update(f); expect(m.target!.at['hand.R'].y).toBeGreaterThan(m.target!.at['head'].y); expect(m.target!.at['hand.L'].y).toBeLessThan(m.target!.at['head'].y);
  });
  it('straightens a tipped camera', () => {
    const tip = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), 0.26), frames = function* () { for (const f of lift('squat', 3, 0, 0.005)) yield { ...f, world: f.world.map(p => { const v = new Vector3(p.x, -p.y, -p.z).applyQuaternion(tip); return { x: v.x, y: -v.y, z: -v.z, visibility: p.visibility }; }) }; };
    const { level, out } = copy(frames()), plain = copy(lift('squat', 3, 0, 0.005)).out;
    expect(level.tilt).toBeGreaterThan(11); expect(Math.max(...plain.map(o => o.want.lean)) - Math.max(...out.slice(30).map(o => o.want.lean))).toBeLessThan(5);
    expect(copy(lift('squat', 3, 40)).level.tilt).toBeLessThan(5);
  });
  it('never guesses legs it can\'t see', () => {
    // Everything below the hips is outside the picture, though the tracker says it's sure of it.
    const m = new Mirror(), low: number[] = [], bend: number[] = []; let t = 0;
    for (const f of lift('squat', 2, 0)) { t = f.t; const cut = Math.max(f.image[23].y, f.image[24].y) + 20; m.update({ ...f, size: [640, cut] }); m.step(1 / 25); if (t > 2) { low.push(m.target!.at.hips.y); bend.push(m.target!.turn['thigh.L'].angleTo(m.target!.turn['shin.L'])); } }
    expect(m.legs).toBe(0); expect(Math.max(...bend)).toBeLessThan(0.15); expect(Math.max(...low) - Math.min(...low)).toBeLessThan(0.05);
    for (const f of lift('squat', 1, 0)) { m.update({ ...f, t: f.t + t, size: [640, 720] }); m.step(1 / 25); }
    expect(m.legs).toBe(1);
  });
  it('stands and waits when nobody is there', () => {
    const m = new Mirror(); for (const f of lift('pushup', 1, 0)) { m.update(f); m.step(1 / 25); } m.idle(); for (let i = 0; i < 60; i++) m.step(1 / 25);
    expect(m.shown!.at.head.y - m.shown!.at.hips.y).toBeGreaterThan(0.5); expect(Math.abs(m.sk.lowest(m.shown!))).toBeLessThan(0.02);
  });
  it('keeps the legs when one hides the other', () => {
    const m = new Mirror(); for (const f of lift('squat', 1, 0)) { for (const i of [25, 27]) f.world[i].visibility = 0.1; m.update({ ...f, size: [640, 720] }); m.step(1 / 25); }
    expect(m.legs).toBe(1);
  });
  it('is quick enough for a phone', () => {
    const frames = [...lift('squat', 6, 40)], t0 = performance.now(); copy(frames); expect((performance.now() - t0) / frames.length).toBeLessThan(6);
  });
});
