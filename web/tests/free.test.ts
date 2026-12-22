import { describe, expect, it } from 'vitest';
import { EXERCISES, type ExerciseId } from '../src/engine/exercises';
import { PEAK, bend, film, perform, pose, shoot, still, type P, type ScriptedRep } from '../src/engine/figure';
import { FreeCounter, type FreeEvent } from '../src/engine/free';
import { Clean } from '../src/engine/clean';
import type { Frame } from '../src/engine/geometry';
import { stray } from '../eval/stray';
import { squatClip } from './clip';

const FPS = 25;
function noise(size = 0.012, seed = 7) { let s = seed; return () => { s = (s * 48271) % 2147483647; return (s / 2147483647 - 0.5) * 2 * size; }; }
const cam = (yaw: number, seed = 7) => ({ yaw, width: 640, height: 720, noise: noise(0.012, seed) });
function watch(frames: Iterable<Frame>) { const c = new FreeCounter(), f = new Clean(), log: (FreeEvent & { t: number })[] = []; for (const x of frames) for (const e of c.update(f.apply(x))) log.push({ t: x.t, ...e }); return { count: c.count, shown: c.count + c.maybe, log }; }
function* act(exercise: ExerciseId, reps: ScriptedRep[], yaw: number, lead = 2, tail = 3): Generator<Frame> {
  const long = reps.reduce((s, r) => s + r.down + r.up + (r.pause ?? 0) + 0.6, 0) + tail, c = cam(yaw);
  for (let t = 0; t < lead + long; t += 1 / FPS) yield film(t, (t > lead ? perform(exercise, reps, t - lead) : null) ?? still(exercise), c);
}
const reps = (ex: ExerciseId, n: number, how: Partial<ScriptedRep> = {}): ScriptedRep[] => Array.from({ length: n }, (_, i) => ({ peak: PEAK[ex], down: 1.1 + 0.15 * Math.sin(i * 2), up: 0.9 + 0.1 * Math.cos(i * 3), ...how }));
const COUNTED = (Object.keys(EXERCISES) as ExerciseId[]).filter(e => !EXERCISES[e].timed);

/** Movements the app has never been told about. */
const base = pose(still('squat')), up = (k: number) => (1 - Math.cos(2 * Math.PI * k)) / 2;
const arms = (l: P, r: P, from = base): P[] => { const p = from.map(v => [...v] as P); for (const [s, h] of [l, r].entries()) { p[15 + s] = h; p[13 + s] = bend(p[11 + s], h, 0.29, 0.26, [s ? -1 : 1, -0.4, 0]); for (const i of [17, 19, 21]) p[i + s] = h; } return p; };
const NEW: Record<string, { beat: number; at: (k: number) => P[] }> = {
  'chest opener': { beat: 2, at: k => arms([0.15 + 0.5 * up(k), 1.35, 0.5 - 0.45 * up(k)], [-0.15 - 0.5 * up(k), 1.35, 0.5 - 0.45 * up(k)]) },
  'arm circles': { beat: 1.6, at: k => { const a = 2 * Math.PI * k, y = 1.4 + 0.45 * Math.sin(a), z = 0.45 * Math.cos(a) * 0.8; return arms([0.32, y, z], [-0.32, y, z]); } },
  'side bend': { beat: 2.6, at: k => { const p = base.map(v => [...v] as P), a = 0.6 * up(k), y0 = base[23][1]; for (let i = 0; i < 23; i++) p[i] = [base[i][0] * Math.cos(a) + (base[i][1] - y0) * Math.sin(a), y0 + (base[i][1] - y0) * Math.cos(a) - base[i][0] * Math.sin(a), base[i][2]]; return p; } },
  'standing knee raise': { beat: 1.8, at: k => { const p = base.map(v => [...v] as P), f: P = [base[27][0], 0.09 + 0.5 * up(k), 0.25 * up(k)]; p[27] = f; p[25] = bend(p[23], f, 0.42, 0.43, [0, 0, 1]); p[29] = p[31] = [f[0], f[1] - 0.06, f[2] + 0.1]; return p; } },
};

describe('free counting', () => {
  it.each(COUNTED)('counts %s exactly without being told what it is', ex => {
    for (const yaw of [15, 60, 90]) for (const n of [2, 9]) expect(watch(act(ex, reps(ex, n), yaw)).shown, `${ex} from ${yaw}, ${n} reps`).toBe(n);
  });
  it.each(Object.keys(NEW))('learns %s, which it has never seen', name => {
    const { beat, at } = NEW[name], n = 8, c = cam(25), frames = function* () { for (let t = 0; t < 2 + n * beat + 2; t += 1 / FPS) yield shoot(t, at(Math.min(n, Math.max(0, (t - 2) / beat)) % 1), c); };
    expect(watch(frames()).count).toBe(n);
  });
  it('is sure by the third rep and includes the first two', () => {
    const { log } = watch(act('squat', reps('squat', 6), 40)), learned = log.find(e => e.type === 'learned')!;
    expect(log[0].type).toBe('maybe');
    expect(learned.type === 'learned' && learned.reps.length).toBe(3);
    expect(learned.t).toBeLessThan(2 + 3 * 2.3 + 0.5);
    expect(log.filter(e => e.type === 'rep')).toHaveLength(3);
  });
  it('counts slow, fast and shallow reps of the same movement', () => {
    const mixed = [...reps('squat', 3), ...reps('squat', 3, { down: 2.4, up: 1.8 }), ...reps('squat', 3, { down: 0.6, up: 0.5 }), ...reps('squat', 2, { peak: 112 })];
    expect(watch(act('squat', mixed, 40)).count).toBe(11);
  });
  it('carries on when you rest, and notices when you change to something else', () => {
    const c = cam(40), a = reps('squat', 5), b = reps('press', 5), frames = function* () { for (let t = 0; t < 45; t += 1 / FPS) yield film(t, perform('squat', a, t - 2) ?? (t > 25 ? (perform('press', b, t - 27) ?? still('press')) : still('squat')), c); };
    expect(watch(frames()).count).toBe(10);
  });
  it.each([11, 23, 47, 81, 99, 1234])('counts nothing in a minute and a half of not exercising (%i)', seed => {
    const c = cam(0, seed), frames = function* () { for (const s of stray(90, FPS, seed)) yield shoot(s.t, s.pts, c); }, { log } = watch(frames());
    expect(log.filter(e => e.type === 'rep' || e.type === 'learned').map(e => `${e.t.toFixed(0)}s ${e.type}`)).toEqual([]);
  });
  it('counts the squats in a real phone clip', () => {
    const { count, log } = watch(squatClip());
    expect(count).toBe(9); // eight whole ones, and a ninth that the clip cuts off just before standing
    expect(log.filter(e => e.type === 'rep').at(-1)!.t).toBeGreaterThan(17);
  });
  it('is quick enough for a phone', () => {
    const frames = [...act('squat', reps('squat', 30), 40)], t0 = performance.now(); watch(frames);
    expect((performance.now() - t0) / frames.length).toBeLessThan(2);
  });
});
