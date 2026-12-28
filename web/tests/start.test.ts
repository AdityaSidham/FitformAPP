// Real people walk into place, stand too close, lose a joint for a moment and don't all bend the same way.
import { describe, expect, it } from 'vitest';
import type { Need } from '../src/engine/advice';
import { EXERCISES, type ExerciseId } from '../src/engine/exercises';
import { PEAK, film, perform, pose, shoot, still, type P, type ScriptedRep } from '../src/engine/figure';
import type { Frame } from '../src/engine/geometry';
import { RepCounter } from '../src/engine/reps';
import { Session, type SessionEvent } from '../src/engine/session';
import { stray } from '../eval/stray';

const FPS = 25, noise = (() => { let s = 7; return () => { s = (s * 48271) % 2147483647; return (s / 2147483647 - 0.5) * 0.02; }; })();
const cam = (yaw = 40) => ({ yaw, width: 640, height: 720, noise });
const reps = (ex: ExerciseId, n: number, how: Partial<ScriptedRep> = {}): ScriptedRep[] => Array.from({ length: n }, () => ({ peak: PEAK[ex], down: 1.1, up: 0.9, ...how }));
function watch(ex: ExerciseId, at: (t: number) => Frame | null, seconds: number, why: (t: number) => Need | null = () => null) {
  const s = new Session([{ exercise: ex, sets: 1, reps: 30, rest: 5 }]), log: SessionEvent[] = [];
  for (let t = 0; t < seconds; t += 1 / FPS) log.push(...s.tick(t, at(t), why(t)));
  return { s, log, said: log.flatMap(e => (e.type === 'say' ? [e.line] : [])), views: log.flatMap(e => (e.type === 'view' ? [e.needs] : [])) };
}
/** Everyone's body moved by `by` metres. */
const shift = (p: P[], by: P) => p.map(v => [v[0] + by[0], v[1] + by[1], v[2] + by[2]] as P);

describe('starting', () => {
  it('never counts walking into place and bending down to put something on the floor', () => {
    const walk = [...stray(9, FPS, 17)], bent = (t: number) => ({ ...still('squat'), angle: 170 - 75 * Math.sin(Math.PI * Math.min(1, t / 1.6)) });
    const { s } = watch('squat', t => { const w = walk[Math.floor(t * FPS)]; return t < 8.5 && w ? shoot(t, w.pts, cam(0)) : t < 11 ? film(t, bent(Math.max(0, t - 9)), cam(0)) : t > 13 ? film(t, perform('squat', reps('squat', 4), t - 13) ?? still('squat'), cam(0)) : film(t, still('squat'), cam(0)); }, 24);
    expect(s.reps).toBe(4);
  });
  it('lets you in after two good reps if you never stood still', () => {
    const { s, said } = watch('squat', t => film(t, perform('squat', reps('squat', 6, { down: 0.8, up: 0.7, pause: 0.1 }), t) ?? still('squat'), cam()), 16);
    expect(said).not.toContain('ready'); expect(s.reps).toBe(6);
    expect(said.filter(l => l.startsWith('count.'))).toEqual([2, 3, 4, 5, 6].map(n => `count.${n}`));
  });
  it('says which part is missing, and which way to go', () => {
    const hide = (...joints: number[]) => (t: number) => { const f = film(t, still('squat'), cam()); for (const j of joints) f.world[j].visibility = 0.1; return f; };
    expect(watch('squat', hide(27, 28), 3).views.at(-1)).toBe('feet');
    expect(watch('squat', hide(25, 26, 27, 28), 3).views.at(-1)).toBe('knees');
    expect(watch('curl', hide(15, 16), 3).views.at(-1)).toBe('arms');
    expect(watch('squat', () => null, 3).views.at(-1)).toBe('nobody');
    const off = (dir: number) => (t: number) => { const f = hide(27, 28, dir < 0 ? 12 : 11)(t); return { ...f, size: [640, 720] as [number, number], image: f.image.map(p => ({ ...p, x: p.x + dir * 290 })) }; };
    // The picture isn't mirrored, so its left side is on your right.
    expect(watch('squat', off(-1), 3).views.at(-1)).toBe('left'); expect(watch('squat', off(1), 3).views.at(-1)).toBe('right');
  });
  it('says what keeps it from being sure of you, on screen and out loud', () => {
    const { views, said, s } = watch('squat', () => null, 12, () => 'dark'); expect(views).toEqual(['dark']); expect(said).toContain('frame.dark'); expect(said).not.toContain('frame.nobody'); expect(s.phase).toBe('framing');
  });
  it('says out loud what is wrong most of the time, not what one picture looked like', () => {
    // One picture in eight says something else, and so does the very one that comes when it's time to speak.
    const { views, said } = watch('squat', () => null, 30, t => ((Math.round(t * FPS) + 4) % 8 ? 'nobody' : 'unsure')); expect(views).toEqual(['nobody']); expect(new Set(said.filter(l => l.startsWith('frame.')))).toEqual(new Set(['frame.nobody']));
  });
  it('only asks for the joints the exercise uses', () => {
    const armsOnly = (t: number) => { const f = film(t, still('jack'), cam(0)); for (const j of [25, 26, 27, 28]) f.world[j].visibility = 0.05; return f; };
    expect(watch('jack', armsOnly, 3).s.phase).toBe('ready');
  });
});

describe('counting real people', () => {
  const count = (ex: ExerciseId, at: (t: number) => Frame | null, seconds: number) => { const c = new RepCounter(EXERCISES[ex]), out: { full: boolean; extreme: number }[] = []; for (let t = 0; t < seconds; t += 1 / FPS) { const f = at(t); if (f) for (const e of c.update(f)) if (e.type === 'rep') out.push(e.rep); } return out; };
  const move = (ex: ExerciseId, r: ScriptedRep[], t: number, yaw?: number) => film(t, (t > 1 ? perform(ex, r, t - 1) : null) ?? still(ex), cam(yaw));
  it.each(['squat', 'pushup', 'jack', 'situp', 'press', 'curl', 'lunge'] as const)('survives losing sight of you for 0.4 s in the middle of a %s', ex => {
    const r = reps(ex, 6), yaw = EXERCISES[ex].stand === 'side' ? 90 : EXERCISES[ex].stand === 'front' ? 0 : 40;
    expect(count(ex, t => { const f = move(ex, r, t, yaw); if (t > 4 && (t - 4) % 2.7 < 0.4) for (const p of f.world) p.visibility = 0.05; return f; }, 19)).toHaveLength(6);
  });
  it('adjusts to somebody whose knees never look quite straight', () => {
    // The tracker often reads a straight knee as 155 to 160 degrees.
    const r = reps('squat', 6, { from: 156 }), out = count('squat', t => film(t, (t > 1 ? perform('squat', r, t - 1) : null) ?? { ...still('squat'), angle: 156 }, cam()), 18);
    expect(out).toHaveLength(6); expect(out.every(x => x.full)).toBe(true);
  });
  it('judges depth by how far the hips drop when the knees point at the camera', () => {
    // Facing the laptop, the tracker can't see how far the shins come forward, so the knee looks straighter than it is.
    const flat = (f: Frame): Frame => { const w = f.world.map(p => ({ ...p })); for (const s of [0, 1]) { const hip = w[23 + s], ankle = w[27 + s]; w[25 + s].z = (hip.z + ankle.z) / 2 + (w[25 + s].z - (hip.z + ankle.z) / 2) * 0.62; } return { ...f, world: w }; };
    const out = count('squat', t => flat(move('squat', reps('squat', 5), t, 0)), 16);
    expect(out).toHaveLength(5); expect(out.every(x => x.full)).toBe(true);
  });
  it('does not take one hand going up for a curl, or a step for a lunge', () => {
    const base = pose(still('curl')), up = pose({ ...still('curl'), angle: 35 });
    const one = (t: number) => shoot(t, base.map((p, i) => ([13, 15, 17, 19, 21].includes(i) ? (p.map((v, a) => v + (up[i][a] - v) * (0.5 - 0.5 * Math.cos((t * 2 * Math.PI) / 2.4))) as P) : p)), cam(0));
    expect(count('curl', one, 12)).toEqual([]);
    const walk = [...stray(20, FPS, 31)]; expect(count('lunge', t => { const w = walk[Math.floor(t * FPS)]; return w?.doing === 'walk' ? shoot(t, w.pts, cam(0)) : null; }, 20)).toEqual([]);
  });
  it('ignores a squat that crosses the room', () => {
    const r = reps('press', 5); expect(count('press', t => shoot(t, shift(pose(perform('press', r, t - 1) ?? still('press')), [Math.min(3, t * 0.5) - 1.5, 0, 0]), cam(0)), 7)).toEqual([]);
  });
});
