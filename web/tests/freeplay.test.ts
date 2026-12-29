import { describe, expect, it } from 'vitest';
import { Clean } from '../src/engine/clean';
import type { ExerciseId } from '../src/engine/exercises';
import { film, partway, perform, pose, RESTING, PEAK, shoot, still, type P, type ScriptedRep } from '../src/engine/figure';
import { FreePlay, type PlayEvent } from '../src/engine/freeplay';
import type { Frame } from '../src/engine/geometry';

const CAM = { yaw: 25, width: 640, height: 720 };
function play(at: (t: number) => Frame, seconds: number, p = new FreePlay(), from = 0) {
  const clean = new Clean(), out: PlayEvent[] = [];
  for (let t = from; t < from + seconds; t += 0.04) out.push(...p.tick(t, clean.apply(at(t - from))));
  return { p, out, said: out.flatMap(e => (e.type === 'say' ? [e.line] : [])) };
}
const set = (id: ExerciseId, reps: Partial<ScriptedRep>[]) => (t: number) => { const s = reps.map(r => ({ peak: PEAK[id], down: 1.1, up: 1, ...r })); return film(t, perform(id, s, t) ?? still(id), CAM); };

describe('free mode', () => {
  it('counts out loud from the third rep, including the first two, and names the exercise', () => {
    const { p, said, out } = play(set('squat', Array(8).fill({})), 22);
    expect(p.reps).toBe(8);
    expect(said.slice(0, 3)).toEqual(['free.intro', 'free.got.3', 'free.name.squat']);
    expect(said.filter(l => l.startsWith('count.'))).toEqual(['count.4', 'count.5', 'count.6', 'count.7', 'count.8']);
    expect(out.find(e => e.type === 'movement')).toMatchObject({ set: { name: 'Squat' } });
  });
  it('takes a guess back when no third rep follows, and only then', () => {
    const guesses = (n: number) => play(set('squat', Array(n).fill({})), 30).out.map(e => e.type).filter(t => t === 'maybe' || t === 'mistaken');
    expect(guesses(2)).toEqual(['maybe', 'mistaken']); expect(guesses(5)).toEqual(['maybe']);
  });
  it('says when a rep is shorter than your best', () => {
    const { p, said } = play(set('squat', [{}, {}, {}, {}, { peak: 118 }, {}, {}]), 20);
    expect(p.reps).toBe(7);
    expect(said).toContain('free.short');
    expect(p.set!.reps[4].range).toBeLessThan(0.8);
    expect(Math.min(...p.set!.reps.filter((_, i) => i !== 4).map(r => r.range ?? 0))).toBeGreaterThan(0.92);
  });
  it('hardly ever calls fast, full reps short on a slow machine', () => {
    let seed = 5, judged = 0, wrong = 0; const lost = () => (seed = (seed * 48271) % 2147483647) / 2147483647 < 0.2;
    for (let k = 0; k < 12; k++) {
      const at = set('jack', Array(12).fill({ down: 0.45, up: 0.45, pause: 0.12 })), p = new FreePlay(), clean = new Clean(), said: string[] = [];
      for (let t = k / 72; t < 16; t += 1 / 6) if (!lost()) for (const e of p.tick(t, clean.apply(at(t)))) if (e.type === 'say') said.push(e.line);
      judged += p.reps; wrong += said.filter(l => l === 'free.short').length;
    }
    expect(wrong).toBeLessThanOrEqual(1);
    expect(judged).toBeGreaterThan(100);
  });
  it('says nothing about steady reps until the end', () => {
    const { said, p } = play(set('press', Array(7).fill({})), 32);
    expect(said.filter(l => /short|left|right|faded/.test(l))).toEqual([]);
    expect(said).toContain('free.steady');
    expect(p.set!.reps.every(r => !r.sides || Math.min(r.sides.left, r.sides.right) > 0.9)).toBe(true);
  });
  it('notices one arm doing less', () => {
    const lazy = (t: number) => { // from the fourth rep, the lifter's left arm goes only part of the way
      const cycle = 2.6, n = Math.floor(t / cycle), k = (1 - Math.cos((Math.min(1, (t % cycle) / 2.1)) * 2 * Math.PI)) / 2, full = pose(partway('raise', n < 9 ? k : 0)), part = pose(partway('raise', n < 9 ? k * (n >= 3 ? 0.55 : 1) : 0));
      return shoot(t, full.map((p, i) => ([13, 15, 17, 19, 21].includes(i) ? part[i] : p) as P), CAM);
    };
    const { said, p } = play(lazy, 24);
    expect(p.reps).toBeGreaterThanOrEqual(8);
    expect(said).toContain('free.left'); expect(said).not.toContain('free.right');
  });
  it('starts a fresh count for a new movement', () => {
    const a = set('squat', Array(5).fill({})), b = set('press', Array(6).fill({}));
    const { p, said } = play(t => (t < 14 ? a(t) : { ...b(t - 14), t }), 34);
    expect(p.sets.map(s => [s.exercise, s.reps.length])).toEqual([['squat', 5], ['press', 6]]);
    const at = said.lastIndexOf('free.got.3');
    expect(said.slice(at, at + 2)).toEqual(['free.got.3', 'free.name.press']);
    expect(said).not.toContain('free.new');
  });
  it('says so when the new movement is one it does not know', () => {
    const a = set('squat', Array(5).fill({}));
    const wave = (t: number) => { // one hand swings across the body, and everything else stays still
      const k = (1 - Math.cos((t / 2.2) * 2 * Math.PI)) / 2, rest = pose(partway('raise', 0)), up = pose(partway('press', k)), bent = pose(partway('squat', 0.25 * k));
      return shoot(t, bent.map((p, i) => ([13, 15, 17, 19, 21].includes(i) ? up[i] : i < 11 ? rest[i] : p) as P), CAM);
    };
    const { p, said } = play(t => (t < 14 ? a(t) : { ...wave(t - 14), t }), 32);
    expect(p.sets.map(s => s.exercise)).toEqual(['squat', null]);
    const at = said.indexOf('free.new');
    expect(at).toBeGreaterThan(0);
    expect(said[at + 1]).toMatch(/^count\./);
  });
  it('says so when it is not sure it sees you, and stops saying so when it is', () => {
    const p = new FreePlay(), at = set('squat', Array(14).fill({})), log: PlayEvent[] = []; for (let t = 0; t < 40; t += 0.04) { const there = t > 12 && t < 28; log.push(...p.tick(t, there ? at(t) : null, there ? null : t < 12 ? 'dark' : 'nobody')); }
    expect(log.flatMap(e => (e.type === 'view' ? [e.needs] : []))).toEqual(['dark', null, 'nobody']); const said = log.flatMap(e => (e.type === 'say' ? [e.line] : [])); expect(said).toContain('frame.dark'); expect(said).toContain('frame.nobody'); expect(p.reps).toBeGreaterThan(1);
  });
  it('does not fuss over a picture or two without you', () => {
    const p = new FreePlay(), at = set('squat', Array(9).fill({})), log: PlayEvent[] = []; for (let i = 0; i < 300; i++) log.push(...p.tick(i / 25, i % 20 < 3 ? null : at(i / 25))); expect(log.flatMap(e => (e.type === 'view' ? [e.needs] : []))).toEqual([null]);
  });
  it('gives a movement its name later, once it knows it', () => {
    // Four squats facing the camera with the arms out in front, which it isn't sure about. Then the hands come in.
    const cam = { yaw: 0, width: 640, height: 720 }, reps: ScriptedRep[] = Array(12).fill({ peak: PEAK.squat, down: 1.1, up: 0.9 }), at = (t: number) => {
      const m = perform('squat', reps, t) ?? still('squat'), p = pose(m), a = 0.16 + 1.36 * Math.min(1, Math.max(0, (175 - m.angle) / 85) * 1.6);
      if (t < 9.9) for (const s of [0, 1]) for (const [j, long] of [[13, 0.28], [15, 0.53], [17, 0.61], [19, 0.61], [21, 0.61]]) { const h = p[11 + s]; p[j + s] = [h[0] + (s ? -0.1 : 0.1) * long, h[1] - Math.cos(a) * long, h[2] + Math.sin(a) * long]; }
      return shoot(t, p, cam);
    };
    const { p, out, said } = play(at, 24), told = out.filter(e => e.type === 'movement');
    expect(p.sets.map(s => s.name)).toEqual(['Squat']); expect(told).toHaveLength(2); // once as a movement it doesn't know, and once with its name
    expect(said.filter(l => l.startsWith('free.name'))).toEqual(['free.name.squat']); expect(said.indexOf('free.name.squat')).toBeGreaterThan(said.indexOf('count.5'));
  });
  it('admits it when nothing repeated', () => {
    const { p } = play(t => film(t, still('raise'), CAM), 6);
    expect(p.finish()).toEqual([{ type: 'say', line: 'free.none' }]);
    void RESTING;
  });
});
