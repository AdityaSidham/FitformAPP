import { describe, expect, it } from 'vitest';
import { Clean } from '../src/engine/clean';
import type { ExerciseId } from '../src/engine/exercises';
import { film, partway, perform, pose, RESTING, PEAK, shoot, still, type P, type ScriptedRep } from '../src/engine/figure';
import { FreePlay, type PlayEvent } from '../src/engine/freeplay';
import type { Frame } from '../src/engine/geometry';

const CAM = { yaw: 25, width: 640, height: 720 };
function play(at: (t: number) => Frame, seconds: number, p = new FreePlay(), from = 0) {
  const clean = new Clean(), out: PlayEvent[] = [];
  for (let t = from; t < from + seconds; t += 0.04) out.push(...p.tick(clean.apply(at(t - from + 0))).map(e => e));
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
      for (let t = k / 72; t < 16; t += 1 / 6) if (!lost()) for (const e of p.tick(clean.apply(at(t)))) if (e.type === 'say') said.push(e.line);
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
  it('admits it when nothing repeated', () => {
    const { p } = play(t => film(t, still('raise'), CAM), 6);
    expect(p.finish()).toEqual([{ type: 'say', line: 'free.none' }]);
    void RESTING;
  });
});
