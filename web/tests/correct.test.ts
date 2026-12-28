import { Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { right, SHOW, toWorld } from '../src/engine/correct';
import { EXERCISES, measure, mistakes, type ExerciseId, type FaultId } from '../src/engine/exercises';
import { PEAK, film, perform, still, type ScriptedRep } from '../src/engine/figure';
import { RepCounter } from '../src/engine/reps';
import { toPoints, type Points } from '../src/engine/skeleton';
import { WRONG, VIEW } from './wrong';

const good = (ex: ExerciseId, how: Partial<ScriptedRep> = {}): ScriptedRep => ({ peak: PEAK[ex], down: 1.1, up: 0.9, ...how });
function rep(ex: ExerciseId, how: Partial<ScriptedRep>, yaw: number, change = (p: Points) => p) {
  const c = new RepCounter({ ...EXERCISES[ex], trust: 'checked' }), frames: Points[] = [], out = [];
  for (let t = 0; t < 5; t += 1 / 25) { const w = film(t, (t > 1 ? perform(ex, [good(ex, how)], t - 1) : null) ?? { ...still(ex) }, { yaw, width: 640, height: 720 }), p = toPoints(w.world, true); frames.push(p); out.push(...c.update({ ...w, world: toWorld(change(p)) })); }
  const r = out.find(e => e.type === 'rep'); return { rep: r?.type === 'rep' ? r.rep : null, frames };
}
const far = (a: Points, b: Points) => Math.max(...a.map((p, i) => p.distanceTo(b[i])));

describe('the right way', () => {
  it.each(WRONG)('%s: puts %s right all the way through the rep', (ex, fault, how) => {
    const yaw = fault === 'knees' ? 15 : VIEW[EXERCISES[ex].stand], bad = rep(ex, how, yaw), usual = rep(ex, {}, yaw).rep!.far.lean, about = { ex: EXERCISES[ex], rep: bad.rep!, usual };
    expect(mistakes(EXERCISES[ex], bad.rep!, usual)).toContain(fault);
    const fixed = rep(ex, how, yaw, p => right(p, fault, about));
    expect(fixed.rep, 'still a rep').not.toBeNull();
    expect(mistakes(EXERCISES[ex], fixed.rep!, usual)).toEqual([]);
    const after = bad.frames.map(p => right(p, fault, about));
    expect(Math.max(...after.map((p, i) => far(p, bad.frames[i]))), 'visibly different').toBeGreaterThan(0.05);
    for (let i = 1; i < after.length; i++) { expect(after[i].every(v => Number.isFinite(v.x + v.y + v.z))).toBe(true); expect(far(after[i], after[i - 1]), `no jumps at frame ${i}`).toBeLessThan(far(bad.frames[i], bad.frames[i - 1]) * 2.2 + 0.03); }
  });
  // While the right way is on screen you do your next rep, and that one may go much further than the one it puts right.
  const SHORT = WRONG.filter(([, fault]) => ['shallow', 'hinge', 'lockout', 'short', 'pull', 'raise', 'chest', 'reach', 'sit', 'drive'].includes(fault));
  it.each(SHORT)('%s, %s: waits at the target when your next rep goes further', (ex, fault, how) => {
    const e = EXERCISES[ex], yaw = VIEW[e.stand], about = { ex: e, rep: rep(ex, how, yaw).rep!, usual: rep(ex, {}, yaw).rep!.far.lean }, goal = e.full + e.dir * 7, read = (p: Points) => measure(toWorld(p))[e.drive];
    for (const p of rep(ex, {}, yaw).frames) { const own = read(p), blue = read(right(p, fault, about)), most = e.dir > 0 ? Math.max(own, goal) : Math.min(own, goal); expect((blue - most) * e.dir, `you are at ${own.toFixed(0)}, the target is ${goal}, and it shows ${blue.toFixed(0)}`).toBeLessThan(3); }
  });
  // By then the rep it looks at is the one you're doing, and its far end moves along with you.
  it.each(SHORT)('%s, %s: does what you do once you pass the target', (ex, fault) => {
    const e = EXERCISES[ex], yaw = VIEW[e.stand], { frames, rep: own } = rep(ex, {}, yaw), goal = e.full + e.dir * 7, past = frames.filter(p => (measure(toWorld(p))[e.drive] - goal) * e.dir > 0); expect(past.length).toBeGreaterThan(2);
    for (const p of past) for (const off of [-1, 0, 1]) { const at = measure(toWorld(p))[e.drive], extreme = at + off; expect(far(right(p, fault, { ex: e, rep: { ...own!, extreme }, usual: own!.far.lean }), p), `you are at ${at.toFixed(0)}, past the target of ${goal}`).toBeLessThan(0.02); }
  });
  it('leaves the hands and feet alone when they were right', () => {
    const bad = rep('squat', { peak: 118 }, 40), about = { ex: EXERCISES.squat, rep: bad.rep!, usual: 40 };
    for (const p of bad.frames) { const q = right(p, 'shallow', about); for (const i of [27, 28, 31, 32]) expect(q[i].distanceTo(p[i])).toBeLessThan(1e-6); }
  });
  it('keeps your limbs the same length', () => {
    for (const [ex, fault, how] of WRONG) { if (fault === 'wide' || fault === 'sag' || fault === 'pike' || fault === 'drive') continue; const bad = rep(ex, how, 60), p = bad.frames[52], q = right(p, fault, { ex: EXERCISES[ex], rep: bad.rep!, usual: 40 }); for (const [a, b] of [[11, 13], [13, 15], [23, 25], [25, 27], [11, 23]]) expect(Math.abs(q[a].distanceTo(q[b]) - p[a].distanceTo(p[b])), `${ex} ${fault} ${a}-${b}`).toBeLessThan(0.012); }
  });
  it('knows where to look for every fault', () => {
    const all = new Set(WRONG.map(([, f]) => f as FaultId)); expect([...all].every(f => SHOW[f].marks.length)).toBe(true); expect(measure(toWorld(Array.from({ length: 33 }, () => new Vector3()))).lean).toBeDefined();
  });
});
