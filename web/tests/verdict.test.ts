import { describe, expect, it } from 'vitest';
import { DrawnLifter } from '../src/engine/demo';
import { EXERCISES, dropped, type ExerciseId, type FaultId, type Rep } from '../src/engine/exercises';
import { PEAK, type ScriptedRep } from '../src/engine/figure';
import type { Frame } from '../src/engine/geometry';
import { Session, type SetSummary } from '../src/engine/session';
import { lightsFor, noted, type Lights, type Reason } from '../src/engine/verdict';
import { VIEW, WRONG } from './wrong';

const show = (l: Lights) => [l.depth, l.form, l.control].map(x => (x === null ? '-' : x ? 'w' : 'r')).join('');
const good = (ex: ExerciseId, n: number, how: Partial<ScriptedRep> = {}): ScriptedRep[] => Array.from({ length: n }, () => ({ peak: PEAK[ex], down: 1.1, up: 0.9, ...how }));
/** Does the reps and writes down the lights each one got, as w for white, r for red and - for dark. */
function lift(ex: ExerciseId, reps: ScriptedRep[], { yaw = VIEW[EXERCISES[ex].stand], fps = 25, change = (f: Frame) => f } = {}) {
  let s = 7; const noise = () => { s = (s * 48271) % 2147483647; return (s / 2147483647 - 0.5) * 0.02; };
  const session = new Session([{ exercise: ex, sets: 1, reps: reps.length, rest: 5 }]), lifter = new DrawnLifter(session, [reps], { yaw, width: 640, height: 720, noise }), lights: string[] = [], why: Reason[][] = [], seen: Rep[] = [];
  for (let t = 0; t < 90 && session.phase !== 'done'; t += 1 / fps) for (const e of session.tick(t, change(lifter.frame(t)))) if (e.type === 'rep') { lights.push(show(e.lights)); why.push(e.why); seen.push(e.rep); }
  return { lights, why, reps: seen, set: session.summaries[0] as SetSummary };
}
const LIGHT: Partial<Record<FaultId, number>> = { shallow: 0, hinge: 0, lockout: 0, short: 0, pull: 0, raise: 0, reach: 0, drive: 0, swing: 2 };

describe('the three lights', () => {
  it('are all white for a good rep', () => {
    for (const ex of ['squat', 'deadlift', 'press', 'curl', 'row', 'lunge'] as const) expect(lift(ex, good(ex, 4)).lights, ex).toEqual(['www', 'www', 'www', 'www']);
  });
  it.each(WRONG.filter(([ex]) => EXERCISES[ex].trust !== 'counts'))('%s: %s turns only its own light red', (ex, fault, how) => {
    const { lights, why } = lift(ex, [...good(ex, 3), ...good(ex, 3, how)], { yaw: fault === 'knees' ? 15 : VIEW[EXERCISES[ex].stand] }), at = LIGHT[fault] ?? 1, last = lights.at(-1)!;
    expect(lights.slice(0, 3).join('')).not.toContain('r');
    expect(last[at], last).toBe('r'); expect(why.at(-1)).toContain(fault);
    expect([...last].filter((c, i) => i !== at && c === 'r'), last).toEqual([]);
  });
  it('stay dark about something seen only once, because any camera is wrong now and then', () => {
    const { lights, why } = lift('squat', [...good('squat', 2), ...good('squat', 1, { cave: 0.45 }), ...good('squat', 2)], { yaw: 15 });
    expect(lights).toEqual(['www', 'www', 'w-w', 'www', 'www']); expect(why.flat()).toEqual([]);
  });
  it('stay dark about what can’t be seen from where the camera stands', () => {
    expect(lift('row', good('row', 3), { yaw: 0 }).lights).toEqual(['w-w', 'w-w', 'w-w']); // from the front, a chest coming up doesn't show
  });
  it('stay dark about how far you went when the camera couldn’t see your legs', () => {
    const dim = (f: Frame): Frame => ({ ...f, world: f.world.map((p, i) => (i > 24 ? { ...p, visibility: 0.52 } : p)) });
    const { lights } = lift('squat', good('squat', 3), { change: dim }); expect(lights).toHaveLength(3); for (const l of lights) expect(l[0], lights.join()).toBe('-');
  });
  it('turn red when you drop into it, or let the weight drop', () => {
    for (const [ex, how] of [['squat', { down: 0.24 }], ['curl', { up: 0.24 }], ['press', { up: 0.24 }]] as const) {
      const { lights, why } = lift(ex, [...good(ex, 2), ...good(ex, 3, how)], { fps: 60 });
      expect(lights.map(l => l[2]).join(''), ex).toBe('ww-rr'); expect(why.at(-1), ex).toEqual(['drop']);
    }
  });
  it('don’t time a rep whose far end fell between two pictures', () => {
    const [r] = lift('squat', good('squat', 1, { down: 0.24 }), { fps: 60 }).reps, { squat } = EXERCISES;
    expect(dropped(squat, r)).toBe(true); expect(dropped(squat, { ...r, missed: 20 })).toBeNull(); expect(dropped(squat, { ...r, blind: true })).toBeNull();
    expect(dropped(squat, { ...r, gap: 0.4 })).toBe(false); // with pictures this far apart it may have taken longer
    expect(noted(squat, r, {}, [])).toMatchObject({ down: 0.2, up: 0.7 }); // the clock stops when you're nearly back
    expect(noted(squat, { ...r, missed: 20 }, {}, [])).toMatchObject({ far: null, down: null, up: null, lights: { depth: null } });
  });
  it('say nothing about the speed of half a rep, which takes less time anyway', () => {
    const [r] = lift('squat', good('squat', 1, { down: 0.24 }), { fps: 60 }).reps; expect(dropped(EXERCISES.squat, { ...r, full: false })).toBeNull();
  });
  it('are only there for what can be judged', () => {
    expect(lightsFor(EXERCISES.squat)).toEqual(['depth', 'form', 'control']);
    expect(lightsFor(EXERCISES.raise)).toEqual(['depth', 'control']); // facing you, the camera has no way to check anything else
    expect(lightsFor(EXERCISES.jack)).toEqual(['depth', 'form']); // jumping is meant to be quick
    for (const ex of ['pushup', 'situp', 'plank'] as const) expect(lightsFor(EXERCISES[ex]), ex).toEqual([]); // these are only counted, or timed
  });
});

describe('looking back at a set', () => {
  it('knows better than it did at the time', () => {
    const { lights, set } = lift('squat', [...good('squat', 2), ...good('squat', 2, { cave: 0.45 })], { yaw: 15 });
    expect(lights).toEqual(['www', 'www', 'w-w', 'wrw']); // the first time could have been the camera
    expect(set.list.map(r => show(r.lights))).toEqual(['www', 'www', 'wrw', 'wrw']); expect(set.list.map(r => r.why)).toEqual([[], [], ['knees'], ['knees']]);
    expect(set.faults).toEqual({ knees: 2 });
  });
  it('keeps how far and how fast every rep went, also the ones that didn’t count', () => {
    const { set } = lift('squat', [...good('squat', 2), ...good('squat', 1, { peak: 118, down: 1.6 })]);
    expect(set.list.map(r => r.full)).toEqual([true, true, false]); expect(set.list[2].why).toEqual(['shallow']);
    expect(set.list[0].far).toBeGreaterThan(76); expect(set.list[0].far).toBeLessThan(92); expect(set.list[2].far).toBeGreaterThan(108);
    expect(set.list[0].down).toBeGreaterThan(0.7); expect(set.list[0].down).toBeLessThan(1.3); expect(set.list[0].up).toBeGreaterThan(0.5); expect(set.list[0].up).toBeLessThan(1.2);
    expect(set.list[2].down! - set.list[0].down!).toBeGreaterThan(0.25);
    for (const r of set.list) expect(r.end).toBeGreaterThan(r.start); // the replay finds its pictures by these
  });
  it('knows which half is the lowering one', () => {
    const { set } = lift('curl', good('curl', 3, { down: 0.8, up: 2 })); for (const r of set.list) expect(r.down! - r.up!).toBeGreaterThan(0.5);
  });
  it('leaves out numbers it can’t trust', () => {
    const dim = (f: Frame): Frame => ({ ...f, world: f.world.map((p, i) => (i > 24 ? { ...p, visibility: 0.52 } : p)) }), { set } = lift('squat', good('squat', 3), { change: dim });
    expect(set.list).toHaveLength(3); for (const r of set.list) expect([r.far, r.down, r.up]).toEqual([null, null, null]);
    expect(lift('squat', [...good('squat', 2), ...good('squat', 1, { up: 11 })]).set.list[2]).toMatchObject({ up: null }); // stopping on the way says nothing about speed
  });
});
