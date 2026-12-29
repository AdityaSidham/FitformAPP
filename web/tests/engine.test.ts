import { afterEach, describe, expect, it } from 'vitest';
import { EXERCISES, measure, type ExerciseId } from '../src/engine/exercises';
import { DEMO, DrawnLifter } from '../src/engine/demo';
import { ideal, worth } from '../src/engine/review';
import { PEAK, film, perform, pose, still, type Camera, type ScriptedRep } from '../src/engine/figure';
import { angleAt, trunkLean, turnedAway, type Frame } from '../src/engine/geometry';
import { CuePicker } from '../src/engine/cues';
import { Session, type Block, type SessionEvent } from '../src/engine/session';
import { talk } from '../src/engine/talk';
import { VIEW, WRONG } from './wrong';
import { squatClip } from './clip';

const FPS = 25;
const TRUST = Object.values(EXERCISES).map(e => [e, e.trust] as const); afterEach(() => { for (const [e, was] of TRUST) e.trust = was; });
/** Repeatable noise, about 1 cm, which is what a steady webcam gives. */
function noise(size = 0.01) { let s = 7; return () => { s = (s * 48271) % 2147483647; return (s / 2147483647 - 0.5) * 2 * size; }; }
const clean = () => 0;
const cam = (yaw = 40, n: Camera['noise'] = noise()): Camera => ({ yaw, width: 640, height: 720, noise: n });

function run(plan: Block[], sets: ScriptedRep[][], camera = cam(), limit = 600) {
  const session = new Session(plan), log: (SessionEvent & { t: number })[] = [], lifter = new DrawnLifter(session, sets, camera);
  for (let t = 0; t < limit && session.phase !== 'done'; t += 1 / FPS) for (const e of session.tick(t, lifter.frame(t))) log.push({ t, ...e });
  return { session, log, said: log.flatMap(e => (e.type === 'say' ? [e.line] : [])) };
}
const good = (peak: number, n: number, extra: Partial<ScriptedRep> = {}): ScriptedRep[] => Array.from({ length: n }, () => ({ peak, down: 1.1, up: 0.9, ...extra }));
const one = (exercise: ExerciseId, reps: number): Block[] => [{ exercise, sets: 1, reps, rest: 5 }];

describe('geometry', () => {
  it('measures angles, lean and which way you face', () => {
    const o = { x: 0, y: 0, z: 0 };
    expect(angleAt({ x: 1, y: 0, z: 0 }, o, { x: 0, y: 1, z: 0 })).toBeCloseTo(90);
    const f = film(0, { exercise: 'squat', angle: 95, lean: 40 }, cam(0, clean));
    expect(trunkLean(f.world)).toBeCloseTo(40, 0);
    expect(turnedAway(f.world)).toBeLessThan(2);
    expect(turnedAway(film(0, still('squat'), cam(90, clean)).world)).toBeGreaterThan(88);
  });
  it('reads the same knee angle from any camera angle', () => {
    const [front, ...rest] = [0, 30, 60, 90].map(yaw => measure(film(0, { exercise: 'squat', angle: 90, lean: 40 }, cam(yaw, clean)).world).knee);
    for (const angle of rest) expect(angle).toBeCloseTo(front, 6);
    expect(Math.abs(front - 90)).toBeLessThan(7); // knees wider than hips close the 3D angle a little
  });
});

const COUNTED = (Object.keys(EXERCISES) as ExerciseId[]).filter(e => !EXERCISES[e].timed);

describe('every exercise', () => {
  it('is drawn at the angles it says it is', () => {
    for (const ex of COUNTED) for (const k of [0.1, 0.5, 1]) {
      const angle = still(ex).angle + (PEAK[ex] - still(ex).angle) * k, m = { ...still(ex), angle }, got = measure(film(0, m, cam(0, clean)).world)[EXERCISES[ex].drive];
      expect(Math.abs(got - angle), `${ex} at ${angle}: ${got}`).toBeLessThan(11);
      for (const p of pose(m)) expect(p.every(Number.isFinite)).toBe(true);
    }
  });
  it.each(COUNTED)('counts clean %s reps and finds nothing wrong', ex => {
    const { session, log } = run(one(ex, 6), [good(PEAK[ex], 6)], cam(VIEW[EXERCISES[ex].stand]));
    expect(session.summaries[0]).toMatchObject({ reps: 6, notCounted: 0 });
    expect(log.flatMap(e => (e.type === 'rep' ? e.faults : []))).toEqual([]);
  });
  it.each(WRONG)('%s: catches %s', (ex, fault, how) => {
    EXERCISES[ex].trust = 'checked'; // the rules have to work before anyone is allowed to hear them
    const { log, said } = run(one(ex, 9), [[...good(PEAK[ex], 3), ...good(PEAK[ex], 3, how)]], cam(fault === 'knees' ? 15 : VIEW[EXERCISES[ex].stand])), faults = log.flatMap(e => (e.type === 'rep' ? [e.faults] : []));
    expect(faults.slice(0, 3).flat()).toEqual([]);
    expect(faults.slice(3)).toHaveLength(3);
    for (const f of faults.slice(3)) expect(f).toContain(fault);
    expect(said).toContain(`cue.${fault}`);
  });
  it.each(WRONG.filter(([ex]) => EXERCISES[ex].trust === 'counts'))('%s: counts, and says nothing about %s while it can’t be trusted', (ex, _, how) => {
    const { session, log, said } = run(one(ex, 6), [good(PEAK[ex], 6, how)], cam(VIEW[EXERCISES[ex].stand]));
    expect(session.summaries[0]).toMatchObject({ reps: 6, notCounted: 0, faults: {} }); expect(log.flatMap(e => (e.type === 'rep' ? e.faults : []))).toEqual([]);
    expect([...said, ...talk(session.summaries[0])].filter(l => /cue|saw|next\.|later|clean|mostly/.test(l))).toEqual([]);
  });
  it('has a scripted mistake for every fault it can report', () => {
    const tried = new Set(WRONG.map(([e, f]) => `${e} ${f}`)), code = (Object.keys(EXERCISES) as ExerciseId[]).flatMap(e => [...String(EXERCISES[e].checks).matchAll(/[{,\n]\s*(\w+):/g)].map(m => `${e} ${m[1]}`)); expect(code.length).toBeGreaterThan(20);
    expect(code.filter(c => !tried.has(c) && !c.startsWith('plank'))).toEqual([]);
  });
  it('uses your own depth as the target', () => {
    const at = (depth: number) => run([{ ...one('squat', 3)[0], depth }], [good(100, 3)]).session.summaries[0];
    expect(at(110)).toMatchObject({ reps: 3, notCounted: 0 });
    expect(at(85)).toMatchObject({ reps: 0, notCounted: 3 });
  });
});

describe('the plank', () => {
  const hold = (seconds: number, at: (t: number) => { sag?: number; up?: boolean }) => {
    const session = new Session(one('plank', seconds)), log: SessionEvent[] = [], n = noise();
    for (let t = 0; t < 120 && session.phase !== 'done'; t += 1 / FPS) { const a = at(t); log.push(...session.tick(t, film(t, a.up ? still('squat') : { ...still('plank'), sag: a.sag }, cam(90, n)))); }
    return { s: session.summaries[0], said: log.flatMap(e => (e.type === 'say' ? [e.line] : [])) };
  };
  it('times a good one', () => {
    const { s, said } = hold(30, () => ({}));
    expect(s).toMatchObject({ reps: 30, timed: true, faults: {} });
    expect(said).toEqual(expect.arrayContaining(['hold.half', 'hold.ten', 'set.done']));
  });
  it('hears about sagging and high hips', () => {
    expect(hold(20, t => ({ sag: t > 8 && t < 12 ? 0.18 : 0 }))).toMatchObject({ s: { mainFault: 'sag' }, said: expect.arrayContaining(['cue.sag']) });
    expect(hold(20, t => ({ sag: t > 8 && t < 12 ? -0.22 : 0 }))).toMatchObject({ s: { mainFault: 'pike' }, said: expect.arrayContaining(['cue.pike']) });
  });
  it('stops the clock when you drop out', () => {
    const { s, said } = hold(30, t => ({ up: t > 12 }));
    expect(said).toContain('hold.lost');
    expect(s.reps).toBeLessThan(12);
  });
});

describe('counting', () => {
  it.each([['squat', 82], ['press', 172], ['curl', 35]] as const)('counts full %s reps from the front, 45 degrees and the side', (ex, peak) => {
    for (const yaw of [0, 45, 90]) expect(run(one(ex, 6), [good(peak, 6)], cam(yaw)).session.summaries[0]).toMatchObject({ reps: 6, notCounted: 0 });
  });
  it.each([['squat', 118, 82], ['press', 140, 172], ['curl', 80, 35]] as const)('does not count half %s reps, and says why', (ex, half, full) => {
    const { session, said } = run(one(ex, 3), [[...good(half, 2), ...good(full, 3)]]);
    expect(session.summaries[0]).toMatchObject({ reps: 3, notCounted: 2 });
    expect(said.filter(l => l === `cue.${{ squat: 'shallow', press: 'lockout', curl: 'short' }[ex]}`)).toHaveLength(2);
    expect(said).toContain('praise.fixed');
  });
  it('ignores small wobbles', () => {
    const { session } = run(one('squat', 3), [[...good(150, 4), ...good(85, 3)]]);
    expect(session.summaries[0]).toMatchObject({ reps: 3, notCounted: 0 });
  });
  it('does not count lowering the weights to your sides as a press', () => {
    const session = new Session(one('press', 5));
    let t = 0;
    const feed = (angle: number, ex: ExerciseId, secs: number) => { for (let k = 0; k < secs * FPS; k++) session.tick((t += 1 / FPS), film(t, { exercise: ex, angle, lean: 3 }, cam())); };
    feed(75, 'press', 3); feed(120, 'curl', 0.3); feed(165, 'curl', 2); feed(75, 'press', 1);
    expect(session.reps).toBe(0);
  });
  it('counts all 8 squats in a real phone clip', () => {
    const session = new Session(one('squat', 8)), said: string[] = [];
    const rows = [...squatClip()], first = rows[4], feed = (f: Frame, t: number) => { for (const e of session.tick(t, { ...f, t })) if (e.type === 'say') said.push(e.line); };
    // The clip starts mid-set, so hold its standing frame first while the coach sets up.
    for (let t = 0; t < 2; t += 1 / 15) feed(first, t);
    for (const f of rows) feed(f, 2 + f.t);
    for (let t = 2 + rows[rows.length - 1].t, end = t + 1; t < end; t += 1 / 15) feed(first, t + 1 / 15);
    expect(said.filter(l => l.startsWith('count.'))).toEqual([1, 2, 3, 4, 5, 6, 7, 8].map(n => `count.${n}`));
    expect(said.filter(l => l.startsWith('cue.'))).toEqual([]);
  });
});

describe('form cues', () => {
  const faulty = (ex: ExerciseId, peak: number, extra: Partial<ScriptedRep>, yaw = 40) => run(one(ex, 6), [good(peak, 6, extra)], cam(yaw)).said;
  it('says nothing about a clean set', () => {
    for (const [ex, peak] of [['squat', 85], ['press', 172], ['curl', 35]] as const) expect(faulty(ex, peak, {}).filter(l => l.startsWith('cue.'))).toEqual([]);
  });
  it('spots each fault', () => {
    expect(faulty('squat', 85, { lean: 28 })).toContain('cue.lean');
    expect(faulty('squat', 85, { cave: 0.45 }, 5)).toContain('cue.knees');
    expect(faulty('press', 172, { lean: 28 })).toContain('cue.arch');
    expect(faulty('curl', 35, { swing: 25 })).toContain('cue.swing');
    expect(faulty('curl', 35, { drift: 48 })).toContain('cue.elbows');
  });
  it('gives one tip for going down fast, and never calls it a mistake', () => {
    const { said, log } = run(one('squat', 8), [good(85, 8, { down: 0.3 })]);
    expect(said.filter(l => l === 'tip.slower')).toHaveLength(1);
    expect(log.flatMap(e => (e.type === 'rep' ? e.faults : []))).toEqual([]);
  });
  it('waits until a mistake shows twice, unless the rep did not count', () => {
    const p = new CuePicker();
    expect([p.next(['lean'], true), p.next([], true), p.next([], true), p.next(['lean'], true), p.next(['lean'], true)].map(x => x.line)).toEqual([null, null, null, null, 'cue.lean']);
    expect(new CuePicker().next(['shallow'], false)).toEqual({ line: 'cue.shallow', sure: ['shallow'] });
  });
  it('does not judge the knees from the side, where the camera cannot tell', () => {
    expect(faulty('squat', 85, { cave: 0.45 }, 75)).not.toContain('cue.knees');
  });
  it('does not call a normal squat fast when the camera is slow', () => {
    for (const fps of [5, 7, 10, 30]) {
      const session = new Session(one('squat', 6)), lifter = new DrawnLifter(session, [good(85, 6, { down: 1.0 })], cam()), said: string[] = [];
      for (let t = 0; t < 60 && session.phase !== 'done'; t += 1 / fps) for (const e of session.tick(t, lifter.frame(t))) if (e.type === 'say') said.push(e.line);
      expect(session.summaries[0].reps).toBe(6);
      expect(said).not.toContain('tip.slower');
    }
  });
  it('leaves a long pause mid-rep out of the tempo', () => {
    const { session } = run(one('squat', 5), [[...good(85, 4), { peak: 85, down: 1.1, up: 9 }]]);
    expect(session.summaries[0]).toMatchObject({ reps: 5 });
    expect(session.summaries[0].slowdown).toBeLessThan(15);
    expect(session.summaries[0].liftSeconds).toBeLessThan(2);
  });
  it('notices when your form changes from your own usual', () => {
    const said = run(one('squat', 8), [[...good(85, 3), ...good(85, 5, { lean: 23 })]]).said;
    expect(said).toContain('cue.lean');
  });
  it('speaks at most every second rep, and drops a cue after three tries', () => {
    const p = new CuePicker();
    expect(Array.from({ length: 10 }, () => p.next(['lean'], true).line)).toEqual([null, 'cue.lean', null, 'cue.lean', null, 'cue.lean', null, null, null, null]);
  });
});

describe('session', () => {
  it('runs a whole workout hands-free, in order', () => {
    const plan: Block[] = [{ exercise: 'squat', sets: 2, reps: 3, rest: 30 }, { exercise: 'curl', sets: 1, reps: 3, rest: 30 }];
    const { said, session, log } = run(plan, [good(85, 3), good(85, 3), good(35, 3)]);
    expect(said).toEqual([
      'intro.squat', 'ready', 'count.1', 'count.2', 'last', 'count.3', 'set.done', 'rest.ten',
      'next.last', 'ready', 'count.1', 'count.2', 'last', 'count.3', 'set.done', 'rest.ten',
      'intro.curl', 'ready', 'count.1', 'count.2', 'last', 'count.3', 'set.done', 'finish',
    ]);
    expect(session.summaries.map(s => [s.exercise, s.set, s.reps])).toEqual([['squat', 1, 3], ['squat', 2, 3], ['curl', 1, 3]]);
    const second = log.filter(e => e.type === 'summary')[1];
    expect(second.type === 'summary' && second.previous?.set).toBe(1);
  });
  it('asks you to step back when it cannot see your feet, and stays quiet otherwise', () => {
    const s = new Session(one('squat', 5)), said: string[] = [];
    for (let t = 0; t < 20; t += 1 / FPS) {
      const f = film(t, still('squat'), cam());
      f.world[27].visibility = f.world[28].visibility = 0.2;
      for (const e of s.tick(t, f)) if (e.type === 'say') said.push(e.line);
    }
    expect(said).toEqual(['intro.squat', 'frame.feet', 'frame.feet']);
    expect(s.phase).toBe('framing');
  });
  it('the demo workout shows two mistakes, a fix and a finish', () => {
    const { said, session } = run(DEMO.plan, DEMO.sets, cam(12)); // the angle the demo is filmed from
    expect(session.summaries.map(s => [s.reps, s.notCounted, s.mainFault])).toEqual([[6, 1, 'knees'], [6, 0, null], [5, 0, 'swing']]);
    expect(session.summaries.map(s => s.faults)).toEqual([{ shallow: 1, knees: 2 }, {}, { swing: 2 }]);
    for (const line of ['cue.shallow', 'cue.knees', 'praise.fixed', 'cue.swing', 'finish']) expect(said).toContain(line);
    expect(worth(session.summaries[1])).toEqual({ rep: 5, why: null, next: 2 }); // while it rests, the tired last rep plays next to the best one
  });
  it('has one squat in every set of the demo that’s clearly the best, whatever the machine does to the timing', () => {
    const { session } = run(DEMO.plan, DEMO.sets, cam(12)), lead = session.summaries.slice(0, 2).map(s => { const top = ideal(s)!, far = s.list.map(r => r.far!); return { top, by: Math.min(...far.flatMap((f, i) => (i === top || !s.list[i].full || s.list[i].why.length ? [] : [f - far[top]]))) }; });
    expect(lead.map(l => l.top)).toEqual([6, 2]); for (const l of lead) expect(l.by).toBeGreaterThan(2.5);
  });
  it('ends the set when you stop early', () => {
    const { said, session } = run(one('squat', 10), [good(85, 4)]);
    expect(said).toContain('set.early');
    expect(session.summaries[0].reps).toBe(4);
  });
  it('encourages you when the reps slow down', () => {
    const { said, session } = run(one('squat', 7), [[...good(85, 3), ...good(85, 4, { up: 2.2 })]]);
    expect(said).toContain('grind');
    expect(session.summaries[0].slowdown).toBeGreaterThan(60);
  });
});

describe('a slow machine that loses camera frames', () => {
  let seed = 11; const rnd = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
  it('still counts fast, clean reps, and hardly ever corrects one', () => { // several frames lost in a row can hide a whole turn
    let sets = 0, miscounted = 0, corrected = 0;
    for (const id of (Object.keys(PEAK) as ExerciseId[]).filter(e => !EXERCISES[e].timed)) for (let k = 0; k < 8; k++) {
      const s = new Session([{ exercise: id, sets: 2, reps: 20, rest: 45 }]), reps: ScriptedRep[] = Array(6).fill({ peak: PEAK[id], down: 0.85, up: 0.75 }), faults: string[] = [], c = { yaw: VIEW[EXERCISES[id].stand], width: 640, height: 720, noise: () => (rnd() - 0.5) * 0.016 };
      for (let t = rnd() / 6; t < 18; t += 1 / 6) if (rnd() > 0.25) for (const e of s.tick(t, film(t, (t > 2 ? perform(id, reps, t - 2) : null) ?? still(id), c))) if (e.type === 'rep') faults.push(...e.faults);
      sets++; if (s.reps !== 6) miscounted++; if (faults.length) corrected++;
    }
    expect(sets).toBe(88); expect(miscounted).toBeLessThanOrEqual(3); expect(corrected).toBeLessThanOrEqual(1);
  });
  it('makes at most the odd mistake on the real squat clip', () => {
    const all = [...squatClip()]; let wrong = 0, reps = 0;
    for (let k = 0; k < 40; k++) {
      const s = new Session([{ exercise: 'squat', sets: 2, reps: 20, rest: 45 }]);
      for (let i = k % 3; i < all.length; i += 3) if (rnd() > 0.25) for (const e of s.tick(all[i].t, all[i])) if (e.type === 'rep') { reps++; wrong += e.faults.length; }
    }
    expect(reps).toBeGreaterThan(260);
    expect(wrong).toBeLessThanOrEqual(3);
  });
});
