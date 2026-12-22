import { describe, expect, it } from 'vitest';
import { EXERCISES, type ExerciseId } from '../src/engine/exercises';
import { DEMO, DrawnLifter } from '../src/engine/demo';
import { film, still, type Camera, type ScriptedRep } from '../src/engine/figure';
import { angleAt, trunkLean, turnedAway, type Frame, type Landmark } from '../src/engine/geometry';
import { CuePicker } from '../src/engine/cues';
import { Session, type Block, type SessionEvent } from '../src/engine/session';
import squat45 from './fixtures/squat-45deg.json';

const FPS = 25;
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
    const [front, ...rest] = [0, 30, 60, 90].map(yaw => EXERCISES.squat.angle(film(0, { exercise: 'squat', angle: 90, lean: 40 }, cam(yaw, clean)).world));
    for (const angle of rest) expect(angle).toBeCloseTo(front, 6);
    expect(Math.abs(front - 90)).toBeLessThan(7); // knees wider than hips close the 3D angle a little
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
    const blank: Landmark = { x: 0, y: 0, z: 0, visibility: 0 };
    let last = 0;
    const feed = (row: (number | number[])[], t: number) => {
      const world = Array.from({ length: 33 }, () => blank);
      squat45.joints.forEach((j, i) => { const [x, y, z, visibility] = row[i + 1] as number[]; world[j] = { x, y, z, visibility }; });
      const f: Frame = { t, world, image: world };
      for (const e of session.tick(t, f)) if (e.type === 'say') said.push(e.line);
      last = t;
    };
    const rows = squat45.frames as unknown as (number | number[])[][];
    // The clip starts mid-set, so hold its standing frame first while the coach sets up.
    for (let t = 0; t < 2; t += 1 / 15) feed(rows[4], t);
    for (const r of rows) feed(r, 2 + (r[0] as number));
    const end = last;
    for (let t = end; t < end + 1; t += 1 / 15) feed(rows[4], t + 1 / 15);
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
    expect(faulty('squat', 85, { down: 0.35 })).toContain('cue.dive');
    expect(faulty('squat', 85, { cave: 0.45 }, 5)).toContain('cue.knees');
    expect(faulty('press', 172, { lean: 28 })).toContain('cue.arch');
    expect(faulty('curl', 35, { swing: 25 })).toContain('cue.swing');
    expect(faulty('curl', 35, { drift: 55 })).toContain('cue.elbows');
  });
  it('does not judge the knees from the side, where the camera cannot tell', () => {
    expect(faulty('squat', 85, { cave: 0.45 }, 75)).not.toContain('cue.knees');
  });
  it('does not call a normal squat fast when the camera is slow', () => {
    for (const fps of [5, 7, 10, 30]) {
      const session = new Session(one('squat', 6)), lifter = new DrawnLifter(session, [good(85, 6, { down: 1.0 })], cam()), said: string[] = [];
      for (let t = 0; t < 60 && session.phase !== 'done'; t += 1 / fps) for (const e of session.tick(t, lifter.frame(t))) if (e.type === 'say') said.push(e.line);
      expect(session.summaries[0].reps).toBe(6);
      expect(said).not.toContain('cue.dive');
    }
  });
  it('leaves a long pause mid-rep out of the tempo', () => {
    const { session } = run(one('squat', 5), [[...good(85, 4), { peak: 85, down: 1.1, up: 20 }]]);
    expect(session.summaries[0]).toMatchObject({ reps: 5, slowdown: 0 });
    expect(session.summaries[0].liftSeconds).toBeLessThan(2);
  });
  it('notices when your form changes from your own usual', () => {
    const said = run(one('squat', 6), [[...good(85, 3), ...good(85, 3, { lean: 18 })]]).said;
    expect(said).toContain('cue.lean');
  });
  it('speaks at most every second rep, and drops a cue after three tries', () => {
    const p = new CuePicker();
    expect(Array.from({ length: 9 }, () => p.next(['lean'], true))).toEqual(['cue.lean', null, 'cue.lean', null, 'cue.lean', null, null, null, null]);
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
  it('the demo workout shows a cue, a fix and a finish', () => {
    const { said, session } = run(DEMO.plan, DEMO.sets);
    expect(session.summaries.map(s => [s.reps, s.notCounted, s.mainFault])).toEqual([[4, 2, 'shallow'], [4, 0, null], [4, 0, null]]);
    for (const line of ['cue.shallow', 'praise.fixed', 'cue.swing', 'finish']) expect(said).toContain(line);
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
