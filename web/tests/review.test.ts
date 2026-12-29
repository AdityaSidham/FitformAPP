import { describe, expect, it } from 'vitest';
import { EXERCISES, type ExerciseId } from '../src/engine/exercises';
import type { Frame } from '../src/engine/geometry';
import type { FreeSet } from '../src/engine/freeplay';
import { beats, best, ideal, next, together, travel, worth } from '../src/engine/review';
import type { Block } from '../src/engine/session';
import { good, lift, train } from './lift';
import { VIEW, WRONG } from './wrong';

const block = (exercise: ExerciseId, sets: number, reps: number, more: Partial<Block> = {}): Block => ({ exercise, sets, reps, rest: 5, ...more });

describe('how far a rep went', () => {
  it('is 1 where reps start to count, so a counted rep never looks short of its target', () => {
    for (const ex of ['squat', 'deadlift', 'press', 'curl', 'row', 'lunge', 'raise', 'jack', 'bridge'] as const) for (const how of [{}, ...WRONG.filter(w => w[0] === ex).map(w => w[2])]) {
      const { set } = lift(ex, [...good(ex, 2), ...good(ex, 2, how)]); expect(set.list.length, ex).toBeGreaterThan(3);
      for (const r of set.list) if (r.far !== null) expect(travel(set, r.far) >= 1, `${ex} ${JSON.stringify(how)} ${r.far}`).toBe(r.full);
    }
  });
  it('is that also for reps just short of the target, and with a slow camera', () => {
    const seen = { counted: 0, not: 0, close: 0, unsure: 0 };
    for (const ex of ['squat', 'press', 'curl', 'lunge'] as const) for (const fps of [30, 12, 8]) {
      const { full, grace, dir } = EXERCISES[ex], { set } = lift(ex, Array.from({ length: 9 }, (_, i) => good(ex, 1, { peak: full - dir * grace * (i / 4 - 0.25) })[0]), { fps });
      for (const r of set.list) if (r.far !== null) { const k = travel(set, r.far); expect(k >= 1, `${ex} at ${fps}: ${r.far}`).toBe(r.full); seen[r.full ? 'counted' : 'not']++; if (r.full && (r.rep.extreme - full) * dir < 0) seen.close++; if (r.full && (r.rep.extreme - full) * dir < -grace) seen.unsure++; }
    }
    expect(seen.counted).toBeGreaterThan(20); expect(seen.not).toBeGreaterThan(8); expect(seen.close).toBeGreaterThan(8); expect(seen.unsure).toBeGreaterThan(2); // turned between two pictures
  });
  it('follows your own depth', () => {
    const at = (depth: number) => train([block('squat', 1, 3, { depth })], [good('squat', 3, { peak: 92 })]).set, far = (s: ReturnType<typeof at>) => travel(s, s.list[0].far!);
    expect(far(at(115))).toBeGreaterThan(far(at(100))); expect(far(at(75))).toBeLessThan(1);
  });
});

describe('the rep worth looking at', () => {
  it('is the first one with the set’s main mistake', () => {
    expect(best(lift('squat', [...good('squat', 1), ...good('squat', 1, { peak: 118 }), ...good('squat', 1), ...good('squat', 2, { cave: 0.45 }), ...good('squat', 1)], { yaw: 15 }).set)).toEqual({ rep: 3, why: 'knees' });
  });
  it('is the last one with a red light when no mistake stands out', () => {
    expect(best(lift('squat', [...good('squat', 2), ...good('squat', 1, { peak: 118 }), ...good('squat', 1)]).set)).toEqual({ rep: 2, why: 'shallow' });
    expect(best(lift('squat', [...good('squat', 2), ...good('squat', 2, { down: 0.22 }), ...good('squat', 1)], { fps: 60 }).set)).toEqual({ rep: 3, why: 'drop' });
  });
  it('is your fullest one when nothing was wrong', () => {
    expect(best(lift('squat', [...good('squat', 1), ...good('squat', 1, { peak: 72 }), ...good('squat', 2)]).set)).toEqual({ rep: 1, why: null });
    expect(best(lift('press', [...good('press', 2), ...good('press', 1, { peak: 176 }), ...good('press', 1, { peak: 160 })]).set)).toEqual({ rep: 2, why: null });
  });
  it('is none when there are no reps to look at', () => { expect(best(train([block('plank', 1, 3)], [[]]).set)).toBeNull(); });
});

describe('your best rep', () => {
  it('is the one that went furthest, of those with nothing to fix', () => {
    const { set } = lift('squat', [...good('squat', 1), ...good('squat', 1, { peak: 80 }), ...good('squat', 2, { peak: 72, cave: 0.45 }), ...good('squat', 1)], { yaw: 15 }); expect(set.list.map(r => r.why.length)).toEqual([0, 0, 1, 1, 0]); expect(ideal(set)).toBe(1);
  });
  it('is none when every rep had something to fix, or when they’re only counted', () => {
    expect(ideal(lift('squat', good('squat', 3, { peak: 118 })).set)).toBeNull(); expect(ideal(lift('pushup', good('pushup', 4)).set)).toBeNull(); expect(ideal(train([block('plank', 1, 3)], [[]]).set)).toBeNull();
  });
});

describe('what to watch while you rest', () => {
  it('is the rep with the mistake, on its own', () => { expect(worth(lift('squat', [...good('squat', 2), ...good('squat', 1, { peak: 118 }), ...good('squat', 1)]).set)).toEqual({ rep: 2, why: 'shallow', next: null }); });
  it('is your last rep next to your best, when nothing was wrong', () => { expect(worth(lift('squat', [...good('squat', 1), ...good('squat', 1, { peak: 76 }), ...good('squat', 2)]).set)).toEqual({ rep: 3, why: null, next: 1 }); });
  it('is your best one alone when that was the last, or when nobody judges them', () => {
    expect(worth(lift('squat', [...good('squat', 2), ...good('squat', 1, { peak: 76 })]).set)).toEqual({ rep: 2, why: null, next: null }); expect(worth(lift('pushup', good('pushup', 3)).set)).toMatchObject({ why: null, next: null }); expect(worth(train([block('plank', 1, 3)], [[]]).set)).toBeNull();
  });
  it('knows your fullest rep in free mode too', () => { const free = (...ranges: (number | null)[]): FreeSet => ({ exercise: 'row', name: 'x', reps: ranges.map(range => ({ range, seconds: 1, usual: 1, sides: null, start: 0, end: 1 })) }); expect(ideal(free(0.8, 1, 0.9))).toBe(1); expect(ideal(free(null, 0.7))).toBe(1); expect(ideal(free(null, null))).toBeNull(); });
});

describe('two reps side by side', () => {
  const film = (long: number) => Array.from({ length: 31 }, (_, i) => ({ t: 5 + (long * i) / 30 })), slow = beats(film(4), { start: 5.25, peak: 7.5, end: 8.8 }), quick = beats(film(2), { start: 5.25, peak: 5.9, end: 6.8 });
  it('start, turn and end together, however fast they were', () => {
    expect(slow.map(b => b.toFixed(3))).toEqual(['0.063', '0.625', '0.950']); slow.forEach((at, i) => expect(together(at, slow, quick)).toBeCloseTo(quick[i], 6)); expect(together(0, slow, quick)).toBe(0); expect(together(1, slow, quick)).toBeCloseTo(1, 6);
  });
  it('never run backwards or jump', () => { for (const [a, b] of [[slow, quick], [quick, slow], [slow, slow]]) for (let k = 0, was = 0; k <= 1; k += 0.01) { const now = together(k, a, b); expect(now).toBeGreaterThanOrEqual(was); expect(now - was).toBeLessThan(0.05); was = now; } });
  it('cope with a film that starts late or stops early', () => { const cut = beats(film(1), { start: 4.8, peak: 5.4, end: 6.3 }); expect(cut).toEqual([0, expect.closeTo(0.4, 6), 1]); expect(together(0.5, slow, cut)).toBeGreaterThan(0.2); expect(Number.isFinite(together(0, cut, slow)) && Number.isFinite(together(1, cut, slow))).toBe(true); });
});

describe('the one thing to work on', () => {
  const knees = { cave: 0.45 }, front = { yaw: 15 };
  it('is the mistake you made most, counted over every set of that exercise', () => {
    const { sets } = train([block('squat', 2, 5), block('curl', 1, 4)], [[...good('squat', 3), ...good('squat', 2, knees)], [...good('squat', 1), ...good('squat', 3, knees), ...good('squat', 1)], [...good('curl', 2), ...good('curl', 2, { lean: 24 })]], front);
    expect(next(sets)).toEqual({ kind: 'fix', exercise: 'squat', why: 'knees', n: 5, of: 10, set: 1, rep: 1 }); // the second set has more of it to show
  });
  it('is not something seen only once', () => {
    const { sets } = train([block('squat', 1, 4)], [[...good('squat', 2), ...good('squat', 1, knees), ...good('squat', 1)]], front); expect(next(sets).kind).toBe('more');
  });
  it('is going slower, when that’s all there is', () => {
    const { sets } = lift('squat', [...good('squat', 2), ...good('squat', 3, { down: 0.22 })], { fps: 60 }); expect(next(sets)).toMatchObject({ kind: 'fix', why: 'drop', n: 3, of: 5 });
  });
  it('is where you stand, when the camera couldn’t judge more than half of your reps', () => {
    expect(next(lift('row', good('row', 4), { yaw: 0 }).sets)).toEqual({ kind: 'unseen', exercise: 'row', light: 'form', n: 4, of: 4 });
    const dim = (f: Frame): Frame => ({ ...f, world: f.world.map((p, i) => (i > 24 ? { ...p, visibility: 0.52 } : p)) }); expect(next(lift('squat', good('squat', 4), { change: dim }).sets)).toMatchObject({ kind: 'unseen', light: 'depth', n: 4, of: 4 });
  });
  it('is a little more, when everything was white', () => {
    expect(next(train([block('squat', 1, 4, { weight: 100, kit: 'bar' })], [good('squat', 4)]).sets)).toEqual({ kind: 'more', exercise: 'squat', kg: 2.5 });
    expect(next(train([block('curl', 1, 4, { weight: 8, kit: 'pair' })], [good('curl', 4)]).sets)).toEqual({ kind: 'more', exercise: 'curl', kg: 1 });
    expect(next(lift('squat', good('squat', 4)).sets)).toEqual({ kind: 'more', exercise: 'squat' });
    expect(next(train([block('squat', 1, 4, { weight: 200, kit: 'bar' })], [good('squat', 4)]).sets)).toEqual({ kind: 'more', exercise: 'squat' }); // the bar doesn't go any heavier
  });
  it('doesn’t ask for more when you stopped before the end', () => { expect(next(train([block('squat', 2, 5)], [good('squat', 5), good('squat', 2)], { stop: 34 }).sets)).toEqual({ kind: 'steady' }); });
  it('says when an exercise is only counted', () => { expect(next(lift('pushup', good('pushup', 4), { yaw: VIEW.side }).sets)).toEqual({ kind: 'counted', exercise: 'pushup' }); });
  it('knows about hips in a plank', () => {
    const { sets } = lift('squat', good('squat', 2)), plank = { ...sets[0], exercise: 'plank' as const, name: 'Plank', timed: true as const, target: 30, reps: 30, list: [], faults: { sag: 2 }, mainFault: 'sag' as const };
    expect(next([plank])).toEqual({ kind: 'fix', exercise: 'plank', why: 'sag', n: 2, of: 0, set: 0, rep: -1 }); expect(next([{ ...plank, faults: {}, mainFault: null }])).toEqual({ kind: 'more', exercise: 'plank' });
  });
  it('never blames an exercise that was fine', () => {
    for (const ex of Object.keys(EXERCISES) as ExerciseId[]) if (!EXERCISES[ex].timed) expect(next(lift(ex, good(ex, 4)).sets).kind, ex).not.toBe('fix');
  });
});
