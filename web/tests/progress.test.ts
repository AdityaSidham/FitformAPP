import { describe, expect, it } from 'vitest';
import type { FreeSet } from '../src/engine/freeplay';
import type { Block } from '../src/engine/session';
import { fresh, type Kept, type Workout } from '../src/ui/past';
import { keepFree, keepSet, lifts, month, newBests, streak, totals } from '../src/ui/progress';
import { good, train } from './lift';

const day = (d: number, m = 11, hour = 18) => new Date(2026, m, d, hour).getTime();
const did = (at: number, ...sets: Kept[]): Workout => ({ at, kind: 'workout', room: 'hall', reps: sets.reduce((n, s) => n + (s.timed ? 0 : s.reps), 0), rows: sets.map(() => ({ name: 'x', count: 'y', more: '' })), sets });
const squat = (kg: number, reps: number, marks = 'g'.repeat(reps)): Kept => ({ ex: 'squat', kg, kit: 'bar', reps, marks });

describe('what is kept about a set', () => {
  const block = (more: Partial<Block>): Block => ({ exercise: 'squat', sets: 1, reps: 3, rest: 5, ...more });
  it('is short, with a letter for every rep', () => {
    const { set } = train([block({ weight: 100, kit: 'bar', depth: 90 })], [[...good('squat', 1), ...good('squat', 1, { peak: 118 }), ...good('squat', 2, { cave: 0.45 })]], { yaw: 15 });
    expect(keepSet(set)).toEqual({ ex: 'squat', kg: 100, kit: 'bar', depth: 90, reps: 3, marks: 'gxmm' });
  });
  it('knows how you stood at the bottom of a squat, in round numbers', () => {
    const { set } = train([block({ weight: 100, kit: 'bar', depth: 90 })], [good('squat', 3)], { yaw: 15 }); expect(keepSet(set, { thigh: 92.4567, shin: 34.04, stance: 0.41234 }).low).toEqual([92.5, 34, 0.41]); expect(keepSet(set, null)).not.toHaveProperty('low');
  });
  it('has no letters for reps nobody judges, and seconds for a plank', () => {
    expect(keepSet(train([block({ exercise: 'pushup' })], [good('pushup', 3)]).set)).toEqual({ ex: 'pushup', reps: 3 });
    expect(keepSet({ ...train([block({})], [good('squat', 3)]).set, exercise: 'plank', timed: true, reps: 42, list: [] })).toEqual({ ex: 'plank', timed: true, reps: 42 });
  });
  it('knows a movement from free mode, named or not', () => {
    const f = (exercise: FreeSet['exercise']): FreeSet => ({ exercise, name: 'x', reps: [1, 1, 1].map(range => ({ range, seconds: 1, usual: 1, sides: null, start: 0, end: 1 })) });
    expect(keepFree(f('jack'))).toEqual({ ex: 'jack', reps: 3 }); expect(keepFree(f(null))).toEqual({ ex: null, reps: 3 });
  });
});

describe('progress in one exercise', () => {
  const list = [did(day(10), squat(95, 5)), did(day(3), squat(100, 6), squat(100, 5, 'ggmmgx')), did(day(1), squat(80, 8), { ex: 'plank', reps: 30, timed: true })]; // newest first, as they're kept
  it('has a day for every workout with it, the oldest first', () => {
    const [s, p] = lifts(list); expect(s).toMatchObject({ ex: 'squat', kit: 'bar', name: 'Squat', measure: 'kg' }); expect(s.days.map(d => [d.at, d.value])).toEqual([[day(1), 80], [day(3), 100], [day(10), 95]]);
    expect(p).toMatchObject({ ex: 'plank', name: 'Plank', measure: 'seconds' }); expect(p.days[0].value).toBe(30);
  });
  it('finds the best one, and how many reps it was for', () => { const [s] = lifts(list); expect(s.best).toMatchObject({ at: day(3), value: 100, reps: 6 }); });
  it('dates a best from the first time', () => { expect(lifts([did(day(9), squat(100, 6)), ...list])[0].best.at).toBe(day(3)); expect(lifts([did(day(9), squat(100, 7)), ...list])[0].best.at).toBe(day(9)); });
  it('says how many reps had nothing to fix', () => { const [s] = lifts(list); expect(s.days.map(d => d.clean)).toEqual([[8, 8], [9, 12], [5, 5]]); });
  it('doesn’t claim that for reps nobody judged', () => { expect(lifts([did(day(1), { ex: 'pushup', reps: 9 })])[0].days[0].clean).toBeNull(); });
  it('keeps a bar, dumbbells and no weight apart, and only then says which', () => {
    const three = [did(day(2), squat(60, 5), { ex: 'squat', reps: 20 }), did(day(1), { ex: 'press', kg: 10, kit: 'pair', reps: 8 }, { ex: 'press', kg: 40, kit: 'bar', reps: 8 })];
    expect(lifts(three).map(l => l.name)).toEqual(['Squat with a bar', 'Squat without weight', 'Shoulder press with dumbbells', 'Shoulder press with a bar']);
    expect(lifts(three)[1]).toMatchObject({ measure: 'reps', best: { value: 20 } });
  });
  it('puts what you did last first, and leaves out what never counted', () => {
    expect(lifts([did(day(5), { ex: 'curl', kg: 8, kit: 'pair', reps: 10 }), ...list]).map(l => l.ex)).toEqual(['curl', 'squat', 'plank']); expect(lifts([did(day(5), squat(120, 0, 'xx'), { ex: null, reps: 5 })])).toEqual([]);
  });
  it('gets along with workouts from before this was kept', () => { const old = did(day(1)); delete old.sets; expect(lifts([old])).toEqual([]); expect(totals([old])).toEqual({ workouts: 1, reps: 0, kg: 0 }); });
});

describe('a new best', () => {
  const before = [did(day(3), squat(100, 6)), did(day(1), { ex: 'pushup', reps: 20 }, { ex: 'plank', timed: true, reps: 30 })];
  it('is heavier, more or longer than ever before', () => {
    expect(newBests(before, [squat(102.5, 3), { ex: 'pushup', reps: 25 }, { ex: 'plank', timed: true, reps: 45 }]).map(b => [b.ex, b.value, b.was])).toEqual([['squat', 102.5, 100], ['pushup', 25, 20], ['plank', 45, 30]]);
  });
  it('can be the same weight for more reps', () => { expect(newBests(before, [squat(100, 7)])).toMatchObject([{ ex: 'squat', value: 100, reps: 7, was: 100, wasReps: 6 }]); expect(newBests(before, [squat(100, 6)])).toEqual([]); });
  it('isn’t the first time you do something, and a lighter or missed one never is', () => { expect(newBests(before, [{ ex: 'curl', kg: 10, kit: 'pair', reps: 8 }, squat(60, 12), squat(140, 0, 'x')])).toEqual([]); expect(newBests([], [squat(100, 5)])).toEqual([]); });
  it('counts once a workout, with the best set', () => { expect(newBests(before, [squat(105, 3), squat(110, 2), squat(110, 1)])).toMatchObject([{ value: 110, reps: 2 }]); });
});

describe('the calendar', () => {
  it('has whole weeks, and empty places before the first and after the last day', () => {
    const w = month(2026, 11, 1); expect(w).toHaveLength(5); expect(w.every(r => r.length === 7)).toBe(true); // December 2026 starts on a Tuesday
    expect(w[0].map(d => d?.getDate() ?? null)).toEqual([null, 1, 2, 3, 4, 5, 6]); expect(w[4].map(d => d?.getDate() ?? null)).toEqual([28, 29, 30, 31, null, null, null]);
  });
  it('starts on Sunday where people expect that', () => { expect(month(2026, 11, 7)[0].map(d => d?.getDate() ?? null)).toEqual([null, null, 1, 2, 3, 4, 5]); });
  it('gets every month right, leap years and clock changes too', () => { for (let y = 2024; y < 2030; y++) for (let m = 0; m < 12; m++) for (const first of [1, 6, 7]) { const all = month(y, m, first).flat().filter(d => d !== null); expect(all.map(d => d.getDate())).toEqual(Array.from({ length: new Date(y, m + 1, 0).getDate() }, (_, i) => i + 1)); expect(all.every(d => d.getMonth() === m && d.getHours() === 0)).toBe(true); } });
  it('adds up a month', () => { expect(totals([did(day(3), squat(100, 5), { ex: 'curl', kg: 8, kit: 'pair', reps: 10 }, { ex: 'plank', timed: true, reps: 60 }), did(day(9), { ex: 'pushup', reps: 12 })])).toEqual({ workouts: 2, reps: 27, kg: 660 }); });
});

describe('weeks in a row', () => {
  const at = (...days: number[]) => days.map(d => did(day(d), squat(60, 5)));
  it('counts weeks with a workout, back from this one', () => { expect(streak(at(28, 21, 15), day(30), 1)).toBe(3); expect(streak(at(28, 27, 22), day(30), 1)).toBe(2); });
  it('doesn’t break just because this week has only begun', () => { expect(streak(at(20, 13, 8), day(23), 1)).toBe(2); expect(streak(at(20, 13), day(29), 1)).toBe(0); });
  it('goes across a new year and a clock change', () => { const w = [new Date(2027, 0, 5, 9), new Date(2026, 11, 30, 9), new Date(2026, 11, 24, 9)].map(d => did(d.getTime(), squat(60, 5))); expect(streak(w, new Date(2027, 0, 6).getTime(), 1)).toBe(3); const s = [new Date(2026, 2, 31, 9), new Date(2026, 2, 28, 23), new Date(2026, 2, 20, 0, 10)].map(d => did(d.getTime(), squat(60, 5))); expect(streak(s, new Date(2026, 3, 1).getTime(), 1)).toBe(3); });
  it('is nothing without workouts', () => { expect(streak([], day(1), 1)).toBe(0); });
});

describe('loading a copy', () => {
  const mine = [did(day(5), squat(100, 5)), did(day(3), squat(95, 5))];
  it('adds what isn’t there yet, in the right order', () => { const more = [did(day(4), squat(97.5, 5)), mine[1], did(day(9), squat(60, 5))], got = fresh(mine, more); expect(got.map(w => w.at)).toEqual([day(4), day(9)]); expect(fresh(mine, mine)).toEqual([]); expect(fresh([], [mine[0], { ...mine[0] }])).toHaveLength(1); });
});
