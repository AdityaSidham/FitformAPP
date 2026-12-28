import { describe, expect, it } from 'vitest';
import type { Kept, Workout } from '../src/ui/past';
import { entry, liftCards, sumUp, weekdays } from '../src/ui/history';
import { newBests } from '../src/ui/progress';
import { bestText, LANG } from '../src/ui/words';

const now = new Date(2026, 11, 28, 12).getTime(), day = (d: number, m = 11, y = 2026) => new Date(y, m, d, 18).getTime(), long = (d: number, m = 11) => new Date(2026, m, d).toLocaleDateString(LANG, { day: 'numeric', month: 'long' });
const did = (at: number, ...sets: Kept[]): Workout => ({ at, kind: 'workout', room: 'hall', reps: sets.reduce((n, s) => n + (s.timed ? 0 : s.reps), 0), rows: sets.map((s, i) => ({ name: `${s.ex}, set ${i + 1}`, count: '', more: '' })), sets });
const squat = (kg: number, reps: number, marks = 'g'.repeat(reps)): Kept => ({ ex: 'squat', kg, kit: 'bar', reps, marks });
const pushes = (...n: number[]): Kept[] => n.map(reps => ({ ex: 'pushup', reps })), planks = (...n: number[]): Kept[] => n.map(reps => ({ ex: 'plank', timed: true, reps }));

describe('an exercise in past workouts', () => {
  const [c] = liftCards([did(day(10), squat(95, 5)), did(day(3), squat(100, 6), squat(100, 5, 'ggmmgx')), did(day(1), squat(80, 8), squat(90, 1))], now);
  it('leads with the best, and when that was', () => { expect(c).toMatchObject({ name: 'Squat', count: '100 kg', note: `Best on ${long(3)}, for 6 reps.`, high: '100 kg', low: '90 kg' }); });
  it('has a point for every day, between the lowest and the best', () => { expect(c.points.map(p => p.y)).toEqual([0, 1, 0.5]); expect(c.points.map(p => p.head)).toEqual([new Date(2026, 11, 1).toLocaleDateString(LANG, { day: 'numeric', month: 'short' }), '3', '10']); expect(c.points.map(p => p.clean)).toEqual([1, 0.75, 1]); });
  it('says what you did that day', () => {
    expect(c.points[1]).toMatchObject({ title: `${long(3)}: 100 kg, your best`, text: '6 and 5 reps.', numbers: '9 of 12 with nothing to fix.' });
    expect(c.points[0]).toMatchObject({ title: `${long(1)}: 90 kg`, text: '80 kg for 8 and 90 kg for 1.', numbers: '9 of 9 with nothing to fix.' });
    expect(c.points[1].label).toBe(`${long(3)}: 100 kg, your best. 6 and 5 reps. 9 of 12 with nothing to fix.`);
  });
  it('counts reps where there’s no weight, and seconds for a plank', () => {
    const [p, k] = liftCards([did(day(4), ...pushes(20, 18, 15), ...planks(75, 40)), did(day(2), ...pushes(12), ...planks(30))], now);
    expect(p).toMatchObject({ name: 'Push-up', count: '20 reps', note: `Best on ${long(4)}.`, high: '20 reps', low: '12 reps' }); expect(p.points[1]).toMatchObject({ text: 'Sets of 20, 18 and 15.', numbers: '', clean: null }); expect(p.points[0].text).toBe('One set.');
    expect(k).toMatchObject({ count: '1:15', high: '1:15', low: '30 s' }); expect(k.points[1]).toMatchObject({ title: `${long(4)}: 1:15, your best`, text: 'Held for 1:15 and 40 s.' });
  });
  it('names the month only where a new one begins', () => { const short = (d: number, m: number) => new Date(2026, m, d).toLocaleDateString(LANG, { day: 'numeric', month: 'short' }); expect(liftCards([did(day(2), squat(60, 5)), did(day(1), squat(60, 5)), did(day(28, 10), squat(60, 5)), did(day(20, 10), squat(60, 5))], now)[0].points.map(p => p.head)).toEqual([short(20, 10), '28', short(1, 11), '2']); });
  it('says it short when every set was alike', () => { expect(liftCards([did(day(4), squat(60, 5), squat(60, 5)), did(day(3), ...pushes(12, 12, 12)), did(day(2), ...planks(30, 30))], now).map(c => c.points[0].text)).toEqual(['2 sets of 5.', '3 sets of 12.', '2 times 30 s.']); });
  it('says each hand for dumbbells', () => { const [d] = liftCards([did(day(4), { ex: 'curl', kg: 8, kit: 'pair', reps: 10 })], now); expect(d).toMatchObject({ count: '8 kg each', note: `Best on ${long(4)}, for 10 reps.` }); expect(d.points[0]).toMatchObject({ y: 1, title: `${long(4)}: 8 kg in each hand, your best` }); });
  it('draws a level line when nothing changed', () => { expect(liftCards([did(day(4), squat(60, 5)), did(day(2), squat(60, 5))], now)[0]).toMatchObject({ low: null, points: [{ y: 1 }, { y: 1 }] }); });
  it('says the year when it’s another one', () => { expect(liftCards([did(day(4, 5, 2025), squat(60, 5))], now)[0].note).toMatch(/2025/); });
});

describe('a month in a sentence', () => {
  it('says how much you did', () => {
    expect(sumUp([did(day(3), squat(100, 5)), did(day(9), squat(100, 6))], new Date(2026, 11, 1), 3)).toEqual(['2 workouts in December.', '11 reps and 1,100 kg lifted. That’s 3 weeks in a row.']);
    expect(sumUp([did(day(3), ...pushes(12))], new Date(2026, 11, 1), 1)).toEqual(['1 workout in December.', '12 reps.']); expect(sumUp([did(day(3), ...planks(60))], new Date(2026, 11, 1), 0)).toEqual(['1 workout in December.', '']);
    expect(sumUp([], new Date(2026, 6, 1), 0)).toEqual(['No workouts in July.', '']);
  });
});

describe('one workout', () => {
  const rows = (...r: [name: string, count?: string][]) => r.map(([name, count = '']) => ({ name, count, more: '' }));
  it('is a line for every exercise', () => {
    const w = { ...did(day(1), squat(100, 8), squat(100, 7, 'gggmgggx'), squat(100, 6), { ex: 'curl', kg: 10, kit: 'pair', reps: 10 }, { ex: 'curl', kg: 10, kit: 'pair', reps: 10 }, ...planks(75)), rows: rows(['Squat, set 1'], ['Squat, set 2'], ['Squat, set 3'], ['Curl, set 1'], ['Curl, set 2'], ['Plank, set 1']) };
    expect(entry(w)).toEqual([{ name: 'Squat', weight: '100 kg', count: '8, 7 and 6 reps', marks: 'gggggggggggmgggxgggggg' }, { name: 'Curl', weight: '10 kg each', count: '2 sets of 10', marks: '' }, { name: 'Plank', weight: '', count: '1:15', marks: '' }]);
  });
  it('starts a new line when the weight changes', () => { expect(entry({ ...did(day(1), squat(100, 5), squat(110, 3), squat(110, 1)), rows: rows(['Squat, set 1'], ['Squat, set 2'], ['Squat, set 3']) }).map(l => `${l.weight} ${l.count}`)).toEqual(['100 kg 5 reps', '110 kg 3 and 1 reps']); });
  it('keeps the names free mode gave', () => { expect(entry({ ...did(day(1), { ex: 'jack', reps: 12 }, { ex: null, reps: 1 }), rows: rows(['Jumping jack', '12 reps'], ['Front raise', '1 rep']) }).map(l => [l.name, l.count])).toEqual([['Jumping jack', '12 reps'], ['Front raise', '1 rep']]); });
  it('still reads the ones from before', () => { const old = { ...did(day(1)), rows: rows(['Squat, set 1', '8 of 8'], ['Squat, set 2', '7 of 8'], ['Your movement', '9 reps']) }; delete old.sets; expect(entry(old)).toEqual([{ name: 'Squat', weight: '', count: '8 of 8 and 7 of 8', marks: '' }, { name: 'Your movement', weight: '', count: '9 reps', marks: '' }]); });
  it('says when nothing of a set counted', () => { expect(entry({ ...did(day(1), squat(100, 0, 'xx')), rows: rows(['Squat, set 1']) })[0].count).toBe('0 reps'); });
});

describe('the days of the week', () => { it('start where the calendar does', () => { const names = (l: string) => weekdays(1, l).map(d => d.long); expect(names('en-GB')).toEqual(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']); expect(weekdays(7, 'en-US')[0]).toEqual({ long: 'Sunday', short: 'S' }); }); });

describe('a new best, in words', () => {
  const said = (before: Kept, now: Kept) => newBests([did(day(1), before)], [now]).map(bestText)[0];
  it('says what it was before', () => {
    expect(said(squat(100, 5), squat(102.5, 3))).toBe('New best: squat with 102.5 kg. It was 100.'); expect(said(squat(100, 5), squat(100, 7))).toBe('New best: 7 squats with 100 kg. It was 5.');
    expect(said({ ex: 'press', kg: 10, kit: 'pair', reps: 8 }, { ex: 'press', kg: 12, kit: 'pair', reps: 8 })).toBe('New best: shoulder press with 12 kg in each hand. It was 10.');
    expect(said(pushes(20)[0], pushes(25)[0])).toBe('New best: 25 push-ups in a set. It was 20.'); expect(said(planks(45)[0], planks(75)[0])).toBe('New best: held a plank for 1:15. It was 45 s.');
  });
});
