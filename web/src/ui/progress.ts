// Works out progress from finished workouts: the calendar, the bests, and how each exercise is going.
import { EXERCISES, type ExerciseId, type Kit } from '../engine/exercises';
import type { FreeSet } from '../engine/freeplay';
import type { lowest } from '../engine/loads';
import type { SetSummary } from '../engine/session';
import type { Kept, Workout } from './past';

/** What stays of a set once the workout is over. `low` is how you stood at the bottom of a squat. */
export const keepSet = (s: SetSummary, low?: ReturnType<typeof lowest>): Kept => ({
  ex: s.exercise, reps: s.reps, ...(s.timed && { timed: true as const }), ...(s.weight !== undefined && { kg: s.weight, kit: s.kit ?? 'bar' }), ...(s.depth !== undefined && { depth: s.depth }),
  ...(EXERCISES[s.exercise].trust !== 'counts' && s.list.length > 0 && { marks: s.list.map(r => (!r.full ? 'x' : r.why.length ? 'm' : 'g')).join('') }), ...(low && { low: [Math.round(low.thigh * 10) / 10, Math.round(low.shin * 10) / 10, Math.round(low.stance * 100) / 100] as Kept['low'] }),
});
export const keepFree = (f: FreeSet): Kept => ({ ex: f.exercise, reps: f.reps.length });

/** One exercise in one workout: its best set, and how many of its reps had nothing to fix. */
export interface Day { at: number; value: number; reps: number; sets: Kept[]; clean: [good: number, of: number] | null }
/** One exercise over time, the oldest day first. With a bar and with dumbbells are two, because their weights don't compare. */
export interface Lift { ex: ExerciseId; kit?: Kit; name: string; measure: 'kg' | 'reps' | 'seconds'; days: Day[]; best: Day }

const key = (k: Kept) => `${k.ex} ${k.kg === undefined ? '' : k.kit ?? 'bar'}`, beats = (a: { value: number; reps: number }, b: { value: number; reps: number }) => a.value > b.value || (a.value === b.value && a.reps > b.reps);
/** Every exercise there is something to say about. What you did last comes first. */
export function lifts(list: Workout[]): Lift[] {
  const found = new Map<string, Lift>();
  for (const w of list) for (const k of new Set((w.sets ?? []).filter(s => s.ex && s.reps).map(key))) {
    const sets = w.sets!.filter(s => key(s) === k), { ex, kg, kit, timed } = sets[0], measure = kg !== undefined ? 'kg' : timed ? 'seconds' : 'reps';
    const top = sets.filter(s => s.reps).map(s => ({ value: measure === 'kg' ? s.kg! : s.reps, reps: s.reps })).reduce((a, b) => (beats(b, a) ? b : a)), marks = sets.map(s => s.marks ?? '').join('');
    const day: Day = { at: w.at, ...top, sets, clean: marks ? [marks.replaceAll(/[^g]/g, '').length, marks.length] : null }, l = found.get(k);
    if (l) { l.days.unshift(day); if (!beats(l.best, day)) l.best = day; } else found.set(k, { ex: ex!, ...(kg !== undefined && { kit: kit ?? 'bar' }), name: '', measure, days: [day], best: day });
  }
  const all = [...found.values()];
  for (const l of all) l.name = `${EXERCISES[l.ex].name}${all.filter(o => o.ex === l.ex).length < 2 ? '' : l.kit === 'pair' ? ' with dumbbells' : l.kit ? ' with a bar' : ' without weight'}`;
  return all;
}

export interface Best { ex: ExerciseId; kit?: Kit; measure: Lift['measure']; value: number; reps: number; was: number; wasReps: number }
/** What you did better than ever before. The first time you do something isn't a best yet. */
export function newBests(before: Workout[], sets: Kept[]): Best[] {
  const old = lifts(before), now = lifts([{ at: 0, kind: 'workout', room: 'hall', reps: 0, rows: [], sets }]);
  return now.flatMap(({ ex, kit, measure, best }) => { const was = old.find(o => o.ex === ex && o.kit === kit && o.measure === measure)?.best; return was && beats(best, was) ? [{ ex, kit, measure, value: best.value, reps: best.reps, was: was.value, wasReps: was.reps }] : []; });
}

/** Added up. A dumbbell in each hand counts twice. */
export const totals = (list: Workout[]) => ({ workouts: list.length, reps: list.reduce((n, w) => n + w.reps, 0), kg: Math.round(list.flatMap(w => w.sets ?? []).reduce((n, s) => n + (s.reps * (s.kg ?? 0) * (s.kit === 'pair' ? 2 : 1)), 0)) });

/** The weeks of a month. `first` is the day a week starts on, from 1 for Monday to 7 for Sunday. */
export function month(year: number, m: number, first: number): (Date | null)[][] {
  const before = (new Date(year, m, 1).getDay() - first + 7) % 7, days = new Date(year, m + 1, 0).getDate(), weeks: (Date | null)[][] = [];
  for (let d = 1 - before; d <= days; d += 7) weeks.push(Array.from({ length: 7 }, (_, i) => (d + i < 1 || d + i > days ? null : new Date(year, m, d + i))));
  return weeks;
}
/** How many weeks in a row had a workout. The week that's going on now doesn't break it. */
export function streak(list: Workout[], now: number, first: number): number {
  const week = (t: number) => { const d = new Date(t); return Math.floor(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate() - ((d.getDay() - first + 7) % 7)) / 6048e5); }, weeks = new Set(list.map(w => week(w.at)));
  let w = week(now), n = 0; if (!weeks.has(w)) w--; while (weeks.has(w--)) n++; return n;
}
