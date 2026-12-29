// What a video says about a set: the exercise, the weight, and how every rep went.
import { EXERCISES } from '../engine/exercises';
import type { FreeSet } from '../engine/freeplay';
import type { SetSummary } from '../engine/session';
import { plural } from './words';

/** One rep: when it was counted and what the count said then. `good` is null when nobody could judge it. */
export interface Told { end: number; count: number; good: boolean | null }
export interface Story { title: string; weight: string; sum: string; reps: Told[] }

export function story(set: SetSummary | FreeSet): Story {
  if (!('list' in set)) return { title: set.name, weight: '', sum: plural(set.reps.length, 'rep'), reps: set.reps.map((r, i) => ({ end: r.end, count: i + 1, good: null })) };
  const counts = EXERCISES[set.exercise].trust === 'counts'; let count = 0;
  const reps = set.list.map((r): Told => ({ end: r.rep.end, count: r.full ? ++count : count, good: counts ? null : r.why.length || !r.full ? false : Object.values(r.lights).includes(null) ? null : true }));
  const n = reps.length, many = (as: boolean | null) => reps.filter(r => r.good === as).length, good = many(true), unseen = many(null);
  return { title: set.name, weight: set.weight === undefined ? '' : `${set.weight} kg${set.kit === 'pair' ? ' in each hand' : ''}`, reps, sum: good === n ? plural(n, 'good rep') : !many(false) || unseen >= n / 2 ? plural(count, 'rep') : `${good} of ${n} good` }; // what nobody could judge isn't praised
}
