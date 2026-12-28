// Looks back over a finished workout: which rep to watch again, and the one thing to work on.
import { EXERCISES, gear, type ExerciseId } from './exercises';
import type { SetSummary } from './session';
import { isFault, lightsFor, reasons, type LightName, type Reason } from './verdict';

/** How far a rep went, where 1 is the point it has to reach to count. The camera isn't exact, so that's a little before the depth you chose. */
export function travel(set: Pick<SetSummary, 'exercise' | 'fullRange'>, far: number): number { const ex = EXERCISES[set.exercise]; return (far - ex.rest) / (set.fullRange - ex.dir * ex.grace - ex.rest); }

/** The rep to watch again: the first with the set's main mistake, else the last with a red light, else the one that went furthest. */
export function best(set: SetSummary): { rep: number; why: Reason | null } | null {
  const { list, mainFault } = set, { dir } = EXERCISES[set.exercise]; if (!list.length) return null;
  const main = mainFault ? list.findIndex(r => r.why.includes(mainFault)) : -1; if (main >= 0) return { rep: main, why: mainFault };
  const red = list.map(r => r.why.length > 0).lastIndexOf(true); if (red >= 0) return { rep: red, why: list[red].why[0] };
  return { rep: list.reduce((top, r, i) => ((r.rep.extreme - list[top].rep.extreme) * dir > 0 ? i : top), 0), why: null };
}

/** What to do about it next time. */
export type Next =
  /** A mistake, made in `n` of `of` reps, and where to see it. A plank has no reps, so there `n` is how often it happened. */
  | { kind: 'fix'; exercise: ExerciseId; why: Reason; n: number; of: number; set: number; rep: number }
  /** The camera couldn't judge this light in most reps. */
  | { kind: 'unseen'; exercise: ExerciseId; light: LightName; n: number; of: number }
  /** Everything was right: more weight if there's any left, otherwise more reps. */
  | { kind: 'more'; exercise: ExerciseId; kg?: number }
  /** Everything was right, but you stopped early. */
  | { kind: 'steady' }
  /** Nothing here gets judged. */
  | { kind: 'counted'; exercise: ExerciseId };

export function next(sets: SetSummary[]): Next {
  const all = [...new Set(sets.map(s => s.exercise))].map(exercise => ({ exercise, ex: EXERCISES[exercise], mine: sets.map((s, set) => ({ s, set })).filter(x => x.s.exercise === exercise) })), judged = all.filter(a => a.ex.trust !== 'counts');
  const fixes = judged.flatMap(({ exercise, ex, mine }) => {
    const reps = mine.flatMap(x => x.s.list), made = new Set<Reason>(ex.timed ? mine.flatMap(x => Object.keys(x.s.faults) as Reason[]) : reps.flatMap(r => r.why));
    return reasons(ex).filter(why => made.has(why)).map(why => {
      const each = mine.map(x => ({ ...x, n: ex.timed ? (isFault(why) && x.s.faults[why]) || 0 : x.s.list.filter(r => r.why.includes(why)).length })), most = each.reduce((a, b) => (b.n > a.n ? b : a));
      return { kind: 'fix' as const, exercise, why, n: each.reduce((sum, x) => sum + x.n, 0), of: reps.length, set: most.set, rep: most.s.list.findIndex(r => r.why.includes(why)) };
    });
  });
  if (fixes.length) return fixes.reduce((a, b) => (b.n > a.n ? b : a));
  for (const { exercise, ex, mine } of judged) {
    const reps = mine.flatMap(x => x.s.list), dark = lightsFor(ex).map(light => ({ light, n: reps.filter(r => r.lights[light] === null).length })).sort((a, b) => b.n - a.n)[0];
    if (dark && dark.n > reps.length / 2) return { kind: 'unseen', exercise, light: dark.light, n: dark.n, of: reps.length };
  }
  if (!judged.length) return { kind: 'counted', exercise: all[0].exercise };
  if (sets.some(s => s.reps < s.target)) return { kind: 'steady' };
  const { exercise, mine } = judged[0], { s } = mine[mine.length - 1], g = s.weight === undefined ? undefined : gear(exercise, s.kit);
  return { kind: 'more', exercise, ...(g && s.weight! + g.step <= g.most && { kg: g.step }) };
}
