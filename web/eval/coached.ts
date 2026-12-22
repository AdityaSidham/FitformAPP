// Scores the coached exercises on recorded sets: how many reps the coach counts, and how many it finds fault with.
import type { Clip } from './count';
import { Clean } from '../src/engine/clean';
import { CuePicker } from '../src/engine/cues';
import type { Frame } from '../src/engine/geometry';
import { EXERCISES, type ExerciseId, type FaultId, type Rep } from '../src/engine/exercises';
import { RepCounter } from '../src/engine/reps';

export const COACHED: Record<string, ExerciseId> = { squat: 'squat', 'push-up': 'pushup', 'jumping jack': 'jack', 'sit-up': 'situp' };

/** The recordings start and stop in the middle of a set, so nobody has to stand still first. The app keeps watching before and
 *  after, so the first and last picture are held for a moment. */
export function held(frames: Frame[], before = 1.4, after = 0.8, step = 1 / 15): Frame[] {
  const a = frames[0], b = frames[frames.length - 1], still = (f: Frame, from: number, n: number) => Array.from({ length: n }, (_, i) => ({ ...f, t: from + i * step }));
  return a ? [...still(a, a.t - before, Math.round(before / step)), ...frames, ...still(b, b.t + step, Math.round(after / step))] : [];
}

export function coach(clip: Clip, id: ExerciseId = COACHED[clip.action], make = (x: ExerciseId) => new RepCounter(EXERCISES[x])) {
  const c = make(id), f = new Clean(), cues = new CuePicker(), reps: { rep: Rep; faults: FaultId[]; sure: FaultId[] }[] = []; let counted = 0;
  const take = (events: ReturnType<RepCounter['update']>) => {
    for (const e of events) if (e.type === 'count') counted++; else if (e.type === 'rep') { const faults = EXERCISES[id].trust === 'counts' ? [] : EXERCISES[id].faults(e.rep, Infinity); reps.push({ rep: e.rep, faults, sure: cues.next(faults, e.rep.full).sure }); }
  };
  for (const frame of held(clip.frames)) take(c.update(f.apply(frame)));
  take(c.flush());
  return { counted, reps };
}
export function scoreCoached(list: Clip[], make?: (x: ExerciseId) => RepCounter) {
  const rows = list.filter(c => c.count > 0 && COACHED[c.action]).map(c => ({ id: c.id, action: c.action, want: c.count, ...coach(c, COACHED[c.action], make) }));
  const of = (r: typeof rows) => {
    const reps = r.flatMap(x => x.reps), faults: Partial<Record<FaultId, number>> = {}; for (const x of reps) for (const k of x.sure) faults[k] = (faults[k] ?? 0) + 1;
    return { clips: r.length, exact: r.filter(x => x.counted === x.want).length / r.length, offByOne: r.filter(x => Math.abs(x.counted - x.want) <= 1).length / r.length,
      /** The recordings' own counts include reps that stop short. This compares them with every rep the coach saw, deep enough or not. */
      noticed: r.filter(x => Math.abs(x.reps.length - x.want) <= 1).length / r.length, error: r.reduce((s, x) => s + Math.min(1, Math.abs(x.counted - x.want) / x.want), 0) / r.length, reps: reps.length, corrected: reps.filter(x => x.sure.length).length, faults };
  };
  return { by: Object.fromEntries([...new Set(rows.map(r => r.action))].sort().map(a => [a, of(rows.filter(r => r.action === a))])), rows };
}
