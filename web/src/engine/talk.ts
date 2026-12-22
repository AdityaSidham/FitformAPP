// What the coach says while you rest, as a list of recorded lines. Every number comes straight from the set's summary.
import { EXERCISES, type FaultId } from './exercises';
import type { SetSummary } from './session';

/** Faults that also stop a rep from counting. */
export const RANGE: FaultId[] = ['shallow', 'lockout', 'short', 'hinge', 'pull', 'raise', 'chest', 'reach', 'sit', 'drive'];
const MOST = 20, MOST_REPS = 50; // the highest numbers there are recordings for

export function talk(s: SetSummary, previous?: SetSummary): string[] {
  const n = (count: number) => Math.min(count, MOST), again = s.set < s.sets;
  if (s.timed) {
    const bad = (['sag', 'pike'] as const).find(f => s.faults[f]);
    return [s.reps >= s.target ? 'talk.held' : 'talk.broke', ...(bad ? [`talk.hold.${bad}`, `talk.${again ? 'next' : 'later'}.${bad}`] : [])];
  }
  const lines = [s.reps === 0 ? 'talk.none' : s.reps >= s.target ? `talk.all.${Math.min(s.reps, MOST_REPS)}` : `talk.got.${Math.min(s.reps, MOST_REPS)}`];
  // Nobody looked at the form, so there's nothing good or bad to say about it.
  if (EXERCISES[s.exercise].trust === 'counts') return s.slowdown >= 50 && s.reps > 0 ? [...lines, 'talk.hard'] : lines;
  const before = previous?.mainFault, main = s.mainFault;
  if (before && !s.faults[before] && s.reps > 0) lines.push(`talk.fixed.${before}`);
  if (main) {
    const count = s.faults[main]!;
    // After "None of those reached full range", there's no need to say how many more didn't.
    if (s.reps > 0 || !RANGE.includes(main)) lines.push(`talk.saw.${main}.${n(count)}`);
    if (main === before && count < previous!.faults[before]!) lines.push('talk.fewer');
    lines.push(`talk.${again ? 'next' : 'later'}.${main}`);
  } else if (s.slowdown >= 50 && s.reps > 0) lines.push('talk.hard');
  else if (Object.keys(s.faults).length) {
    const worst = (Object.entries(s.faults) as [FaultId, number][]).sort((a, b) => b[1] - a[1]), bad = worst.reduce((n, [, k]) => n + k, 0);
    // One slip in a long set is no trouble. In a short one it's a good part of the set, so say what to change.
    if (bad * 3 > s.reps + s.notCounted) lines.push(`talk.${again ? 'next' : 'later'}.${worst[0][0]}`);
    else if (s.reps > 0) lines.push('talk.mostly');
  }
  else if (lines.length === 1 && s.reps > 0) lines.push('talk.clean', ...(again ? ['talk.again'] : []));
  return lines;
}
