// What the coach says while you rest, as a list of recorded lines. Every number comes straight from the set's summary.
import type { FaultId } from './exercises';
import type { SetSummary } from './session';

/** Faults that also stop a rep from counting. */
const RANGE: FaultId[] = ['shallow', 'lockout', 'short'];
const MOST = 20; // the highest number there's a recording for

export function talk(s: SetSummary, previous?: SetSummary): string[] {
  const n = (count: number) => Math.min(count, MOST), again = s.set < s.sets;
  const lines = [s.reps === 0 ? 'talk.none' : s.reps >= s.target ? `talk.all.${n(s.reps)}` : `talk.got.${n(s.reps)}`];
  const before = previous?.mainFault, main = s.mainFault;
  if (before && !s.faults[before] && s.reps > 0) lines.push(`talk.fixed.${before}`);
  if (main) {
    const count = s.faults[main]!;
    // After "None of those reached full range", there's no need to say how many more didn't.
    if (s.reps > 0 || !RANGE.includes(main)) lines.push(`talk.saw.${main}.${n(count)}`);
    if (main === before && count < previous!.faults[before]!) lines.push('talk.fewer');
    lines.push(`talk.${again ? 'next' : 'later'}.${main}`);
  } else if (s.slowdown >= 50 && s.reps > 0) lines.push('talk.hard');
  else if (Object.keys(s.faults).length) { if (s.reps > 0) lines.push('talk.mostly'); }
  else if (lines.length === 1 && s.reps > 0) lines.push('talk.clean', ...(again ? ['talk.again'] : []));
  return lines;
}
