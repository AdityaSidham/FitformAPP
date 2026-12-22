// Turns a set summary into the plain facts the coach may talk about, and a line to use when the model can't be trusted.
import type { FaultId } from '../src/engine/exercises.js';
import type { SetSummary } from '../src/engine/session.js';
import type { Allowed } from './numbers.js';

const FAULTS: Record<FaultId, { saw: string; fix: string }> = {
  shallow: { saw: 'stopped above full depth', fix: 'sit down until your thighs are level' },
  knees: { saw: 'had your knees drift in', fix: 'push your knees out over your toes' },
  lean: { saw: 'tipped forward', fix: 'keep your chest up as you stand' },
  dive: { saw: 'dropped down too fast', fix: 'take a slow count on the way down' },
  lockout: { saw: 'stopped short of straight arms', fix: 'finish with your arms straight' },
  arch: { saw: 'leaned away from upright', fix: 'squeeze your glutes and stand tall' },
  short: { saw: 'stopped before the top', fix: 'bring your hands right up to your shoulders' },
  swing: { saw: 'used your body to swing the weight', fix: 'keep your body still, and go lighter if you need to' },
  elbows: { saw: 'had your elbows drift forward', fix: 'keep your elbows by your sides' },
};

class BadInput extends Error {}
const int = (v: unknown, max: number) => {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > max) throw new BadInput('number out of range');
  return Math.round(v);
};
const tenth = (v: unknown) => { int(v, 60); return Math.round((v as number) * 10) / 10; };

/** Rebuilds the summary from known fields only, so a caller can't slip text through to the model. */
export function clean(raw: unknown): SetSummary {
  const s = raw as SetSummary;
  if (!s || typeof s !== 'object' || !['squat', 'press', 'curl'].includes(s.exercise)) throw new BadInput('unknown exercise');
  const faults: SetSummary['faults'] = {};
  for (const id of Object.keys(FAULTS) as FaultId[]) if (s.faults?.[id]) faults[id] = int(s.faults[id], 99);
  return {
    exercise: s.exercise, name: { squat: 'Squat', press: 'Shoulder press', curl: 'Curl' }[s.exercise],
    set: int(s.set, 20), sets: int(s.sets, 20), target: int(s.target, 99), reps: int(s.reps, 99), notCounted: int(s.notCounted, 99),
    range: int(s.range, 180), fullRange: int(s.fullRange, 180), lowerSeconds: tenth(s.lowerSeconds), liftSeconds: tenth(s.liftSeconds),
    slowdown: int(s.slowdown, 999), faults, mainFault: s.mainFault && Object.hasOwn(faults, s.mainFault) ? s.mainFault : null,
  };
}
export const isBadInput = (e: unknown) => e instanceof BadInput;

const times = (n: number) => `${n} rep${n === 1 ? '' : 's'}`;

export function facts(s: SetSummary, previous?: SetSummary): { text: string; allowed: Allowed } {
  const left = Math.max(0, s.sets - s.set), lines = [
    `Exercise: ${s.name}. This was set ${s.set} of ${s.sets}. ${left ? `Sets left: ${left}.` : 'No sets of this exercise left.'}`,
    `Counted reps: ${s.reps} of a planned ${s.target}.`,
  ];
  if (s.notCounted) lines.push(`Reps that didn't reach full range, so weren't counted: ${s.notCounted}.`);
  if (s.lowerSeconds) lines.push(`Average time to lower: ${s.lowerSeconds} seconds. Average time to lift: ${s.liftSeconds} seconds.`);
  if (s.slowdown >= 40) lines.push(`The last rep was ${s.slowdown} percent slower to lift than the fastest one, a sign of real effort.`);
  if (s.mainFault) lines.push(`Main thing to fix: on ${times(s.faults[s.mainFault]!)} they ${FAULTS[s.mainFault].saw.replace(/\byour\b/g, 'their')}. The fix: ${FAULTS[s.mainFault].fix}.`);
  else lines.push('No repeated form problem was seen.');
  const allowed: Allowed = {
    reps: [s.reps, s.target, s.notCounted, Math.max(0, s.target - s.reps), ...Object.values(s.faults)],
    seconds: [s.lowerSeconds, s.liftSeconds], percent: s.slowdown >= 40 ? [s.slowdown] : [], sets: [s.set, s.sets, left],
  };
  const before = previous?.mainFault;
  if (previous && before) {
    const now = s.faults[before] ?? 0, was = previous.faults[before]!;
    lines.push(`Compared with the set before: they ${FAULTS[before].saw.replace(/\byour\b/g, 'their')} on ${times(was)} then, and on ${times(now)} this time. That is ${now < was ? 'better' : now > was ? 'worse' : 'the same'}.`);
    allowed.reps!.push(now, was);
  }
  return { text: lines.join('\n'), allowed };
}

/** Said when the model's line is missing or fails the check. Built only from the facts. */
export function template(s: SetSummary, previous?: SetSummary): string {
  const open = s.reps >= s.target ? `That's all ${times(s.reps)}.` : `That's ${times(s.reps)}.`, before = previous?.mainFault;
  if (before && !s.faults[before]) return `${open} And you fixed it. Not one rep where you ${FAULTS[before].saw}. Keep doing that.`;
  if (!s.mainFault) return `${open} Nothing to fix there. ${s.set < s.sets ? 'Do the same again.' : 'Good work.'}`;
  const n = s.faults[s.mainFault]!;
  return `${open} On ${n} of them you ${FAULTS[s.mainFault].saw}. ${s.set < s.sets ? 'Next set' : 'Next time'}, ${FAULTS[s.mainFault].fix}.`;
}
