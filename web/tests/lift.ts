// Puts the drawn lifter through whole workouts, for the tests.
import { DrawnLifter } from '../src/engine/demo';
import { EXERCISES, type ExerciseId, type Rep } from '../src/engine/exercises';
import { PEAK, type ScriptedRep } from '../src/engine/figure';
import type { Frame } from '../src/engine/geometry';
import { Session, type Block, type SetSummary } from '../src/engine/session';
import type { Lights, Reason } from '../src/engine/verdict';
import { VIEW } from './wrong';

/** Lights as letters: w for white, r for red and - for dark. */
export const show = (l: Lights) => [l.depth, l.form, l.control].map(x => (x === null ? '-' : x ? 'w' : 'r')).join('');
export const good = (ex: ExerciseId, n: number, how: Partial<ScriptedRep> = {}): ScriptedRep[] => Array.from({ length: n }, () => ({ peak: PEAK[ex], down: 1.1, up: 0.9, ...how }));

interface How { yaw?: number; fps?: number; change?: (f: Frame) => Frame; /** Ends it after this many seconds. */ stop?: number }
/** Does every set with these reps, and gives back what the coach keeps about them. */
export function train(plan: Block[], sets: ScriptedRep[][], { yaw = VIEW[EXERCISES[plan[0].exercise].stand], fps = 25, change = f => f, stop = 400 }: How = {}) {
  let s = 7; const noise = () => { s = (s * 48271) % 2147483647; return (s / 2147483647 - 0.5) * 0.02; };
  const session = new Session(plan), lifter = new DrawnLifter(session, sets, { yaw, width: 640, height: 720, noise }), lights: string[] = [], why: Reason[][] = [], reps: Rep[] = [];
  for (let t = 0; t < stop && session.phase !== 'done'; t += 1 / fps) for (const e of session.tick(t, change(lifter.frame(t)))) if (e.type === 'rep') { lights.push(show(e.lights)); why.push(e.why); reps.push(e.rep); }
  session.stop();
  return { lights, why, reps, sets: session.summaries as SetSummary[], set: session.summaries[0] as SetSummary };
}
/** One set of as many reps as you script. */
export const lift = (ex: ExerciseId, reps: ScriptedRep[], how: How = {}) => train([{ exercise: ex, sets: 1, reps: reps.length, rest: 5 }], [reps], { stop: 90, ...how });
