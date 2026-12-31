// Scores the coached exercises on recorded sets: how many reps the coach counts, and how many it finds fault with.
import type { Clip } from './count';
import { CuePicker } from '../src/engine/cues';
import type { Frame } from '../src/engine/geometry';
import { EXERCISES, type ExerciseId, type FaultId, type Rep } from '../src/engine/exercises';
import { LIGHTS, check, found, isFault, judge, lightsFor, type Lights } from '../src/engine/verdict';
import { Eyes } from '../src/engine/person';
import { RepCounter } from '../src/engine/reps';

export const COACHED: Record<string, ExerciseId> = { squat: 'squat', 'push-up': 'pushup', 'jumping jack': 'jack', 'sit-up': 'situp' };

const BEFORE = 2.4; // seconds
/** The recordings start and stop in the middle of a set, so nobody has to stand still first. The app takes a second to be sure
 *  of you, and keeps watching before and after the set, so the first and last picture are held for a moment. */
export function held(frames: Frame[], before = BEFORE, after = 0.8, step = 1 / 15): Frame[] {
  const a = frames[0], b = frames[frames.length - 1], still = (f: Frame, from: number, n: number) => Array.from({ length: n }, (_, i) => ({ ...f, t: from + i * step }));
  return a ? [...still(a, a.t - before, Math.round(before / step)), ...frames, ...still(b, b.t + step, Math.round(after / step))] : [];
}

/** The app finds you before your set starts, so in these recordings it already has. How well it finds people is measured on its own. */
export function known(clip: Clip): Eyes { const e = new Eyes(); e.person.believe((clip.frames[0]?.t ?? 0) - BEFORE); return e; }
export interface Looks { look(t: number, f: Frame | null): Frame | null; /** Whether the athlete may copy the last picture. */ clear?: boolean; /** The same body without the smoothing, for the athlete. */ fresh?: Frame | null }
/** The pictures the app would count from: those where it's sure it sees you. Between them it was told that nobody was found. */
export function watched(frames: Frame[], eyes: Looks): Frame[] {
  const out: Frame[] = []; let last = Infinity;
  for (const raw of held(frames)) { for (let t = last + 1 / 15; t < raw.t - 0.05; t += 1 / 15) eyes.look(t, null); last = raw.t; const f = eyes.look(raw.t, raw); if (f) out.push(f); }
  return out;
}

export function coach(clip: Clip, id: ExerciseId = COACHED[clip.action], make = (x: ExerciseId) => new RepCounter(EXERCISES[x]), eyes: Looks = known(clip)) {
  const c = make(id), cues = new CuePicker(), reps: { rep: Rep; faults: FaultId[]; sure: FaultId[]; /** The control light would be red. */ dropped: boolean; lights: Lights }[] = []; let counted = 0;
  const take = (events: ReturnType<RepCounter['update']>) => {
    for (const e of events) if (e.type === 'count') counted++; else if (e.type === 'rep') { const c = check(EXERCISES[id], e.rep, Infinity), wrong = found(c), sure = cues.next(wrong, e.rep.full).sure; reps.push({ rep: e.rep, faults: wrong.filter(isFault), sure: sure.filter(isFault), dropped: sure.includes('drop'), lights: judge(EXERCISES[id], e.rep, c, sure) }); }
  };
  for (const f of watched(clip.frames, eyes)) take(c.update(f));
  take(c.flush());
  return { counted, reps };
}
export function scoreCoached(list: Clip[], make?: (x: ExerciseId) => RepCounter) {
  const rows = list.filter(c => c.count > 0 && COACHED[c.action]).map(c => ({ id: c.id, action: c.action, want: c.count, ...coach(c, COACHED[c.action], make) }));
  const of = (r: typeof rows) => {
    const reps = r.flatMap(x => x.reps), faults: Partial<Record<FaultId, number>> = {}; for (const x of reps) for (const k of x.sure) faults[k] = (faults[k] ?? 0) + 1;
    return { clips: r.length, exact: r.filter(x => x.counted === x.want).length / r.length, offByOne: r.filter(x => Math.abs(x.counted - x.want) <= 1).length / r.length,
      /** The recordings' own counts include reps that stop short. This compares them with every rep the coach saw, deep enough or not. */
      noticed: r.filter(x => Math.abs(x.reps.length - x.want) <= 1).length / r.length, error: r.reduce((s, x) => s + Math.min(1, Math.abs(x.counted - x.want) / x.want), 0) / r.length, reps: reps.length, corrected: reps.filter(x => x.sure.length).length, dropped: reps.filter(x => x.dropped).length, faults,
      /** The share of reps each light could judge. In the others it stays dark. */
      lit: Object.fromEntries(LIGHTS.filter(l => lightsFor(EXERCISES[COACHED[r[0].action]]).includes(l)).map(l => [l, reps.filter(x => x.lights[l] !== null).length / reps.length])) };
  };
  return { by: Object.fromEntries([...new Set(rows.map(r => r.action))].sort().map(a => [a, of(rows.filter(r => r.action === a))])), rows };
}
