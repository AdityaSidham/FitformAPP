// Finished workouts, kept on this device only.
import { EXERCISES, gear, type ExerciseId, type Kit } from '../engine/exercises';
import type { Block } from '../engine/session';
import type { Room } from '../scene/stage';
import { LANG } from './words';

export interface Row { name: string; count: string; more: string }
/** A set in numbers, so progress can be worked out from it. */
export interface Kept {
  /** Null for a movement free mode had no name for. */
  ex: ExerciseId | null;
  /** Counted reps, or seconds for a plank. */
  reps: number; timed?: true; kg?: number; kit?: Kit; depth?: number;
  /** A letter for every rep: g for nothing to fix, m for counted but with a mistake, x for not counted. */
  marks?: string;
  /** For squats, how you stood at the bottom: how far thighs and shins leaned from upright, in degrees, and how far apart the feet were, in metres. */
  low?: [thigh: number, shin: number, stance: number];
}
export interface Workout { at: number; kind: 'workout' | 'free'; room: Room; reps: number; rows: Row[]; /** The same sets as the rows, in the same order. Workouts saved by older versions have none. */ sets?: Kept[]; /** What to do again. Free mode has none. */ plan?: Block[] }
const KEY = 'fitform.past', MOST = 1000;

const within = (x: unknown, a: number, b: number) => typeof x === 'number' && x >= a && x <= b;
/** What was saved may be old or damaged, so nothing is started without checking it. */
const fits = (b: Block) => { const e = EXERCISES[b?.exercise], g = e && gear(b.exercise, b.kit); return !!e && within(b.sets, 1, 8) && within(b.reps, 1, 120) && within(b.rest, 5, 240) && (b.weight === undefined || (!!g && within(b.weight, g.least, g.most))) && (b.depth === undefined || (!!e.depth && within(b.depth, e.depth[1], e.depth[0]))); };
const text = (x: unknown) => typeof x === 'string' && x.length < 400;
const kept = (k: Kept) => !!k && (k.ex === null || Object.hasOwn(EXERCISES, k.ex)) && within(k.reps, 0, 9999) && (k.timed === undefined || k.timed === true) && (k.kg === undefined || within(k.kg, 0, 999)) && (k.kit === undefined || k.kit === 'bar' || k.kit === 'pair') && (k.depth === undefined || within(k.depth, 0, 180)) && (k.marks === undefined || /^[gmx]{0,999}$/.test(k.marks)) && (k.low === undefined || (Array.isArray(k.low) && k.low.length === 3 && within(k.low[0], 0, 180) && within(k.low[1], 0, 90) && within(k.low[2], 0, 3)));
/** Takes what we know out of something saved, and leaves everything else behind. Null when it isn't a workout. */
function clean(w: unknown): Workout | null {
  const { at, kind = 'workout', room = 'hall', reps, rows, sets, plan } = (w ?? {}) as Partial<Workout>;
  if (!within(at, 0, 41e11) || !within(reps, 0, 99999) || !['workout', 'free'].includes(kind) || !['hall', 'studio'].includes(room) || !Array.isArray(rows) || rows.length > 200 || !rows.every(r => r && text(r.name) && text(r.count) && text(r.more))) return null;
  const fine = Array.isArray(sets) && sets.length === rows.length && sets.every(kept), again = Array.isArray(plan) && plan.length > 0 && plan.length < 50 && plan.every(fits);
  return {
    at: at!, kind, room, reps: reps!, rows: rows.map(({ name, count, more }) => ({ name, count, more })),
    ...(fine && { sets: sets.map(k => ({ ex: k.ex, reps: k.reps, ...(k.timed && { timed: true as const }), ...(k.kg !== undefined && { kg: k.kg }), ...(k.kit && { kit: k.kit }), ...(k.depth !== undefined && { depth: k.depth }), ...(k.marks !== undefined && { marks: k.marks }), ...(k.low && { low: [k.low[0], k.low[1], k.low[2]] as Kept['low'] }) })) }),
    ...(again && { plan: plan.map(b => ({ exercise: b.exercise, sets: b.sets, reps: b.reps, rest: b.rest, ...(b.weight !== undefined && { weight: b.weight }), ...(b.kit && { kit: b.kit }), ...(b.depth !== undefined && { depth: b.depth }) })) }),
  };
}
const cleaned = (list: unknown[]) => list.map(clean).filter(w => w !== null);

/** All workouts as a file to keep somewhere else. */
export const copyOf = (list: Workout[]) => JSON.stringify({ app: 'fitform', workouts: list }, null, 1);
/** What's in such a file, or null when it isn't one. */
export function readCopy(file: string): Workout[] | null {
  try { const x = JSON.parse(file) as { app?: unknown; workouts?: unknown } | null; return x?.app === 'fitform' && Array.isArray(x.workouts) ? cleaned(x.workouts) : null; } catch { return null; }
}
/** The ones that aren't in `mine` yet. */
export function fresh(mine: Workout[], more: Workout[]): Workout[] { const have = new Set(mine.map(w => w.at)); return more.filter(w => !have.has(w.at) && have.add(w.at)); }

export class Past {
  list: Workout[] = [];
  /** Whether this browser lets us keep anything. A private window may not. */
  works = true;
  constructor(private store: Pick<Storage, 'getItem' | 'setItem'> | null) {
    try { const v = JSON.parse(store?.getItem(KEY) ?? '[]') as unknown; if (Array.isArray(v)) this.list = cleaned(v); } catch { /* nothing readable */ }
  }
  get last(): Workout | undefined { return this.list.find(w => w.plan?.length); }
  /** The newest comes first. */
  add(w: Workout) { this.list = [w, ...this.list].slice(0, MOST); this.keep(); }
  /** Adds what isn't here yet, and says how many that were. The other thing it gives takes them out again. */
  join(more: Workout[]): [added: number, undo: () => void] { const was = this.list, add = fresh(was, more); this.list = [...was, ...add].sort((a, b) => b.at - a.at).slice(0, MOST); this.keep(); return [add.length, () => { this.list = was; this.keep(); }]; }
  remove(w: Workout): () => void { const was = this.list; this.list = was.filter(x => x !== w); this.keep(); return () => { this.list = was; this.keep(); }; }
  clear() { this.list = []; this.keep(); }
  private keep() { try { if (!this.store) throw new Error('no storage'); this.store.setItem(KEY, JSON.stringify(this.list)); this.works = true; } catch { this.works = false; } }
}
export function when(at: number, now = Date.now()): string {
  const day = (t: number) => { const d = new Date(t); return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime(); }, days = Math.round((day(now) - day(at)) / 864e5), time = new Date(at).toLocaleTimeString(LANG, { hour: 'numeric', minute: '2-digit' });
  return days === 0 ? `Today, ${time}` : days === 1 ? `Yesterday, ${time}` : `${new Date(at).toLocaleDateString(LANG, { weekday: 'short', day: 'numeric', month: 'short', ...(days > 300 && { year: 'numeric' }) })}, ${time}`;
}
