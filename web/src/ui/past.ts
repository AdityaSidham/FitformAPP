// Finished workouts, kept on this device only.
import { EXERCISES, gear } from '../engine/exercises';
import type { Block } from '../engine/session';
import type { Room } from '../scene/stage';

export interface Row { name: string; count: string; more: string }
export interface Workout { at: number; kind: 'workout' | 'free'; room: Room; reps: number; rows: Row[]; /** What to do again. Free mode has none. */ plan?: Block[] }
const KEY = 'fitform.past', MOST = 100;

const within = (x: unknown, a: number, b: number) => typeof x === 'number' && x >= a && x <= b;
/** What was saved may be old or damaged, so nothing is started without checking it. */
const fits = (b: Block) => { const e = EXERCISES[b?.exercise], g = e && gear(b.exercise, b.kit); return !!e && within(b.sets, 1, 8) && within(b.reps, 1, 120) && within(b.rest, 5, 240) && (b.weight === undefined || (!!g && within(b.weight, g.least, g.most))) && (b.depth === undefined || (!!e.depth && within(b.depth, e.depth[1], e.depth[0]))); };
const good = (w: unknown): w is Workout => { const x = w as Workout; return !!x && Number.isFinite(x.at) && Array.isArray(x.rows) && Number.isFinite(x.reps); };
export class Past {
  list: Workout[] = [];
  /** Whether this browser lets us keep anything. A private window may not. */
  works = true;
  constructor(private store: Pick<Storage, 'getItem' | 'setItem'> | null) {
    try { const v = JSON.parse(store?.getItem(KEY) ?? '[]') as unknown; if (Array.isArray(v)) this.list = v.filter(good).map(({ plan, ...w }) => (Array.isArray(plan) && plan.length && plan.every(fits) ? { ...w, plan } : w)); } catch { /* nothing readable */ }
  }
  get last(): Workout | undefined { return this.list.find(w => w.plan?.length); }
  /** The newest comes first. */
  add(w: Workout) { this.list = [w, ...this.list].slice(0, MOST); this.keep(); }
  remove(w: Workout): () => void { const was = this.list; this.list = was.filter(x => x !== w); this.keep(); return () => { this.list = was; this.keep(); }; }
  clear() { this.list = []; this.keep(); }
  private keep() { try { if (!this.store) throw new Error('no storage'); this.store.setItem(KEY, JSON.stringify(this.list)); this.works = true; } catch { this.works = false; } }
}
export function when(at: number, now = Date.now()): string {
  const day = (t: number) => { const d = new Date(t); return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime(); }, days = Math.round((day(now) - day(at)) / 864e5), time = new Date(at).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  return days === 0 ? `Today, ${time}` : days === 1 ? `Yesterday, ${time}` : `${new Date(at).toLocaleDateString([], { weekday: 'short', day: 'numeric', month: 'short', ...(days > 300 && { year: 'numeric' }) })}, ${time}`;
}
