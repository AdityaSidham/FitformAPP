// Free mode: counts whatever you do, names it when it can, and compares every rep with your best one.
import { Notice, type Need } from './advice';
import { EXERCISES, type ExerciseId } from './exercises';
import { N } from './features';
import { FreeCounter, type FreeRep, type KnownId, type Learned } from './free';
import type { Frame } from './geometry';
import { recognise } from './recognise';
import { Sight } from './sight';

export interface Compared {
  /** How far this rep went, against your best. 1 is as far. Null when the camera was too slow to tell. */
  range: number | null;
  seconds: number; /** Your usual rep. */ usual: number;
  /** Each side's share of the stronger one, or null when only one side works or the camera can't see both. */
  sides: { left: number; right: number } | null;
  /** When it began and ended, for showing it again. */
  start: number; end: number;
}
export interface FreeSet { exercise: ExerciseId | null; name: string; reps: Compared[] }
export type PlayEvent =
  | { type: 'say'; line: string; urgent?: boolean }
  /** Two alike: probably a rep, but not certain until the third. */
  | { type: 'maybe' }
  /** No third one came, so they weren't reps after all. */
  | { type: 'mistaken' }
  /** A new movement, or one that just got its name. */
  | { type: 'movement'; set: FreeSet }
  | { type: 'rep'; reps: number; compared: Compared }
  /** What keeps the camera from being sure of you. Null once it is. */
  | { type: 'view'; needs: Need | null }
  /** Your legs went out of view, or came back. */
  | { type: 'legs'; seen: boolean }
  | { type: 'rest'; set: FreeSet };

/** Exercises the network knows that the coach has no rules for. They get a name and a count. Here with the line that says the name. */
const ALSO: Partial<Record<string, [string, string]>> = { raise: ['Front raise', 'front'], pullup: ['Pull-up', 'pullup'], bench: ['Bench press', 'bench'] };
const UNKNOWN = 'Your movement';
interface Called { exercise: ExerciseId | null; name: string; line: string }
const byRules = (id: ExerciseId | null): Called | null => id && { exercise: id, name: EXERCISES[id].name, line: id };
const byNetwork = (id: KnownId | null): Called | null => { const also = id && ALSO[id]; return also ? { exercise: null, name: also[0], line: also[1] } : byRules(id as ExerciseId | null); };
const MOST = 50; // the highest number there's a recording for
const SHORT = 0.8, UNEVEN = 0.78;
const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];

/** How far a rep travelled along the learned movement. */
function reach(r: FreeRep, L: Learned): number { let s = 0; for (let i = 0; i < N; i++) s += L.way[i] * L.weight[i] * (r.ends[1][i] - r.ends[0][i]); return Math.abs(s); }

/** How much of a rep is certain to show when frames are this far apart. A slow machine misses the far end of a fast rep. */
const shown = (r: FreeRep) => Math.max(0.05, Math.cos(Math.PI * Math.min(0.5, r.gap / (r.end - r.start))));

/** How much each side moved. Left and right joints sit next to each other in the list. */
function sides(r: FreeRep, L: Learned): { left: number; right: number } | null {
  let left = 0, right = 0;
  const most = Math.max(...L.weight), swing = (i: number) => { const v = r.path.map(p => p[i]); return Math.max(...v) - Math.min(...v); };
  for (let i = 0; i < 8; i += 2) if (Math.min(L.weight[i], L.weight[i + 1]) > 0.5 * most) { left += swing(i); right += swing(i + 1); }
  const top = Math.max(left, right);
  return top < 0.15 ? null : { left: left / top, right: right / top };
}

export class FreePlay {
  readonly counter = new FreeCounter();
  readonly sets: FreeSet[] = [];
  /** The movement being counted now. */
  set: FreeSet | null = null;
  private far: number[] = []; private started = false; private told = -9; private said = 0; private twoSided = true; private sight = new Sight(); private spoke = -Infinity; private notice = new Notice();

  get reps() { return this.set?.reps.length ?? 0; }
  /** 0 at the start of a rep, 1 at the far end. */
  get progress() { return this.counter.progress; }

  /** Feed one camera frame. `why` is what keeps the camera from being sure of you, before it has found you and after it has lost you. */
  tick(t: number, f: Frame | null, why: Need | null = null): PlayEvent[] {
    const out: PlayEvent[] = [];
    if (!this.started) { this.started = true; this.notice.quiet(t + 3); out.push({ type: 'say', line: 'free.intro' }); }
    if (f || why) { const had = this.notice.now, needs = f ? null : why; if (this.notice.see(needs, t)) { out.push({ type: 'view', needs }); if (had === null) this.notice.quiet(t); } }
    const line = this.notice.line(t); if (line) out.push({ type: 'say', line });
    if (!f) return out;
    const legs = this.sight.legs;
    if (this.sight.update(f) !== legs) {
      out.push({ type: 'legs', seen: !legs });
      if (legs ? f.t - this.spoke > 20 : this.spoke > -Infinity && f.t - this.spoke < 20) out.push({ type: 'say', line: legs ? 'see.upper' : 'see.whole' });
      if (legs) this.spoke = f.t;
    }
    for (const e of this.counter.update(f)) {
      if (e.type === 'maybe' || e.type === 'mistaken') out.push({ type: e.type });
      if (e.type === 'lost' && this.set) { out.push({ type: 'rest', set: this.set }); this.verdict(out); this.said = 0; }
      if (e.type === 'learned') this.learn(e.reps, e.same, out);
      if (e.type === 'rep') this.add(e.rep, out);
    }
    return out;
  }

  private learn(reps: FreeRep[], same: boolean, out: PlayEvent[]) {
    const L = this.counter.learned!, fresh = !this.set || !same, called = fresh ? byNetwork(this.counter.known) ?? byRules(recognise(L)) : null;
    if (fresh) {
      this.set = { exercise: called?.exercise ?? null, name: called?.name ?? UNKNOWN, reps: [] };
      this.sets.push(this.set); this.far = []; this.told = -9;
      const start = sides(reps[0], L);
      this.twoSided = !!start && Math.min(start.left, start.right) > 0.6; // a one-armed curl isn't uneven, it's one-armed
      out.push({ type: 'movement', set: this.set });
    }
    for (const r of reps) this.log(r, L);
    const n = this.reps;
    out.push({ type: 'rep', reps: n, compared: this.set!.reps[n - 1] });
    // Fast reps leave little time to talk, so a new movement gets one short introduction: its name, or that it's new.
    if (fresh && this.sets.length > 1 && !called) out.push({ type: 'say', line: 'free.new' });
    else if (fresh && reps.length <= 4) out.push({ type: 'say', line: `free.got.${reps.length}` });
    else if (n <= MOST) out.push({ type: 'say', line: `count.${n}`, urgent: true });
    if (called) out.push({ type: 'say', line: `free.name.${called.line}` }); else this.rename(out);
  }
  /** The first reps don't always give it away. Once the network knows a movement, it gets its name. */
  private rename(out: PlayEvent[]) {
    const called = this.set!.name === UNKNOWN ? byNetwork(this.counter.known) : null; if (!called) return;
    this.set!.exercise = called.exercise; this.set!.name = called.name; out.push({ type: 'movement', set: this.set! }, { type: 'say', line: `free.name.${called.line}` });
  }

  private log(r: FreeRep, L: Learned): Compared {
    this.far.push(reach(r, L));
    // One wild rep shouldn't become the best that every other rep is held to.
    const top = [...this.far].sort((a, b) => b - a), best = top.length > 3 && top[0] > top[1] * 1.15 ? top[1] : top[0], seconds = r.end - r.start;
    const c: Compared = { range: best > 0.01 ? Math.min(1, this.far[this.far.length - 1] / best / shown(r)) : null, seconds, usual: median([...this.set!.reps.map(x => x.seconds), seconds]), sides: this.twoSided ? sides(r, L) : null, start: r.start, end: r.end };
    this.set!.reps.push(c);
    return c;
  }

  private add(r: FreeRep, out: PlayEvent[]) {
    if (!this.set) return;
    const c = this.log(r, this.counter.learned!), n = this.reps;
    out.push({ type: 'rep', reps: n, compared: c });
    if (n <= MOST) out.push({ type: 'say', line: `count.${n}`, urgent: true });
    this.rename(out);
    if (n - this.told < 4) return;
    const last = this.set.reps.slice(-2), weak = (side: 'left' | 'right') => last.length === 2 && last.every(x => x.sides && x.sides[side] < UNEVEN), line = c.range !== null && c.range < SHORT ? 'free.short' : weak('left') ? 'free.left' : weak('right') ? 'free.right' : null;
    if (line) { this.told = n; this.said++; out.push({ type: 'say', line }); }
  }

  /** One thing worth knowing about the set that just ended. */
  private verdict(out: PlayEvent[]) {
    const r = this.set!.reps;
    if (r.length < 5) return;
    const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length, far = (x: Compared) => x.range ?? 1, start = mean(r.slice(0, 3).map(far)), end = mean(r.slice(-3).map(far));
    const even = r.every(x => x.sides && Math.min(x.sides.left, x.sides.right) > 0.88);
    out.push({ type: 'say', line: end < start - 0.12 ? 'free.faded' : r.every(x => x.range !== null && x.range > 0.85) ? 'free.steady' : even ? 'free.even' : `talk.got.${Math.min(MOST, r.length)}` });
  }

  /** Ends free mode. Says so when nothing was counted. */
  finish(): PlayEvent[] { const out: PlayEvent[] = []; if (this.set) this.verdict(out); else out.push({ type: 'say', line: 'free.none' }); return out; }
}
