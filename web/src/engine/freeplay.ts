// Free mode: counts whatever you do, names it when it can, and compares every rep with your best one.
import { EXERCISES, type ExerciseId } from './exercises';
import { N } from './features';
import { FreeCounter, type FreeRep, type Learned } from './free';
import type { Frame } from './geometry';
import { recognise } from './recognise';
import { Sight } from './sight';

export interface Compared {
  /** How far this rep went, against your best. 1 is as far. Null when the camera was too slow to tell. */
  range: number | null;
  seconds: number; /** Your usual rep. */ usual: number;
  /** Each side's share of the stronger one, or null when only one side works or the camera can't see both. */
  sides: { left: number; right: number } | null;
}
export interface FreeSet { exercise: ExerciseId | null; name: string; reps: Compared[] }
export type PlayEvent =
  | { type: 'say'; line: string; urgent?: boolean }
  /** Two alike: probably a rep, but not certain until the third. */
  | { type: 'maybe' }
  | { type: 'movement'; set: FreeSet }
  | { type: 'rep'; reps: number; compared: Compared }
  /** Your legs went out of view, or came back. */
  | { type: 'legs'; seen: boolean }
  | { type: 'rest'; set: FreeSet };

/** Exercises the network knows that the coach has no rules for. They get a name and a count. */
const ALSO = { raise: 'Front raise', pullup: 'Pull-up', bench: 'Bench press' };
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
  private far: number[] = []; private started = false; private told = -9; private said = 0; private twoSided = true; private sight = new Sight(); private spoke = -Infinity;

  get reps() { return this.set?.reps.length ?? 0; }
  /** 0 at the start of a rep, 1 at the far end. */
  get progress() { return this.counter.progress; }

  tick(f: Frame | null): PlayEvent[] {
    const out: PlayEvent[] = [];
    if (!this.started) { this.started = true; out.push({ type: 'say', line: 'free.intro' }); }
    if (!f) return out;
    const legs = this.sight.legs;
    if (this.sight.update(f) !== legs) {
      out.push({ type: 'legs', seen: !legs });
      if (legs ? f.t - this.spoke > 20 : this.spoke > -Infinity && f.t - this.spoke < 20) out.push({ type: 'say', line: legs ? 'see.upper' : 'see.whole' });
      if (legs) this.spoke = f.t;
    }
    for (const e of this.counter.update(f)) {
      if (e.type === 'maybe') out.push({ type: 'maybe' });
      if (e.type === 'lost' && this.set) { out.push({ type: 'rest', set: this.set }); this.verdict(out); this.said = 0; }
      if (e.type === 'learned') this.learn(e.reps, e.same, out);
      if (e.type === 'rep') this.add(e.rep, out);
    }
    return out;
  }

  private learn(reps: FreeRep[], same: boolean, out: PlayEvent[]) {
    const L = this.counter.learned!, fresh = !this.set || !same;
    if (fresh) {
      const known = this.counter.known, also = known && known in ALSO ? known as keyof typeof ALSO : null, id = also ? null : known ? known as ExerciseId : recognise(L);
      this.set = { exercise: id, name: also ? ALSO[also] : id ? EXERCISES[id].name : 'Your movement', reps: [] };
      this.sets.push(this.set); this.far = []; this.told = -9;
      const start = sides(reps[0], L);
      this.twoSided = !!start && Math.min(start.left, start.right) > 0.6; // a one-armed curl isn't uneven, it's one-armed
      out.push({ type: 'movement', set: this.set });
    }
    for (const r of reps) this.log(r, L);
    const n = this.reps;
    out.push({ type: 'rep', reps: n, compared: this.set!.reps[n - 1] });
    // Fast reps leave little time to talk, so a new movement gets one short introduction: its name, or that it's new.
    const called = this.set!.exercise ?? (this.counter.known && this.counter.known in ALSO ? { raise: 'front', pullup: 'pullup', bench: 'bench' }[this.counter.known as keyof typeof ALSO] : null);
    if (fresh && this.sets.length > 1 && !called) out.push({ type: 'say', line: 'free.new' });
    else if (fresh && reps.length <= 4) out.push({ type: 'say', line: `free.got.${reps.length}` });
    else if (n <= MOST) out.push({ type: 'say', line: `count.${n}`, urgent: true });
    if (fresh && called) out.push({ type: 'say', line: `free.name.${called}` });
  }

  private log(r: FreeRep, L: Learned): Compared {
    this.far.push(reach(r, L));
    // One wild rep shouldn't become the best that every other rep is held to.
    const top = [...this.far].sort((a, b) => b - a), best = top.length > 3 && top[0] > top[1] * 1.15 ? top[1] : top[0], seconds = r.end - r.start;
    const c: Compared = { range: best > 0.01 ? Math.min(1, this.far[this.far.length - 1] / best / shown(r)) : null, seconds, usual: median([...this.set!.reps.map(x => x.seconds), seconds]), sides: this.twoSided ? sides(r, L) : null };
    this.set!.reps.push(c);
    return c;
  }

  private add(r: FreeRep, out: PlayEvent[]) {
    if (!this.set) return;
    const c = this.log(r, this.counter.learned!), n = this.reps;
    out.push({ type: 'rep', reps: n, compared: c });
    if (n <= MOST) out.push({ type: 'say', line: `count.${n}`, urgent: true });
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
