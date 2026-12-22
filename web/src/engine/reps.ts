// Turns a stream of poses into reps. A rep needs the full range and a return to the start.
import { confidence, measure, type Exercise, type Measures, type Rep } from './exercises';
import { kneeGap, turnedAway, type Frame } from './geometry';

export type RepEvent = { type: 'start' } | { type: 'count' } | { type: 'rep'; rep: Rep };

export const MIN_CONFIDENCE = 0.5;
const FACING = 30; // degrees: past this the camera can't judge the gap between the knees
const SETTLE = 0.5; // seconds allowed for the last bit of a deadlift's lockout
const LOST = 0.7; // seconds without a clear view before a rep is dropped

const each = (a: Measures, b: Measures, f: (x: number, y: number) => number) => Object.fromEntries(Object.entries(a).map(([k, x]) => [k, f(x, b[k as keyof Measures])])) as unknown as Measures;
const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];

/** How much further a joint could have gone than any frame shows. On a slow machine, the turn at the bottom of a fast rep
 *  falls between two frames. The joint can't move faster than it did in the rest of the rep, and it slows down to turn. */
function unseen(trace: { t: number; angle: number }[]): number {
  const v = trace.map(x => x.angle), start = v[0], far = v.reduce((k, a, i) => (Math.abs(a - start) > Math.abs(v[k] - start) ? i : k), 0), swing = Math.abs(v[far] - start) / 2;
  const speed = Math.max(...trace.slice(1).map((x, i) => Math.abs(x.angle - v[i]) / Math.max(0.01, x.t - trace[i].t)));
  return Math.max(0, ...[far, far + 1].filter(i => i > 0 && i < v.length).map(i => {
    const travel = speed * (trace[i].t - trace[i - 1].t);
    return Math.min((travel - Math.abs(v[i] - v[i - 1])) / 2, travel ** 2 / (8 * Math.max(1, swing)));
  }));
}

export class RepCounter {
  angle = NaN;
  moving = false;
  /** True once the rep in progress has been counted. */
  counted = false;
  private armed = false; // seen at the start position, so the next move can be a rep
  private seen = 0;
  private before = { t: 0, angle: NaN };
  private standing: number[] = [];
  private bottom: { angle: number; gap: number }[] = [];
  private rep?: Rep;
  private trace: { t: number; angle: number }[] = [];
  private done?: { rep: Rep; until: number }; // finished, but still straightening up

  constructor(readonly ex: Exercise) {}

  /** The furthest the joint has gone in the rep in progress. */
  get extreme() { return this.rep?.extreme ?? NaN; }

  /** Is angle `a` at or past `b` in the working direction? */
  private past(a: number, b: number) { return (a - b) * this.ex.dir >= 0; }

  update({ t, world: w }: Frame): RepEvent[] {
    const { ex } = this, out: RepEvent[] = [];
    if (confidence(ex, w) < MIN_CONFIDENCE) {
      if (t - this.seen > LOST) { this.close(out); this.reset(); }
      return out;
    }
    this.seen = t;
    const m = measure(w);
    if (!ex.valid(m, w)) { this.close(out); this.reset(); return out; }
    const { before } = this, a = (this.angle = m[ex.drive]), facing = turnedAway(w) < FACING;
    this.before = { t, angle: a };

    if (!this.moving) {
      if (!this.past(a, ex.rest)) {
        this.armed = true;
        if (this.done) { this.done.rep.back = each(this.done.rep.back, m, Math.max); if (t > this.done.until) this.close(out); }
        if (facing) { this.standing.push(kneeGap(w)); if (this.standing.length > 45) this.standing.shift(); }
      } else if (this.armed && this.past(a, ex.begin)) {
        this.close(out);
        this.moving = true; this.counted = false; this.bottom = []; this.trace = [before, { t, angle: a }];
        // The move began somewhere between the last frame and this one.
        const k = (before.angle - ex.begin) / (before.angle - a), start = k >= 0 && k <= 1 ? before.t + k * (t - before.t) : t;
        this.rep = { full: false, start, gap: t - before.t, peak: t, end: t, extreme: a, missed: 0, first: m, far: m, most: m, least: m, back: m };
        out.push({ type: 'start' });
      }
      return out;
    }

    const r = this.rep!;
    this.trace.push({ t, angle: a });
    if (before.t === r.peak) r.gap = Math.max(r.gap, t - before.t); // the real turn may have come after the last frame on the way in
    if (this.past(a, r.extreme)) { r.gap = Math.max(r.gap, t - before.t); r.extreme = a; r.peak = t; r.far = m; }
    r.most = each(r.most, m, Math.max); r.least = each(r.least, m, Math.min);
    if (facing) this.bottom.push({ angle: a, gap: kneeGap(w) });
    if (!r.full && this.past(r.extreme, ex.full)) r.full = true;
    if (r.full && !this.counted && ex.countAt === 'peak') { this.counted = true; out.push({ type: 'count' }); }

    if (!this.past(a, ex.rest)) {
      this.moving = false;
      r.end = t;
      r.missed = unseen(this.trace);
      if (!r.full && this.past(r.extreme + ex.dir * r.missed, ex.full)) { r.full = true; if (ex.countAt === 'peak') { this.counted = true; out.push({ type: 'count' }); } } // it may well have been, so it counts
      const deep = this.bottom.filter(b => Math.abs(b.angle - r.extreme) < 15).map(b => b.gap);
      if (deep.length >= 3 && this.standing.length >= 8) r.kneeRatio = median(deep) / median(this.standing);
      if (r.full && ex.countAt === 'return') out.push({ type: 'count' });
      r.back = m;
      if (r.full || this.past(r.extreme, ex.attempt)) { this.done = { rep: r, until: t + (ex.id === 'deadlift' ? SETTLE : 0) }; if (ex.id !== 'deadlift') this.close(out); }
    }
    return out;
  }

  /** Hands over a finished rep. A deadlift waits a moment first, to see whether you stand all the way up. */
  private close(out: RepEvent[]) { if (this.done) out.push({ type: 'rep', rep: this.done.rep }); this.done = undefined; }

  reset() { this.moving = false; this.armed = false; this.angle = NaN; }
}
