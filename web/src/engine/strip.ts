// The line on a chart of the last few seconds: how far into a rep you were at every moment, with a mark on each rep.

interface At { t: number; v: number }
/** A place on the chart: `x` from its left edge to its right one, and `v` from the start of a rep to its far end, both from 0 to 1. */
export interface Point { x: number; v: number }
export interface Mark extends Point { /** Which rep it was. Null when it didn't count. */ n: number | null }
const GAP = 0.4; // seconds without a reading that break the line
const AHEAD = 0.05; // share of the chart that's empty in front of the newest reading, when the line stays in place

/** It scrolls, with the newest reading at the right edge. With `still`, nothing moves: the newest writes over the oldest. */
export class Strip {
  private line: At[] = []; private reps: (At & { n: number | null })[] = [];
  /** `span` is how many seconds fit on it. */
  constructor(readonly span = 12) {}

  add(t: number, v: number) {
    const { line, reps, span } = this; if (line.length && t <= line[line.length - 1].t) return;
    line.push({ t, v }); while (line[0].t < t - span - 1) line.shift(); while (reps.length && reps[0].t < t - span) reps.shift();
  }
  /** Marks a rep at its far end, which is where the line went furthest between two moments. */
  mark(from: number, to: number, n: number | null) {
    let far: At | null = null; for (const p of this.line) if (p.t >= from && p.t <= to && (!far || p.v > far.v)) far = p;
    if (far) this.reps.push({ ...far, n });
  }
  clear() { this.line = []; this.reps = []; }

  /** What the line said at a moment. Null where it has a gap. */
  at(t: number): number | null {
    const i = this.line.findIndex(p => p.t >= t), b = this.line[i], a = this.line[i - 1]; if (i < 0) return null;
    return b.t === t ? b.v : !a || b.t - a.t > GAP ? null : between(a, b, t);
  }
  /** The moment that's at a place on the chart. */
  when(x: number, now: number, still = false): number { return now - this.span * (still ? (((now / this.span - x) % 1) + 1) % 1 : 1 - x); }

  /** The line in pieces, each without a gap. */
  lines(now: number, still = false): Point[][] {
    const out: Point[][] = [], left = this.left(now, still); let was: At | null = null;
    for (const p of this.line) {
      if (p.t > now) break; if (p.t < left) { was = p; continue; }
      const near = was && p.t - was.t <= GAP ? was : null, x = this.across(p.t, now, still); let last = out[out.length - 1];
      if (!near || !last || x < last[last.length - 1].x) out.push((last = near && near.t < left ? [{ x: this.across(left, now, still), v: between(near, p, left) }] : []));
      last.push({ x, v: p.v }); was = p;
    }
    return out;
  }
  marks(now: number, still = false): Mark[] { const left = this.left(now, still); return this.reps.filter(r => r.t >= left && r.t <= now).map(r => ({ x: this.across(r.t, now, still), v: r.v, n: r.n })); }

  private left(now: number, still: boolean) { return now - this.span * (still ? 1 - AHEAD : 1); }
  private across(t: number, now: number, still: boolean) { return still ? (t / this.span) % 1 : 1 - (now - t) / this.span; }
}
const between = (a: At, b: At, t: number) => a.v + ((b.v - a.v) * (t - a.t)) / (b.t - a.t);
