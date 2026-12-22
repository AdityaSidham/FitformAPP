// The small network that says how far into a rep you are. It reads a steady 15 times a second and remembers the last few
// seconds, so one bad camera frame doesn't fool it. eval/model/train.py makes the weights.

interface Layer { w: number[]; b: number[] }
export interface Weights { exercises: string[]; rate: number; /** How many steps the answer runs behind. */ lag: number; dense: Layer; update: Layer; reset: Layer; fresh: Layer; out: Layer }
/** `far` is 0 at the start of a rep and 1 at its far end. `on` is how sure it is that you're doing that exercise at all. */
export interface Reading { t: number; far: number[]; on: number[] }

/** Longer than this without a clear view, in seconds, and it starts again. */
export const BLIND = 1.2;
type Vec = Float64Array<ArrayBuffer>;
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export class RepNet {
  private h: Vec; private u: Vec; private x: Vec; private both: Vec;
  private was: { t: number; x: ArrayLike<number> } | null = null; private next = 0;
  constructor(readonly net: Weights) { this.h = new Float64Array(net.update.b.length); this.u = new Float64Array(net.dense.b.length); this.x = new Float64Array(net.dense.w.length / net.dense.b.length); this.both = new Float64Array(this.u.length + this.h.length); }

  forget() { this.was = null; this.h.fill(0); }

  /** Takes the looks of one camera frame and gives a reading for every step since the last one. */
  read(t: number, looks: ArrayLike<number>): Reading[] {
    const { was, net } = this, step = 1 / net.rate, out: Reading[] = [];
    if (was && t <= was.t) return out;
    if (!was || t - was.t > BLIND) { this.forget(); this.next = t; }
    const from = this.was ?? { t, x: looks }, gap = t - from.t;
    for (; this.next <= t + 1e-9; this.next += step) {
      const k = gap > 0 ? Math.min(1, Math.max(0, (this.next - from.t) / gap)) : 1, n = this.x.length - 1;
      for (let i = 0; i < n; i++) this.x[i] = from.x[i] + (looks[i] - from.x[i]) * k;
      this.x[n] = gap > 0.25 ? 1 : 0;
      out.push(this.think(this.next));
    }
    this.was = { t, x: Float64Array.from(looks) };
    return out;
  }

  private think(t: number): Reading {
    const { net, u, h, both } = this;
    layer(net.dense, this.x, u); for (let i = 0; i < u.length; i++) if (u[i] < 0) u[i] *= 0.05;
    both.set(u); both.set(h, u.length);
    const z = layer(net.update, both).map(sigmoid), r = layer(net.reset, both).map(sigmoid);
    for (let i = 0; i < h.length; i++) both[u.length + i] = r[i] * h[i];
    const c = layer(net.fresh, both);
    for (let i = 0; i < h.length; i++) h[i] += z[i] * (Math.tanh(c[i]) - h[i]);
    const y = layer(net.out, h), n = net.exercises.length;
    return { t: t - net.lag / net.rate, far: Array.from(y.subarray(0, n), sigmoid), on: Array.from(y.subarray(n), sigmoid) };
  }
}

/** A few networks trained separately. Their average is steadier than any one of them. */
export class RepNets {
  readonly exercises: string[]; private nets: RepNet[];
  constructor(all: Weights[]) { this.nets = all.map(w => new RepNet(w)); this.exercises = all[0].exercises; }
  forget() { for (const n of this.nets) n.forget(); }
  read(t: number, looks: ArrayLike<number>): Reading[] {
    const all = this.nets.map(n => n.read(t, looks)), mean = (v: number[][]) => v[0].map((_, k) => v.reduce((s, x) => s + x[k], 0) / v.length);
    return all[0].map((r, i) => ({ t: r.t, far: mean(all.map(a => a[i].far)), on: mean(all.map(a => a[i].on)) }));
  }
}

function layer({ w, b }: Layer, x: Vec, y: Vec = new Float64Array(b.length)): Vec {
  for (let o = 0, at = 0; o < b.length; o++) { let s = b[o]; for (let i = 0; i < x.length; i++) s += w[at++] * x[i]; y[o] = s; }
  return y;
}
