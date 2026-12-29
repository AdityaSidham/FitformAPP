// Counts any repeated movement without being told what it is.
//
// 1. Each frame becomes a list of joint angles, so it doesn't matter where you stand or how big you are.
// 2. Until it knows your movement, it looks back over the last few seconds for the combination of joints that moves
//    most, and for turning points in it. Two trips out and back along the same path are a maybe: tying your shoes twice
//    looks like that too. A third one makes it certain, and all three count.
// 3. After that, a rep counts only if your whole body follows the learned path again, whatever the speed.
// 4. For seven common exercises there's also a small network, trained on real people. When it's sure what you're doing, its
//    reps are used instead, because it copes better with a body the camera can't see well.
import { N, NAMES, describe, scaleOf, type Vec } from './features';
import { mid, type Frame } from './geometry';
import { Looker } from './look';
import { RepNets, type Weights } from './model';
import { Pulse } from './pulse';
import learned from './reps.json';

/** Where to look for the movement: the whole body first, then its parts, so a badly seen part can't hide a clear one. */
const PARTS = [NAMES.map((_, i) => i), [0, 1, 2, 3, 8, 9, 14], [4, 5, 6, 7, 10, 11, 13], [12, 15, 16, 17, 18, 4, 5, 2, 3]];
export const LEVELS = 8;

const T = {
  every: 0.25, // seconds between searches
  windows: [3, 5, 8, 13, 22], // seconds to look back
  motion: 0.55, // the least movement worth looking at
  turn: 0.42, // share of the movement that makes a turning point
  even: 0.42, // the smaller of two reps against the bigger
  shortest: 0.3, // seconds for one rep
  alike: [0.72, 0.78, 0.64, 0.5, 0.4, 0.34], // how closely two, three, four and more reps must match
  paced: 2, // the longest rep of a new movement against the shortest
  hurry: 3, // the same for later reps, against the usual one
  slow: 0.72, // the same for reps longer than three seconds
  first: 6, // the longest a rep can take while it's still learning
  chain: 0.2, // the worst match allowed between neighbours in a longer run
  uneven: 0.5, // how much uneven timing counts against a run
  keep: 0.42, loose: 0.6, // how closely each later rep must match: this much, or this share of how well the learned ones matched
  again: 0.78, // two refused reps this alike were right, and the learned one was wrong
  size: 0.45, // the smallest rep that counts, against the learned one
  part: 0.92, // how much less to trust one part of the body than all of it
  body: 0.6, // how much the height in the picture says, against a joint
  pause: 3, // seconds between reps while it's still learning
  roam: 0.65, // metres the hips can move sideways before it's walking, not a rep
  idle: 9, // seconds without a rep before it starts looking again
  sure: 0.6, // how sure the network has to be that it's one of its exercises, over each of the first three reps
  still: 0.3, // and over every rep after that
};
export type Tuning = typeof T;

/** The way out and the way back, each as the pose at evenly spaced points along the movement, not in time. */
type Path = Vec[];
interface Sample { t: number; x: Vec; seen: Vec; c: { x: number; y: number }; size: number }
export interface FreeRep { start: number; far: number; end: number; /** The longest time between two frames. */ gap: number; /** The body at the start and at the far end, not averaged. */ ends: [Vec, Vec]; /** Against the learned rep. */ size: number; alike: number; path: Path }
export interface Learned { way: Vec; middle: Vec; weight: Vec; rest: number; far: number; path: Path; reps: number; seconds: number; /** How closely the learned reps match each other. */ match: number }
export type FreeEvent = { type: 'maybe'; reps: FreeRep[] } | { type: 'mistaken' } | { type: 'learned'; reps: FreeRep[]; same: boolean } | { type: 'rep'; rep: FreeRep } | { type: 'skipped'; why: 'different' | 'small' } | { type: 'lost' };

const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));

/** 1 when two reps trace the same path through every joint, 0 when they have nothing in common. */
export function alike(a: Path, b: Path, weight: Vec): number {
  let shared = 0, spread = 0;
  for (let i = 0; i < N; i++) {
    let ma = 0, mb = 0, apart = 0, moved = 0;
    for (let k = 0; k < a.length; k++) { ma += a[k][i]; mb += b[k][i]; }
    ma /= a.length; mb /= b.length;
    for (let k = 0; k < a.length; k++) { apart += (a[k][i] - b[k][i]) ** 2; moved += (a[k][i] - ma) ** 2 + (b[k][i] - mb) ** 2; }
    // A joint that disagrees completely counts against the match, but can't outweigh the ones that agree.
    shared += weight[i] * Math.max(-0.5 * moved, moved - apart); spread += weight[i] * moved;
  }
  return spread < 1e-9 ? 0 : shared / spread;
}

/** What the network knows, in the order of its outputs. */
export type KnownId = 'squat' | 'pushup' | 'jack' | 'situp' | 'raise' | 'pullup' | 'bench';
interface Trip { start: number; peak: number; end: number; on: number }
/** Follows all the network's exercises at once. */
class Trained {
  readonly names: KnownId[]; private net: RepNets; private looker = new Looker(); private pulses: Pulse[]; private past: { t: number; far: number[]; on: number[] }[] = [];
  constructor(w: Weights[]) { this.names = w[0].exercises as KnownId[]; this.net = new RepNets(w); this.pulses = this.names.map(() => new Pulse()); }
  /** Reps that have just ended, as [exercise, rep]. */
  read(f: Frame): [number, Trip][] {
    const out: [number, Trip][] = [];
    for (const r of this.net.read(f.t, this.looker.read(f))) {
      this.past.push(r); while (this.past[0].t < r.t - 24) this.past.shift();
      this.pulses.forEach((p, k) => { for (const e of p.update(r.t, r.far[k])) if (e.type === 'rep') { const during = this.past.filter(x => x.t >= e.start && x.t <= e.end); out.push([k, { start: e.start, peak: e.peak, end: e.end, on: during.reduce((a, x) => a + x.on[k], 0) / Math.max(1, during.length) }]); } });
    }
    return out;
  }
  far(t: number, k: number): number {
    let i = this.past.length - 1; while (i > 0 && this.past[i].t > t) i--;
    const a = this.past[i], b = this.past[i + 1]; if (!a) return 0; if (!b) return a.far[k];
    return a.far[k] + (b.far[k] - a.far[k]) * clamp((t - a.t) / (b.t - a.t), 0, 1);
  }
  progress(k: number) { return clamp(this.pulses[k].value || 0, 0, 1); }
  moving(k: number) { return this.pulses[k].moving; }
}

export class FreeCounter {
  count = 0;
  learned: Learned | null = null;
  /** Reps that look right so far but aren't certain yet. They aren't in `count`. */
  maybe = 0;
  /** How far into a rep you are: 0 at the start, 1 at the far end. */
  progress = 0;
  private past: Sample[] = [];
  private looked = -Infinity; private guessed = 0;
  private since = -Infinity; // nothing before this moment can be counted again
  private lastRep = 0; private misses = 0; private refused: FreeRep | null = null;
  private low = { u: 0, i: 0 }; private high = { u: 0, i: 0 }; private out = false;
  private smooth: Vec | null = null;

  /** The exercise the network is counting, or null while the general method does it. */
  known: KnownId | null = null;
  private trained: Trained | null; private at = -1; private runs: Trip[][] = [];
  /** The middle of every rep the general method has counted. */
  private done: number[] = [];

  constructor(readonly tuning: Tuning = T, weights: Weights[] | null = learned as Weights[]) { this.trained = weights && new Trained(weights); }

  private scale = 0;
  update({ t, world, image }: Frame): FreeEvent[] {
    const scale = scaleOf(image, world), gone = t - (this.past[this.past.length - 1]?.t ?? -99);
    this.scale = this.scale && gone < 1.2 ? this.scale + (scale - this.scale) * clamp(gone * 0.4, 0, 1) : scale;
    const { x, seen } = describe({ world, image }, this.scale), last = this.past[this.past.length - 1], events: FreeEvent[] = [];
    if (last && t - last.t > 1.2) { this.past = []; this.smooth = null; this.out = false; }
    // Weigh each joint by how well the camera has seen it lately.
    this.smooth ??= seen.slice();
    for (let i = 0; i < N; i++) this.smooth[i] += (seen[i] - this.smooth[i]) * clamp((t - (last?.t ?? t)) * 1.5, 0, 1);
    this.past.push({ t, x, seen, c: mid(image[23], image[24]), size: this.scale });
    while (this.past.length && t - this.past[0].t > this.tuning.windows[this.tuning.windows.length - 1] + 1) { this.past.shift(); this.low.i--; this.high.i--; }
    for (const [k, trip] of this.trained?.read({ t, world, image }) ?? []) this.trip(k, trip, t, events);
    if (this.known) {
      this.progress = this.trained!.progress(this.at);
      const long = Math.max(4, this.learned!.seconds * 2.5);
      if (t - this.lastRep > long && !this.trained!.moving(this.at)) { this.known = null; this.low = { u: this.along(this.learned!, x), i: this.past.length - 1 }; this.out = false; this.misses = 1; } // over to the general method
      else return events;
    }
    if (this.learned) this.follow(t, events);
    if (t - this.looked >= this.tuning.every) { this.looked = t; this.search(t, events); }
    return events;
  }

  /** The network saw a rep of exercise `k`. */
  private trip(k: number, trip: Trip, t: number, events: FreeEvent[]) {
    this.which = k;
    const { sure, still, pause } = this.tuning, mine = !!this.known && k === this.at, run = (this.runs[k] ??= []), last = run[run.length - 1], usual = run.length ? run.reduce((s, x) => s + x.end - x.start, 0) / run.length : 0;
    // Hands go overhead in a jumping jack. A lateral raise looks much the same to the network, but stops at the shoulders.
    const arms = this.past.filter(s => s.t >= trip.start && s.t <= trip.end).map(s => Math.max(s.x[2], s.x[3]));
    if (trip.on < (mine ? still : sure) || (this.trained!.names[k] === 'jack' && arms.length && Math.max(...arms) < 1.2)) { if (!mine) run.length = 0; return; }
    if (last && trip.start - last.end > Math.max(pause, usual)) run.length = 0;
    run.push(trip); if (run.length > 6) run.shift();
    const fresh = run.filter(x => (x.start + x.end) / 2 > this.since && x.start >= this.past[0].t);
    if (mine) { for (const x of fresh) { this.count++; this.lastRep = t; this.since = x.end; this.learned!.reps++; this.learned!.seconds += 0.25 * (x.end - x.start - this.learned!.seconds); events.push({ type: 'rep', rep: this.cut(x, this.learned!.weight, this.learned!.path) }); } return; }
    // Somebody else's exercise only takes over when it's the clearest of them all.
    if (run.length < 3) { if (run.length === 2 && !this.learned && !this.maybe) { this.maybe = 2; this.guessed = t; events.push({ type: 'maybe', reps: [] }); } return; }
    const score = (r: Trip[] = []) => r.slice(-3).filter(x => x.end > run[run.length - 3].start).reduce((s, x) => s + x.on * (x.end - x.start), 0);
    if (this.runs.some((r, j) => r && j !== k && score(r) > score(run)) || (this.known && fresh.length < 3)) return;
    // Two methods that agree need no referee.
    if (this.learned && !this.known && this.done.filter(x => x >= run[0].start && x <= run[run.length - 1].end).length === run.length) return;
    const reps = run.filter(x => x.start >= this.past[0].t), weight = new Float64Array(N).map((_, d) => clamp((this.smooth![d] - 0.2) / 0.5, 0.02, 1) * (d >= 15 && d !== 17 ? this.tuning.body : 1));
    if (reps.length < 2) return;
    const cuts = reps.map(x => this.cut(x, weight)), path = cuts[0].path.map((_, p) => new Float64Array(N).map((_, d) => cuts.reduce((s, r) => s + r.path[p][d], 0) / cuts.length));
    for (const r of cuts) r.alike = alike(r.path, path, weight);
    const a = path[0], b = path[LEVELS], way = new Float64Array(N).map((_, d) => (b[d] - a[d]) * weight[d]), long = Math.hypot(...way) || 1, middle = new Float64Array(N).map((_, d) => (a[d] + b[d]) / 2);
    for (let d = 0; d < N; d++) way[d] /= long;
    const L: Learned = { way, middle, weight, rest: 0, far: 1, path, reps: cuts.length, seconds: reps.reduce((s, x) => s + x.end - x.start, 0) / reps.length, match: cuts.reduce((s, r) => s + r.alike, 0) / cuts.length }, rest = this.along(L, a), far = this.along(L, b);
    L.rest = rest; L.far = Math.abs(far - rest) < 1e-6 ? rest + 1 : far;
    const old = this.learned ?? this.before, during = !this.known && !!this.learned && this.lastRep > run[0].start, same = during || (!!old && alike(old.path, path, weight) > 0.3), add = cuts.filter((_, i) => fresh.includes(reps[i]));
    this.learned = L; this.before = null; this.known = this.trained!.names[k]; this.at = k; this.maybe = 0; this.misses = 0; this.refused = null; this.out = false; this.lastRep = t;
    if (!add.length) return;
    this.count += add.length; this.since = reps[reps.length - 1].end;
    events.push({ type: 'learned', reps: add, same });
  }
  private cut(x: Trip, weight: Vec, model?: Path): FreeRep {
    const near = (t: number) => { let i = this.past.length - 1; while (i > 0 && this.past[i].t > t) i--; return i; }, last = this.past.length - 1, a = Math.min(near(x.start), last - 2), b = clamp(near(x.peak), Math.max(0, a) + 1, last - 1);
    return this.rep(i => this.trained!.far(this.past[i].t, this.which), Math.max(0, a), b, Math.max(b + 1, near(x.end)), weight, model);
  }
  private which = 0;

  /** Counts reps of the movement it knows. */
  private follow(t: number, events: FreeEvent[]) {
    const L = this.learned!, k = this.tuning, i = this.past.length - 1, u = this.along(L, this.past[i].x);
    this.progress = u;
    if (!this.out) {
      if (u < this.low.u || this.low.i < 0) this.low = { u, i };
      if (u - this.low.u > k.size) { this.out = true; this.high = { u, i }; }
    } else {
      if (u > this.high.u) this.high = { u, i };
      const swing = this.high.u - this.low.u;
      if (this.high.u - u > Math.max(k.size * 0.9, swing * 0.62)) {
        this.out = false;
        if (this.low.i >= 0 && this.high.i > this.low.i) {
          const rep = this.rep(j => this.along(L, this.past[j].x), this.low.i, this.high.i, i, L.weight, L.path), long = rep.end - rep.start, paced = long >= k.shortest && Math.max(long, L.seconds) / Math.min(long, L.seconds) <= k.hurry;
          if (rep.alike >= Math.min(k.keep, k.loose * L.match) && paced && this.roamed(rep.start, rep.end) < k.roam) {
            this.count++; this.misses = 0; this.refused = null; this.lastRep = t; this.since = t; this.done.push((rep.start + rep.end) / 2);
            const a = 0.25;
            L.reps++; L.seconds += a * (long - L.seconds);
            for (let p = 0; p < L.path.length; p++) for (let d = 0; d < N; d++) L.path[p][d] += a * (rep.path[p][d] - L.path[p][d]);
            const s = L.far - L.rest; L.rest += 0.3 * clamp(this.low.u, -0.3, 0.3) * s; L.far += 0.3 * clamp(this.high.u - 1, -0.3, 0.3) * s;
            events.push({ type: 'rep', rep });
          } else if (paced && this.refused && rep.start - this.refused.end < L.seconds + 1 && alike(rep.path, this.refused.path, L.weight) >= k.again) {
            // The same thing twice in a row: that's the movement now.
            const pair = [this.refused, rep];
            this.done.push(...pair.map(r => (r.start + r.end) / 2));
            this.count += 2; this.misses = 0; this.refused = null; this.lastRep = this.since = t;
            L.path = rep.path.map((p, j) => p.map((v, d) => (v + pair[0].path[j][d]) / 2)); L.seconds = (rep.end - pair[0].start) / 2; L.reps += 2;
            events.push({ type: 'learned', reps: pair, same: true });
          } else { this.misses++; this.refused = rep; events.push({ type: 'skipped', why: 'different' }); }
        }
        this.low = { u, i };
      }
    }
    if (t - this.lastRep > Math.max(k.idle, L.seconds * 2.5) && !this.out) { this.forget(events); }
  }
  private before: Learned | null = null;
  private forget(events: FreeEvent[]) { this.before = this.learned; this.learned = null; this.out = false; this.progress = 0; events.push({ type: 'lost' }); }

  private along(L: Learned, x: Vec) { let s = 0; for (let d = 0; d < N; d++) s += L.way[d] * (x[d] - L.middle[d]) * L.weight[d]; return (s - L.rest) / (L.far - L.rest); }

  /** Cuts one rep out of the past, as poses at even steps of progress. `u` gives the progress at each moment. */
  private rep(u: (i: number) => number, a: number, b: number, c: number, weight: Vec, model?: Path): FreeRep {
    const u0 = u(a), u1 = u(b), go = (from: number, to: number, path: Path) => {
      const start = u(from), end = u(to), up = end > start;
      let j = from, best = start;
      for (let k = 0; k <= LEVELS; k++) {
        const want = start + ((end - start) * k) / LEVELS;
        while (j < to && (up ? best < want : best > want)) { const v = u(++j); if (up ? v > best : v < best) best = v; }
        // A little averaging keeps one bad frame from spoiling a whole rep.
        const lo = Math.max(from, j - 1), hi = Math.min(to, j + 1), p = new Float64Array(N);
        for (let m = lo; m <= hi; m++) { const x = this.past[m].x; for (let d = 0; d < N; d++) p[d] += x[d] / (hi - lo + 1); }
        path.push(p);
      }
    };
    const path: Path = [];
    go(a, b, path); go(b, c, path);
    let start = a; // skip the time spent standing still before the rep
    while (start < b && (u(start + 1) - u0) / (u1 - u0) < 0.08) start++;
    return { start: this.past[start].t, far: this.past[b].t, end: this.past[c].t, gap: Math.max(...this.past.slice(start, c + 1).map((p, i, all) => (i ? p.t - all[i - 1].t : 0))), ends: [this.past[a].x, this.past[b].x], size: Math.abs(u1 - u0), alike: model ? alike(path, model, weight) : 1, path };
  }

  /** Looks for a movement that has just been repeated. */
  private search(t: number, events: FreeEvent[]) {
    const k = this.tuning, last = this.past.length - 1;
    if (last < 8) return;
    // While reps keep coming there's nothing to look for.
    if (this.learned && !this.misses && t - this.lastRep < Math.max(3, this.learned.seconds * 1.6)) return;
    let best: { L: Learned; reps: FreeRep[]; score: number } | null = null, first = last + 1;
    const sum = new Float64Array(N), cross = Array.from({ length: N }, () => new Float64Array(N));
    for (const back of k.windows) {
      const from = Math.max(t - back, this.since - 0.05), had = first;
      // Each longer look back adds to the sums from the shorter one.
      while (first > 0 && this.past[first - 1].t >= from) { const x = this.past[--first].x; for (let a = 0; a < N; a++) { const row = cross[a], xa = x[a]; sum[a] += xa; for (let b = a; b < N; b++) row[b] += xa * x[b]; } }
      if (first === had) break; // no more past to look at
      const n = last - first + 1;
      if (n < 9) continue;
      const middle = sum.map(v => v / n) as Vec, cov = cross.map((row, a) => row.map((v, b) => v / n - middle[a] * middle[b]));
      for (const [i, part] of PARTS.entries()) for (const f of this.pattern(first, last, part, middle, cov, i ? k.part : 1)) if (!best || f.score > best.score) best = f;
    }
    if (!best) { if (this.maybe && t - this.guessed > 6) { this.maybe = 0; events.push({ type: 'mistaken' }); } return; }
    if (this.learned) {
      // Already counting something. Only change our mind for a clearly repeated movement the current one is missing.
      if (best.reps.length < 3 || this.lastRep > best.reps[0].start + 0.3) return;
    }
    if (best.reps.length < 3) { if (!this.maybe) events.push({ type: 'maybe', reps: best.reps }); this.maybe = 2; this.guessed = t; return; }
    this.maybe = 0;
    const old = this.learned ?? this.before, same = !!old && alike(old.path, best.L.path, best.L.weight) > 0.3;
    this.learned = best.L; this.before = null;
    this.done.push(...best.reps.map(r => (r.start + r.end) / 2));
    this.count += best.reps.length; this.misses = 0; this.refused = null; this.lastRep = this.since = t; this.out = false;
    this.low = { u: this.along(best.L, this.past[last].x), i: last };
    events.push({ type: 'learned', reps: best.reps, same });
  }

  /** The two strongest combinations of these joints, checked for repeats. */
  private pattern(first: number, last: number, part: number[], middle: Vec, whole: Vec[], trust: number) {
    const n = last - first + 1, m = part.length, weight = new Float64Array(N), cov = new Float64Array(m * m), v = new Float64Array(m), next = new Float64Array(m), q = new Float64Array(m);
    for (const d of part) weight[d] = clamp((this.smooth![d] - 0.2) / 0.5, 0.02, 1) * (d >= 15 && d !== 17 ? this.tuning.body : 1);
    let all = 0;
    for (let a = 0; a < m; a++) { for (let b = 0; b < m; b++) cov[a * m + b] = whole[Math.min(part[a], part[b])][Math.max(part[a], part[b])] * weight[part[a]] * weight[part[b]]; all += cov[a * m + a]; }
    const out: { L: Learned; reps: FreeRep[]; score: number }[] = [], least = (this.tuning.motion / 3) ** 2;
    for (let pc = 0; pc < 2 && all > least; pc++) {
      let power = 0;
      for (let a = 0; a < m; a++) v[a] = cov[a * m + a] + 1e-9 * (a + 1);
      for (let it = 0; it < 12; it++) {
        let long = 0;
        for (let a = 0; a < m; a++) { let p = 0; for (let b = 0; b < m; b++) p += cov[a * m + b] * v[b]; next[a] = p; long += p * p; }
        power = Math.sqrt(long);
        if (power < 1e-9) break;
        for (let a = 0; a < m; a++) v[a] = next[a] / power;
      }
      if (power < least) break;
      all -= power;
      const s = new Float64Array(n), way = new Float64Array(N);
      let zero = 0;
      for (let a = 0; a < m; a++) { for (let b = 0; b < m; b++) cov[a * m + b] -= power * v[a] * v[b]; way[part[a]] = v[a]; q[a] = v[a] * weight[part[a]]; zero += q[a] * middle[part[a]]; }
      for (let i = 0; i < n; i++) { const x = this.past[first + i].x; let p = -zero; for (let a = 0; a < m; a++) p += q[a] * x[part[a]]; s[i] = p; }
      const f = this.cycles(s, first, last, way, middle, weight);
      if (f) { f.score *= trust; out.push(f); }
    }
    return out;
  }

  /** Finds trips out and back that end right now and match each other. */
  private cycles(s: Vec, first: number, last: number, way: Vec, middle: Vec, weight: Vec) {
    const k = this.tuning, order = s.slice().sort(), size = order[Math.floor(order.length * 0.96)] - order[Math.floor(order.length * 0.04)];
    if (size < k.motion) return null;
    const turns: { i: number; v: number }[] = [], step = k.turn * size;
    let lo = 0, hi = 0, dir = 0;
    for (let i = 1; i < s.length; i++) {
      if (s[i] > s[hi]) hi = i;
      if (s[i] < s[lo]) lo = i;
      if (dir >= 0 && s[hi] - s[i] > step) { if (dir === 0 && lo < hi) turns.push({ i: lo, v: s[lo] }); turns.push({ i: hi, v: s[hi] }); dir = -1; lo = i; }
      else if (dir <= 0 && s[i] - s[lo] > step) { if (dir === 0 && hi < lo) turns.push({ i: hi, v: s[hi] }); turns.push({ i: lo, v: s[lo] }); dir = 1; hi = i; }
    }
    const now = dir > 0 ? hi : lo;
    if (dir === 0 || turns.length < 4) return null;
    // The last trip has to be nearly finished, otherwise wait.
    const start = turns[turns.length - 2].v, far = turns[turns.length - 1].v;
    if (Math.abs(s[now] - far) < 0.72 * Math.abs(start - far)) return null;
    const ends = [...turns, { i: now, v: s[now] }], sign = Math.sign(far - start), L = { way: way.map(v => v * sign), middle, weight, rest: 0, far: 0 };
    L.rest = sign * start; L.far = sign * far;
    if (Math.abs(L.far - L.rest) < 1e-6) return null;
    const reps: FreeRep[] = [];
    let total = 0;
    for (let e = ends.length - 1; e >= 2; e -= 2) {
      const [a, b, c] = [ends[e - 2], ends[e - 1], ends[e]], r = this.rep(i => s[i - first] * sign, first + a.i, first + b.i, first + c.i, weight), long = r.end - r.start, out = Math.abs(b.v - a.v), home = Math.abs(b.v - c.v);
      if (long < k.shortest || long > k.first || Math.min(out, home) / Math.max(out, home) < k.even) break;
      if (reps.length) {
        const near = reps[reps.length - 1], match = alike(r.path, near.path, weight);
        if (match < k.chain || near.start - r.end > k.pause || Math.min(r.size, near.size) / Math.max(r.size, near.size) < k.even || Math.max(long, ...reps.map(x => x.end - x.start)) / Math.min(long, ...reps.map(x => x.end - x.start)) > k.paced) break;
        total += match; r.alike = match;
      }
      reps.push(r);
    }
    if (reps.length < 2) return null;
    // Weak neighbours at the far end of the run don't belong to it.
    while (reps.length > 2 && reps[reps.length - 1].alike < 0.5 * (total / (reps.length - 1))) total -= reps.pop()!.alike;
    const spell = reps.reduce((x, r) => x + r.end - r.start, 0) / reps.length, uneven = Math.sqrt(reps.reduce((x, r) => x + (r.end - r.start - spell) ** 2, 0) / reps.length) / spell;
    const need = k.alike[Math.min(k.alike.length, reps.length - 1) - 1], match = (total / (reps.length - 1)) * (1 - k.uneven * uneven);
    // Slow movements happen by chance more easily, so they have to match better.
    if (match < (spell > 3 ? Math.max(need, k.slow) : need) || this.walking(last, reps)) return null;
    reps.reverse();
    const mean = (f: (r: FreeRep) => number) => reps.reduce((x, r) => x + f(r), 0) / reps.length;
    const path = reps[0].path.map((_, p) => new Float64Array(N).map((_, d) => mean(r => r.path[p][d])));
    for (const r of reps) r.alike = alike(r.path, path, weight);
    const learned: Learned = { ...L, path, reps: reps.length, seconds: mean(r => r.end - r.start), match };
    return { L: learned, reps, score: match * (1 - 0.5 / reps.length) * Math.min(1, size / 1.2) };
  }

  /** How far the hips went sideways between two moments, in metres. */
  private roamed(from: number, to: number): number {
    let a = Infinity, b = -Infinity, size = 0, n = 0;
    for (let i = this.past.length - 1; i >= 0 && this.past[i].t >= from; i--) if (this.past[i].t <= to) { const p = this.past[i]; a = Math.min(a, p.c.x); b = Math.max(b, p.c.x); size += p.size; n++; }
    return n ? (b - a) / (size / n) : 0;
  }
  /** Legs taking turns, without much bend, is somebody walking about. So is anyone who crosses the room. */
  private walking(last: number, reps: FreeRep[]): boolean {
    const span = reps[0].path.length, swing = (d: number) => { const v = reps.flatMap(r => r.path.map(p => p[d])); return Math.max(...v) - Math.min(...v); };
    const together = (a: number, b: number) => { let ma = 0, mb = 0, ab = 0, aa = 0, bb = 0; const p = reps[0].path; for (let i = 0; i < span; i++) { ma += p[i][a] / span; mb += p[i][b] / span; } for (let i = 0; i < span; i++) { ab += (p[i][a] - ma) * (p[i][b] - mb); aa += (p[i][a] - ma) ** 2; bb += (p[i][b] - mb) ** 2; } return ab / Math.sqrt(aa * bb + 1e-12); };
    const upright = this.past[last].x[12] < 0.4, small = Math.max(swing(4), swing(5)) < 0.62 && Math.max(swing(2), swing(3)) < 0.62;
    if (upright && small && Math.max(swing(6), swing(7)) > 0.25 && together(6, 7) < 0.2) return true;
    return this.roamed(reps[reps.length - 1].start, reps[0].end) > this.tuning.roam;
  }
}
