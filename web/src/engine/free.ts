// Counts any repeated movement without being told what it is.
//
// 1. Each frame becomes a list of joint angles, so it doesn't matter where you stand or how big you are.
// 2. Until it knows your movement, it looks back over the last few seconds for the combination of joints that moves
//    most, and for turning points in it. Two trips out and back along the same path are a maybe: tying your shoes twice
//    looks like that too. A third one makes it certain, and all three count.
// 3. After that, a rep counts only if your whole body follows the learned path again, whatever the speed.
import { J, angleAt, len, mid, sub, trunkLean, type Frame, type Landmark } from './geometry';

/** Joint angles in quarter turns, and distances against your own size. Left and right sit next to each other. */
const NAMES = ['elbowL', 'elbowR', 'armL', 'armR', 'hipL', 'hipR', 'kneeL', 'kneeR', 'handL', 'handR', 'footL', 'footR', 'lean', 'feet', 'hands', 'chest', 'seat', 'tilt', 'twist'] as const;
export type Feature = (typeof NAMES)[number];
/** Where to look for the movement: the whole body first, then its parts, so a badly seen part can't hide a clear one. */
const PARTS = [NAMES.map((_, i) => i), [0, 1, 2, 3, 8, 9, 14], [4, 5, 6, 7, 10, 11, 13], [12, 15, 16, 17, 18, 4, 5, 2, 3]];
export const N = NAMES.length, LEVELS = 8;
export type Vec = Float64Array;

/** Pixels per metre at the body. Works in any position, even lying towards the camera. */
export function scaleOf(image: Landmark[], w: Landmark[]): number {
  const wide = (p: Landmark[]) => { let mx = 0, my = 0, s = 0; const n = p.length - 11; for (let i = 11; i < p.length; i++) { mx += p[i].x / n; my += p[i].y / n; } for (let i = 11; i < p.length; i++) s += (p[i].x - mx) ** 2 + (p[i].y - my) ** 2; return Math.sqrt(s / n); };
  return wide(image) / Math.max(0.02, wide(w));
}

/** `scale` is pixels per metre, held steady over time so that it doesn't add movement of its own. */
export function describe({ world: w, image }: Pick<Frame, 'world' | 'image'>, scale = scaleOf(image, w)): { x: Vec; seen: Vec } {
  const x = new Float64Array(N), seen = new Float64Array(N), trunk = Math.max(0.2, len(sub(mid(w[11], w[12]), mid(w[23], w[24]))));
  const sees = (...i: number[]) => Math.min(...i.map(k => w[k].visibility));
  for (const s of [0, 1]) {
    const [sh, el, wr, hi, kn, an] = [J.shoulder[s], J.elbow[s], J.wrist[s], J.hip[s], J.knee[s], J.ankle[s]];
    const put = (i: number, value: number, ...by: number[]) => { x[i + s] = value; seen[i + s] = sees(...by); };
    put(0, angleAt(w[sh], w[el], w[wr]) / 90, sh, el, wr);
    put(2, angleAt(w[hi], w[sh], w[el]) / 90, hi, sh, el);
    put(4, angleAt(w[sh], w[hi], w[kn]) / 90, sh, hi, kn);
    put(6, angleAt(w[hi], w[kn], w[an]) / 90, hi, kn, an);
    put(8, (image[sh].y - image[wr].y) / scale / 0.75, sh, wr);
    put(10, (0.6 * (w[an].y - w[hi].y)) / trunk, hi, an);
  }
  x[12] = trunkLean(w) / 90; seen[12] = sees(11, 12, 23, 24);
  x[13] = (0.6 * len(sub(w[27], w[28]))) / trunk; seen[13] = sees(27, 28);
  x[14] = (0.6 * len(sub(w[15], w[16]))) / trunk; seen[14] = sees(15, 16);
  // How high the shoulders and hips are in the picture. In a push-up or pull-up that says more than any joint.
  x[15] = -(image[11].y + image[12].y) / 2 / scale / 0.5; seen[15] = Math.max(w[11].visibility, w[12].visibility);
  x[16] = -(image[23].y + image[24].y) / 2 / scale / 0.5; seen[16] = Math.max(w[23].visibility, w[24].visibility);
  // Bending sideways, and turning the shoulders against the hips.
  const s = sub(w[11], w[12]), h = sub(w[23], w[24]), up = sub(mid(w[11], w[12]), mid(w[23], w[24])), wide = Math.max(0.05, len(h));
  x[17] = (2 / Math.PI) * Math.asin(clamp((up.x * h.x + up.y * h.y + up.z * h.z) / (wide * trunk), -1, 1)); seen[17] = seen[12];
  const turn = Math.atan2(s.z, s.x) - Math.atan2(h.z, h.x);
  x[18] = (2 / Math.PI) * Math.atan2(Math.sin(turn), Math.cos(turn)); seen[18] = seen[12];
  return { x, seen };
}

const T = {
  every: 0.25, // seconds between searches
  windows: [3, 5, 8, 13, 22], // seconds to look back
  motion: 0.55, // the least movement worth looking at
  turn: 0.42, // share of the movement that makes a turning point
  even: 0.42, // the smaller of two reps against the bigger
  shortest: 0.3, // seconds for one rep
  alike: [0.7, 0.75, 0.6, 0.48, 0.4, 0.34], // how closely two, three, four and more reps must match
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
};
export type Tuning = typeof T;

/** The way out and the way back, each as the pose at evenly spaced points along the movement, not in time. */
type Path = Vec[];
interface Sample { t: number; x: Vec; seen: Vec; c: { x: number; y: number }; size: number }
export interface FreeRep { start: number; far: number; end: number; /** The longest time between two frames. */ gap: number; /** The body at the start and at the far end, not averaged. */ ends: [Vec, Vec]; /** Against the learned rep. */ size: number; alike: number; path: Path }
export interface Learned { way: Vec; middle: Vec; weight: Vec; rest: number; far: number; path: Path; reps: number; seconds: number; /** How closely the learned reps match each other. */ match: number }
export type FreeEvent = { type: 'maybe'; reps: FreeRep[] } | { type: 'learned'; reps: FreeRep[]; same: boolean } | { type: 'rep'; rep: FreeRep } | { type: 'skipped'; why: 'different' | 'small' } | { type: 'lost' };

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

  constructor(readonly tuning: Tuning = T) {}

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
    if (this.learned) this.follow(t, events);
    if (t - this.looked >= this.tuning.every) { this.looked = t; this.search(t, events); }
    return events;
  }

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
            this.count++; this.misses = 0; this.refused = null; this.lastRep = t; this.since = t;
            const a = 0.25;
            L.reps++; L.seconds += a * (long - L.seconds);
            for (let p = 0; p < L.path.length; p++) for (let d = 0; d < N; d++) L.path[p][d] += a * (rep.path[p][d] - L.path[p][d]);
            const s = L.far - L.rest; L.rest += 0.3 * clamp(this.low.u, -0.3, 0.3) * s; L.far += 0.3 * clamp(this.high.u - 1, -0.3, 0.3) * s;
            events.push({ type: 'rep', rep });
          } else if (paced && this.refused && rep.start - this.refused.end < L.seconds + 1 && alike(rep.path, this.refused.path, L.weight) >= k.again) {
            // The same thing twice in a row: that's the movement now.
            const pair = [this.refused, rep];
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
    if (!best) { if (this.maybe && t - this.guessed > 6) this.maybe = 0; return; }
    if (this.learned) {
      // Already counting something. Only change our mind for a clearly repeated movement the current one is missing.
      if (best.reps.length < 3 || this.lastRep > best.reps[0].start + 0.3) return;
    }
    if (best.reps.length < 3) { if (!this.maybe) events.push({ type: 'maybe', reps: best.reps }); this.maybe = 2; this.guessed = t; return; }
    this.maybe = 0;
    const old = this.learned ?? this.before, same = !!old && alike(old.path, best.L.path, best.L.weight) > 0.3;
    this.learned = best.L; this.before = null;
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
