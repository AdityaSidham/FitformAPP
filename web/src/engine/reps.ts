// Turns a stream of poses into reps. Two things happen side by side. Counting follows how far into a rep you are, which is
// read by a small network for the exercises it has learned and from the working joint for the rest, and adjusts to your own
// range. Judging then looks back over the finished rep, and only at what the camera could really see.
import { confidence, measure, type Exercise, type Measures, type Rep } from './exercises';
import { scaleOf } from './features';
import { J, angleAt, kneeGap, mid, turnedAway, type Frame } from './geometry';
import { Looker } from './look';
import { RepNets, type Weights } from './model';
import { PULSE, Pulse, type PulseEvent } from './pulse';
import learned from './reps.json';

export type RepEvent = { type: 'start' } | { type: 'count' } | { type: 'rep'; rep: Rep };

export const MIN_CONFIDENCE = 0.4;
export const TUNING = {
  facing: 30, // degrees: past this the camera can't judge the gap between the knees
  settle: 0.6, // seconds to get back to the start after a rep has counted
  even: 0.4, // when both arms should work, the lazier one has to do at least this share
  ready: 0.5, again: 0.25, // seconds in a position the exercise uses before a rep can start: at first, and once a set is under way
  hold: 2, // seconds at the far end before a set is under way: longer than this is somebody reading a phone
  roam: 0.45, // metres: hips that travel further than this are walking
  nearer: 1.3, // times: so is a body that grows or shrinks this much
  doing: 0.45, going: 0.2, // how sure the network has to be, over a whole rep, that it's this exercise: at first, and once a set is under way
  under: 10, // seconds: with two reps this close together, a set is under way
  still: 0.6, // seconds of holding the start position before counting begins
  net: { ...PULSE }, joint: { ...PULSE, recent: 7, least: 0.5, blur: 0.06, ride: 1.05, long: 7 },
};
const HOME = 12; // degrees between "back at the start" and where most people rest
const DRIFT = 20; // degrees somebody's own start position may differ from that

const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
const each = (a: Measures, b: Measures, f: (x: number, y: number) => number) => Object.fromEntries(Object.entries(a).map(([k, x]) => [k, f(x, b[k as keyof Measures])])) as unknown as Measures;
/** The top of a list, or the bottom, without the one frame that may have been a slip. */
const top = (v: number[], way: 1 | -1) => { const s = [...v].sort((a, b) => way * (b - a)); return s[s.length > 9 ? 1 : 0]; };

/** What one frame said. */
interface Seen { t: number; m: Measures; w: Frame['world']; sure: number; turned: number; hips: { x: number; y: number }; size: number; /** Hips above ankles in the picture, in metres. */ tall: number; /** The working joint on each side, when both can be seen. */ sides: [number, number] | null }

/** How much further a joint could have gone than any frame shows. On a slow machine, the turn at the bottom of a fast rep
 *  falls between two frames. The joint can't move faster than it did in the rest of the rep, and it slows down to turn. */
function unseen(trace: { t: number; angle: number }[]): number {
  if (trace.length < 2) return 0;
  const v = trace.map(x => x.angle), start = v[0], far = v.reduce((k, a, i) => (Math.abs(a - start) > Math.abs(v[k] - start) ? i : k), 0), swing = Math.abs(v[far] - start) / 2;
  const speed = Math.max(...trace.slice(1).map((x, i) => Math.abs(x.angle - v[i]) / Math.max(0.01, x.t - trace[i].t)));
  return Math.max(0, ...[far, far + 1].filter(i => i > 0 && i < v.length).map(i => {
    const travel = speed * (trace[i].t - trace[i - 1].t);
    return Math.min((travel - Math.abs(v[i] - v[i - 1])) / 2, travel ** 2 / (8 * Math.max(1, swing)));
  }));
}

/** The knee angle that goes with hips this high above the ankles, as a share of standing. The picture shows a drop in height
 *  from every side, where a knee bending towards the camera hardly shows at all. */
function kneeFor(share: number): number {
  const high = (bend: number) => (Math.cos(bend * 0.35) + Math.cos(bend * 0.65)) / 2;
  let a = 0, b = Math.PI; for (let i = 0; i < 20; i++) { const c = (a + b) / 2; if (high(c) > share) a = c; else b = c; }
  return 180 - (a * 180) / Math.PI;
}

/** The working joint of each arm, or nothing when one of them is hidden. */
function sides(ex: Exercise, w: Frame['world']): [number, number] | null {
  if (!ex.together) return null;
  const [a, b, c] = ex.together, seen = [0, 1].every(s => Math.min(w[a[s]].visibility, w[b[s]].visibility, w[c[s]].visibility) > 0.6);
  return seen ? [0, 1].map(s => angleAt(w[a[s]], w[b[s]], w[c[s]])) as [number, number] : null;
}

export class RepCounter {
  angle = NaN;
  /** True once the rep in progress has been counted. */
  counted = false;
  /** The working joint's angle in this person's own start position. */
  home: number;
  /** How far into a rep you are: 0 at the start, 1 at the far end. */
  progress = 0;
  /** What it went by last: how far into a rep you were at a moment, and how sure the network was that it's this exercise. An exercise the network never learned goes by the joint, and has no `on`. */
  said: { t: number; far: number; on: number | null } | null = null;
  private net: RepNets | null; private out = -1; private pulse: Pulse; private looker = new Looker();
  private doing: { t: number; on: number }[] = [];
  private past: Seen[] = []; private standing: Seen[] = [];
  private from = 0; private far = NaN; private ended = -Infinity; private last = -Infinity; private sight = -Infinity; private fit = Infinity; private good = -Infinity; private tallest: number;
  private done?: { rep: Rep; until: number; back: boolean; off: number };

  constructor(readonly ex: Exercise, weights: Weights[] | null = learned as Weights[]) {
    this.out = weights?.[0].exercises.indexOf(ex.net ?? '') ?? -1;
    this.net = this.out >= 0 ? new RepNets(weights!) : null;
    this.pulse = new Pulse(this.net ? TUNING.net : TUNING.joint);
    this.home = this.tallest = ex.rest - ex.dir * HOME;
  }

  get moving() { return this.pulse.moving; }
  /** How sure the network has to be over a whole rep before that counts. */
  get needs() { return this.under(this.last) ? TUNING.going : TUNING.doing; }
  /** The furthest the joint has gone in the rep in progress. */
  get extreme() { return this.moving ? this.far : NaN; }
  /** Is angle `a` at or past `b` in the working direction? */
  private beyond(a: number, b: number) { return (a - b) * this.ex.dir >= 0; }

  update(f: Frame): RepEvent[] {
    if (f.t - this.last > 2) this.reset();
    this.last = f.t;
    const { ex, past } = this, { t, world: w } = f, events: RepEvent[] = [], sure = confidence(ex, w), m = measure(w), clear = sure >= MIN_CONFIDENCE, fits = clear && ex.valid(m, w);
    // The network can follow a body the camera hardly sees, so its reps are kept, but never judged.
    if (clear || this.net) {
      const size = scaleOf(f.image, w), hips = mid(f.image[23], f.image[24]);
      past.push({ t, m, w, sure, turned: turnedAway(w), hips, size, tall: (mid(f.image[27], f.image[28]).y - hips.y) / size, sides: sides(ex, w) });
      if (fits && (this.fit === Infinity || this.fit === -Infinity)) this.fit = t; else if (!fits && t - this.good > 0.4) this.fit = Infinity;
      if (fits) this.good = t;
      while (past[0].t < t - 14) past.shift();
      if (clear) this.angle = m[ex.drive];
      if (clear && this.moving && !(this.beyond(this.far, this.angle))) this.far = this.angle;
    }
    // How far into the rep is it?
    let pulses: PulseEvent[] = [];
    // When you vanish for a moment, it's better to wait than to believe where the tracker puts you.
    if (sure > 0.3) this.sight = t;
    if (this.net) {
      if (sure > 0.3 || t - this.sight > 0.5) for (const r of this.net.read(t, this.looker.read(f))) { this.said = { t: r.t, far: r.far[this.out], on: r.on[this.out] }; this.doing.push({ t: r.t, on: r.on[this.out] }); pulses.push(...this.pulse.update(r.t, r.far[this.out])); }
      while (this.doing.length && this.doing[0].t < t - 14) this.doing.shift();
    } else { const k = fits ? clamp((m[ex.drive] - this.home) / (ex.full - this.home), -0.3, 1.3) : null; if (k !== null) this.said = { t, far: clamp(k, 0, 1), on: null }; pulses = this.pulse.update(t, k); }
    this.progress = clamp(this.pulse.value || 0, 0, 1);

    if (this.done && clear) this.finish(t, m);
    for (const e of pulses) {
      if (e.type === 'start') { this.land(t, events); this.close(events); this.from = e.t; this.far = this.angle; this.counted = false; events.push({ type: 'start' }); }
      // A press counts at the top, not on the way down.
      if (e.type === 'turn' && ex.countAt === 'peak' && !this.counted && this.reached(this.from, t) && this.real(this.from, t)) this.count(events);
      if (e.type === 'rep') { this.land(t, events); this.coming = { e, until: t + 5 }; }
    }
    // Somebody grinding a rep out is past halfway long before they're up. Say the number when they arrive.
    if (this.coming && (this.progress < 0.3 || t > this.coming.until || (clear && Math.abs(m[ex.drive] - this.home) < 0.3 * Math.abs(ex.full - this.home)))) this.land(t, events);
    if (this.moving && ex.countAt === 'peak' && !this.counted && fits && this.real(this.from, t) && this.beyond(m[ex.drive], ex.full) && t - this.from > 0.25) this.count(events);
    if (this.done && t >= this.done.until) this.close(events);
    if (!this.moving && !this.done && !this.coming && fits && this.progress < 0.3) this.rest();
    return events;
  }

  private coming?: { e: Extract<PulseEvent, { type: 'rep' }>; until: number };
  private land(t: number, events: RepEvent[]) { const c = this.coming; this.coming = undefined; if (c) this.rep(c.e, t, events); }

  private count(events: RepEvent[]) { this.counted = true; this.counts = [this.counts[1], this.last]; events.push({ type: 'count' }); }
  private counts = [-Infinity, -Infinity];
  /** Is a set under way? Before that, a rep has to look more like one. */
  private under(t: number) { return t - this.counts[1] < TUNING.under && this.counts[1] - this.counts[0] < TUNING.under; }

  /** Learns how you stand between reps. */
  private rest() {
    const { ex, standing } = this;
    standing.push(this.past[this.past.length - 1]); if (standing.length > 60) standing.shift();
    if (standing.length < 6) return;
    const usual = ex.rest - ex.dir * HOME;
    this.home = clamp(median(standing.map(s => s.m[ex.drive])), usual - DRIFT, usual + DRIFT);
    if (standing.length < 30 || !this.beyond(this.home, this.tallest)) this.tallest = this.home;
  }

  /** The body in the start position, not moving and not crossing the room. */
  get still(): boolean {
    const { past, ex } = this, last = past[past.length - 1];
    if (!last || this.moving || past[0].t > last.t - TUNING.still) return false;
    const now = past.filter(s => s.t >= last.t - TUNING.still), range = (v: number[]) => Math.max(...v) - Math.min(...v);
    return now.length >= 3 && now.every(s => s.sure >= MIN_CONFIDENCE && ex.valid(s.m, s.w)) && !this.beyond(last.m[ex.drive], ex.begin) && (!this.net || this.progress < 0.45)
      && range(now.map(s => s.m[ex.drive])) < 16 && range(now.map(s => s.hips.x / s.size)) < 0.1 && range(now.map(s => s.hips.y / s.size)) < 0.12;
  }

  /** The working joint's furthest point between two moments, as well as it could be seen. */
  private reached(from: number, to: number): boolean {
    const seen = this.past.filter(s => s.t >= from && s.t <= to);
    return seen.length > 0 && this.beyond(top(seen.map(s => s.m[this.ex.drive]), this.ex.dir) + this.ex.dir * this.ex.grace, this.ex.full);
  }

  private rep(e: Extract<PulseEvent, { type: 'rep' }>, now: number, events: RepEvent[]) {
    const { ex, past } = this, from = this.left(e), i0 = Math.max(0, past.findIndex(s => s.t >= from - 0.001)), seen = past.slice(i0).filter(s => s.t <= Math.max(e.end, e.peak + 0.05, ex.countAt === 'return' ? now : 0));
    if (!seen.length || (!ex.lying && this.walked(seen)) || !this.real(from, now)) return;
    const doing = this.doing.filter(d => d.t >= e.start && d.t <= e.end);
    if (doing.length && doing.reduce((s, d) => s + d.on, 0) / doing.length < (this.under(now) ? TUNING.going : TUNING.doing)) return;

    const drive = seen.map(s => s.m[ex.drive]), extreme = top(drive, ex.dir), at = seen[drive.indexOf(extreme)], keys = Object.keys(at.m) as (keyof Measures)[], over = (way: 1 | -1) => Object.fromEntries(keys.map(k => [k, top(seen.map(s => s.m[k]), way)])) as unknown as Measures;
    const missed = unseen(seen.map(s => ({ t: s.t, angle: s.m[ex.drive] }))), before = seen.filter(s => s.t <= at.t), stood = this.standing.filter(s => s.t <= from + 0.05).slice(-6), first = stood.length > 2 ? Object.fromEntries(keys.map(k => [k, median(stood.map(s => s.m[k]))])) as unknown as Measures : seen[0].m;
    const r: Rep = {
      full: false, start: from, peak: at.t, end: now, extreme, missed, turned: median(seen.map(s => s.turned)),
      gap: Math.max(0, ...seen.slice(1, before.length + 1).map((s, i) => s.t - seen[i].t), past[i0 - 1] ? seen[0].t - past[i0 - 1].t : 0), gapBack: Math.max(0, ...seen.slice(before.length).map((s, i) => s.t - (seen[before.length + i - 1] ?? s).t)),
      first, far: at.m, most: over(1), least: over(-1), back: past[past.length - 1].m, home: this.tallest,
      feet: median(seen.map(s => Math.max(...J.ankle.map(k => s.w[k].visibility)))),
    };
    if (ex.real?.(r) === false) return;
    const held = seen.filter(s => Math.abs(s.m[ex.drive] - extreme) < 0.2 * Math.abs(extreme - this.home));
    if (!this.net && ex.countAt === 'return' && !this.under(now) && held[held.length - 1].t - held[0].t > TUNING.hold) return;
    const facing = (s: Seen) => s.turned < TUNING.facing, wide = this.standing.filter(facing), deep = seen.filter(s => facing(s) && Math.abs(s.m[ex.drive] - extreme) < 15);
    if (deep.length >= 3 && wide.length >= 6) r.kneeRatio = median(deep.map(s => kneeGap(s.w))) / median(wide.map(s => kneeGap(s.w)));
    if (ex.id === 'squat' && r.feet > 0.5 && this.standing.length > 5) {
      const tall = median(this.standing.map(s => s.tall)), low = top(seen.map(s => s.tall), -1);
      if (tall > 0.4) r.extreme = Math.min(r.extreme, Math.max(60, kneeFor(clamp(low / tall, 0, 1))));
    }
    // The network knows a rep from sides where the joint's angle can't be read. Then it counts, without a word about depth.
    const judged = !this.net || (ex.judge?.(r) !== false && median(seen.map(s => s.sure)) > 0.6);
    if (!judged && !this.counted) r.blind = true;
    r.full = this.counted || !judged || ex.trust === 'counts' || this.beyond(r.extreme + ex.dir * (missed + ex.grace), ex.full);
    if (!r.full && !this.beyond(r.extreme + ex.dir * missed, ex.attempt)) return; // a dip on the spot, not a try
    if (r.full && !this.counted) this.count(events);
    this.ended = at.t; this.done = { rep: r, until: now + TUNING.settle, back: false, off: Infinity };
  }

  /** When the working joint really left the start position. The network only notices once you're well on your way. */
  private left(e: { start: number; peak: number }): number {
    const { ex, past } = this, go = past.filter(s => s.t > this.ended && s.t <= e.peak + 0.1), far = go.length ? top(go.filter(s => s.t >= e.start).map(s => s.m[ex.drive]), ex.dir) : NaN;
    if (Number.isNaN(far) || !go.length) return e.start;
    const near = this.home + 0.12 * (far - this.home); let i = go.length - 1;
    while (i > 0 && !this.beyond(go[i].m[ex.drive], (near + far) / 2)) i--; // from the far end, not from a frame past it
    while (i > 0 && this.beyond(go[i].m[ex.drive], near)) i--;
    const a = go[i], b = go[i + 1]; if (!b) return a.t;
    const k = clamp((near - a.m[ex.drive]) / (b.m[ex.drive] - a.m[ex.drive] || 1), 0, 1);
    return Math.max(a.t + k * (b.t - a.t), e.start - 1.5);
  }

  /** Follows a counted rep back to the start, to see where it really ended. */
  private finish(t: number, m: Measures) {
    const d = this.done!, { ex } = this;
    d.rep.back = each(d.rep.back, m, Math.max);
    const off = Math.abs(m[ex.drive] - this.home), near = off < 0.14 * Math.abs(ex.full - this.home);
    if (ex.id !== 'deadlift' && off < d.off - 1.5) { d.off = off; d.until = Math.max(d.until, t + 0.4); } // still on the way up
    if (!d.back) { d.rep.gapBack = Math.max(d.rep.gapBack, t - d.rep.end); d.rep.end = t; d.back = near; }
    if (near && ex.id !== 'deadlift') d.until = t; // a deadlift waits, to see whether you stand all the way up
  }

  /** Both arms worked, the hips really dropped, and it started from the right position. */
  private real(from: number, to: number): boolean {
    const { ex } = this, seen = this.past.filter(s => s.t >= from - 0.1 && s.t <= to);
    if (!this.net && this.fit > from - (this.under(to) ? TUNING.again : TUNING.ready)) return false;
    const both = seen.filter(s => s.sides), swing = (k: 0 | 1) => { const v = both.map(s => s.sides![k]); return top(v, 1) - top(v, -1); };
    if (both.length > 3 && both.length > 0.7 * seen.length) { const [a, b] = [swing(0), swing(1)]; if (Math.min(a, b) < TUNING.even * Math.max(a, b)) return false; }
    if (ex.drop && this.standing.length > 5) {
      const tall = median(this.standing.map(s => s.tall)), low = top(seen.map(s => s.tall), -1);
      if (tall > 0.4 && median(seen.map(s => Math.max(...J.ankle.map(k => s.w[k].visibility)))) > 0.5 && low > tall * (1 - ex.drop)) return false;
    }
    return true;
  }

  /** Somebody who crosses the room, or comes closer, isn't doing a rep. */
  private walked(seen: Seen[]): boolean {
    const x = seen.map(s => s.hips.x), size = median(seen.map(s => s.size)), third = Math.max(1, Math.floor(seen.length / 4)), a = median(seen.slice(0, third).map(s => s.size)), b = median(seen.slice(-third).map(s => s.size));
    const go = Math.abs(median(seen.slice(-third).map(s => s.hips.x)) - median(seen.slice(0, third).map(s => s.hips.x))) / size;
    const loose = this.net ? 2 : this.under(seen[seen.length - 1].t) ? 1 : 0.5; // the network already knows walking when it sees it
    return go > TUNING.roam * loose || (Math.max(...x) - Math.min(...x)) / size > 1.2 * loose || Math.max(a / b, b / a) > 1 + (TUNING.nearer - 1) * Math.max(1, loose);
  }

  private close(out: RepEvent[]) { if (this.done) out.push({ type: 'rep', rep: this.done.rep }); this.done = undefined; }

  /** Hands over a rep that's still settling, for when the set ends. */
  flush(): RepEvent[] { const out: RepEvent[] = []; this.land(this.last, out); this.close(out); return out; }

  reset() { this.said = null; this.past = []; this.coming = undefined; this.fit = Infinity; this.angle = NaN; this.pulse.forget(); this.net?.forget(); this.doing = []; this.looker = new Looker(); }
}
