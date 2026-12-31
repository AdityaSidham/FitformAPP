// Is there really somebody there? The tracker always answers, even for an empty room, a coat on a chair or a pair of legs.
// Nothing moves and nothing counts until this is sure of you, and after that it throws out bodies that can't be yours.
import { Vector3 } from 'three';
import { Clean } from './clean';
import { scaleOf } from './features';
import { len, mid, sub, type Frame, type Landmark } from './geometry';
import { seen } from './sight';

/** Why it isn't sure: there's no body, it's too unclear, it isn't built like a person, or it can't have got there that fast. */
export type Doubt = 'nobody' | 'unsure' | 'odd' | 'moved';
export const PERSON = {
  find: 0.7, keep: 0.45, // how certain the tracker has to be of your shoulders and hips, to find you and to stay with you
  need: 1, again: 0.35, // seconds of that before it's sure, and when you've only just gone
  gone: [2, 3], // seconds before it lets go: without anybody at all, and without a body it can believe
  pass: ['unsure', 'odd', 'moved'] as Doubt[], // the kinds of unclear picture that are still good enough to count from
  near: 10, // seconds it remembers where you were
  settle: 0.35, // seconds a sudden new place has to hold together before it follows you there
  built: [0.7, 1.4], // the size of the whole body against a usual one. When the tracker is lost, its bodies shrink
  head: [-0.5, -0.85], // how far your head may be below your hips, to find you and to stay with you: a decline bench is fine, a headstand isn't
  walk: [0.2, 4], swing: [0.4, 9], grow: [0.25, 1.5], // the furthest you can get, in metres, radians and size: at once, and more each second
};
/** The parts of a body, on either side, and their usual length in metres. */
const PARTS: [number, number, number, number, number][] = [[11, 12, 11, 12, 0.32], [23, 24, 23, 24, 0.21], [23, 25, 24, 26, 0.4], [25, 27, 26, 28, 0.38], [11, 13, 12, 14, 0.25], [13, 15, 14, 16, 0.24]];
const TRUNK = 0.48;
interface Place { x: number; y: number; size: number; up: Vector3 | null }

export class Person {
  /** Looking until it has found you, then sure of you. Lost when you've gone, and it's looking again. */
  state: 'looking' | 'sure' | 'lost' = 'looking';
  /** How far along it is with making sure, from 0 to 1. */
  sure = 0;
  doubt: Doubt | null = 'nobody';
  /** How certain the tracker is of your shoulders and hips in the latest picture, from 0 to 1. */
  certain = 0;
  /** The time of the latest picture. */
  at = 0;
  /** You told it to carry on whatever it sees, so it doesn't let go. */
  trusting = false;
  private from = 0; private place: Place | null = null; private placed = -Infinity; private there = -Infinity; private before: Place | null = null; private together = 0; private begun = false;

  /** How certain that has to be right now. */
  get needs() { return this.state === 'sure' ? PERSON.keep : PERSON.find; }
  /** Seconds it has been looking for you. */
  get waited() { return this.state === 'sure' ? 0 : this.at - this.from; }

  /** Takes what the tracker says, and gives it back once it's sure of you and until it has lost you. When `doubt` is set, that
   *  one picture is only good enough to count from: the athlete shouldn't copy it. */
  check(t: number, f: Frame | null): Frame | null {
    if (!this.begun) this.from = t; const dt = this.begun ? Math.min(0.1, Math.max(0, t - this.at)) : 0; this.at = t; this.begun = true;
    this.certain = f ? certainty(f) : 0;
    const have = this.state === 'sure', why = f ? doubtful(f, this.certain, this.needs, PERSON.head[+have]) : 'nobody', now = f && !why ? whereabouts(f) : null;
    const flows = !!now && !!this.before && reachable(this.before, now, dt); this.before = now; this.together = flows ? this.together + dt : 0;
    if (have) {
      if (now && (!this.place || reachable(this.place, now, Math.min(0.15, Math.max(0, t - this.placed))) || this.together >= PERSON.settle)) { this.doubt = null; return this.keep(t, now, f!); }
      this.doubt = why ?? 'moved'; if (f) this.there = t;
      if (!this.trusting && (t - this.there > PERSON.gone[0] || t - this.placed > PERSON.gone[1])) { this.state = 'lost'; this.sure = 0; this.from = t; return null; }
      return PERSON.pass.includes(this.doubt) ? f : null;
    }
    this.doubt = why;
    const known = this.state === 'lost' && !!now && !!this.place && t - this.placed < PERSON.near && reachable(this.place, now, 0.25);
    this.sure = now && (flows || !this.sure) ? Math.min(1, this.sure + dt / (known ? PERSON.again : PERSON.need)) : now ? 0 : Math.max(0, this.sure - (2 * dt) / PERSON.need);
    if (this.sure < 1 - 1e-9) return null;
    this.sure = 1; this.state = 'sure'; return this.keep(t, now!, f!);
  }
  /** You're there because you say so. */
  believe(t: number, trusting = false) { this.state = 'sure'; this.sure = 1; this.doubt = null; this.place = null; this.placed = this.there = t; this.trusting = trusting; }
  private keep(t: number, p: Place, f: Frame): Frame { this.place = p; this.placed = this.there = t; return f; }
}

const PAIRS = [[11, 12], [23, 24]], FACE = [0, 7, 8];
/** Whether the hips are below the edge of the picture, as they are when you sit close to a laptop. */
function hipless(f: Frame): boolean { return !!f.size && [23, 24].every(i => f.image[i].y > f.size![1] * 0.99); }
/** As certain as the shoulder or hip it sees worst. */
function certainty(f: Frame): number { return Math.min(...PAIRS[0].map(i => seen(f, i)), ...(hipless(f) ? [Math.max(...FACE.map(i => seen(f, i)))] : PAIRS[1].map(i => seen(f, i)))); }
function doubtful(f: Frame, certain: number, clear: number, head: number): Doubt | null {
  const w = f.world, low = hipless(f), up = sub(mid(w[11], w[12]), mid(w[23], w[24])), long = len(up);
  if (certain < clear) return 'unsure';
  if (low) return Math.min(f.image[7].y, f.image[8].y) < Math.max(f.image[11].y, f.image[12].y) ? null : 'odd'; // a head belongs above its shoulders
  const size = PARTS.reduce((s, [a, b, c, d, usual]) => s + Math.max(gap(w, a, b), gap(w, c, d)) / usual, long / TRUNK) / (PARTS.length + 1);
  return size < PERSON.built[0] || size > PERSON.built[1] || -up.y / long < head ? 'odd' : null;
}
const gap = (w: Landmark[], a: number, b: number) => len(sub(w[a], w[b]));
function whereabouts(f: Frame): Place {
  const at = mid(f.image[11], f.image[12]), up = sub(mid(f.world[11], f.world[12]), mid(f.world[23], f.world[24]));
  return { x: at.x, y: at.y, size: scaleOf(f.image, f.world), up: hipless(f) ? null : new Vector3(up.x, up.y, up.z).normalize() };
}
/** Whether a body could get from one place to the other in this time. */
function reachable(a: Place, b: Place, dt: number): boolean {
  const { walk, swing, grow } = PERSON;
  return Math.hypot(a.x - b.x, a.y - b.y) / Math.max(a.size, b.size) < walk[0] + walk[1] * dt && Math.abs(Math.log(a.size / b.size)) < grow[0] + grow[1] * dt && (!a.up || !b.up || a.up.angleTo(b.up) < swing[0] + swing[1] * dt);
}

/** What the camera sees of you: nothing until it's sure it's you, and then a body with its mistakes cleaned up. `clear` says whether the athlete may copy it. */
export class Eyes {
  readonly person = new Person(); private clean = new Clean();
  /** The same body as `look` gives back, but without its smoothing: for the athlete, who does his own. */
  fresh: Frame | null = null;
  get clear() { return !this.person.doubt || (this.person.trusting && this.person.doubt === 'unsure'); }
  look(t: number, raw: Frame | null): Frame | null { const f = this.person.check(t, raw), calm = f && this.clean.apply(f); this.fresh = f && this.clean.fresh; return calm; }
}
