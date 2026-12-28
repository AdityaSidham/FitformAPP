// What to tell you when the camera can't see you well enough: more light, a step back, or just stepping in front of it.
import type { Reading, Wrong } from '../light';
import type { Exercise } from './exercises';
import { J, type Frame, type Landmark } from './geometry';
import type { Person } from './person';
import { seen } from './sight';

/** Which part of you is missing, which way to go, or what else would help. */
export type Need = 'nobody' | 'feet' | 'knees' | 'hips' | 'arms' | 'back' | 'left' | 'right' | 'still' | 'unsure' | 'dark' | 'behind' | 'covered' | 'stand';

const CLEAR = 0.5; // how sure the tracker has to be of a joint before you can start
const PATIENT = 5, FLOOR = 6; // seconds before it blames the light when nobody is there, and before it asks you to stand up first
const RECENT = 0.4, LEAD = 0.1; // seconds it looks back to see what's wrong most of the time, and by how much that has to lead
const REPEAT = 7; // seconds between saying it out loud

/** What would help it to be sure of you. Null once it is. `floor` is for exercises you do lying down, and `ex` is the one it has to see you do. */
export function help(person: Person, raw: Frame | null, light: Reading | null, floor = false, ex: Exercise | null = null): Need | null {
  if (person.state === 'sure') return null;
  if (light?.wrong === 'covered') return 'covered';
  if (!person.doubt) return (ex && raw && missing(ex, raw)) ?? 'still'; // it's making sure
  if (light?.wrong && (person.doubt !== 'nobody' || person.waited > PATIENT)) return light.wrong;
  if (floor && person.waited > FLOOR) return 'stand';
  return person.doubt === 'nobody' || !raw ? 'nobody' : place(raw) ?? 'unsure';
}

/** Which way to go when you're half out of the picture. It isn't mirrored, so its left edge is on your right. */
function place({ image: p, size }: Frame): 'left' | 'right' | null {
  if (!size) return null;
  const x = [11, 12, 23, 24].reduce((s, i) => s + p[i].x / size[0] - 0.5, 0) / 4; return x < -0.36 ? 'left' : x > 0.36 ? 'right' : null;
}

/** The part of the body the camera can't see well enough to start, or which way to step. Only the joints this exercise uses matter. */
export function missing(ex: Exercise, frame: Frame): Need | null {
  const best = (pair: readonly number[]) => Math.max(seen(frame, pair[0]), seen(frame, pair[1])), above = (l: Landmark) => !!frame.size && l.y < 0;
  if ([0, 1].some(s => ex.needs.every(pair => seen(frame, pair[s]) >= CLEAR))) return null;
  const way = place(frame); if (way) return way;
  if (above(frame.image[J.nose]) && ex.needs.includes(J.shoulder) && best(J.ankle) < CLEAR) return 'back';
  const weak = ex.needs.filter(pair => best(pair) < CLEAR);
  if (weak.includes(J.hip)) return 'hips';
  if (weak.includes(J.knee)) return 'knees';
  if (weak.includes(J.ankle)) return 'feet';
  return weak.length ? 'arms' : 'still';
}

/** The parts of you the camera check ticks off, from the top down. */
export const PARTS = ['shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle'] as const;
export type Part = (typeof PARTS)[number];
const ASKED: Partial<Record<Need, Part[]>> = { feet: ['ankle'], back: ['ankle'], knees: ['knee'], hips: ['hip'], arms: ['wrist', 'elbow'] }, FINE = new Set<unknown>([null, 'still']), UNKNOWN = new Set<unknown>([undefined, 'nobody', 'unsure', 'covered', 'stand', 'dark', 'behind']);
/** Which parts get a tick. The advice on screen comes first, so the two never disagree: nothing is ticked before it's sure there's somebody,
 *  never the part it's asking for, and everything once you can start. */
export function ticks(needs: Need | null | undefined, parts: readonly Part[], inView: (p: Part) => boolean): Partial<Record<Part, boolean>> {
  const ok: Partial<Record<Part, boolean>> = {}; for (const p of parts) ok[p] = FINE.has(needs) || (!UNKNOWN.has(needs) && inView(p));
  if (FINE.has(needs) || UNKNOWN.has(needs)) return ok;
  const asked = (ASKED[needs!] ?? []).filter(p => parts.includes(p)); if (asked.length && asked.every(p => ok[p])) ok[asked[0]] = false;
  if (parts.every(p => ok[p])) ok[parts[parts.length - 1]] = false;
  return ok;
}
/** What's wrong with the light, for the same list. Undefined without a camera. */
export const lamp = (needs: Need | null | undefined, light: Reading | null): Wrong | null | undefined => light ? (needs === 'dark' || needs === 'behind' || needs === 'covered' ? needs : light.wrong) : undefined;

/** Something that only changes once it has been different for this many seconds. */
export class Settled<T> {
  private since: number | null = null; private next: T;
  constructor(public now: T, private wait: number) { this.next = now; }
  see(v: T, t: number): T {
    if (v === this.now) this.since = null; else if (this.since === null || v !== this.next) { this.next = v; this.since = t; }
    if (this.since !== null && t - this.since >= this.wait) { this.now = this.next; this.since = null; }
    return this.now;
  }
}

const LINES: Partial<Record<Need, string>> = { knees: 'body', hips: 'body' };
/** Keeps the advice steady. It shows what's wrong most of the time, or the words would flicker, and says it out loud now and then. */
export class Notice {
  /** What's on screen. Undefined until there has been anything. */
  now: Need | null | undefined;
  private lately = new Map<Need, number>(); private at = 0; private told = 0;

  /** True when the words on screen should change. */
  see(needs: Need | null, t: number): boolean {
    const dt = Math.min(0.1, Math.max(0, t - this.at)), was = this.now, { lately } = this; this.at = t;
    if (!needs || !was) { lately.clear(); this.now = needs; return needs !== was; } // being sure of you is settled before it gets here
    for (const [n, v] of lately) lately.set(n, v * Math.exp(-dt / RECENT)); lately.set(needs, (lately.get(needs) ?? 0) + dt);
    for (const [n, v] of lately) if (v > (lately.get(this.now!) ?? 0) + LEAD) this.now = n;
    return this.now !== was;
  }
  /** The line to say, when it's time to say it again. */
  line(t: number): string | null { if (!this.now || t - this.told <= REPEAT) return null; this.told = t; return `frame.${LINES[this.now] ?? this.now}`; }
  /** Say nothing for a while from this moment. */
  quiet(t: number) { this.told = t; }
  /** Start over, for the next set. */
  clear() { this.now = undefined; }
}
