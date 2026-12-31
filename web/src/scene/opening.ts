// The opening: the arena is dark and empty until the tracker's points light up. They squat, and on the way up the athlete fills in around them and the lights come on.
import { quiet } from './follow';
import type { Show } from './show';
import type { View } from './stage';

type Seat = Omit<View, 'x' | 'z'>;

/** Seconds. */
export const END = 2.5;
const clamp = (x: number) => Math.min(1, Math.max(0, x)), span = (t: number, a: number, b: number) => clamp((t - a) / (b - a)), mix = (a: number, b: number, k: number) => a + (b - a) * k;
const smooth = (x: number) => x * x * (3 - 2 * x), glide = (x: number) => x * x * x * (x * (x * 6 - 15) + 10);

export interface Moment {
  /** How many of the points are there, from the feet up, and how clear they are. */
  found: number; clear: number;
  /** How far down the squat goes. */
  down: number;
  /** Up to this many metres over the floor the athlete and the bar are there, and how bright the edge is. */
  risen: number; glow: number;
  /** How far the lights are up. */
  lamps: number;
  /** How far the view has come back to where the page wants it. */
  back: number;
  /** Whether the sign says who that is. */
  named: boolean;
}
/** The opening `t` seconds in. */
export function moment(t: number): Moment {
  return {
    found: span(t, 0, 0.5), clear: 1 - span(t, 1.95, 2.3), down: smooth(span(t, 0.5, 1.12)) - smooth(span(t, 1.17, 1.92)),
    risen: t < END ? mix(-0.15, 2.3, span(t, 1.12, 2.02)) : Infinity, glow: smooth(span(t, 1, 1.25)) * (1 - smooth(span(t, 1.9, 2.25))),
    lamps: mix(0.05, 1, smooth(span(t, 1.15, 2.1))), back: glide(span(t, 0.2, 2.4)), named: t >= 1.95,
  };
}
/** It starts nearer to them, and further round their left side. */
const beside = (to: Seat): Seat => ({ ...to, turn: to.turn + 40, far: to.far * (to.aside ? 0.7 : 0.84), look: to.look - 0.04, aside: to.aside && 0.25 });

/** Runs once. `seat` says where the page wants to see it from. Resolves when it's over or skipped. `hurry` plays the rest four times as fast. */
export function opening(show: Show, seat: () => Seat): { done: Promise<void>; hurry(): void; skip(): void } {
  const { stage } = show; let t = -1, pace = 1, named = false, over!: () => void; const done = new Promise<void>(r => { over = r; });
  const put = (at: number) => {
    const m = moment(at), to = seat(), from = beside(to);
    show.direct({ k: m.down, found: m.found, clear: m.clear, bare: true, red: 0, blue: 0 }); show.rise(m.risen, m.glow); stage.dim(m.lamps);
    stage.see(Object.fromEntries(Object.entries(to).map(([k, v]) => [k, mix(from[k as keyof Seat], v, m.back)])), true);
    if (m.named && !named) { named = true; stage.sign('Your double', to.aside ? quiet(0) : 0, to.aside ? 0.016 : undefined); /* clear of his arm */ stage.react('good', 0.8); }
  };
  const finish = () => { if (!show.script) return; show.script = null; put(END); show.direct(null); show.wait = 0.6; over(); };
  show.rise(-1, 0); // he and the bar are there all along, only out of sight
  show.script = dt => { if (t < 0) stage.sign('', 2); t = t < 0 ? 0 : t + dt * pace; if (t < END) { put(t); return true; } finish(); return false; };
  return { done, hurry: () => { pace = 4; }, skip: finish };
}
