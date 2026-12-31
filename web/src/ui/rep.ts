// The home page is one rep. This says what the athlete does and which words show for each point of the scroll, from 0 to 1.
import type { View } from '../scene/stage';

/** Where each beat's words are on the page's way down. */
export const BANDS: readonly (readonly [number, number])[] = [[0, 0.14], [0.155, 0.31], [0.325, 0.48], [0.495, 0.65], [0.665, 0.82], [0.835, 1]];
/** What the sign round the arena says in each beat. */
export const SIGNS = ['Your double', 'Finding you', 'Too high', 'Go to the blue', '1 rep', 'Good lift'] as const;
/** Which beat this is. The next one begins halfway between their words. */
export function bandAt(p: number): number { let i = 0; while (i + 1 < BANDS.length && p >= (BANDS[i][1] + BANDS[i + 1][0]) / 2) i++; return i; }
/** How far you scroll for the whole rep, in hundredths of the screen's height. */
export const LONG = 660;
/** The knee's angle at the bottom, with the hip as low as the knee. That's the depth a judge asks for. */
export const LOW = 52;
/** Where the first try stops. The hip is still above the knee. */
const HIGH = 0.58;

const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x)), smooth = (x: number) => { const k = clamp(x); return k * k * (3 - 2 * k); };
/** 0 before `a`, 1 after `b`. */
const to = (p: number, a: number, b: number) => smooth((p - a) / (b - a));

/** How clear a beat's words are. The first are there from the start and the last stay. */
export function clear(p: number, i: number): number {
  const [a, b] = BANDS[i], f = Math.min(0.02, (b - a) / 3);
  return (i === 0 ? 1 : to(p, a, a + f)) * (i === BANDS.length - 1 ? 1 : 1 - to(p, b - f, b));
}
/** How far a beat's words have come together. */
export function gather(p: number, i: number): number { const [a, b] = BANDS[i]; return clamp((p - a) / Math.min(0.036, (b - a) * 0.35)); }

export interface Beat {
  /** How far down the athlete is. 1 is the bottom. */
  k: number;
  /** The points on the joints, the red marks, the blue body and the lines at hip and knee: 0 hidden, 1 there. */
  found: number; red: number; blue: number; levels: number;
  count: 0 | 1; lights: 0 | 1 | 2 | 3; view: Omit<View, 'aside' | 'up' | 'x' | 'z'>;
}
/** Where you see each beat from. In between it glides. */
const VIEWS: readonly (readonly [at: number, turn: number, rise: number, far: number, look: number])[] = [
  [0.08, 24, 6, 5.7, 0.95], [0.21, 6, 5, 5.0, 0.98], [0.3, 8, 5, 5.0, 0.95], [0.4, 62, 3, 4.6, 0.78], [0.62, 66, 3, 4.6, 0.72], [0.77, 28, 6, 5.4, 0.95], [0.9, 10, 1, 7.6, 1.5],
];
function seen(p: number): Beat['view'] {
  const i = VIEWS.findIndex(v => v[0] > p), a = VIEWS[i < 0 ? VIEWS.length - 1 : Math.max(0, i - 1)], b = VIEWS[i < 0 ? VIEWS.length - 1 : i], t = a === b ? 0 : to(p, a[0], b[0]), mix = (n: 1 | 2 | 3 | 4) => a[n] + (b[n] - a[n]) * t;
  return { turn: mix(1), rise: mix(2), far: mix(3), look: mix(4) };
}
export function beat(p: number): Beat {
  const k = p < 0.6 ? HIGH * to(p, 0.29, 0.365) + (1 - HIGH) * to(p, 0.505, 0.57) : 1 - to(p, 0.645, 0.725);
  return {
    k, found: to(p, 0.14, 0.23) * (1 - to(p, 0.29, 0.325)), red: to(p, 0.36, 0.375) * (1 - to(p, 0.505, 0.55)), blue: to(p, 0.48, 0.5) * (1 - to(p, 0.63, 0.66)), levels: to(p, 0.345, 0.37) * (1 - to(p, 0.63, 0.66)),
    count: p >= 0.72 ? 1 : 0, lights: p >= 0.87 ? 3 : p >= 0.86 ? 2 : p >= 0.85 ? 1 : 0, view: seen(p),
  };
}
