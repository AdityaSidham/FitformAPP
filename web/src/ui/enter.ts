// How the home page's letters arrive. Each way acts out its moment, runs backwards when you scroll back, and ends at rest.

/** Where a letter is. `x` and `y` are in letter heights, right and down. */
export interface Put { x: number; y: number; size: number; clear: number }

const REST: Put = { x: 0, y: 0, size: 1, clear: 1 };
const clamp = (x: number) => Math.min(1, Math.max(0, x)), smooth = (x: number) => { const k = clamp(x); return k * k * (3 - 2 * k); };
/** The same numbers every visit, so a letter always comes from the same place. */
const chance = (seed: number) => { let t = (seed + 1) * 0x6d2b79f5; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
/** This letter's own part of the way, when they set off one after the other. */
const turn = (i: number, n: number, k: number, spread: number) => clamp((k - (i / Math.max(1, n - 1)) * spread) / (1 - spread));

/** It finds you: letters start as small points, scattered like the first guesses, and gather into words. */
export function gatherIn(i: number, _n: number, k: number): Put {
  const t = clamp((k - chance(i * 4) * 0.35) / 0.65); if (t >= 1) return REST;
  const away = 1 - smooth(t), a = chance(i * 4 + 1) * Math.PI * 2, r = 1.2 + chance(i * 4 + 2) * 3.4;
  return { x: Math.cos(a) * r * away, y: Math.sin(a) * r * 0.55 * away, size: 0.1 + 0.9 * smooth((t - 0.4) / 0.6), clear: clamp(k / 0.1) };
}
/** Too high: letters fall and stop dead on the line, with one small bounce. */
export function drop(i: number, n: number, k: number): Put {
  const t = turn(i, n, k, 0.45), hit = 0.6; if (t >= 1) return REST;
  const u = clamp((t - hit) / 0.28), y = t < hit ? -1.5 * (1 - (t / hit) ** 2) : -0.1 * 4 * u * (1 - u);
  return { x: 0, y: Math.min(0, y), size: 1, clear: clamp(t / 0.2) };
}
/** It counts: letters slide to their places one after the other, like plates onto a bar. */
export function plates(i: number, n: number, k: number): Put {
  const t = turn(i, n, k, 0.55); if (t >= 1) return REST;
  return { x: 3 * (1 - t) ** 1.6, y: 0, size: 1, clear: clamp(t / 0.15) };
}
/** How big the number is as it lands. */
export const punch = (k: number) => 0.6 + 0.4 * (1 + 3.6 * (clamp(k) - 1) ** 3 + 2.6 * (clamp(k) - 1) ** 2);
