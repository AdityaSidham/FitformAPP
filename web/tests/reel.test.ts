// A whole set as one short film.
import { describe, expect, test } from 'vitest';
import { reel as join, type Take } from '../src/engine/reel';

const reel = (...a: Parameters<typeof join<number>>) => join(...a)!;

/** A rep that starts at `from` and takes `long` seconds, filmed 30 times a second, from a bit before to a bit after. The pictures are numbered by when they were taken. */
const take = (from: number, long: number): Take<number> => ({ film: Array.from({ length: Math.round((long + 0.45) * 30) + 1 }, (_, i) => { const t = from - 0.25 + i / 30; return { t, p: t }; }), end: from + long });
/** What was filmed at a moment of the reel. */
const at = (r: { moments: { t: number; p: number }[] }, t: number) => { const i = Math.max(1, r.moments.findIndex(m => m.t >= t)), [a, b] = [r.moments[i - 1], r.moments[i]]; return a.p + ((b.p - a.p) * (t - a.t)) / (b.t - a.t); };
/** How fast it plays around a moment. */
const pace = (r: { moments: { t: number; p: number }[] }, t: number) => (at(r, t + 0.05) - at(r, t - 0.05)) / 0.1;
const set = (n: number, long: number, wait = 1) => Array.from({ length: n }, (_, i) => take(10 + i * (long + wait), long));

describe('a set as one film', () => {
  test('has every rep, one after the other, without the waiting', () => {
    const r = reel(set(3, 2, 5)); expect(r.long).toBeCloseTo(3 * 2.45, 0); expect(r.counts).toHaveLength(3); expect(r.moments[0].t).toBe(0); expect(r.moments.at(-1)!.t).toBeCloseTo(r.long, 5);
  });
  test('never goes back in time, also when one rep follows right after another', () => {
    for (const wait of [0, 0.1, 0.4, 3]) { const r = reel(set(5, 1.2, wait)); for (let i = 1; i < r.moments.length; i++) { expect(r.moments[i].t).toBeGreaterThan(r.moments[i - 1].t); expect(r.moments[i].p).toBeGreaterThan(r.moments[i - 1].p); } }
  });
  test('counts a rep at the moment it was counted', () => {
    const takes = set(4, 2), r = reel(takes); r.counts.forEach((c, i) => expect(at(r, c)).toBeCloseTo(takes[i].end, 1));
  });
  test('plays a short set as fast as it was done', () => {
    const r = reel(set(4, 2)); for (const c of r.counts) expect(pace(r, c - 1)).toBeCloseTo(1, 1);
  });
  test('is never longer than it may be, however long the set was', () => {
    for (const [n, long] of [[1, 20], [2, 9], [3, 5], [6, 3], [12, 2.5], [30, 4]]) { const r = reel(set(n, long), 12); expect(r.long).toBeLessThanOrEqual(12.001); expect(r.long).toBeGreaterThan(11); expect(r.counts).toHaveLength(n); }
  });
  test('speeds up the reps in the middle, so you still see the first and the last one well', () => {
    const r = reel(set(12, 2.5), 12); expect(pace(r, r.counts[0] - 1)).toBeCloseTo(1, 1); expect(pace(r, r.counts[11] - 1)).toBeCloseTo(1, 1); expect(pace(r, r.counts[5] - 0.2)).toBeGreaterThan(3);
  });
  test('never plays the middle slower than the rest', () => {
    const r = reel(set(3, 5), 12), [a, b, c] = r.counts.map(x => pace(r, x - 1)); expect(b).toBeGreaterThanOrEqual(a - 0.05); expect(b).toBeGreaterThanOrEqual(c - 0.05); expect(a).toBeGreaterThan(1);
  });
  test('still counts a rep that nobody filmed, together with the one before', () => {
    const takes = set(4, 2); takes[1].film = []; const r = reel(takes); expect(r.counts).toHaveLength(4); expect(at(r, r.counts[0])).toBeCloseTo(takes[0].end, 1); expect(at(r, r.counts[2])).toBeCloseTo(takes[2].end, 1); expect(r.counts[1]).toBeGreaterThan(r.counts[0]); expect(r.counts[1]).toBeLessThan(r.counts[2]);
  });
  test('is nothing when there’s nothing to show', () => { expect(reel([])).toBeNull(); expect(reel([{ film: [], end: 3 }])).toBeNull(); });
});
