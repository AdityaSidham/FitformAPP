// The opening, moment by moment, before any of it is drawn.
import { describe, expect, test } from 'vitest';
import { END, moment } from '../src/scene/opening';

const film = Array.from({ length: Math.round(END * 60) + 1 }, (_, i) => ({ t: i / 60, ...moment(i / 60) })), after = (is: (m: (typeof film)[number]) => boolean) => film.find(is)?.t ?? Infinity;
/** The top of his head and of the plates, standing, with some room. */
const TALL = 2;

describe('the opening', () => {
  test('starts in a dark arena with nobody there', () => { const { found, risen, lamps, named } = moment(0); expect(found).toBe(0); expect(risen).toBeLessThan(0); expect(lamps).toBeLessThan(0.1); expect(named).toBe(false); });
  test('finds every point before they move', () => { const all = after(m => m.found >= 1); expect(all).toBeLessThan(0.7); expect(all).toBeLessThanOrEqual(after(m => m.down > 0.01)); });
  test('squats all the way down before any of him shows', () => { const low = after(m => m.down > 0.99); expect(low).toBeLessThan(1.4); expect(low).toBeLessThanOrEqual(after(m => m.risen > 0)); });
  test('fills him in from the feet up, on the way up', () => {
    const there = film.filter(m => m.risen > 0 && m.risen < TALL); expect(there.length).toBeGreaterThan(20);
    there.forEach((m, i) => { if (!i) return; expect(m.risen, `${m.t}`).toBeGreaterThan(there[i - 1].risen); expect(m.down, `${m.t}`).toBeLessThanOrEqual(there[i - 1].down); });
    expect(there[0].down).toBeGreaterThan(0.9); expect(there.at(-1)!.down).toBeLessThan(0.35);
  });
  test('puts the lights on along with him, and keeps the points until he is all there', () => {
    const half = after(m => m.lamps > 0.5); expect(half).toBeGreaterThan(after(m => m.risen > 0)); expect(half).toBeLessThan(after(m => m.risen > TALL) + 0.2);
    expect(after(m => m.clear < 1)).toBeGreaterThanOrEqual(after(m => m.risen > TALL)); expect(after(m => m.named)).toBeGreaterThanOrEqual(after(m => m.risen > TALL));
  });
  test('ends where the page goes on: he stands there, lit, and nothing of it is left', () => { for (const t of [END, END + 1]) expect(moment(t)).toEqual({ found: 1, clear: 0, down: 0, risen: Infinity, glow: 0, lamps: 1, back: 1, named: true }); });
  test('takes two and a half seconds, and nothing jumps', () => {
    expect(END).toBe(2.5); const most = { found: 0.06, clear: 0.12, down: 0.06, risen: 0.09, glow: 0.12, lamps: 0.06, back: 0.03 };
    film.forEach((m, i) => { if (!i) return; for (const [k, by] of Object.entries(most) as [keyof typeof most, number][]) expect(Math.abs(Math.min(m[k], TALL + 0.3) - Math.min(film[i - 1][k], TALL + 0.3)), `${k} at ${m.t.toFixed(2)} s`).toBeLessThanOrEqual(by); });
  });
});
