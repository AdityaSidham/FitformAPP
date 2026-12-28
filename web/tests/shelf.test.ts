import { describe, expect, it } from 'vitest';
import { Shelf } from '../src/engine/shelf';

const film = (from: number, to: number, fps = 30) => Array.from({ length: Math.round((to - from) * fps) }, (_, i) => ({ t: from + i / fps }));
describe('the shelf with every rep on it', () => {
  it('cuts a rep out of the film, with a little before and after', () => {
    const s = new Shelf(), rep = {}; s.put(rep, film(0, 10), 3, 5); const c = s.get(rep)!;
    expect(c[0].t).toBeGreaterThan(2.74); expect(c[0].t).toBeLessThan(2.8); expect(c.at(-1)!.t).toBeGreaterThan(5.1); expect(c.at(-1)!.t).toBeLessThan(5.2);
  });
  it('keeps what it has when the film has moved on', () => { const s = new Shelf(), rep = {}; s.put(rep, film(0, 10), 3, 5); s.put(rep, film(20, 30), 3, 5); expect(s.get(rep)![0].t).toBeLessThan(3); });
  it('has nothing for a rep nobody filmed', () => { const s = new Shelf(), rep = {}; s.put(rep, film(0, 3), 7, 9); expect(s.get(rep)).toBeNull(); expect(s.get({})).toBeNull(); });
  it('thins out the oldest reps of a long workout, and never the newest', () => {
    const s = new Shelf(600), reps = Array.from({ length: 30 }, () => ({})); reps.forEach((r, i) => s.put(r, film(i * 3, i * 3 + 4), i * 3 + 0.5, i * 3 + 2.5));
    const long = reps.map(r => s.get(r)!.length), whole = long[29]; expect(long.reduce((a, b) => a + b, 0)).toBeLessThan(900); expect(whole).toBeGreaterThan(65); expect(long[0]).toBeLessThan(whole / 2); expect(Math.min(...long)).toBeGreaterThan(8);
    for (const [i, r] of reps.entries()) { const c = s.get(r)!; expect(c.at(-1)!.t - c[0].t, `rep ${i}`).toBeGreaterThan(2.3); } // from beginning to end, with fewer pictures
  });
});
