// The home page's rep: the words and the athlete as you scroll.
import { describe, expect, test } from 'vitest';
import { partway, pose } from '../src/engine/figure';
import { drop, gatherIn, plates, punch, type Put } from '../src/ui/enter';
import { BANDS, LONG, LOW, SIGNS, bandAt, beat, clear, gather } from '../src/ui/rep';

const HIGH = 900; // a common height for a laptop's page, in pixels
/** What a reader sees after each turn of the wheel. */
const flick = (step: number) => { const long = (LONG / 100) * HIGH, out: number[][] = []; for (let y = 0; y <= long + step; y += step) out.push(BANDS.map((_, i) => clear(Math.min(1, y / long), i))); return out; };

describe('words', () => {
  test('stay long enough to read, however fast you scroll', () => {
    const slow = flick(120), fast = flick(360);
    BANDS.forEach((_, i) => {
      let run = 0, best = 0; for (const at of slow) { run = at[i] > 0.98 ? run + 1 : 0; best = Math.max(best, run); }
      expect(best, `band ${i}, small turns`).toBeGreaterThanOrEqual(5); expect(fast.some(at => at[i] > 0.98), `band ${i}, big turns`).toBe(true);
    });
  });
  test('never talk over each other', () => { for (let p = 0; p <= 1; p += 0.001) expect(BANDS.filter((_, i) => clear(p, i) > 0.05).length).toBeLessThanOrEqual(1); });
  test('are there from the start and stay at the end', () => { expect(clear(0, 0)).toBe(1); expect(clear(1, BANDS.length - 1)).toBe(1); });
  test('belong to one beat at a time, and the next begins while no words show', () => {
    expect(SIGNS.length).toBe(BANDS.length); expect(bandAt(0)).toBe(0); expect(bandAt(1)).toBe(BANDS.length - 1);
    let was = 0; for (let p = 0; p <= 1; p += 0.0005) { const now = bandAt(p); if (now !== was) { expect(now).toBe(was + 1); expect(clear(p, was)).toBeLessThan(0.05); expect(clear(p, now)).toBeLessThan(0.05); } was = now; }
    BANDS.forEach(([a, b], i) => { expect(bandAt(a + 0.001)).toBe(i); expect(bandAt(b - 0.001)).toBe(i); });
  });
  test('are put together before the middle of their band', () => { BANDS.forEach(([a, b], i) => { expect(gather(a, i)).toBe(0); expect(gather((a + b) / 2, i)).toBe(1); }); });
});

describe('the rep', () => {
  const middle = (i: number) => beat((BANDS[i][0] + BANDS[i][1]) / 2);
  test('starts and ends standing', () => { expect(beat(0).k).toBe(0); expect(beat(1).k).toBe(0); });
  test('goes one way down and one way up', () => {
    let last = 0, up = false;
    for (let p = 0; p <= 1; p += 0.002) { const { k } = beat(p); if (k < last - 1e-9) up = true; if (up) expect(k).toBeLessThanOrEqual(last + 1e-9); last = k; }
    expect(up).toBe(true);
  });
  test('stops too high, in red, before the blue body shows the way', () => {
    const high = middle(2), blue = middle(3);
    expect(high.k).toBeGreaterThan(0.4); expect(high.k).toBeLessThan(0.75); expect(high.red).toBe(1); expect(high.blue).toBe(0);
    expect(blue.k).toBeGreaterThan(0.95); expect(blue.blue).toBe(1); expect(blue.red).toBe(0);
  });
  test('stands still while you read that it was too high', () => { const [a, b] = BANDS[2]; expect(beat(a + (b - a) * 0.4).k).toBe(beat(b).k); });
  test('counts once it’s all the way up, and only then', () => { for (let p = 0; p <= 1; p += 0.002) { const now = beat(p); if (now.count) expect(now.k).toBeLessThan(0.05); } expect(middle(3).count).toBe(0); expect(middle(4).count).toBe(1); });
  test('gets its three lights at the end, one after the other', () => { const seen = new Set<number>(); for (let p = 0; p <= 1; p += 0.0005) seen.add(beat(p).lights); expect([...seen]).toEqual([0, 1, 2, 3]); expect(middle(4).lights).toBe(0); expect(middle(5).lights).toBe(3); });
  test('looks from the side while depth is the question', () => { expect(middle(2).view.turn).toBeGreaterThan(45); expect(Math.abs(middle(5).view.turn)).toBeLessThan(15); });
  test('is the squat a judge would pass, and the first try isn’t', () => {
    const side = (k: number) => { const p = pose(partway('squat', k, { peak: LOW })); return { hip: p[23], knee: p[25], ankle: p[27], shoulder: p[11] }; };
    const low = side(1), high = side(middle(2).k), forward = (Math.atan2(low.knee[2] - low.ankle[2], low.knee[1] - low.ankle[1]) * 180) / Math.PI;
    expect(low.hip[1]).toBeLessThanOrEqual(low.knee[1]); expect(high.hip[1] - high.knee[1]).toBeGreaterThan(0.12);
    expect(forward).toBeLessThan(40); // heels stay down
    expect(low.shoulder[2]).toBeGreaterThan(-0.05); expect(low.shoulder[2]).toBeLessThan(0.2); // the bar stays over the feet
  });
  test('never jumps', () => {
    let was = beat(0); for (let p = 0.001; p <= 1; p += 0.001) { const now = beat(p); expect(Math.abs(now.k - was.k)).toBeLessThan(0.04); expect(Math.abs(now.view.turn - was.view.turn)).toBeLessThan(1.6); expect(Math.abs(now.found - was.found)).toBeLessThan(0.08); was = now; }
  });
});

describe('how the letters arrive', () => {
  const ways: [string, (i: number, n: number, k: number) => Put][] = [['points', gatherIn], ['drop', drop], ['plates', plates]], N = 13, every = (f: (i: number) => void) => { for (let i = 0; i < N; i++) f(i); };
  test.each(ways)('%s: starts out of sight and ends exactly in place', (_, way) => {
    every(i => { expect(way(i, N, 0).clear).toBe(0); const at = way(i, N, 1); expect(at).toEqual({ x: 0, y: 0, size: 1, clear: 1 }); });
  });
  test.each(ways)('%s: never jumps, forwards or back', (_, way) => {
    every(i => { let was = way(i, N, 0); for (let k = 0.005; k <= 1; k += 0.005) { const now = way(i, N, k); if (was.clear > 0.05) { expect(Math.hypot(now.x - was.x, now.y - was.y)).toBeLessThan(0.35); expect(Math.abs(now.size - was.size)).toBeLessThan(0.12); } was = now; } });
  });
  test('points: they start as small as the points on the joints, and far apart', () => {
    const at = Array.from({ length: N }, (_, i) => gatherIn(i, N, 0.12)), wide = Math.max(...at.map(a => a.x)) - Math.min(...at.map(a => a.x));
    expect(Math.max(...at.map(a => a.size))).toBeLessThan(0.3); expect(wide).toBeGreaterThan(3);
  });
  test('points: every visit looks the same', () => { expect(gatherIn(4, N, 0.3)).toEqual(gatherIn(4, N, 0.3)); });
  test('drop: letters land on the line and never go through it', () => { every(i => { for (let k = 0; k <= 1; k += 0.01) expect(drop(i, N, k).y).toBeLessThanOrEqual(0); }); });
  test('plates: go on one after the other, the inside one first', () => {
    const lands = (i: number) => { for (let k = 0; k <= 1; k += 0.002) if (Math.abs(plates(i, N, k).x) < 0.01 && plates(i, N, k).clear > 0.5) return k; return 1; };
    for (let i = 1; i < N; i++) expect(lands(i)).toBeGreaterThan(lands(i - 1));
  });
  test('punch: the number overshoots a little, then settles', () => { let top = 0; for (let k = 0; k <= 1; k += 0.01) top = Math.max(top, punch(k)); expect(top).toBeGreaterThan(1.04); expect(top).toBeLessThan(1.2); expect(punch(1)).toBe(1); expect(punch(0)).toBeLessThan(0.8); });
});
