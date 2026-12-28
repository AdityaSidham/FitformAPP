// The home page's rep: the words and the athlete as you scroll.
import { describe, expect, test } from 'vitest';
import { partway, pose } from '../src/engine/figure';
import { BANDS, LONG, LOW, beat, clear, gather } from '../src/ui/rep';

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
