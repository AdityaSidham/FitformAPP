import { describe, expect, test } from 'vitest';
import { Light } from '../src/light';
import { pack, Recorder, unpack } from '../src/recorder';
import { due, Pace, startWith } from '../src/scene/stage';
import { shoot } from '../src/engine/figure';

/** Plays a device that needs `base` ms a picture plus `each` ms per million pixels, on a screen with `hz` pictures a second. `known` is what an earlier visit found out about it. */
function device(base: (t: number) => number, each: number, hz = 60, seconds = 60, known?: number) {
  const area = 1512 * 860, pace = new Pace(), top = 2; let at = pace.fit(1.24, top, known), t = 0, changes = 0, late = 0, n = 0, early = 0; const seen: number[] = [at];
  while (t < seconds) {
    const work = (base(t) + (each * area * at * at) / 1e6) / 1000, dt = Math.max(1, Math.ceil(work * hz - 1e-6)) / hz;
    t += dt; if (t > seconds / 2) { n++; if (dt > 1 / 45) late++; } if (t < 5 && dt > 1 / 45) early++;
    const next = pace.beat(dt); if (next !== null) { at = next; changes++; } seen.push(at);
  }
  return { at, changes, late: late / n, early, lowest: Math.min(...seen), proven: pace.proven };
}

test('a fast device works its way up to full sharpness', () => { const d = device(() => 2, 1); expect(d.at).toBe(2); expect(d.late).toBe(0); });
test('a slow device settles on fewer pixels and stays smooth', () => { const d = device(() => 4, 9); expect(d.at).toBeLessThan(1.1); expect(d.late).toBeLessThan(0.1); expect(d.changes).toBeLessThan(9); });
test('it steps down again when the work gets heavier later', () => { const d = device(t => (t < 20 ? 4 : 12), 3.2); expect(d.lowest).toBeLessThan(1.06); expect(d.late).toBeLessThan(0.1); });
test('it leaves the picture sharp when fewer pixels would not help', () => { const d = device(() => 30, 0.2); expect(d.at).toBeGreaterThan(1.2); }); // held to 30 a second, as in low power mode
test('a browser limited to 30 pictures a second keeps its sharpness', () => { const d = device(() => 1, 1, 30); expect(d.at).toBeGreaterThan(1.2); });

test('a very slow device gets as few pixels as it goes, and keeps them because they help', () => { const d = device(() => 60, 150); expect(d.at).toBe(0.6); expect(d.changes).toBeLessThan(6); }); // 360 ms a picture at first and 130 in the end: late both times, but not the same
test('a tab that was hidden now and then keeps its sharpness', () => { const pace = new Pace(); let at = pace.fit(1.24, 2); for (let i = 1; i < 9000; i++) at = pace.beat(i % 150 ? 1 / 60 : 8) ?? at; expect(at).toBe(2); });

describe('the next visit starts with what this one found out', () => {
  test('a fast device is as sharp as it gets from the first picture', () => { const first = device(() => 2, 1), next = device(() => 2, 1, 60, 10, first.proven); expect(first.lowest).toBeCloseTo(1.24, 2); expect(next.lowest).toBe(2); });
  test('a slow one doesn’t stutter all over again', () => { const first = device(() => 4, 9), next = device(() => 4, 9, 60, 60, first.proven); expect(first.early).toBeGreaterThan(60); expect(next.early).toBe(0); expect(next.late).toBeLessThan(0.1); expect(next.at).toBeCloseTo(first.at, 1); });
  test('a stumble during a short visit teaches it nothing', () => { expect(device(t => (t > 2 && t < 3.5 ? 40 : 2), 1, 60, 6).proven).toBe(0); });
  test('not even in a much bigger window does it start blurrier than it would ever get', () => { expect(new Pace().fit(1.24, 2, 0.3)).toBe(0.6); });
  test('one that got faster still works its way up', () => { expect(device(() => 2, 1, 60, 60, 0.7).at).toBe(2); });
  test('drawing fast while the page moves still falls back to the usual size, not to the remembered one', () => { const pace = new Pace(); pace.fit(1.24, 2, 2); let at = 2; for (let i = 0; i < 400; i++) at = pace.beat(i % 5 ? 1 / 120 : 1 / 40, true) ?? at; expect(at).toBeCloseTo(1.24, 2); });
});

describe('how sharp the first visit starts', () => {
  const pixels = (w: number, h: number, dense: number, low: boolean) => { const { first, top } = startWith({ x: w, y: h }, dense, low); return { start: (w * h * first * first) / 1e6, first, top }; };
  test('a phone starts with about half of what it can go up to', () => { for (const [w, h] of [[390, 844], [430, 932], [360, 740], [412, 915]]) { const p = pixels(w, h, 3, true); expect(p.first).toBe(1.5); expect(p.top).toBe(2); expect(p.start).toBeLessThan(0.91); } });
  test('a computer starts with two million pixels, and a tablet does too', () => { expect(pixels(1512, 860, 2, false).start).toBeCloseTo(2, 5); expect(pixels(1180, 820, 2, true).start).toBeCloseTo(2, 5); });
  test('nobody gets more than their screen shows', () => { expect(pixels(1280, 760, 1, false).first).toBe(1); expect(pixels(390, 600, 1, true).first).toBe(1); });
});

describe('while a finger scrolls a phone', () => {
  test('every other picture is enough', () => { for (const [hz, rate] of [[60, 30], [90, 30], [120, 30]]) { let n = 0, was = 0; for (let i = 1; i <= hz * 2; i++) if (due(((i - was) * 1000) / hz, false, true)) { n++; was = i; } expect(n / 2).toBe(rate); } });
  test('and nobody takes that for a slow phone', () => { const pace = new Pace(); let at = pace.fit(1.5, 2); for (let t = 0, i = 0; t < 60; i++) { const slow = t % 10 < 5, took = slow ? 1 / 30 : 1 / 60; t += took; at = pace.beat(slow ? took / 2 : took) ?? at; } expect(at).toBe(2); });
});

/** A page that's scrolled for two seconds out of every five. The graphics card needs `base` ms a picture plus `each` ms per million pixels, and once it's more than one picture behind, the browser waits for it. */
function scrolled(base: number, each: number, { hz = 120, seconds = 60, stall = 0, moves = (t: number) => t % 5 < 2 } = {}) {
  const area = 1512 * 860, pace = new Pace(), cost = () => (base + (each * area * at * at) / 1e6) / 1000; let at = pace.fit(1.24, 2), busy = 0, was = 0; const film: { t: number; took: number; at: number; moving: boolean }[] = [];
  for (let i = 1; i < seconds * hz; i++) {
    const t = i / hz, moving = moves(t); if (busy - t > cost()) continue; if (stall && moving && i % hz === hz >> 1) busy = t + stall / 1000;
    const quick = moving && pace.quick; if (!due((t - was) * 1000, quick)) continue;
    const took = t - was; was = t; at = pace.beat(took, quick) ?? at; busy = Math.max(busy, t) + cost(); film.push({ t, took, at, moving: moving && t % 5 > 0.1 });
  }
  /** What it's like after the first half: pictures a second, how many of them come later than the others, and how sharp they are. */
  const like = (moving: boolean) => { const f = film.filter(x => x.t > seconds / 2 && x.moving === moving && (moving || x.t % 5 > 2.1)), all = f.reduce((n, x) => n + x.took, 0), usual = f.map(x => x.took).sort((a, b) => a - b)[f.length >> 1]; return { rate: Math.round(f.length / all), uneven: f.filter(x => x.took > usual * 1.4).length / f.length, at: Math.min(...f.map(x => x.at)) }; };
  return { moving: like(true), resting: like(false), quick: pace.quick, sizes: film.map(x => x.at) };
}

describe('on a fast screen', () => {
  test('a strong graphics card draws every picture while the page moves, as sharp as it gets, and rests in between', () => { const d = scrolled(1, 1); expect(d.moving).toEqual({ rate: 120, uneven: 0, at: 2 }); expect(d.resting).toEqual({ rate: 60, uneven: 0, at: 2 }); });
  test('one that can only do that with fewer pixels has fewer while the page moves, and all of them when it rests', () => { const d = scrolled(1, 2.5); expect(d.moving.rate).toBe(120); expect(d.moving.uneven).toBeLessThan(0.02); expect(d.moving.at).toBeCloseTo(1.24, 2); expect(d.resting).toEqual({ rate: 60, uneven: 0, at: 2 }); });
  test('a weak one goes back to 60 a second, all of them on time', () => { const d = scrolled(3, 3.5); expect(d.quick).toBe(false); expect(d.moving.rate).toBeGreaterThan(57); expect(d.moving.rate).toBeLessThan(61); expect(d.moving.uneven).toBeLessThan(0.05); expect(d.moving.at).toBeGreaterThan(1.2); });
  test('it takes a weak one two seconds of scrolling to find that out', () => { const d = scrolled(3, 3.5, { seconds: 6 }); expect(d.quick).toBe(false); });
  test('a short stall now and then doesn’t end it', () => { const d = scrolled(1, 1, { stall: 60 }); expect(d.quick).toBe(true); expect(d.moving.at).toBe(2); });
  test('others get what suits them: 144 a second is fine, and 240 would be a waste', () => { expect(scrolled(1, 0.5, { hz: 144 }).moving.rate).toBe(144); expect(scrolled(1, 0.5, { hz: 165 }).moving.rate).toBe(165); expect(scrolled(1, 0.5, { hz: 240 }).moving.rate).toBe(120); });
  test('nothing changes on a screen with 60 a second', () => { const d = scrolled(2, 1, { hz: 60 }); expect(d.moving).toEqual({ rate: 60, uneven: 0, at: 2 }); expect(d.resting).toEqual(d.moving); for (const [base, each] of [[2, 1], [4, 9], [12, 3.2], [30, 0.2]]) expect(scrolled(base, each, { hz: 60, moves: () => true }).sizes).toEqual(scrolled(base, each, { hz: 60, moves: () => false }).sizes); });
});

test('the movement file gives back what the tracker saw, without any picture', () => {
  const f = shoot(1.234, Array.from({ length: 33 }, (_, i): [number, number, number] => [i / 40, 1 + i / 50, i / 90]), { yaw: 20, width: 960, height: 720 }), g = unpack(JSON.parse(JSON.stringify(pack(1234.4, f))))!;
  expect(g.t).toBeCloseTo(1.234, 3);
  g.world.forEach((p, i) => { expect(p.x).toBeCloseTo(f.world[i].x, 2); expect(p.z).toBeCloseTo(f.world[i].z, 2); expect(p.visibility).toBeCloseTo(f.world[i].visibility, 1); });
  g.image.forEach((p, i) => expect(Math.abs(p.x - f.image[i].x)).toBeLessThan(0.06));
  expect(unpack(pack(5, null))).toBeNull();
  const r = new Recorder(); r.frame(0, f, [960, 720]); expect(r.runs).toHaveLength(0); // nothing is kept before you start
  r.start('workout', false, null); r.frame(0, f, [960, 720]); r.frame(2000, null, [960, 720]); r.event(1500.4, { type: 'rep' });
  expect(r.seconds).toBe(2); expect(r.runs[0].events).toEqual([{ type: 'rep', at: 1500 }]);
});

test('taking the grain out of a picture leaves plenty of time to look at it', () => {
  const w = 640, h = 360, light = new Light(), took: number[] = []; let s = 9; const rnd = () => (s = (s * 48271) % 2147483647) / 2147483647;
  for (let n = 0; n < 24; n++) { const data = new Uint8ClampedArray(w * h * 4); for (let i = 0; i < data.length; i++) data[i] = 40 + rnd() * 60; const from = performance.now(); light.clean({ data, width: w, height: h }); if (n > 8) took.push(performance.now() - from); }
  expect(light.cleaning).toBe(true); took.sort((a, b) => a - b); console.log(`cleaning a dark picture: ${took[took.length >> 1].toFixed(1)} ms`); expect(took[took.length >> 1]).toBeLessThan(20);
});
