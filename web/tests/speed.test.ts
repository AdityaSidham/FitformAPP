import { expect, test } from 'vitest';
import { Light } from '../src/light';
import { pack, Recorder, unpack } from '../src/recorder';
import { Pace } from '../src/scene/stage';
import { shoot } from '../src/engine/figure';

/** Plays a device that needs `base` ms a picture plus `each` ms per million pixels, on a screen with `hz` pictures a second. */
function device(base: (t: number) => number, each: number, hz = 60, seconds = 60) {
  const area = 1512 * 860, pace = new Pace(), top = 2; let at = pace.fit(1.24, top), t = 0, changes = 0, late = 0, n = 0; const seen: number[] = [];
  while (t < seconds) {
    const work = (base(t) + (each * area * at * at) / 1e6) / 1000, dt = Math.max(1, Math.ceil(work * hz - 1e-6)) / hz;
    t += dt; if (t > seconds / 2) { n++; if (dt > 1 / 45) late++; }
    const next = pace.beat(dt); if (next !== null) { at = next; changes++; } seen.push(at);
  }
  return { at, changes, late: late / n, lowest: Math.min(...seen) };
}

test('a fast device works its way up to full sharpness', () => { const d = device(() => 2, 1); expect(d.at).toBe(2); expect(d.late).toBe(0); });
test('a slow device settles on fewer pixels and stays smooth', () => { const d = device(() => 4, 9); expect(d.at).toBeLessThan(1.1); expect(d.late).toBeLessThan(0.1); expect(d.changes).toBeLessThan(9); });
test('it steps down again when the work gets heavier later', () => { const d = device(t => (t < 20 ? 4 : 12), 3.2); expect(d.lowest).toBeLessThan(1.06); expect(d.late).toBeLessThan(0.1); });
test('it leaves the picture sharp when fewer pixels would not help', () => { const d = device(() => 30, 0.2); expect(d.at).toBeGreaterThan(1.2); }); // held to 30 a second, as in low power mode
test('a browser limited to 30 pictures a second keeps its sharpness', () => { const d = device(() => 1, 1, 30); expect(d.at).toBeGreaterThan(1.2); });

test('a very slow device gets as few pixels as it goes, and keeps them because they help', () => { const d = device(() => 60, 150); expect(d.at).toBe(0.6); expect(d.changes).toBeLessThan(6); }); // 360 ms a picture at first and 130 in the end: late both times, but not the same
test('a tab that was hidden now and then keeps its sharpness', () => { const pace = new Pace(); let at = pace.fit(1.24, 2); for (let i = 1; i < 9000; i++) at = pace.beat(i % 150 ? 1 / 60 : 8) ?? at; expect(at).toBe(2); });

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
