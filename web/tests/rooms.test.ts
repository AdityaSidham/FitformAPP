import { expect, test } from 'vitest';
import { PerspectiveCamera, Vector3 } from 'three';
import { AISLES, seats } from '../src/scene/seats';
import { closest, lightsAt } from '../src/scene/stage';
import { beam, panes } from '../src/scene/sun';

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

test('people sit in rows that rise and never on a stair', () => {
  const all = seats(10, 0.8), gap = (Math.PI * 2) / AISLES;
  expect(all.length).toBeGreaterThan(700);
  for (const s of all) {
    const a = Math.atan2(s.x, s.z), r = Math.hypot(s.x, s.z), k = Math.round(wrap(a) / gap); // the stairs start at the front, one behind the athlete as you face them
    expect(Math.abs(wrap(a - k * gap)) * r).toBeGreaterThan(0.75); // half a stair and half a person
  }
  const high = (row: number) => all.find(s => s.row === row)!.y;
  for (let i = 1; i < 10; i++) expect(high(i)).toBeGreaterThan(high(i - 1));
});

test('neighbours have room to sit, and everyone looks at the platform', () => {
  const all = seats(4, 1);
  for (const row of [0, 1, 2, 3]) { const r = all.filter(s => s.row === row); for (let i = 1; i < r.length; i++) expect(Math.hypot(r[i].x - r[i - 1].x, r[i].z - r[i - 1].z)).toBeGreaterThan(0.5); }
  for (const s of all) { const to = new Vector3(-s.x, 0, -s.z).normalize(), look = new Vector3(Math.sin(s.turn), 0, Math.cos(s.turn)); expect(to.dot(look)).toBeGreaterThan(0.95); }
});

test('the same seats are taken every time, and about as many as asked', () => {
  expect(seats(6, 0.5)).toEqual(seats(6, 0.5));
  const share = seats(6, 0.5).length / seats(6, 1).length;
  expect(share).toBeGreaterThan(0.44); expect(share).toBeLessThan(0.56);
});

/** Whether the sun gets to a point in the room through any pane. */
const lit = (p: Vector3) => panes(beam).some(pane => { let inside = true; for (let i = 0; i < 4; i++) { const a = pane[i], b = pane[(i + 1) % 4], q = beam.onto(p); if ((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) < 0) inside = false; } return inside; });

test('the sun falls on the athlete, from the feet to raised hands', () => {
  // Bars between the panes cast thin shadows, so most of the body counts, not every point.
  const body = Array.from({ length: 48 }, (_, i) => new Vector3(((i % 4) - 1.5) * 0.12, 0.05 + (i / 47) * 2.1, 0));
  expect(body.filter(lit).length / body.length).toBeGreaterThan(0.85);
});

test('no sun beside the windows or above them', () => {
  expect(lit(new Vector3(7.5, 5, 0))).toBe(false); // higher than the tops of the windows let it reach
  expect(lit(new Vector3(-7.6, 0, 0))).toBe(false); // right under a window
});

test('the camera leaves out what stands between it and the athlete', () => {
  expect(closest(5.6)).toBeCloseTo(0.1); // inside the room
  expect(closest(11)).toBeGreaterThan(3.5); // a phone stands so far back that it looks through a wall
  for (const far of [5, 8, 11, 14]) expect(far - closest(far)).toBeGreaterThan(2.5); // never the athlete or the bar
});

test('the page knows where the three lights show, so nothing has to cover them', () => {
  for (const [far, rise, look] of [[5.7, 6, 0.95], [6.6, 6, 1.12], [9.1, 8, 0.95], [5.3, 9, 0.42], [12, 3, 0.95]]) {
    // They hang 4.7 metres behind the middle of the platform, 2.5 metres up. Seen through a real camera:
    const eye = new PerspectiveCamera(27, 1, 0.1, 100), r = (rise * Math.PI) / 180, metre = 2 * far * Math.tan((27 * Math.PI) / 360); eye.position.set(0, look + Math.sin(r) * far, Math.cos(r) * far); eye.lookAt(0, look, 0); eye.updateMatrixWorld();
    const seen = (x: number, y: number) => { const q = new Vector3(x, y, -4.7).project(eye); return [(q.x / 2) * metre, look + (q.y / 2) * metre]; }, [l, t] = seen(-0.75, 2.7), [right, b] = seen(0.75, 2.3), at = lightsAt({ far, rise, look });
    for (const [got, want] of [[at.l, l], [at.t, t], [at.r, right], [at.b, b]]) expect(Math.abs(got - want), `${far} ${rise}: ${got} instead of ${want}`).toBeLessThan(0.03);
  }
});
