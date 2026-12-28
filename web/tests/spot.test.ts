// The ring in the camera picture: where to stand, then around you.
import { describe, expect, it } from 'vitest';
import { film, partway, PEAK } from '../src/engine/figure';
import { EXERCISES, type ExerciseId } from '../src/engine/exercises';
import type { Frame } from '../src/engine/geometry';
import { around, filled, Halo, place, type Spot } from '../src/ui/spot';

const SHAPES = [[1280, 720], [640, 480], [480, 640], [720, 1280]] as const, SEEN = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32];
const shot = (ex: ExerciseId, k: number, yaw: number, w: number, h: number): Frame => ({ ...film(0, partway(ex, k, { peak: PEAK[ex] }), { yaw, width: w, height: h }), size: [w, h] });
/** How far out a point is: 1 is on the ring. */
const out = (s: Spot, p: { x: number; y: number }) => Math.hypot((p.x - s.x) / s.rx, (p.y - s.y) / s.ry);
const inside = (s: Spot, w: number, h: number) => s.x - s.rx >= 0 && s.x + s.rx <= w && s.y - s.ry >= 0 && s.y + s.ry <= h;

describe('where to stand', () => {
  it('fits in every camera, standing up and lying down', () => { for (const [w, h] of SHAPES) for (const floor of [false, true]) expect(inside(place(w, h, floor), w, h), `${w}x${h} ${floor}`).toBe(true); });
  it('is tall for standing, and wide for the floor', () => { for (const [w, h] of SHAPES) { const up = place(w, h, false), down = place(w, h, true); expect(up.ry).toBeGreaterThan(up.rx * 1.3); expect(down.rx).toBeGreaterThan(down.ry * 1.3); } });
  it('leaves you enough room: a whole body standing in it fills most of the picture', () => { for (const [w, h] of SHAPES) expect(place(w, h, false).ry * 2).toBeGreaterThan(Math.min(h * 0.8, w * 1.4)); });
  it('stays clear of the words, which are on the left', () => { const s = place(1280, 720, false); expect(1280 - s.x).toBeGreaterThan(640); /* the picture is mirrored, so left in it is right on the screen */ expect(place(480, 640, false).x).toBe(240); });
});

describe('around you', () => {
  const bodies = (Object.keys(EXERCISES) as ExerciseId[]).flatMap(ex => [0, 0.5, 1].flatMap(k => [0, 45, 90].map(yaw => [ex, k, yaw] as const)));
  it('holds every part of you that is in view', () => {
    for (const [ex, k, yaw] of bodies) { const whole = shot(ex, k, yaw, 640, 480), f = { ...whole, image: whole.image.map(p => ({ ...p, x: 320 + (p.x - 320) * 0.6, y: 240 + (p.y - 240) * 0.6 })) }, s = around(f)!; for (const i of SEEN) if (f.world[i].visibility > 0.5) expect(out(s, f.image[i]), `${ex} ${k} ${yaw} joint ${i}`).toBeLessThan(1); }
  });
  it('is not much bigger than you', () => { for (const [ex, k, yaw] of bodies) { const f = shot(ex, k, yaw, 640, 480), s = around(f)!, far = Math.max(...SEEN.filter(i => f.world[i].visibility > 0.5).map(i => out(s, f.image[i]))); expect(far, `${ex} ${k} ${yaw}`).toBeGreaterThan(0.6); } });
  it('never leaves the picture, even when you do', () => {
    for (const by of [-400, -200, 0, 200, 400]) for (const grow of [0.4, 1, 2.5]) { const f = shot('squat', 0, 20, 640, 480), s = around({ ...f, image: f.image.map(p => ({ ...p, x: 320 + (p.x - 320) * grow + by, y: 240 + (p.y - 240) * grow })) }); if (s) { expect(inside(s, 640, 480), `${by} ${grow}`).toBe(true); expect(Math.min(s.rx, s.ry)).toBeGreaterThan(20); } }
  });
  it('is not there without a body', () => { const f = shot('squat', 0, 0, 640, 480); expect(around({ ...f, world: f.world.map(p => ({ ...p, visibility: 0.1 })) })).toBeNull(); });
});

describe('how full it is', () => {
  it('is empty without you, and fills as it gets sure', () => { expect(filled(0, 0, 4, false)).toBe(0); expect(filled(0.5, 4, 4, false)).toBeGreaterThan(0.3); expect(filled(1, 4, 4, false)).toBeGreaterThan(filled(0.5, 4, 4, false)); });
  it('has a gap for every part that is missing', () => { expect(filled(1, 3, 4, false)).toBeLessThan(filled(1, 4, 4, false) - 0.15); });
  it('only closes when you can start', () => { expect(filled(1, 4, 4, false)).toBeLessThan(0.95); expect(filled(0.2, 1, 4, true)).toBe(1); });
});

describe('how it moves', () => {
  const a: Spot = { x: 300, y: 240, rx: 100, ry: 200 }, b: Spot = { x: 200, y: 260, rx: 60, ry: 180 };
  it('starts where you should stand, without flying in', () => { const h = new Halo(); h.move(a, 0, 1 / 30); expect(h.at).toEqual(a); });
  it('glides over to you within a second', () => {
    const h = new Halo(); h.move(a, 0, 1 / 30); let far = 0; for (let i = 0; i < 30; i++) { const was = h.at!.x; h.move(b, 0.9, 1 / 30); far = Math.max(far, Math.abs(h.at!.x - was)); }
    expect(far).toBeLessThan(30); expect(Math.abs(h.at!.x - b.x)).toBeLessThan(3); expect(Math.abs(h.at!.ry - b.ry)).toBeLessThan(1); expect(h.fill).toBeGreaterThan(0.85);
  });
  it('goes there at once when you asked for less movement', () => { const h = new Halo(); h.move(a, 0, 1 / 30); h.move(b, 0.5, 1 / 30, true); expect(h.at).toEqual(b); expect(h.fill).toBe(0.5); });
  it('takes the same time on a slow computer', () => { const quick = new Halo(), slow = new Halo(); quick.move(a, 0, 0.1); slow.move(a, 0, 0.1); for (let i = 0; i < 12; i++) quick.move(b, 1, 1 / 30); for (let i = 0; i < 2; i++) slow.move(b, 1, 0.2); expect(slow.at!.x).toBeCloseTo(quick.at!.x, 0); expect(slow.fill).toBeCloseTo(quick.fill, 1); });
});
