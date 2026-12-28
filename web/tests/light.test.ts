import { describe, expect, it } from 'vitest';
import { Lens, Light, type Pixels } from '../src/light';

const W = 320, H = 180;
let s = 3; const rnd = () => { s = (s * 48271) % 2147483647; return s / 2147483647; }, bell = () => Math.sqrt(-2 * Math.log(rnd() || 1e-9)) * Math.cos(2 * Math.PI * rnd());
type Scene = (x: number, y: number, t: number) => number;
/** A still room: soft stripes and a dark cupboard. */
const ROOM: Scene = (x, y) => 70 + 30 * Math.sin(x / 17) + 20 * Math.cos(y / 11) - (x > 220 && y > 60 ? 35 : 0);
/** Somebody bright walking through it, eight dots a picture. */
const WALK: Scene = (x, y, t) => { const at = 20 + ((t * 8) % 260); return x > at && x < at + 34 && y > 40 && y < 170 ? 190 : ROOM(x, y, t); };
function shoot(scene: Scene, t: number, grain: number): Pixels { const data = new Uint8ClampedArray(W * H * 4); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = (y * W + x) * 4, v = scene(x, y, t); data[i] = v + bell() * grain; data[i + 1] = v * 0.95 + bell() * grain; data[i + 2] = v * 0.85 + bell() * grain; data[i + 3] = 255; } return { data, width: W, height: H }; }
/** How far a picture is from the scene without grain, on average, in shades of 255. */
function off(p: Pixels, scene: Scene, t: number, where: (x: number, y: number) => boolean = () => true) { let sum = 0, n = 0; for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (where(x, y)) { sum += Math.abs(p.data[(y * W + x) * 4] - scene(x, y, t)); n++; } return sum / n; }
const same = (a: Pixels, b: Pixels) => a.data.every((v, i) => v === b.data[i]); // a failing toEqual would print whole pictures
function film(scene: Scene, grain: number, n: number, light = new Light()) { let raw!: Pixels, out!: Pixels, t = 0; for (; t < n; t++) { raw = shoot(scene, t, grain); out = { ...raw, data: raw.data.slice() }; light.clean(out); } return { light, raw, out, t: t - 1 }; }

describe('grain', () => {
  it('leaves a clear picture alone', () => {
    const { light, raw, out } = film(WALK, 1.2, 12); expect(light.cleaning).toBe(false); expect(same(out, raw)).toBe(true);
  });
  it('goes away in a dark room', () => {
    const { light, raw, out, t } = film(ROOM, 16, 20); expect(light.cleaning).toBe(true); expect(light.grain).toBeGreaterThan(8);
    expect(off(out, ROOM, t)).toBeLessThan(0.45 * off(raw, ROOM, t));
  });
  it('goes away without smearing somebody who moves', () => {
    const { out, raw, t } = film(WALK, 16, 24), at = 20 + ((t * 8) % 260);
    expect(off(out, WALK, t, (x, y) => x > at - 60 && x < at - 8 && y > 50 && y < 160)).toBeLessThan(1.15 * off(raw, WALK, t)); // where they've just been
    expect(off(out, WALK, t, (x, y) => x > at + 4 && x < at + 30 && y > 50 && y < 160)).toBeLessThan(1.15 * off(raw, WALK, t)); // where they are now
  });
  it('does not take a camera that moves for grain', () => {
    // Leaves and fences sliding past under a plain sky, as when somebody holds the camera.
    const slide: Scene = (x, y, t) => (y < 50 ? 170 : 90 + 45 * Math.sin((x + 3 * t) / 1.7) + 40 * Math.cos((y + 2 * t) / 2.3)), { light, raw, out } = film(slide, 1.2, 20);
    expect(light.grain).toBeLessThan(2); expect(light.cleaning).toBe(false); expect(same(out, raw)).toBe(true);
  });
  it('follows at once when somebody turns on the light', () => {
    const { light } = film(ROOM, 16, 15), lit: Scene = (x, y, t) => ROOM(x, y, t) + 90; let out!: Pixels;
    for (let t = 0; t < 2; t++) { out = shoot(lit, t, 3); light.clean(out); } expect(off(out, lit, 0)).toBeLessThan(6);
  });
  it('stops looking for grain once the light is good', () => {
    const { light } = film(ROOM, 16, 15); film(ROOM, 1, 40, light); expect(light.cleaning).toBe(false);
  });
  it('starts afresh when the picture changes shape', () => {
    const { light } = film(ROOM, 16, 8), small: Pixels = { data: new Uint8ClampedArray(64 * 64 * 4).fill(90), width: 64, height: 64 }; expect(() => light.clean(small)).not.toThrow();
  });
});

describe('what is wrong with the light', () => {
  const at = (scene: Scene, grain: number) => film(scene, grain, 6).light.wrong;
  it('says nothing about a room with enough light', () => { expect(at((x, y, t) => ROOM(x, y, t) + 40, 2)).toBeNull(); });
  it('knows a dark room', () => { expect(at((x, y, t) => ROOM(x, y, t) * 0.35, 14)).toBe('dark'); });
  it('knows a dark room that the camera has turned up', () => { expect(at(ROOM, 20)).toBe('dark'); });
  it('knows a covered camera', () => { expect(at(() => 2, 1)).toBe('covered'); });
  it('knows a window behind you', () => { expect(at((x, y) => (x > 90 && x < 230 && y > 30 ? 25 : 248), 2)).toBe('behind'); });
});

describe('when it looks', () => {
  /** A canvas that only knows what the lens needs. */
  const canvas = () => { const c = { width: 0, height: 0, looks: 0, held: null as Pixels | null, getContext: () => ({ canvas: c, drawImage: (p: Pixels) => { c.held = { ...p, data: p.data.slice() }; }, getImageData: () => { c.looks++; return c.held!; }, putImageData: (p: Pixels) => { c.held = p; } }) }; return c; };
  function open() { const c = canvas(); (globalThis as { document?: unknown }).document = { createElement: () => c }; const lens = new Lens(); return { c, lens, see: (p: Pixels, at: number) => lens.through(p as never, at) as unknown }; }
  it('takes two pictures a second while the light is good, and hands on the camera picture untouched', () => {
    const { c, see } = open(); let same = 0; for (let i = 0; i < 90; i++) { const p = shoot(ROOM, i, 1); if (see(p, (i * 1000) / 30) === p) same++; } expect(same).toBe(90); expect(c.looks).toBeGreaterThanOrEqual(6); expect(c.looks).toBeLessThanOrEqual(8);
  });
  it('starts cleaning with the second picture of a dark room', () => {
    const { c, see } = open(); see(shoot(ROOM, 0, 16), 0); expect(see(shoot(ROOM, 1, 16), 33) === c).toBe(true);
  });
  it('does not lose a second when the picture changes shape between its two looks', () => {
    const { c, see } = open(), small: Pixels = { data: new Uint8ClampedArray(64 * 64 * 4), width: 64, height: 64 }; see(small, 0); see(shoot(ROOM, 0, 16), 33); expect(see(shoot(ROOM, 1, 16), 66) === c).toBe(true);
  });
});
