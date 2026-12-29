// The ring over the camera picture: where to stand, then around you.
import { describe, expect, it } from 'vitest';
import { film, partway, PEAK } from '../src/engine/figure';
import { EXERCISES, type ExerciseId } from '../src/engine/exercises';
import { around, contain, covered, filled, fitting, Halo, outline, place, points, sideways, union, type Box, type Spot, type Stand } from '../src/ui/spot';

const SEEN = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32];
const box = (l: number, t: number, r: number, b: number): Box => ({ l, t, r, b }), all = (s: Spot) => box(s.x - s.rx, s.y - s.ry, s.x + s.rx, s.y + s.ry);
const meet = (a: Box, b: Box) => a.l < b.r && a.r > b.l && a.t < b.b && a.b > b.t, inside = (s: Spot, b: Box) => { const a = all(s); return a.l >= b.l - 0.01 && a.t >= b.t - 0.01 && a.r <= b.r + 0.01 && a.b <= b.b + 0.01; };
/** How far out a point is: 1 is on the ring. */
const out = (s: Spot, p: { x: number; y: number }) => { const r = Math.min(s.rx, s.ry), dx = Math.max(0, Math.abs(p.x - s.x) - (s.rx - r)), dy = Math.max(0, Math.abs(p.y - s.y) - (s.ry - r)); return Math.hypot(dx, dy) / r; };

describe('where the picture is', () => {
  const same = (a: Box, b: Box) => { for (const k of ['l', 't', 'r', 'b'] as const) expect(a[k], k).toBeCloseTo(b[k], 6); };
  it('fills the height of a wide window, on the right', () => { same(contain(1280, 760, 4 / 3, 100, 50), box(1280 - 760 * 4 / 3, 0, 1280, 760)); });
  it('starts at the top of a phone', () => { same(contain(390, 844, 3 / 4, 50, 0), box(0, 0, 390, 520)); });
  it('sits in the middle when the window is taller', () => { same(contain(1280, 960, 16 / 9, 100, 50), box(0, 120, 1280, 840)); });
});

/** The screens as they are: the picture, and what's on top of it. */
const top = [box(41, 29, 206, 73), box(237, 35, 672, 67), box(702, 29, 935, 73)], phone = [box(18, 10, 372, 54), box(18, 60, 372, 90), box(268, 110, 372, 249)];
const STANDING: Record<string, [Box, Box[]]> = {
  computer: [contain(1280, 760, 4 / 3, 100, 50), [...top, box(41, 219, 641, 719), box(996, 537, 1239, 719)]], 'wide camera': [contain(1280, 760, 16 / 9, 100, 50), [...top, box(41, 219, 641, 719), box(959, 556, 1239, 719)]],
  'big screen': [contain(1920, 1080, 16 / 9, 100, 50), [box(62, 40, 960, 90), box(62, 560, 662, 1018), box(1588, 866, 1858, 1018)]], 'small window': [contain(900, 700, 4 / 3, 100, 50), [box(29, 20, 860, 64), box(29, 200, 452, 671), box(700, 543, 871, 671)]],
  phone: [contain(390, 844, 3 / 4, 50, 0), [...phone, box(18, 511, 372, 828)]], 'small phone': [contain(375, 667, 3 / 4, 50, 0), [box(18, 10, 357, 54), box(18, 60, 357, 90), box(253, 110, 357, 249), box(18, 370, 357, 651)]],
};
const FLOOR: Record<string, [Box, Box[]]> = { computer: [contain(1280, 760, 4 / 3, 100, 50), [...top, box(41, 100, 976, 470), box(996, 96, 1239, 278)]], phone: STANDING.phone, 'wide camera': [contain(1440, 900, 16 / 9, 100, 50), [...top, box(46, 100, 1100, 490), box(1120, 96, 1394, 250)]] };

describe('where to stand', () => {
  it('stays in the picture and clear of everything on top of it', () => { for (const [set, floor] of [[STANDING, false], [FLOOR, true]] as const) for (const [name, [pic, covers]] of Object.entries(set)) { const s = place(pic, covers, floor); expect(inside(s, pic), name).toBe(true); for (const c of covers) expect(meet(all(s), c), `${name} ${JSON.stringify([all(s), c])}`).toBe(false); } });
  it('is tall for standing, and long for the floor', () => { for (const [pic, covers] of Object.values(STANDING)) { const s = place(pic, covers, false); expect(s.ry / s.rx).toBeGreaterThan(1.9); expect(s.ry / s.rx).toBeLessThan(2.9); } for (const [pic, covers] of Object.values(FLOOR)) { const s = place(pic, covers, true); expect(s.rx / s.ry).toBeGreaterThan(1.9); expect(s.rx / s.ry).toBeLessThan(2.9); } });
  it('is big enough to find yourself in, with room above for your arms', () => { for (const [name, [pic, covers]] of Object.entries(STANDING)) { const share = (place(pic, covers, false).ry * 2) / (pic.b - pic.t); expect(share, name).toBeGreaterThan(name === 'small phone' ? 0.45 : 0.55); expect(share, name).toBeLessThan(0.81); } for (const [name, [pic, covers]] of Object.entries(FLOOR)) expect((place(pic, covers, true).rx * 2) / (pic.r - pic.l), name).toBeGreaterThan(0.5); });
  it('is as near the middle of the picture as it can be, and low, because your feet are', () => {
    const [pic, covers] = STANDING['big screen'], s = place(pic, covers, false); expect(s.x).toBeCloseTo((pic.l + pic.r) / 2, 0); expect(pic.b - (s.y + s.ry)).toBeLessThan(30);
    const [p2, c2] = STANDING.phone, t = place(p2, c2, false); expect(t.x).toBeGreaterThan(140); const [p3, c3] = FLOOR.computer, f = place(p3, c3, true); expect(p3.b - (f.y + f.ry)).toBeLessThan(30);
  });
  it('still shows a place when the words cover nearly everything', () => { const pic = contain(390, 400, 3 / 4, 50, 0), s = place(pic, [box(0, 0, 390, 395)], false); expect(inside(s, pic)).toBe(true); expect(s.ry).toBeGreaterThan(100); });
});

/** On an upright phone you fill the picture, and the small one is on top of it. */
describe('the small picture', () => {
  const small = box(268, 110, 372, 249), ring = (x: number): Spot => ({ x, y: 300, rx: 75, ry: 200 });
  it('makes way when it would cover you or your ring', () => { expect(covered(small, ring(300), false)).toBe(true); expect(covered(small, ring(200), false)).toBe(true); });
  it('stays when you stand clear of it, whichever side you\'re on', () => { expect(covered(small, ring(150), false)).toBe(false); expect(covered(small, { x: 320, y: 420, rx: 60, ry: 150 }, false)).toBe(false); });
  it('stays away until there\'s real room again, so it doesn\'t flicker while you shift about', () => { let away = false, turns = 0; for (let i = 0; i < 60; i++) { const now = covered(small, ring(180 + 12 * Math.sin(i)), away); if (now !== away) turns++; away = now; } expect(turns).toBe(1); expect(covered(small, ring(120), true)).toBe(false); });
});

describe('around you', () => {
  const pic = box(100, 0, 740, 480), bodies = (Object.keys(EXERCISES) as ExerciseId[]).flatMap(ex => [0, 0.5, 1].flatMap(k => [0, 45, 90].map(yaw => [ex, k, yaw] as const)));
  /** The parts of you the camera sees, where they are in the window. */
  const parts = (ex: ExerciseId, k: number, yaw: number, scale = 0.6, by = 0) => { const f = film(0, partway(ex, k, { peak: PEAK[ex] }), { yaw, width: 640, height: 480 }); return SEEN.filter(i => f.world[i].visibility > 0.5).map(i => ({ x: 420 + (f.image[i].x - 320) * scale + by, y: 240 + (f.image[i].y - 240) * scale })); };
  it('holds every part of you that is in view', () => { for (const [ex, k, yaw] of bodies) { const p = parts(ex, k, yaw), s = around(p, pic)!; for (const q of p) expect(out(s, q), `${ex} ${k} ${yaw}`).toBeLessThan(1); } });
  it('is not much bigger than you', () => { for (const [ex, k, yaw] of bodies) { const p = parts(ex, k, yaw), s = around(p, pic)!; expect(Math.max(...p.map(q => out(s, q))), `${ex} ${k} ${yaw}`).toBeGreaterThan(0.55); const tall = Math.max(...p.map(q => q.y)) - Math.min(...p.map(q => q.y)), wide = Math.max(...p.map(q => q.x)) - Math.min(...p.map(q => q.x)); expect(Math.max(s.rx, s.ry) * 2, `${ex} ${k} ${yaw}`).toBeLessThan(Math.hypot(tall, wide) * 1.3); } });
  it('never leaves the picture, even when you do', () => { for (const by of [-400, -200, 0, 200, 400]) for (const scale of [0.4, 1, 2.5]) { const s = around(parts('squat', 0, 20, scale, by), pic); if (s) { expect(inside(s, pic), `${by} ${scale}`).toBe(true); expect(Math.min(s.rx, s.ry)).toBeGreaterThan(20); } } });
  it('is not there without a body', () => { expect(around([], pic)).toBeNull(); expect(around(parts('squat', 0, 0).slice(0, 3), pic)).toBeNull(); });
});

describe('your parts', () => {
  const frame = (yaw = 20, hide: number[] = []) => { const f = film(0, partway('squat', 0, { peak: 84 }), { yaw, width: 640, height: 480 }); return { ...f, world: f.world.map((p, i) => (hide.includes(i) ? { ...p, visibility: 0.1 } : p)) }; };
  const FACE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], high = (p: { y: number }[]) => Math.min(...p.map(q => q.y));
  it('include the top of your head, also when your face is hidden', () => { for (const yaw of [0, 20, 90]) { const f = frame(yaw), ears = Math.min(f.image[7].y, f.image[8].y), trunk = f.image[23].y - f.image[11].y; for (const hide of [[], FACE]) { const top = high(points(frame(yaw, hide))); expect(ears - top, `${yaw}`).toBeGreaterThan(trunk * 0.08); expect(ears - top, `${yaw}`).toBeLessThan(trunk * 0.5); } } });
  it('leave out what the camera does not see', () => { const all = points(frame()), some = points(frame(20, [25, 26, 27, 28, 31, 32])); expect(some.length).toBe(all.length - 6); expect(points(frame(20, Array.from({ length: 33 }, (_, i) => i)))).toEqual([]); });
});

describe('its line', () => {
  it('starts at the top and runs clockwise, round at both ends', () => {
    expect(outline({ x: 100, y: 200, rx: 40, ry: 100 })).toBe('M100 100A40 40 0 0 1 140 140V260A40 40 0 0 1 60 260V140A40 40 0 0 1 100 100Z');
    expect(outline({ x: 200, y: 100, rx: 100, ry: 40 })).toBe('M200 60H260A40 40 0 0 1 260 140H140A40 40 0 0 1 140 60H200Z');
  });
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

/** What's on the screen, as it is in the app: its size, and the words, the top bar and the small picture on it. */
const SCREENS: Record<string, [Box, Box[]]> = {
  computer: [box(0, 0, 1280, 800), [box(41, 20, 575, 81), box(41, 190, 420, 759), box(997, 578, 1239, 759)]], 'low window': [box(0, 0, 1024, 576), [box(33, 20, 560, 64), box(33, 110, 400, 543), box(808, 406, 991, 543)]], 'square window': [box(0, 0, 1024, 768), [box(33, 20, 560, 64), box(33, 238, 400, 735), box(749, 554, 991, 735)]],
  tablet: [box(0, 0, 820, 1180), [box(26, 18, 546, 62), box(26, 711, 400, 1154), box(552, 973, 794, 1154)]], phone: [box(0, 0, 390, 844), [box(18, 10, 372, 54), box(18, 484, 360, 828)]], 'small phone': [box(0, 0, 375, 667), [box(18, 10, 357, 54), box(18, 353, 350, 651)]], 'phone on its side': [box(0, 0, 844, 390), [box(27, 6, 560, 50), box(27, 125, 440, 380), box(666, 250, 817, 363)]],
};
/** Two bodies next to each other, in metres from between the first one's feet: legs, and arms with a bar. */
const PAIR = [{ l: -0.45, r: 1.43, t: 1.15, b: -0.06 }, { l: -0.62, r: 1.6, t: 1.92, b: 1.15 }], parts = (s: Stand, of = PAIR) => of.map(p => box(s.x + p.l * s.size, s.y - p.t * s.size, s.x + p.r * s.size, s.y - p.b * s.size));
const free = (s: Stand, win: Box, covers: Box[]) => parts(s).every(p => p.l >= win.l - 0.01 && p.r <= win.r + 0.01 && p.t >= win.t - 0.01 && p.b <= win.b + 0.01 && !covers.some(c => meet({ l: c.l + 0.01, r: c.r - 0.01, t: c.t + 0.01, b: c.b - 0.01 }, p)));

describe('where two bodies go', () => {
  /** Where he stands by himself, to the right of the words. */
  const alone = ({ r, b }: Box): Stand => ({ x: r * 0.68, y: b * 0.85, size: b / 2.74 });
  it('is clear of everything on the screen, and inside it', () => { for (const [name, [win, covers]] of Object.entries(SCREENS)) { const s = fitting(win, covers, PAIR, alone(win)); expect(s && free(s, win, covers), name).toBe(true); } });
  it('is where he already is when there’s room', () => { const win = box(0, 0, 2400, 900), at = alone(win); expect(fitting(win, [box(40, 300, 500, 860)], PAIR, at)).toEqual(at); });
  it('is as big as it can be, but never bigger than he was', () => {
    for (const [name, [win, covers]] of Object.entries(SCREENS)) {
      const at = alone(win), s = fitting(win, covers, PAIR, at)!; expect(s.size, name).toBeLessThanOrEqual(at.size); const size = s.size * 1.07; if (size > at.size) continue;
      let room = false; for (let x = 0; x < win.r && !room; x += 4) for (let y = 0; y < win.b && !room; y += 4) room = free({ x, y, size }, win, covers); expect(room, name).toBe(false);
    }
  });
  it('moves him no further than it has to', () => {
    for (const [name, [win, covers]] of Object.entries(SCREENS)) {
      const at = alone(win), s = fitting(win, covers, PAIR, at)!, far = (p: { x: number; y: number }) => Math.hypot(p.x - at.x, p.y - at.y); let least = Infinity;
      for (let x = 0; x < win.r; x += 4) for (let y = 0; y < win.b; y += 4) if (free({ x, y, size: s.size }, win, covers)) least = Math.min(least, far({ x, y })); expect(far(s), name).toBeLessThanOrEqual(least + 0.01);
    }
  });
  it('is nowhere when the words fill the window', () => { expect(fitting(box(0, 0, 400, 400), [box(10, 10, 390, 390)], PAIR, alone(box(0, 0, 400, 400)))).toBeNull(); });
});

describe('one box round several', () => {
  it('reaches as far as any of them', () => { expect(union([{ l: 10, t: 40, r: 30, b: 50 }, { l: 20, t: 5, r: 25, b: 45 }, { l: 12, t: 41, r: 90, b: 42 }])).toEqual({ l: 10, t: 5, r: 90, b: 50 }); });
  it('is nothing when there are none', () => { expect(union([])).toBeNull(); });
});

describe('your own picture next to the panel', () => {
  const middle = (wide: number, high: number, shape: number, edge: number) => { const p = contain(wide, high, shape, sideways(wide, high, shape, edge) * 100, 50); return { ...p, x: (p.l + p.r) / 2 }; };
  it('stays on the right when you already stand clear of it', () => { expect(sideways(1280, 760, 4 / 3, 919)).toBe(1); });
  it('moves over when you’d stand behind it, just far enough', () => { const p = middle(1280, 760, 0.75, 919); expect(919 - p.x).toBeCloseTo(0.17 * 760, 3); expect(p.r).toBeLessThan(1280); });
  it('never goes further than the window', () => { expect(sideways(1280, 760, 0.75, 200)).toBe(0); });
  it('has nowhere to go when it’s as wide as the window', () => { expect(sideways(1280, 720, 16 / 9, 919)).toBe(1); expect(sideways(1000, 900, 16 / 9, 600)).toBe(1); });
});
