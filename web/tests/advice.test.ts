// What it tells you when it can't be sure it sees you.
import { describe, expect, it } from 'vitest';
import { help } from '../src/engine/advice';
import { film, still } from '../src/engine/figure';
import type { Frame } from '../src/engine/geometry';
import { Person } from '../src/engine/person';
import type { Reading } from '../src/light';

const FPS = 25, GOOD: Reading = { bright: 110, grain: 0.6, cleaning: false, wrong: null }, light = (wrong: Reading['wrong']): Reading => ({ ...GOOD, wrong });
const body = (t: number, sure = 1, by = 0): Frame => { const f = film(t, still('squat'), { yaw: 15, width: 640, height: 720 }); f.size = [640, 720]; return { ...f, world: f.world.map(p => ({ ...p, visibility: p.visibility * sure })), image: f.image.map(p => ({ ...p, x: p.x + by })) }; };
/** What it says after watching this for some seconds. */
function after(seconds: number, at: (t: number) => Frame | null, reading: Reading | null = GOOD, floor = false, p = new Person()) { let said: ReturnType<typeof help> = null; for (let i = 0; i <= seconds * FPS; i++) { const raw = at(i / FPS); p.check(i / FPS, raw); said = help(p, raw, reading, floor); } return said; }

describe('what it tells you', () => {
  it('has nothing to say once it is sure of you', () => { expect(after(2, t => body(t))).toBeNull(); });
  it('asks you to hold still while it makes sure', () => { expect(after(0.5, t => body(t))).toBe('still'); });
  it('asks you to step in front of the camera', () => { expect(after(3, () => null)).toBe('nobody'); });
  it('says it cannot see you clearly', () => { expect(after(3, t => body(t, 0.5))).toBe('unsure'); });
  it('says which way to go when you are half out of the picture', () => { expect(after(3, t => body(t, 0.5, -300))).toBe('left'); expect(after(3, t => body(t, 0.5, 300))).toBe('right'); });
  it('asks for light when that is what it takes', () => {
    expect(after(1, t => body(t, 0.5), light('dark'))).toBe('dark'); expect(after(1, t => body(t, 0.5), light('behind'))).toBe('behind');
    expect(after(1, () => null, light('covered'))).toBe('covered');
  });
  it('first asks you to step in, and only blames the light when that did not help', () => { expect(after(2, () => null, light('dark'))).toBe('nobody'); expect(after(7, () => null, light('dark'))).toBe('dark'); });
  it('says nothing about poor light when it sees you anyway', () => { expect(after(2, t => body(t), light('dark'))).toBeNull(); });
  it('asks you to stand up first when it cannot find you on the floor', () => { expect(after(3, t => body(t, 0.5), GOOD, true)).toBe('unsure'); expect(after(8, t => body(t, 0.5), GOOD, true)).toBe('stand'); expect(after(8, t => body(t, 0.5), light('dark'), true)).toBe('dark'); });
  it('works without a light reading, as in the demo', () => { expect(after(2, () => null, null)).toBe('nobody'); });
});
