// What it tells you when it can't be sure it sees you.
import { describe, expect, it } from 'vitest';
import { help, lamp, PARTS, Settled, ticks, type Need, type Part } from '../src/engine/advice';
import { EXERCISES, type Exercise } from '../src/engine/exercises';
import { film, still } from '../src/engine/figure';
import type { Frame } from '../src/engine/geometry';
import { Person } from '../src/engine/person';
import type { Reading } from '../src/light';

const FPS = 25, GOOD: Reading = { bright: 110, grain: 0.6, cleaning: false, wrong: null }, light = (wrong: Reading['wrong']): Reading => ({ ...GOOD, wrong });
const body = (t: number, sure = 1, by = 0): Frame => { const f = film(t, still('squat'), { yaw: 15, width: 640, height: 720 }); f.size = [640, 720]; return { ...f, world: f.world.map(p => ({ ...p, visibility: p.visibility * sure })), image: f.image.map(p => ({ ...p, x: p.x + by })) }; };
/** What it says after watching this for some seconds. */
function after(seconds: number, at: (t: number) => Frame | null, reading: Reading | null = GOOD, floor = false, ex: Exercise | null = null, p = new Person()) { let said: ReturnType<typeof help> = null; for (let i = 0; i <= seconds * FPS; i++) { const raw = at(i / FPS); p.check(i / FPS, raw); said = help(p, raw, reading, floor, ex); } return said; }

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

/** The same body with these joints out of sight. */
const without = (t: number, joints: number[]): Frame => { const f = body(t); return { ...f, world: f.world.map((p, i) => (joints.includes(i) ? { ...p, visibility: 0.2 } : p)) }; };
/** The parts that have no tick, when the camera sees everything or only some of it. */
const open = (needs: Need | null | undefined, inView: (p: Part) => boolean = () => true, parts: readonly Part[] = PARTS) => { const t = ticks(needs, parts, inView); return parts.filter(p => !t[p]); };

describe('the camera check', () => {
  it('already says what is missing while it makes sure of you', () => {
    expect(after(0.5, t => without(t, [27, 28]), GOOD, false, EXERCISES.squat)).toBe('feet'); expect(after(0.5, t => without(t, [25, 26, 27, 28]), GOOD, false, EXERCISES.squat)).toBe('knees');
    expect(after(0.5, t => without(t, [25, 26, 27, 28]), GOOD, false, EXERCISES.curl)).toBe('still'); expect(after(0.5, t => body(t), GOOD, false, EXERCISES.squat)).toBe('still');
  });
  it('ticks nothing off until it is sure there is somebody', () => { for (const n of [undefined, 'nobody', 'unsure', 'covered', 'stand', 'dark', 'behind'] as const) expect(open(n), n).toEqual([...PARTS]); });
  it('ticks everything off once it has all it needs, even when a part flickers', () => { for (const n of [null, 'still'] as const) expect(open(n, () => false), String(n)).toEqual([]); });
  it('never ticks off the part it asks for', () => {
    expect(open('feet')).toEqual(['ankle']); expect(open('knees')).toEqual(['knee']); expect(open('hips')).toEqual(['hip']); expect(open('back')).toEqual(['ankle']);
    expect(open('arms')).toEqual(['wrist']); expect(open('arms', p => p !== 'elbow')).toEqual(['elbow']); expect(open('arms', () => true, ['shoulder', 'elbow'])).toEqual(['elbow']);
  });
  it('goes by what is in view for the other parts', () => { expect(open('feet', p => p !== 'hip')).toEqual(['hip', 'ankle']); expect(open('left', p => p !== 'knee')).toEqual(['knee']); });
  it('never has every tick while it still asks for something', () => { for (const n of ['left', 'right', 'back', 'arms'] as const) for (const parts of [PARTS, ['shoulder', 'hip'], ['elbow', 'wrist']] as const) expect(open(n, () => true, parts).length, `${n} ${parts}`).toBeGreaterThan(0); });
  it('says the same about the light as the advice does', () => {
    expect(lamp('dark', GOOD)).toBe('dark'); expect(lamp('covered', light('dark'))).toBe('covered'); // the advice changes a little later than the light
    expect(lamp('still', light('dark'))).toBe('dark'); expect(lamp('feet', GOOD)).toBeNull(); expect(lamp('still', null)).toBeUndefined();
  });
});
describe('a value that settles', () => {
  it('only changes after it has been different for a while', () => {
    const s = new Settled(false, 0.2); expect(s.see(true, 0)).toBe(false); expect(s.see(true, 0.1)).toBe(false); expect(s.see(false, 0.15)).toBe(false); expect(s.see(true, 0.2)).toBe(false); expect(s.see(true, 0.35)).toBe(false); expect(s.see(true, 0.41)).toBe(true); expect(s.see(false, 0.5)).toBe(true);
  });
  it('starts counting again when it becomes something else', () => { const s = new Settled('a', 0.2); s.see('b', 0); expect(s.see('c', 0.15)).toBe('a'); expect(s.see('c', 0.25)).toBe('a'); expect(s.see('c', 0.36)).toBe('c'); });
});
