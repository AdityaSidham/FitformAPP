// The view into the tracker: how certain it is, what the rep network says, the chart that moves with it, and the words around them.
import { describe, expect, it, test } from 'vitest';
import { ALL, EXERCISES, type ExerciseId } from '../src/engine/exercises';
import { PEAK, film, perform, still, type ScriptedRep } from '../src/engine/figure';
import type { Frame } from '../src/engine/geometry';
import { PERSON, Person, type Doubt } from '../src/engine/person';
import { RepCounter, TUNING } from '../src/engine/reps';
import { Strip } from '../src/engine/strip';
import { shade } from '../src/ui/picture';
import { aboutLight, aboutPerson, aboutSpeed, doing, heights, inWords, moment, title } from '../src/ui/see';

const CAM = { yaw: 20, width: 640, height: 720 };
const see = (f: Frame, by: number, ...only: number[]): Frame => ({ ...f, size: [640, 720], world: f.world.map((p, i) => (only.length && !only.includes(i) ? p : { ...p, visibility: by })) });
const stand = (t: number, by = 0.95, ...only: number[]) => see(film(t, still('squat'), CAM), by, ...only);

describe('how certain the tracker is of a person', () => {
  it('goes by the shoulder or hip it sees worst', () => {
    const p = new Person(); p.check(0, stand(0, 0.62)); expect(p.certain).toBeCloseTo(0.62); p.check(0.04, stand(0.04, 0.3, 24)); expect(p.certain).toBeCloseTo(0.3);
  });
  it('is nothing at all when nobody is there', () => { const p = new Person(); p.check(0, stand(0)); p.check(0.04, null); expect(p.certain).toBe(0); });
  it('has to be higher to find you than to stay with you', () => {
    const p = new Person(); p.check(0, stand(0)); expect(p.needs).toBe(PERSON.find); for (let i = 1; i < 40; i++) p.check(i / 25, stand(i / 25)); expect(p.state).toBe('sure'); expect(p.needs).toBe(PERSON.keep);
  });
});

/** Does a set in front of a counter, and keeps everything it says about it on the way. */
function count(ex: ExerciseId, n: number, until: number) {
  const c = new RepCounter(EXERCISES[ex]), reps: ScriptedRep[] = Array.from({ length: n }, () => ({ peak: PEAK[ex], down: 0.8, up: 0.7 })), said: { t: number; far: number; on: number | null; now: number; needs: number }[] = [];
  for (let i = 0; i / 30 < until; i++) { const t = i / 30; c.update({ ...film(t, (t > 1.5 ? perform(ex, reps, t - 1.5) : null) ?? still(ex), CAM), size: [2000, 2000] }); if (c.said) said.push({ ...c.said, now: t, needs: c.needs }); }
  return { c, said };
}
describe('what the counter goes by', () => {
  it('is the rep network: near nothing while you stand, far along at the bottom, and sure that it’s a squat', () => {
    const { said } = count('squat', 3, 7), before = said.filter(s => s.t > 0.5 && s.t < 1.4), during = said.filter(s => s.t > 1.8 && s.t < 6);
    expect(before.length).toBeGreaterThan(5); expect(Math.max(...before.map(s => s.far))).toBeLessThan(0.3); expect(Math.max(...during.map(s => s.far))).toBeGreaterThan(0.8);
    expect(during.reduce((n, s) => n + s.on!, 0) / during.length).toBeGreaterThan(TUNING.doing);
  });
  it('comes with its own time, a moment behind the picture', () => { const { said } = count('squat', 1, 4); expect(said.length).toBeGreaterThan(50); for (const s of said) { expect(s.t).toBeLessThanOrEqual(s.now + 1e-9); expect(s.now - s.t).toBeLessThan(0.5); } });
  it('has to be surer that it’s this exercise at first than once a set is under way', () => { const { said } = count('squat', 4, 9); expect(said[0].needs).toBe(TUNING.doing); expect(said.at(-1)!.needs).toBe(TUNING.going); });
  it('is the joint for an exercise the network never learned, and then there’s nothing to be sure of', () => {
    const { said } = count('press', 2, 6); expect(said.length).toBeGreaterThan(100); expect(said.every(s => s.on === null)).toBe(true); expect(Math.min(...said.map(s => s.far))).toBeLessThan(0.15); expect(Math.max(...said.map(s => s.far))).toBeGreaterThan(0.85);
  });
  it('is nothing before the first picture, and after it lost you', () => { const { c } = count('squat', 1, 4); expect(new RepCounter(EXERCISES.squat).said).toBeNull(); expect(c.said).not.toBeNull(); c.reset(); expect(c.said).toBeNull(); });
});

describe('the chart of the last few seconds', () => {
  /** A line that goes out and back every two seconds. */
  const wave = (t: number) => (1 - Math.cos(Math.PI * t)) / 2, draw = (from: number, to: number, skip: (t: number) => boolean = () => false) => { const s = new Strip(12); for (let i = Math.round(from * 15); i <= to * 15; i++) if (!skip(i / 15)) s.add(i / 15, wave(i / 15)); return s; };
  it('is one line while the pictures keep coming, with the newest at its right edge', () => {
    const l = draw(0, 5).lines(5); expect(l).toHaveLength(1); expect(l[0].at(-1)!.x).toBeCloseTo(1); expect(l[0][0].x).toBeCloseTo(1 - 5 / 12); expect(l[0].map(p => p.v)).toEqual(draw(0, 5).lines(5)[0].map(p => p.v)); expect(Math.max(...l[0].map(p => p.v))).toBeCloseTo(1, 1);
  });
  it('has a gap where it couldn’t see you', () => { const l = draw(0, 6, t => t > 2 && t < 3).lines(6); expect(l).toHaveLength(2); expect(l[0].at(-1)!.x).toBeCloseTo(1 - 4 / 12); expect(l[1][0].x).toBeCloseTo(1 - 3 / 12); });
  it('goes right up to the left edge, and never past it', () => { const l = draw(0, 20).lines(20.03); expect(l[0][0].x).toBeCloseTo(0, 5); expect(l[0][0].v).toBeCloseTo(wave(8.03), 1); expect(l.flat().every(p => p.x >= 0 && p.x <= 1)).toBe(true); });
  it('carries on moving when nothing new comes', () => { const s = draw(0, 5); expect(s.lines(9)[0].at(-1)!.x).toBeCloseTo(1 - 4 / 12); expect(s.lines(20)).toEqual([]); });
  it('takes no reading twice, and none that comes late', () => { const s = draw(0, 3); s.add(3, 0.2); s.add(2.5, 0.2); expect(s.lines(3)[0].at(-1)!.v).toBeCloseTo(wave(3)); expect(s.lines(3)[0].filter(p => p.v === 0.2)).toEqual([]); });
  it('marks a rep where the line went furthest, with its number', () => { const s = draw(0, 6); s.mark(2, 4, 2); const [m] = s.marks(6); expect(m.n).toBe(2); expect(m.x).toBeCloseTo(1 - 3 / 12); expect(m.v).toBeCloseTo(1); });
  it('marks one that didn’t count without a number', () => { const s = draw(0, 6); s.mark(2, 4, null); expect(s.marks(6).map(m => m.n)).toEqual([null]); });
  it('marks nothing it didn’t see', () => { const s = draw(0, 6, t => t > 1.9 && t < 4.1); s.mark(2, 4, 2); expect(s.marks(6)).toEqual([]); });
  it('lets the marks leave with the line', () => { const s = draw(0, 14); s.mark(0, 2, 1); s.mark(12, 14, 7); expect(s.marks(14).map(m => m.n)).toEqual([7]); });
  it('knows what it was at any moment, but not in a gap', () => { const s = draw(0, 6, t => t > 2 && t < 3); expect(s.at(1.03)).toBeCloseTo(wave(1.03), 1); expect(s.at(2.5)).toBeNull(); expect(s.at(9)).toBeNull(); });
  it('knows which moment is where, to look at one more closely', () => { const s = draw(0, 14); expect(s.when(1, 14)).toBeCloseTo(14); expect(s.when(0.5, 14)).toBeCloseTo(8); expect(s.when(2 / 12, 14, true)).toBeCloseTo(14); expect(s.when(0.5, 14, true)).toBeCloseTo(6); expect(s.when(0.1, 14, true)).toBeCloseTo(13.2); });
  it('starts again for another exercise', () => { const s = draw(0, 6); s.mark(0, 2, 1); s.clear(); expect(s.lines(6)).toEqual([]); expect(s.marks(6)).toEqual([]); s.add(6.1, 0.5); expect(s.lines(6.1)[0]).toHaveLength(1); });
  it('stays in place for people who asked for less movement, and writes over the oldest part', () => {
    const s = draw(0, 14), [a, b] = [s.lines(14, true), s.lines(14.2, true)], old = a.flat().filter(p => p.x > 0.3), then = b.flat().filter(p => p.x > 0.3);
    expect(then.every(p => old.some(q => Math.abs(p.x - q.x) < 1e-9 && p.v === q.v))).toBe(true); // nothing that's still there has moved
    expect(a.flat().every(p => p.x <= 2 / 12 + 1e-6 || p.x > 2 / 12 + 0.02)).toBe(true); // with a gap in front of the newest
    for (const line of a) for (let i = 1; i < line.length; i++) expect(line[i].x).toBeGreaterThan(line[i - 1].x); // no line back across the chart
  });
});

describe('words', () => {
  const person = (state: Person['state'], doubt: Doubt | null) => aboutPerson({ state, doubt });
  test('say why it isn’t sure of you', () => {
    const all = [person('looking', 'nobody'), person('looking', 'unsure'), person('looking', 'odd'), person('looking', null), person('sure', null), person('sure', 'nobody'), person('sure', 'unsure'), person('sure', 'odd'), person('sure', 'moved')];
    expect(new Set(all).size).toBe(all.length); expect(person('looking', 'unsure')).toContain('70%'); expect(person('sure', null)).toContain('45%'); expect(person('lost', 'nobody')).toBe(person('looking', 'nobody'));
    for (const s of all) { expect(s).toMatch(/^[A-Z].*\.$/); expect(s.length).toBeLessThan(48); expect(s).not.toMatch(/[—–]/); }
  });
  test('say what the light is like, and what it does about it', () => {
    const l = { grain: 1, bright: 120, cleaning: false, wrong: null }; expect(aboutLight(l)).toBe('Good light.'); expect(aboutLight(null)).toBe('');
    const all = [aboutLight(l), aboutLight({ ...l, cleaning: true, wrong: 'dark' }), aboutLight({ ...l, wrong: 'dark' }), aboutLight({ ...l, wrong: 'behind' }), aboutLight({ ...l, wrong: 'covered' })]; expect(new Set(all).size).toBe(5); expect(all[1]).toMatch(/clean/);
  });
  test('say how fast it is, and where it runs', () => {
    expect(aboutSpeed({ rate: 0, body: 0, reps: 0, chip: 'CPU' })).toBe('Measuring the speed.');
    expect(aboutSpeed({ rate: 29.7, body: 23.4, reps: 0.4, chip: 'CPU' })).toBe('30 pictures a second. Finding you takes 23\u00a0ms and counting under 1\u00a0ms, all on this device’s processor.');
    expect(aboutSpeed({ rate: 29.7, body: 9.4, reps: 1.6, chip: 'GPU' })).toBe('30 pictures a second. Finding you takes 9\u00a0ms and counting 2\u00a0ms, all on this device’s graphics chip.');
  });
  test('own up to the lifter in the demo', () => { const s = aboutSpeed({ rate: 30, body: null, reps: 0.4 }); expect(s).toMatch(/drawn/); expect(s).not.toMatch(/Finding you/); });
  test('name the exercise only where the network has learned it', () => {
    expect(doing('squat')).toBe('Doing squats'); expect(doing('jack')).toBe('Doing jumping jacks'); expect(ALL.filter(e => doing(e.id)).map(e => e.id)).toEqual(ALL.filter(e => e.net).map(e => e.id));
  });
  test('say what the chart shows and where that comes from', () => {
    expect(title('squat')).toBe('How far down you are, from the rep network'); expect(title('situp')).toBe('How far into the rep you are, from the rep network');
    expect(title('press')).toBe('How far into the rep you are, from your elbows'); expect(title('lunge')).toBe('How far down you are, from your front knee'); expect(title(null)).toBe('How far into the rep you are, learned from you'); expect(title('plank')).toBe('');
    for (const e of ALL) expect(title(e.id)).not.toMatch(/undefined|—/);
  });
  test('say what’s on the chart for people who can’t see it', () => {
    const say = (...reps: (number | null)[]) => inWords('How far down you are', 12, reps); expect(say()).toBe('How far down you are, over the last 12 seconds.');
    expect(say(2, 3)).toBe('How far down you are, over the last 12 seconds. Reps in it: 2, 3.'); expect(say(2, null, 3)).toBe('How far down you are, over the last 12 seconds. Reps in it: 2, one that didn’t count, 3.');
  });
  test('say when a moment was, and how far along you were', () => { expect(moment(0.84, 0.638)).toBe('0.8 s ago, 64%'); expect(moment(0.04, 1)).toBe('Now, 100%'); expect(moment(3, null)).toBe('3.0 s ago, not seen'); });
});

describe('how high things are on the chart', () => {
  const all = [40, 88, 104, 150].flatMap(high => [true, false].map(dips => ({ high, ...heights(high, dips), dips })));
  it('runs from the start of a rep to its far end, down for a squat and up for a press', () => {
    for (const { high, line, dips } of all) { expect(Math.sign(line(1) - line(0))).toBe(dips ? 1 : -1); expect(line(0.5)).toBeCloseTo((line(0) + line(1)) / 2); expect(Math.abs(line(1) - line(0))).toBeGreaterThan(high * 0.3); }
  });
  it('never cuts off the number of a rep, not even one that went further than full', () => {
    for (const { high, line, number } of all) for (const v of [0, 0.4, 1, 1.05, 1.1, 1.6]) { expect(number(v) - 6).toBeGreaterThanOrEqual(0); expect(number(v) + 6).toBeLessThanOrEqual(high); expect(Math.abs(number(v) - line(v))).toBeGreaterThanOrEqual(12); }
  });
  it('keeps the line on the chart', () => { for (const { high, line } of all) for (const v of [-1, -0.05, 0, 1, 2]) { expect(line(v)).toBeGreaterThanOrEqual(1); expect(line(v)).toBeLessThanOrEqual(high - 1); } });
  it('shows a rep that went further than full as further', () => { for (const { line, dips } of all) expect((line(1.08) - line(1)) * (dips ? 1 : -1)).toBeGreaterThan(0.9); });
});

test('the surer it is of a point, the brighter the point', () => {
  const light = (c: string) => { const [r, g, b] = /^rgb\((\d+) (\d+) (\d+)\)$/.exec(c)!.slice(1).map(Number); return 0.3 * r + 0.59 * g + 0.11 * b; }, all = [0, 0.2, 0.4, 0.6, 0.8, 1].map(v => light(shade(v)));
  for (let i = 1; i < all.length; i++) expect(all[i]).toBeGreaterThan(all[i - 1] + 10); expect(shade(-1)).toBe(shade(0)); expect(shade(2)).toBe(shade(1));
});
