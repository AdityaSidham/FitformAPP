import { describe, expect, it } from 'vitest';
import { past, rise, shinAt, squat, START, thighAt, type Stand } from '../src/engine/loads';
import type { Build } from '../src/engine/skeleton';
import { answer, lastSquat, question, RANGE, reads, TRY } from '../src/ui/ifs';
import type { Kept, Workout } from '../src/ui/past';

const BUILDS: Build[] = ['man', 'woman'], to = (change: Partial<Stand>) => ({ ...START, ...change });

describe('the question', () => {
  it('says what was changed', () => {
    expect(question(START, START)).toBe('What if you squatted differently?');
    expect(question(START, to({ thigh: 105 }))).toBe('What if you went deeper?'); expect(question(START, to({ thigh: 70 }))).toBe('What if you stopped higher?');
    expect(question(START, to({ shin: 27 }))).toBe('What if you held your knees back?'); expect(question(START, to({ shin: 40 }))).toBe('What if your knees went further forward?');
    expect(question(START, to({ stance: 0.6 }))).toBe('What if you stood wider?'); expect(question(START, to({ stance: 0.2 }))).toBe('What if you stood narrower?');
    expect(question(START, to({ bar: START.bar + 20 }))).toBe('What if you added 20 kg?'); expect(question(START, to({ bar: START.bar - 35 }))).toBe('What if you took 35 kg off?');
  });
  it('covers more than one change', () => {
    expect(question(START, to({ thigh: 105, stance: 0.6 }))).toBe('What if you did both?'); expect(question(START, to({ thigh: 105, stance: 0.6, shin: 27 }))).toBe('What if you did all that?');
  });
  it('doesn’t mind rounding', () => { expect(question(START, to({ thigh: START.thigh + 0.2, shin: START.shin - 0.2, stance: START.stance + 0.001 }))).toBe('What if you squatted differently?'); });
});

describe('the answer', () => {
  const by = (change: Partial<Stand>, build: Build = 'man') => { const [a, b] = [START, to(change)].map(s => squat({ build }, s)); return { text: answer(a, b, START, to(change)), change: (['knee', 'hip', 'back'] as const).map(k => Math.round((b.loads[k] / a.loads[k] - 1) * 100)) }; };
  it('gives every joint its number', () => {
    const { text, change: [knee, hip, back] } = by({ shin: 27 }); expect(knee).toBeLessThan(-5); expect(hip).toBeGreaterThan(5); expect(back).toBeGreaterThan(5);
    expect(text).toBe(`Your knees work ${-knee}% less, your hips ${hip}% more and your lower back ${back}% more.`);
  });
  it('has a word for no difference', () => { const a = squat({ build: 'man' }, START), b = { ...a, loads: { knee: a.loads.knee * 1.002, hip: a.loads.hip * 1.1, back: a.loads.back } }; expect(answer(a, b, START, START)).toBe('Your knees work the same, your hips 10% more and your lower back the same.'); });
  it('says where it starts from while nothing has changed', () => { const a = squat({ build: 'man' }, START); expect(answer(a, a, START, START)).toBe(`We start with the hips level with the knees and ${START.bar} kg on the bar.`); });
  it('warns when somebody would fall: right down, knees as far back as the slider goes, and only the bar', () => { expect(by({ thigh: thighAt('man', RANGE.depth[0] / 100), shin: shinAt('man', RANGE.knees[0] / 100), bar: RANGE.weight[0] }).text).toBe('You’d fall backwards here. Let your knees come forward, or put more on the bar.'); });
  it('admits that studies disagree about wide stances', () => { expect(by({ stance: 0.6 }).text).toMatch(/\. Out wide, the hips also work sideways\. Studies disagree how hard\.$/); expect(by({ stance: 0.3 }).text).not.toMatch(/disagree/); expect(by({ shin: 27 }).text).not.toMatch(/disagree/); });
  it('admits that a study measured more load on the knees further down', () => { const deep = by({ thigh: 104 }); expect(deep.change[0]).toBeLessThanOrEqual(0); expect(deep.text).toMatch(/\. In one study, going deeper loaded the knees more\.$/); expect(by({ thigh: 75 }).text).not.toMatch(/study/); expect(by({ bar: 120 }).text).not.toMatch(/study/); });
});

describe('your last squat', () => {
  const did = (...sets: Kept[]): Workout => ({ at: 1, kind: 'workout', room: 'hall', reps: 1, rows: sets.map(() => ({ name: 'x', count: 'y', more: '' })), sets }), squat5 = (more: Partial<Kept> = {}): Kept => ({ ex: 'squat', reps: 5, kg: 60, kit: 'bar', low: [96, 33, 0.44], ...more });
  it('is the last set of the newest workout that has one', () => {
    const list = [did({ ex: 'curl', reps: 8 }), did(squat5({ kg: 80 }), squat5({ kg: 90, low: [88, 30, 0.5] }), squat5({ low: undefined })), did(squat5())];
    expect(lastSquat(list, 'man')).toEqual({ stand: { thigh: 88, shin: 30, stance: 0.5, bar: 90 }, barred: true });
    expect(lastSquat([did({ ex: 'curl', reps: 8 })], 'man')).toBeNull(); expect(lastSquat([], 'man')).toBeNull();
  });
  it('stays within what the sliders can do', () => {
    for (const build of BUILDS) { const { stand } = lastSquat([did(squat5({ kg: 240, low: [140, 60, 1.1] }))], build)!; expect(rise(build, stand.thigh) * 100).toBeCloseTo(RANGE.depth[0], 3); expect(past(build, stand.shin) * 100).toBeCloseTo(RANGE.knees[1], 3); expect(stand.stance).toBe(RANGE.stance[1] / 100); expect(stand.bar).toBe(RANGE.weight[1]); }
  });
  it('puts a bar on your back if you had none: an empty one, or as heavy as both dumbbells', () => {
    expect(lastSquat([did(squat5({ kg: undefined, kit: undefined }))], 'man')).toMatchObject({ stand: { bar: 20 }, barred: false }); expect(lastSquat([did(squat5({ kg: 24, kit: 'pair' }))], 'man')).toMatchObject({ stand: { bar: 48 }, barred: false });
  });
  it('is what the lab starts from, and it says so', () => {
    const s = to({ thigh: thighAt('man', 0.04), bar: 60 }), a = squat({ build: 'man' }, s);
    expect(answer(a, a, s, s, { stand: s, barred: true })).toBe('This is your last squat: hips 4 cm above the knees, 60 kg on the bar.'); expect(answer(a, a, s, s, { stand: s, barred: false })).toBe('This is your last squat: hips 4 cm above the knees, and now with 60 kg on your back.');
    const level = to({ bar: 60 }), l = squat({ build: 'man' }, level); expect(answer(l, l, level, level, { stand: level, barred: true })).toBe('This is your last squat: hips level with the knees, 60 kg on the bar.');
  });
});

describe('the sliders', () => {
  it('read like a sentence', () => {
    expect(reads.depth(5)).toEqual(['5 cm', 'above the knees']); expect(reads.depth(0)).toEqual(['Level', 'with the knees']); expect(reads.depth(-8)).toEqual(['8 cm', 'below the knees']);
    expect(reads.knees(3)).toEqual(['3 cm', 'past the toes']); expect(reads.knees(0)).toEqual(['Right over', 'the toes']); expect(reads.knees(-6)).toEqual(['6 cm', 'behind the toes']);
    expect(reads.stance(40)).toEqual(['40 cm', 'between the feet']); expect(reads.weight(100)).toEqual(['100 kg', 'on the bar']);
  });
  it('turn centimetres into the angles that give them', () => {
    for (const build of BUILDS) { for (let cm = RANGE.depth[0]; cm <= RANGE.depth[1]; cm++) expect(rise(build, thighAt(build, cm / 100))).toBeCloseTo(cm / 100, 6); for (let cm = RANGE.knees[0]; cm <= RANGE.knees[1]; cm++) expect(past(build, shinAt(build, cm / 100))).toBeCloseTo(cm / 100, 6); }
  });
});

describe('the examples', () => {
  it('each change one thing, and nobody falls over', () => {
    expect(TRY.map(t => t.name)).toEqual(['Hold the knees back', 'Stand wider', 'Go deeper', 'Add 20 kg']);
    for (const t of TRY) for (const build of BUILDS) { const next = { ...START, ...t.change(START, build) }, moved = (['thigh', 'shin', 'stance', 'bar'] as const).filter(k => next[k] !== START[k]); expect(moved, t.name).toHaveLength(1); expect(squat({ build }, next).falls, t.name).toBe(false); expect(question(START, next)).not.toMatch(/differently/); }
  });
});
