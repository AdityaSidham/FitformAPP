import { describe, expect, it } from 'vitest';
import { EXERCISES, type ExerciseId } from '../src/engine/exercises';
import type { FreeSet } from '../src/engine/freeplay';
import type { Frame } from '../src/engine/geometry';
import type { Block, SetSummary } from '../src/engine/session';
import { cards, freeCards, lifted } from '../src/ui/results';
import { many, toDo } from '../src/ui/words';
import { good, lift, train } from './lift';
import { WRONG } from './wrong';

const block = (exercise: ExerciseId, sets: number, reps: number, more: Partial<Block> = {}): Block => ({ exercise, sets, reps, rest: 5, ...more }), front = { yaw: 15 };
const plank: SetSummary = { exercise: 'plank', name: 'Plank', set: 1, sets: 2, target: 30, reps: 24, timed: true, notCounted: 0, range: 0, fullRange: 150, lowerSeconds: 0, liftSeconds: 0, slowdown: 0, faults: { sag: 2 }, mainFault: 'sag', list: [] };

describe('a set in the results', () => {
  const { sets } = train([block('squat', 1, 6, { weight: 100, kit: 'bar' })], [[...good('squat', 2), ...good('squat', 1, { peak: 118 }), ...good('squat', 2), ...good('squat', 2, { cave: 0.45 })]], front), [card] = cards(sets);
  it('says what you did', () => { expect(card).toMatchObject({ name: 'Squat, set 1', count: '6 of 6', note: '100 kg. Knees caving in twice. Too shallow once.', far: 'How deep', downward: true, timed: true }); });
  it('has a column for every rep, also the one that didn’t count', () => {
    expect(card.reps).toHaveLength(7); expect(card.reps.map(r => r.full)).toEqual([true, true, false, true, true, true, true]); expect(card.lights.map(l => l.name)).toEqual(['Depth', 'Form', 'Control']);
    expect(card.reps[2].lights).toEqual({ depth: false, form: true, control: true }); expect(card.reps[2].far).toBeLessThan(1); expect(card.reps[0].far).toBeGreaterThan(1);
  });
  it('starts at the rep worth looking at', () => { expect(card.first).toBe(5); });
  it('says about each rep what was wrong and what to do', () => {
    expect(card.reps[5]).toMatchObject({ title: 'Rep 6: knees caving in', text: 'Push them out over your toes.' }); expect(card.reps[2]).toMatchObject({ title: 'Rep 3: too shallow', text: 'Sink until you reach your target depth.' });
    expect(card.reps[0]).toMatchObject({ title: 'Rep 1: nothing to fix', text: '' });
    expect(card.reps[2].numbers).toMatch(/^\d\.\d s down, \d\.\d s up\. It got \d\d% of the way\.$/); expect(card.reps[0].numbers).toMatch(/^\d\.\d s down, \d\.\d s up\.$/);
  });
  it('tells people who can’t see the lights everything about them', () => {
    expect(card.reps[5].label).toMatch(/^Rep 6: knees caving in\. Depth: good\. Form: not good\. Control: good\. \d\.\d s down, \d\.\d s up\.$/);
    expect(card.reps[2].label).toMatch(/^Rep 3: too shallow, so it didn’t count\. Depth: not good\. Form: good\. Control: good\./);
  });
  it('says when it couldn’t tell', () => {
    const dim = (f: Frame): Frame => ({ ...f, world: f.world.map((p, i) => (i > 24 ? { ...p, visibility: 0.52 } : p)) }), [c] = cards(lift('squat', good('squat', 3), { change: dim }).sets);
    expect(c.reps[0]).toMatchObject({ title: 'Rep 1: nothing wrong that I could see', text: 'I couldn’t judge your depth on this one.', numbers: '' }); expect(c.note).toBe('I couldn’t judge your depth.'); expect(c.far).toBeNull(); expect(c.timed).toBe(false); // nothing to draw
    expect(c.reps[0].label).toContain('Depth: can’t tell.');
  });
  it('only counts what isn’t judged yet', () => {
    const [c] = cards(lift('pushup', good('pushup', 4)).sets); expect(c).toMatchObject({ count: '4 of 4', note: 'Counted only.', lights: [], far: null, timed: false }); expect(c.reps).toHaveLength(4);
    expect(c.reps[1]).toMatchObject({ title: 'Rep 2', text: '', label: 'Rep 2' });
  });
  it('has no reps for a plank, only how long and what went wrong', () => { expect(cards([plank])[0]).toMatchObject({ name: 'Plank, set 1', count: '24 of 30 s', note: 'Hips sagging twice.', reps: [] }); });
  it('says each weight for a pair of dumbbells', () => { expect(cards(train([block('curl', 1, 3, { weight: 8, kit: 'pair' })], [good('curl', 3)]).sets)[0].note).toBe('8 kg in each hand. Nothing to fix.'); });
  it('goes up for exercises that go up', () => { expect(cards(lift('press', good('press', 3)).sets)[0]).toMatchObject({ far: 'How far', downward: false }); });
});

describe('free mode in the results', () => {
  const set: FreeSet = { exercise: 'squat', name: 'Squat', reps: [1, 0.96, 0.71, null].map((range, i) => ({ range, seconds: [2, 2.1, 2.2, 2.5][i], usual: 2, sides: null, start: i * 3, end: i * 3 + 2 })) }, [c] = freeCards([set]);
  it('compares every rep with your best', () => {
    expect(c).toMatchObject({ name: 'Squat', count: '4 reps', note: '2 of 3 went as far as your best. 2.2 seconds a rep.', lights: [], far: 'How far', first: 0 });
    expect(c.reps.map(r => r.far)).toEqual([1, 0.96, 0.71, null]); expect(c.reps[2]).toMatchObject({ title: 'Rep 3: 71% as far as your best', numbers: '2.2 s.' }); expect(c.reps[0].title).toBe('Rep 1: your fullest one');
    expect(c.reps[3].title).toBe('Rep 4'); expect(c.reps[1].title).toBe('Rep 2: as far as your best');
    expect(freeCards([{ ...set, reps: set.reps.map(r => ({ ...r, range: null })) }])[0].note).toBe('2.2 seconds a rep.'); // nothing to compare
  });
});

describe('what the results say to work on', () => {
  it('is a plain sentence for every mistake there is', () => {
    for (const [ex, why] of WRONG) { const [title, text] = toDo({ kind: 'fix', exercise: ex, why, n: 3, of: 12, set: 0, rep: 0 }); expect(title).toMatch(/^(You|Your|The) .+ on 3 of 12 [a-z- ]+s\.$/); expect(text).toMatch(/^[A-Z].+\.$/); }
    expect(toDo({ kind: 'fix', exercise: 'squat', why: 'knees', n: 5, of: 10, set: 1, rep: 1 })).toEqual(['Your knees caved in on 5 of 10 squats.', 'Push them out over your toes.']);
    expect(toDo({ kind: 'fix', exercise: 'press', why: 'drop', n: 2, of: 2, set: 1, rep: 1 })[0]).toBe('You went down too fast on 2 of 2 shoulder presses.');
    expect(toDo({ kind: 'fix', exercise: 'plank', why: 'sag', n: 1, of: 0, set: 0, rep: -1 })[0]).toBe('Your hips sagged once in the plank.'); expect(toDo({ kind: 'fix', exercise: 'plank', why: 'pike', n: 3, of: 0, set: 0, rep: -1 })[0]).toBe('Your hips were too high 3 times in the plank.');
  });
  it('is where to stand when the camera saw too little', () => { expect(toDo({ kind: 'unseen', exercise: 'row', light: 'form', n: 3, of: 4 })).toEqual(['I couldn’t judge your form on 3 of 4 bent-over rows.', 'Next time, turn side-on to the camera.']); });
  it('is a little more when nothing was wrong', () => {
    expect(toDo({ kind: 'more', exercise: 'squat', kg: 2.5 })).toEqual(['No red lights.', 'If that felt easy, add 2.5 kg next time.']); expect(toDo({ kind: 'more', exercise: 'squat' })).toEqual(['No red lights.', 'If that felt easy, do two more squats a set next time.']);
    expect(toDo({ kind: 'more', exercise: 'plank' })).toEqual(['You held it to the end.', 'If that felt easy, hold it ten seconds longer next time.']);
  });
  it('knows the names of more than one', () => { expect((Object.keys(EXERCISES) as ExerciseId[]).map(many)).toEqual(['squats', 'deadlifts', 'shoulder presses', 'curls', 'bent-over rows', 'lunges', 'lateral raises', 'push-ups', 'jumping jacks', 'sit-ups', 'glute bridges', 'planks']); });
});

describe('the weight you moved', () => {
  it('adds up every counted rep, with both dumbbells', () => {
    const { sets } = train([block('squat', 1, 3, { weight: 100, kit: 'bar' }), block('curl', 1, 2, { weight: 8, kit: 'pair' })], [good('squat', 3), good('curl', 2)], front); expect(lifted(sets)).toBe(332); expect(lifted([plank])).toBe(0);
  });
});
