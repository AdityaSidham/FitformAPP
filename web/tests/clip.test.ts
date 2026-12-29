// What a video of a set says.
import { describe, expect, test } from 'vitest';
import type { FreeSet } from '../src/engine/freeplay';
import type { SetSummary } from '../src/engine/session';
import type { Reason } from '../src/engine/verdict';
import { story } from '../src/ui/story';

type Made = { full?: boolean; why?: Reason[]; dark?: boolean };
const set = (reps: Made[], more: Partial<SetSummary> = {}) => ({ exercise: 'squat', name: 'Squat', weight: 100, kit: 'bar', set: 1, sets: 3, target: 6, reps: reps.filter(r => r.full !== false).length, notCounted: 0, faults: {}, mainFault: null,
  list: reps.map((r, i) => ({ rep: { start: i * 3, peak: i * 3 + 1, end: i * 3 + 2 }, full: r.full !== false, why: r.why ?? [], lights: { form: r.dark ? null : true, depth: true, control: true }, far: 90 })), ...more } as unknown as SetSummary);

describe('the words in a video', () => {
  test('say what you did and how much was on the bar', () => { expect(story(set([{}, {}]))).toMatchObject({ title: 'Squat', weight: '100 kg', sum: '2 good reps' }); expect(story(set([{}]))).toMatchObject({ sum: '1 good rep' }); });
  test('tell one dumbbell from two, and say nothing about a weight there wasn’t', () => { expect(story(set([{}], { kit: 'pair', weight: 10 })).weight).toBe('10 kg in each hand'); expect(story(set([{}], { weight: undefined, kit: undefined })).weight).toBe(''); });
  test('are honest about mistakes', () => { const s = story(set([{}, { why: ['knees'] }, {}, { full: false, why: ['shallow'] }])); expect(s.sum).toBe('2 of 4 good'); expect(s.reps.map(r => r.good)).toEqual([true, false, true, false]); });
  test('count only the reps that counted', () => { expect(story(set([{}, { full: false, why: ['shallow'] }, {}])).reps.map(r => r.count)).toEqual([1, 1, 2]); });
  test('don’t praise what the camera couldn’t judge', () => { const s = story(set([{ dark: true }, { dark: true }, {}])); expect(s.sum).toBe('3 reps'); expect(s.reps.map(r => r.good)).toEqual([null, null, true]); expect(story(set([{}, {}, {}, { dark: true }])).sum).toBe('4 reps'); expect(story(set([{}, { why: ['knees'] }, {}, { dark: true }])).sum).toBe('2 of 4 good'); });
  test('don’t judge exercises that are only counted', () => { const s = story(set([{}, {}], { exercise: 'situp', name: 'Sit-up', weight: undefined })); expect(s.sum).toBe('2 reps'); expect(s.reps.every(r => r.good === null)).toBe(true); });
  test('know when every rep was counted', () => { expect(story(set([{}, {}])).reps.map(r => r.end)).toEqual([2, 5]); });
  test('work for a movement of your own', () => {
    const own = { exercise: null, name: 'Movement 2', reps: [1, 2, 3].map(i => ({ start: i, end: i + 0.8, seconds: 0.8, range: 1, far: 1, sides: null })) } as unknown as FreeSet; expect(story(own)).toMatchObject({ title: 'Movement 2', weight: '', sum: '3 reps' }); expect(story(own).reps).toEqual([{ end: 1.8, count: 1, good: null }, { end: 2.8, count: 2, good: null }, { end: 3.8, count: 3, good: null }]);
  });
});
