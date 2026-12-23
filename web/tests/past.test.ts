import { describe, expect, it } from 'vitest';
import { Past, when, type Workout } from '../src/ui/past';

const box = (start: string | null = null) => { let v = start; return { getItem: () => v, setItem: (_: string, x: string) => { v = x; }, get value() { return v; } }; };
const one = (at: number, extra: Partial<Workout> = {}): Workout => ({ at, kind: 'workout', room: 'hall', reps: 8, rows: [{ name: 'Curl, set 1', count: '8 of 8', more: '' }], plan: [{ exercise: 'curl', kit: 'pair', weight: 5, sets: 2, reps: 8, rest: 60 }], ...extra });

describe('past workouts', () => {
  it('keeps them, newest first, and finds the last one you can repeat', () => {
    const b = box(), p = new Past(b); p.add(one(1)); p.add(one(2, { kind: 'free', plan: undefined }));
    const again = new Past(b); expect(again.list.map(w => w.at)).toEqual([2, 1]); expect(again.last?.at).toBe(1); expect(again.last?.plan?.[0].weight).toBe(5);
  });
  it('gives a deleted one back', () => { const p = new Past(box()); p.add(one(1)); p.add(one(2)); const undo = p.remove(p.list[0]); expect(p.list.map(w => w.at)).toEqual([1]); undo(); expect(p.list.map(w => w.at)).toEqual([2, 1]); });
  it('never offers to repeat something that no longer makes sense', () => {
    const odd = [{ exercise: 'gone', sets: 1, reps: 8, rest: 60 }, { exercise: 'curl', kit: 'pair', weight: 900, sets: 1, reps: 8, rest: 60 }, { exercise: 'curl', sets: 99, reps: 8, rest: 60 }];
    for (const plan of odd) { const p = new Past(box(JSON.stringify([one(1, { plan: [plan] as never })]))); expect(p.list).toHaveLength(1); expect(p.last).toBeUndefined(); }
    for (const bad of ['{', '5', 'null', '[null, {"at":"x"}]']) expect(new Past(box(bad)).list).toEqual([]);
  });
  it('says so when the browser keeps nothing', () => { const p = new Past({ getItem: () => null, setItem: () => { throw new Error('full'); } }); p.add(one(1)); expect(p.works).toBe(false); expect(p.list).toHaveLength(1); expect(new Past(null).list).toEqual([]); });
  it('names the day', () => { const now = new Date(2026, 5, 10, 9).getTime(); expect(when(now - 36e5, now)).toMatch(/^Today/); expect(when(new Date(2026, 5, 9, 23).getTime(), now)).toMatch(/^Yesterday/); expect(when(new Date(2026, 5, 1).getTime(), now)).not.toMatch(/^(Today|Yesterday)/); });
});
