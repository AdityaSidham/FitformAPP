import { describe, expect, it } from 'vitest';
import { Past, copyOf, readCopy, when, type Workout } from '../src/ui/past';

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

describe('a copy to keep', () => {
  const sets: Workout['sets'] = [{ ex: 'curl', kg: 5, kit: 'pair', reps: 8, marks: 'ggggmggg' }];
  it('comes back the way it was', () => { const list = [one(Date.UTC(2026, 11, 3), { sets }), one(Date.UTC(2026, 11, 1), { kind: 'free', plan: undefined })]; const text = copyOf(list); expect(readCopy(text)).toEqual(JSON.parse(JSON.stringify(list))); expect(JSON.parse(text)).toMatchObject({ app: 'fitform' }); });
  it('is refused when it isn’t one', () => { for (const bad of ['', '{', '5', 'null', '[]', '{"app":"other","workouts":[]}', '{"app":"fitform"}', '<html>']) expect(readCopy(bad), bad).toBeNull(); });
  it('keeps how you squatted, if it makes sense', () => {
    const at = Date.UTC(2026, 11, 3), back = (low: unknown) => readCopy(JSON.stringify({ app: 'fitform', workouts: [one(at, { sets: [{ ex: 'squat', reps: 5, low } as never] })] }))![0].sets?.[0].low;
    expect(back([92.5, 34, 0.42])).toEqual([92.5, 34, 0.42]); for (const odd of [[900, 34, 0.4], [92, 34], [92, '34', 0.4], [92, 34, 0.4, 1], 'x', {}, null]) expect(back(odd), JSON.stringify(odd)).toBeUndefined();
  });
  it('leaves out what is damaged, and keeps the rest', () => {
    const at = Date.UTC(2026, 11, 3), text = (w: unknown[]) => JSON.stringify({ app: 'fitform', workouts: w }), ok = one(at);
    expect(readCopy(text([ok, null, { at: 'x' }, { ...ok, at: -5 }, { ...ok, at: 9e15 }, { ...ok, rows: 'no' }, { ...ok, rows: [{ name: 5, count: {}, more: null }] }, { ...ok, kind: 'other' }, { ...ok, room: 'cellar' }, { ...ok, reps: -1 }, { ...ok, reps: '7' }, { ...ok, rows: [{ name: 'x'.repeat(5000), count: '', more: '' }] }]))!.map(w => w.at)).toEqual([at]);
    for (const odd of [[{ ex: 'gone', reps: 5 }], [{ ex: 'curl', reps: -1 }], [{ ex: 'curl', reps: 5, kg: 1e9 }], [{ ex: 'curl', reps: 5, marks: '<b>' }], [{ ex: 'curl', reps: 5, kit: 'car' }], [], 'x', [sets![0], sets![0]]]) { const [w] = readCopy(text([{ ...ok, sets: odd }]))!; expect(w.sets, JSON.stringify(odd)).toBeUndefined(); expect(w.rows).toHaveLength(1); }
  });
  it('brings nothing along that isn’t ours', () => { const [w] = readCopy(JSON.stringify({ app: 'fitform', workouts: [{ ...one(Date.UTC(2026, 1, 1), { sets: [{ ...sets![0], extra: 1 } as never] }), __proto__: null, extra: 'x', rows: [{ name: 'a', count: 'b', more: 'c', extra: 1 }] }] }))!; expect(Object.keys(w).sort()).toEqual(['at', 'kind', 'plan', 'reps', 'room', 'rows', 'sets']); expect(Object.keys(w.rows[0])).toEqual(['name', 'count', 'more']); expect(Object.keys(w.sets![0]).sort()).toEqual(['ex', 'kg', 'kit', 'marks', 'reps']); });
  it('goes in between the others, newest first', () => { const p = new Past(box()); p.add(one(10)); p.add(one(30)); const [n, undo] = p.join([one(20), one(40), one(10)]); expect(n).toBe(2); expect(p.list.map(w => w.at)).toEqual([40, 30, 20, 10]); undo(); expect(p.list.map(w => w.at)).toEqual([30, 10]); });
});
