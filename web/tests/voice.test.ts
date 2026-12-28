import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { EXERCISES, RANGE, type ExerciseId, type FaultId } from '../src/engine/exercises';
import type { SetSummary } from '../src/engine/session';
import { talk } from '../src/engine/talk';
import { WRONG } from './wrong';

const HOME = new URL('../public/voice/', import.meta.url);
const { clips } = JSON.parse(readFileSync(new URL('manifest.json', HOME), 'utf8')) as { clips: Record<string, { file: string; text: string }[]> };
const IDS = Object.keys(EXERCISES) as ExerciseId[], TIMED = IDS.filter(e => EXERCISES[e].timed);
/** Every fault each exercise can have. `wrong.ts` holds one of each, and another test makes sure none is missing. */
const FAULTS = Object.fromEntries(IDS.map(e => [e, EXERCISES[e].timed ? ['sag', 'pike'] : WRONG.filter(w => w[0] === e).map(w => w[1])])) as Record<ExerciseId, FaultId[]>;
const ONES = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' '), TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty'];
const NUMBERS = new Map(Array.from({ length: 51 }, (_, n) => [n < 20 ? ONES[n] : TENS[Math.floor(n / 10)] + (n % 10 ? `-${ONES[n % 10]}` : ''), n]));
const set = (o: Partial<SetSummary> = {}): SetSummary => ({
  exercise: 'squat', name: 'Squat', set: 1, sets: 3, target: 8, reps: 8, notCounted: 0, range: 88, fullRange: 100, lowerSeconds: 1.4, liftSeconds: 1.1, slowdown: 12, faults: {}, mainFault: null, list: [], ...o,
});
const say = (s: SetSummary, previous?: SetSummary) => talk(s, previous).map(l => clips[l]?.[0].text ?? `MISSING ${l}`).join(' ');

describe('the talk between sets', () => {
  it('sounds right', () => {
    const shallow = set({ faults: { shallow: 3 }, notCounted: 3, mainFault: 'shallow' });
    expect(say(shallow)).toBe("That's all eight reps. Three more didn't count, because you stopped above full depth. Next set, sit down until your thighs are level.");
    expect(say(set({ set: 2 }), shallow)).toBe("That's all eight reps. And you hit full depth every time. That's the fix.");
    expect(say(set({ set: 2, faults: { shallow: 2 }, notCounted: 2, mainFault: 'shallow' }), shallow)).toContain("Two more didn't count, because you stopped above full depth. That's fewer than last set.");
    expect(say(set())).toBe("That's all eight reps. Nothing to fix there. Do exactly that again.");
    expect(say(set({ set: 3, reps: 5, faults: { knees: 2 }, mainFault: 'knees' }))).toBe("That's five reps. Your knees drifted in on two reps. Next time, push your knees out over your toes.");
    expect(say(set({ reps: 0, notCounted: 4, faults: { shallow: 4 }, mainFault: 'shallow' }))).toBe('None of those reached full range. Next set, sit down until your thighs are level.');
    expect(say(set({ faults: { lean: 1 } }))).toBe("That's all eight reps. Mostly clean. Keep it up.");
    expect(say(set({ reps: 1, notCounted: 1, faults: { shallow: 1 } }))).toBe("That's one rep. Next set, sit down until your thighs are level.");
    expect(say(set({ slowdown: 80 }))).toContain('that was a hard set');
  });

  it('has a recording for every possible set, and every number in it is true', () => {
    const inside = new Map(Object.entries(clips).map(([l, c]) => [l, /\.\d+$/.test(l) ? c.map(x => (x.text.toLowerCase().match(/[a-z]+(-[a-z]+)*/g) ?? []).flatMap(w => NUMBERS.get(w) ?? [])) : []]));
    let tried = 0;
    for (const exercise of IDS) if (!TIMED.includes(exercise)) for (const id of [null, ...FAULTS[exercise]]) for (const reps of [...Array(26).keys(), 30, 31, 39, 40, 49, 50]) for (let n = 2; n <= 20; n++) {
      if (id && !RANGE.includes(id) && n > reps) continue;
      for (const before of [undefined, ...FAULTS[exercise]]) for (const last of [1, 3]) {
        const s = set({ exercise, reps, target: 12, set: last, faults: id ? { [id]: n } : {}, mainFault: id }), previous = before && set({ exercise, faults: { [before]: 5 }, mainFault: before });
        const lines = talk(s, previous), spoken = lines.flatMap(l => inside.get(l)?.flat() ?? []);
        const missing = lines.filter(l => !clips[l]);
        if (missing.length || !spoken.every(v => v === reps || v === n)) throw new Error(`${JSON.stringify(s)} said ${lines} (${spoken})`);
        tried++;
      }
    }
    expect(tried).toBeGreaterThan(50000);
  });

  it('has a recording for every timed hold', () => {
    for (const exercise of TIMED) for (const reps of [0, 12, 30]) for (const again of [1, 3]) for (const id of [null, 'sag', 'pike'] as const) for (const count of [1, 3])
      for (const line of talk(set({ exercise, timed: true, target: 30, reps, set: again, faults: id ? { [id]: count } : {}, mainFault: id }))) expect(clips[line], line).toBeDefined();
  });
  it('knows a way to get every fault wrong', () => {
    const source = readFileSync(new URL('../src/engine/exercises.ts', import.meta.url), 'utf8'), named = [...source.matchAll(/checks: .*?\(\{(.*?)\}\)/gs)].flatMap(m => [...m[1].matchAll(/(\w+): /g)].map(x => x[1]));
    expect(named.length).toBeGreaterThan(20);
    expect(named.filter(f => !Object.values(FAULTS).flat().includes(f as FaultId))).toEqual([]);
  });
});

describe('the recordings', () => {
  it('cover every line the workout can ask for', () => {
    const source = ['engine/session.ts', 'engine/cues.ts', 'engine/freeplay.ts', 'app.ts'].map(f => readFileSync(new URL(`../src/${f}`, import.meta.url), 'utf8')).join();
    const fixed = [...source.matchAll(/'((?:ready|grind|last|finish|replay|rest\.ten|(?:next|set|praise|frame|hold|free|finish)\.\w+))'/g)].map(m => m[1]);
    expect(new Set(fixed).size).toBeGreaterThan(20);
    const made = [...IDS.map(e => `intro.${e}`), 'frame.feet', 'frame.body', 'frame.arms', 'frame.left', 'frame.right', 'frame.back', 'frame.still', 'frame.nobody', 'tip.slower', 'free.name.front', 'free.name.pullup', 'free.name.bench', ...Object.values(FAULTS).flat().map(f => `cue.${f}`), ...[...NUMBERS.values()].slice(1).map(n => `count.${n}`),
      ...IDS.filter(e => !TIMED.includes(e)).map(e => `free.name.${e}`), ...[2, 3, 4].map(n => `free.got.${n}`), ...[...NUMBERS.values()].slice(1).map(n => `talk.got.${n}`)];
    expect([...fixed, ...made].filter(l => !clips[l])).toEqual([]);
  });
  it('are all there, match lines.json, and leave nothing behind', () => {
    const script = JSON.parse(readFileSync(new URL('../../voice/lines.json', import.meta.url), 'utf8')) as { lines: Record<string, string[]>; numbers: Record<string, { from: number; to: number }> };
    const wanted = Object.values(script.lines).flat().length + Object.values(script.numbers).reduce((n, t) => n + t.to - t.from + 1, 0), files = Object.values(clips).flat().map(c => c.file);
    expect(files).toHaveLength(wanted);
    for (const [line, texts] of Object.entries(script.lines)) expect(clips[line]?.map(c => c.text)).toEqual(texts);
    expect(files.filter(f => !existsSync(new URL(f, HOME)))).toEqual([]);
    expect(readdirSync(HOME).filter(f => f.endsWith('.mp3')).sort()).toEqual([...files].sort());
  });
});
