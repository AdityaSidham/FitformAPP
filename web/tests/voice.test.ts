import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { EXERCISES, type ExerciseId, type FaultId } from '../src/engine/exercises';
import type { SetSummary } from '../src/engine/session';
import { talk } from '../src/engine/talk';

const HOME = new URL('../public/voice/', import.meta.url);
const { clips } = JSON.parse(readFileSync(new URL('manifest.json', HOME), 'utf8')) as { clips: Record<string, { file: string; text: string }[]> };
const FAULTS: Record<ExerciseId, FaultId[]> = { squat: ['shallow', 'knees', 'lean', 'dive'], press: ['lockout', 'arch'], curl: ['short', 'swing', 'elbows'] };
const RANGE = ['shallow', 'lockout', 'short'];
const set = (o: Partial<SetSummary> = {}): SetSummary => ({
  exercise: 'squat', name: 'Squat', set: 1, sets: 3, target: 8, reps: 8, notCounted: 0, range: 88, fullRange: 100, lowerSeconds: 1.4, liftSeconds: 1.1, slowdown: 12, faults: {}, mainFault: null, ...o,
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
    expect(say(set({ slowdown: 80 }))).toContain('that was a hard set');
  });

  it('has a recording for every possible set, and every number in it is true', () => {
    const words = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(' ');
    let tried = 0;
    for (const exercise of Object.keys(EXERCISES) as ExerciseId[]) for (const id of [null, ...FAULTS[exercise]]) for (let reps = 0; reps <= 20; reps++) for (let n = 2; n <= 20; n++) {
      if (id && !RANGE.includes(id) && n > reps) continue;
      for (const before of [undefined, ...FAULTS[exercise]]) for (const last of [1, 3]) {
        const s = set({ exercise, reps, target: 12, set: last, faults: id ? { [id]: n } : {}, mainFault: id }), previous = before && set({ exercise, faults: { [before]: 5 }, mainFault: before });
        const lines = talk(s, previous), spoken = lines.flatMap(l => (/\.(\d+)$/.test(l) ? (clips[l]?.[0].text.toLowerCase().match(/[a-z]+/g) ?? []).filter(w => words.includes(w)).map(w => words.indexOf(w)) : []));
        const missing = lines.filter(l => !clips[l]);
        if (missing.length || !spoken.every(v => v === reps || v === n)) throw new Error(`${JSON.stringify(s)} said ${lines} (${spoken})`);
        tried++;
      }
    }
    expect(tried).toBeGreaterThan(5000);
  });
});

describe('the recordings', () => {
  it('cover every line the workout can ask for', () => {
    const source = ['session.ts', 'cues.ts'].map(f => readFileSync(new URL(`../src/engine/${f}`, import.meta.url), 'utf8')).join();
    const fixed = [...source.matchAll(/'((?:ready|grind|last|finish|rest\.ten|next\.\w+|set\.\w+|praise\.\w+|frame\.\w+))'/g)].map(m => m[1]);
    expect(fixed.length).toBeGreaterThan(9);
    const made = [...(Object.keys(EXERCISES).map(e => `intro.${e}`)), 'frame.feet', 'frame.arms', ...Object.values(FAULTS).flat().map(f => `cue.${f}`), ...Array.from({ length: 20 }, (_, i) => `count.${i + 1}`)];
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
