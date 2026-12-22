import { describe, expect, it } from 'vitest';
import { Clean } from '../src/engine/clean';
import { ALL } from '../src/engine/exercises';
import { film, perform, pose, shoot, still, type P } from '../src/engine/figure';
import { FreeCounter, type Learned } from '../src/engine/free';
import type { Frame } from '../src/engine/geometry';
import { recognise } from '../src/engine/recognise';

function learn(at: (t: number, cam: { yaw: number; width: number; height: number; noise: () => number }) => Frame | null, yaw: number): Learned | null {
  const counter = new FreeCounter(), clean = new Clean();
  let s = 7;
  const noise = () => { s = (s * 48271) % 2147483647; return (s / 2147483647 - 0.5) * 0.02; };
  for (let t = 0; t < 16; t += 0.04) { const f = at(t, { yaw, width: 640, height: 720, noise }); if (!f) break; if (counter.update(clean.apply(f)).some(e => e.type === 'learned')) return counter.learned; }
  return null;
}
const reps = () => Array.from({ length: 6 }, () => ({ peak: undefined as unknown as number, down: 1.1, up: 1 }));

describe('naming a movement', () => {
  it.each(ALL.filter(e => !e.timed).flatMap(e => [0, 35, 80].map(yaw => [e.id, yaw] as const)))('knows a %s seen from %i degrees', (id, yaw) => {
    const learned = learn((t, cam) => { const m = perform(id, reps(), t); return m && film(t, m, cam); }, yaw);
    expect(learned && recognise(learned)).toBe(id);
  });

  // Movements that look like something it knows, but aren't.
  const stand = pose(still('raise')), wave = (t: number) => (1 - Math.cos((t * Math.PI * 2) / 2.2)) / 2;
  const move = (change: (p: P, i: number, k: number) => P) => (t: number, cam: Parameters<typeof shoot>[2]) => shoot(t, stand.map((p, i) => change([...p] as P, i, wave(t))), cam);
  const HANDS = [15, 16, 17, 18, 19, 20, 21, 22];
  it.each([
    ['raising both arms to the front', move((p, i, k) => { const j = i % 2 ? 11 : 12; if (![13, 14, ...HANDS].includes(i)) return p; const a = k * 1.5, y = p[1] - stand[j][1], z = p[2] - stand[j][2]; return [p[0], stand[j][1] + y * Math.cos(a) + z * Math.sin(a), stand[j][2] - y * Math.sin(a) + z * Math.cos(a)]; })],
    ['heel raises', move((p, i, k) => (i >= 31 ? p : [p[0], p[1] + 0.09 * k, p[2] + 0.02 * k]))],
    ['bending to one side', move((p, i, k) => { if (i > 22) return p; const y0 = stand[23][1], a = k * 0.6, x = p[0], y = p[1] - y0; return [x * Math.cos(a) + y * Math.sin(a), y0 + y * Math.cos(a) - x * Math.sin(a), p[2]]; })],
  ])('gives no name to %s', (_, at) => {
    for (const yaw of [0, 35]) { const learned = learn(at, yaw); if (learned) expect(recognise(learned)).toBeNull(); }
  });
});
