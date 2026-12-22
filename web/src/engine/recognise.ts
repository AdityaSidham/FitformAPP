// Names a movement the free counter has learned, by comparing it with how the drawn lifter does each known exercise.
import { ALL, type ExerciseId } from './exercises';
import { partway, pose, shoot, type Camera, type Move } from './figure';
import { describe, N, type Vec } from './features';
import { alike, LEVELS, type Learned } from './free';

const HEIGHTS = new Set([15, 16]); // where the body is in the picture says nothing about posture
const CAMERA: Camera = { yaw: 30, width: 640, height: 720 };
interface Template { id: ExerciseId; path: Vec[]; middle: Vec; swing: Vec }
/** What tells lookalikes apart, and how much each may differ: a pull-up lifts the whole body where a press only lifts the
 *  arms, a front raise keeps the hands together where a lateral raise spreads them, and lying down isn't standing up. */
const LEAN = 12, FEET = 13, HANDS = 14, CHEST = 15;

const look = (m: Move) => describe(shoot(0, pose(m), CAMERA)).x;
let known: Template[] | null = null;
/** Every exercise at full range and at a shorter one, and starting from either end. */
function templates(): Template[] {
  return (known ??= ALL.filter(e => !e.timed).flatMap(({ id }) => [1, 0.75].flatMap(range => {
    const out = Array.from({ length: LEVELS + 1 }, (_, i) => look(partway(id, (i / LEVELS) * range))), back = [...out].reverse();
    return [[...out, ...back], [...back, ...out]].map(path => ({ id, path, middle: average(path), swing: swings(path) }));
  })));
}
function average(path: Vec[]): Vec { const m = new Float64Array(N); for (const p of path) for (let i = 0; i < N; i++) m[i] += p[i] / path.length; return m; }

function swings(path: Vec[]): Vec { return new Float64Array(N).map((_, i) => Math.max(...path.map(p => p[i])) - Math.min(...path.map(p => p[i]))); }

export interface Guess { id: ExerciseId; score: number; /** How far ahead of the next best exercise it is. */ clear: number }
/** The closest known exercises, best first. */
export function rank({ path, weight }: Pick<Learned, 'path' | 'weight'>): Guess[] {
  const middle = average(path), swing = swings(path), sees = (i: number) => weight[i] > 0.25 * Math.max(...weight), best = new Map<ExerciseId, number>();
  for (const t of templates()) {
    if ([FEET, HANDS].some(i => t.swing[i] > 0.3 && (!sees(i) || swing[i] < 0.4 * t.swing[i]))) continue;
    if (Math.abs(swing[CHEST] - t.swing[CHEST]) > 0.55 || Math.abs(middle[LEAN] - t.middle[LEAN]) > 0.4) continue;
    let apart = 0, all = 0;
    for (let i = 0; i < N; i++) if (!HEIGHTS.has(i)) { apart += weight[i] * Math.min(1, (middle[i] - t.middle[i]) ** 2 * 4); all += weight[i]; }
    const score = alike(path, t.path, weight) - 1.1 * (apart / Math.max(1e-9, all));
    if (score > (best.get(t.id) ?? -Infinity)) best.set(t.id, score);
  }
  const list = [...best].map(([id, score]) => ({ id, score, clear: 0 })).sort((a, b) => b.score - a.score);
  return list.map((g, i) => ({ ...g, clear: g.score - (list[i + 1]?.score ?? -1) }));
}
/** The exercise this is, or null when nothing fits well enough to say so out loud. */
export function recognise(learned: Pick<Learned, 'path' | 'weight'>): ExerciseId | null {
  const [first] = rank(learned);
  return first && first.clear > 0.35 && (first.score > 0.42 || (first.score > 0.33 && first.clear > 0.5)) ? first.id : null;
}
