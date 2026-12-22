import type { Frame } from '../src/engine/geometry';
import clip from './fixtures/squat-45deg.json';

/** Eight real squats, as the tracker saw them. */
export function* squatClip(): Generator<Frame> {
  for (const [t, ...n] of clip.frames) yield { t, world: Array.from({ length: 33 }, (_, i) => ({ x: n[i * 6], y: n[i * 6 + 1], z: n[i * 6 + 2], visibility: n[i * 6 + 3] })), image: Array.from({ length: 33 }, (_, i) => ({ x: n[i * 6 + 4], y: n[i * 6 + 5], z: 0, visibility: n[i * 6 + 3] })) };
}
