// Scores the free counter on recorded body positions. See eval/README.md.
import { readFileSync, readdirSync } from 'node:fs';
import { FreeCounter, type Tuning } from '../src/engine/free';
import { FreePlay } from '../src/engine/freeplay';
import type { Frame } from '../src/engine/geometry';
import { known, watched, type Looks } from './coached';

export interface Clip { id: string; action: string; count: number; frames: Frame[] }
/** RepCount spells some exercises two ways. */
const NAMES: Record<string, string> = { benchpressing: 'bench press', frontraise: 'front raise', jumpjack: 'jumping jack', jumpjacks: 'jumping jack', pommelhorse: 'pommel horse', pullup: 'pull-up', pullups: 'pull-up', pushup: 'push-up', pushups: 'push-up', situp: 'sit-up', squant: 'squat' };
/** Each clip is a .json with its details and a .bin of 32-bit numbers: per frame, the time, 33 world points (x, y, z, visibility) and 33 image points (x, y, z). */
export function clip(folder: string, id: string): Clip {
  const info = JSON.parse(readFileSync(`${folder}/${id}.json`, 'utf8')) as { action: string; count: number; size?: [number, number] }, raw = readFileSync(`${folder}/${id}.bin`), n = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4), size = 1 + 33 * 7, frames: Frame[] = [];
  for (let i = 0; i + size <= n.length; i += size) {
    if (Number.isNaN(n[i + 1])) continue; // nobody in view
    frames.push({ t: n[i], ...(info.size && { size: info.size }), world: Array.from({ length: 33 }, (_, k) => ({ x: n[i + 1 + k * 4], y: n[i + 2 + k * 4], z: n[i + 3 + k * 4], visibility: n[i + 4 + k * 4] })), image: Array.from({ length: 33 }, (_, k) => ({ x: n[i + 133 + k * 3], y: n[i + 134 + k * 3], z: n[i + 135 + k * 3], visibility: n[i + 4 + k * 4] })) });
  }
  return { id, action: NAMES[info.action.replace(/_/g, '')] ?? info.action.replace(/_/g, ' '), count: info.count, frames };
}
export const names = (folder: string) => readdirSync(folder).filter(f => f.endsWith('.json')).sort().map(f => f.replace('.json', ''));
export const clips = (folder: string) => names(folder).map(id => clip(folder, id));
export function count(clip: Clip, tuning?: Tuning, eyes: Looks = known(clip)): number {
  const c = new FreeCounter(tuning);
  for (const f of watched(clip.frames, eyes)) c.update(f);
  return c.count + c.maybe; // what the screen would show
}
/** What free mode calls the movement it counted most of. Null when it counted nothing. */
export function named(clip: Clip): string | null {
  const p = new FreePlay(); for (const f of watched(clip.frames, known(clip))) p.tick(f.t, f);
  return [...p.sets].sort((a, b) => b.reps.length - a.reps.length)[0]?.name ?? null;
}
/** How often that name is right, of the sets it counted. `Your movement` means it wasn't sure enough to say. */
export function scoreNames(list: Clip[]) {
  const KNOWN = ['bench press', 'front raise', 'jumping jack', 'pull-up', 'push-up', 'sit-up', 'squat'], rows = list.filter(c => c.count > 2 && KNOWN.includes(c.action)).map(c => ({ action: c.action, name: named(c)?.toLowerCase() })).filter(r => r.name);
  const of = (r: typeof rows) => ({ clips: r.length, right: r.filter(x => x.name === x.action).length / r.length, unsure: r.filter(x => x.name === 'your movement').length / r.length });
  return { all: of(rows), by: Object.fromEntries(KNOWN.filter(a => rows.some(r => r.action === a)).map(a => [a, of(rows.filter(r => r.action === a))])) };
}
export function score(list: Clip[], tuning?: Tuning) {
  const rows = list.filter(c => c.count > 0).map(c => ({ id: c.id, action: c.action, want: c.count, got: count(c, tuning) }));
  const of = (r: typeof rows) => ({ clips: r.length, exact: r.filter(x => x.got === x.want).length / r.length, offByOne: r.filter(x => Math.abs(x.got - x.want) <= 1).length / r.length, error: r.reduce((s, x) => s + Math.abs(x.got - x.want) / x.want, 0) / r.length });
  return { all: of(rows), by: Object.fromEntries([...new Set(rows.map(r => r.action))].sort().map(a => [a, of(rows.filter(r => r.action === a))])), rows };
}
