// The test page's movement file: the points the tracker found, what the coach made of them, and how fast everything ran.
// Never video, never sound. It stays in memory until you press Save.
import type { Frame, Landmark } from './engine/geometry';

/** One frame: the time in milliseconds, then 33 world points (x, y, z in millimetres, visibility in hundredths), then 33 picture points
 *  (x, y, z in tenths of a pixel), then how clearly each hand was seen, in hundredths. Only the time when nobody was found. Whole numbers keep the file small. */
export type Packed = number[];
export interface Run { kind: string; demo: boolean; plan: unknown; size: [number, number]; frames: Packed[]; events: ({ at: number; type: string } & Record<string, unknown>)[] }
export interface Second { at: number; drawn: number; longest: number; pixels: number; tracked: number; tracker: number; delay: number }
export interface Recording { fitform: 1; made: string; browser: string; screen: [number, number, number]; graphics: string; tracker: string; runs: Run[]; speed: Second[] }

const LONGEST = 30 * 60 * 20; // about twenty minutes of frames
const r = Math.round;
export const pack = (at: number, f: Frame | null): Packed => (f ? [r(at), ...f.world.flatMap(p => [r(p.x * 1000), r(p.y * 1000), r(p.z * 1000), r(p.visibility * 100)]), ...f.image.flatMap(p => [r(p.x * 10), r(p.y * 10), r(p.z * 10)]), ...(f.hands ?? []).map(h => r(h * 100))] : [r(at)]);
export function unpack(v: Packed): Frame | null {
  if (v.length < 2) return null;
  const world: Landmark[] = Array.from({ length: 33 }, (_, i) => ({ x: v[1 + i * 4] / 1000, y: v[2 + i * 4] / 1000, z: v[3 + i * 4] / 1000, visibility: v[4 + i * 4] / 100 }));
  return { ...(v.length > 233 && { hands: [v[232] / 100, v[233] / 100] as [number, number] }), t: v[0] / 1000, world, image: world.map((p, i) => ({ x: v[133 + i * 3] / 10, y: v[134 + i * 3] / 10, z: v[135 + i * 3] / 10, visibility: p.visibility })) };
}

export class Recorder {
  readonly runs: Run[] = []; readonly speed: Second[] = [];
  private frames = 0;
  start(kind: string, demo: boolean, plan: unknown) { this.runs.push({ kind, demo, plan, size: [0, 0], frames: [], events: [] }); }
  frame(at: number, f: Frame | null, size: [number, number]) {
    const run = this.runs[this.runs.length - 1]; if (!run || this.frames >= LONGEST) return;
    run.size = size; run.frames.push(pack(at, f)); this.frames++;
  }
  event(at: number, detail: { type: string }) { this.runs[this.runs.length - 1]?.events.push({ ...detail, at: r(at) }); }
  get seconds() { return this.runs.reduce((n, run) => n + (run.frames.length > 1 ? run.frames[run.frames.length - 1][0] - run.frames[0][0] : 0), 0) / 1000; }
  file(about: Pick<Recording, 'graphics' | 'tracker'>): Recording {
    return { fitform: 1, made: new Date().toISOString(), browser: navigator.userAgent, screen: [innerWidth, innerHeight, devicePixelRatio], ...about, runs: this.runs, speed: this.speed };
  }
}
