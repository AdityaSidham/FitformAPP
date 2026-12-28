// The ring in the camera picture. First it shows where to stand, then it closes around you and fills up as the coach gets sure of you.
import type { Frame } from '../engine/geometry';

/** An ellipse, in the camera's own picture. That one isn't mirrored yet. */
export interface Spot { x: number; y: number; rx: number; ry: number }
const BODY = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32];
const EDGE = 0.03; // share of the picture that stays free around it
const TALL = 0.58, WIDE = 2.2; // the shape for somebody standing, and for somebody on the floor
const ROOM = 1.12, SLIM = 0.4; // how far outside you it runs, and how narrow it can get
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

/** Where to stand, or to lie, before anybody is there: a whole body fits in it. The words are on the left of a wide picture, so there it's further right. */
export function place(w: number, h: number, floor: boolean): Spot {
  const gap = EDGE * Math.min(w, h), rx = Math.min(w / 2 - gap, floor ? h * 0.6 : (h / 2 - gap) * TALL), ry = floor ? rx / WIDE : h / 2 - gap;
  return { x: clamp(w > h ? w * 0.42 : w / 2, gap + rx, w - gap - rx), y: floor ? Math.min(h * 0.66, h - gap - ry) : h / 2, rx, ry };
}
/** Around the parts of you that are in view. Null when that's too little to go by. */
export function around(f: Frame): Spot | null {
  const [w, h] = f.size!, gap = EDGE * Math.min(w, h), p = BODY.filter(i => f.world[i].visibility > 0.5).map(i => f.image[i]); if (p.length < 4) return null;
  const xs = p.map(q => q.x), ys = p.map(q => q.y), x = (Math.min(...xs) + Math.max(...xs)) / 2, y = (Math.min(...ys) + Math.max(...ys)) / 2, a = Math.max(1, ...xs.map(v => v - x)), b = Math.max(1, ...ys.map(v => v - y));
  const all = Math.max(...p.map(q => Math.hypot((q.x - x) / a, (q.y - y) / b))) * ROOM, rx = Math.max(a * all, b * all * SLIM), ry = Math.max(b * all, a * all * SLIM);
  const [l, r, t, u] = [clamp(x - rx, gap, w - gap), clamp(x + rx, gap, w - gap), clamp(y - ry, gap, h - gap), clamp(y + ry, gap, h - gap)];
  return Math.min(r - l, u - t) < h * 0.1 ? null : { x: (l + r) / 2, y: (t + u) / 2, rx: (r - l) / 2, ry: (u - t) / 2 };
}
/** How full it is: how sure the coach is of you, with a gap for every part that's missing. It only closes when you can start. */
export const filled = (sure: number, ticked: number, of: number, started: boolean) => (started ? 1 : 0.9 * sure * (of ? ticked / of : 1));

const GLIDE = 7, FILL = 3, EMPTY = 2; // how fast it moves, and how much it fills and empties in a second
export class Halo {
  at: Spot | null = null; fill = 0;
  /** `quick` is for people who asked for less movement. */
  move(to: Spot, fill: number, dt: number, quick = false) {
    if (!this.at || quick) { this.at = { ...to }; this.fill = fill; return; }
    const k = 1 - Math.exp(-GLIDE * dt), { at } = this; for (const key of ['x', 'y', 'rx', 'ry'] as const) at[key] += (to[key] - at[key]) * k;
    this.fill += clamp(fill - this.fill, -EMPTY * dt, FILL * dt);
  }
  clear() { this.at = null; this.fill = 0; }
  /** Draws it over a mirrored picture. While there's nobody in it, it's a dashed line. */
  draw(ctx: CanvasRenderingContext2D, empty: boolean) {
    const s = this.at; if (!s) return; const { width: w, height: h } = ctx.canvas, line = Math.max(3, Math.min(w, h) * 0.011), top = -Math.PI / 2;
    const arc = (k: number, width: number, colour: string) => { ctx.lineWidth = width; ctx.strokeStyle = colour; ctx.beginPath(); ctx.ellipse(w - s.x, s.y, s.rx, s.ry, 0, top, top + 2 * Math.PI * k); ctx.stroke(); };
    ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.lineCap = 'butt'; if (empty) ctx.setLineDash([line * 5, line * 3.2]);
    arc(1, line * 1.6, 'rgb(20 25 28 / 0.42)'); arc(1, line * 0.7, 'rgb(233 237 236 / 0.75)'); ctx.setLineDash([]);
    if (this.fill > 0.004) { ctx.lineCap = 'round'; arc(this.fill, line * 2.7, 'rgb(20 25 28 / 0.5)'); arc(this.fill, line * 1.8, '#e9edec'); }
    ctx.restore();
  }
}
