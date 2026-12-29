// The ring over the camera picture. First it shows where to stand, then it closes around you and fills up as the coach gets sure of you.

/** A ring, by its middle and its half sizes, in the window's pixels. Its short sides are half circles. */
export interface Spot { x: number; y: number; rx: number; ry: number }
export interface Box { l: number; t: number; r: number; b: number }
const GAP = 14; // pixels it keeps free around it
const SLIM = 0.36, FULL = 0.5; // how wide it is for its length, at least and at most
const MOST = 0.8; // share of the picture's height, so there's room left for raised arms
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v)), meet = (a: Box, b: Box) => a.l < b.r && a.r > b.l && a.t < b.b && a.b > b.t;

/** The smallest box round all of these. */
export const union = (l: Box[]): Box | null => (l.length ? { l: Math.min(...l.map(b => b.l)), t: Math.min(...l.map(b => b.t)), r: Math.max(...l.map(b => b.r)), b: Math.max(...l.map(b => b.b)) } : null);

/** Where the whole of a picture ends up in a box, for `object-fit: contain` and an `object-position` in percent. `shape` is its width for a height of 1. */
export function contain(wide: number, high: number, shape: number, px: number, py: number): Box {
  const w = Math.min(wide, high * shape), h = w / shape, l = ((wide - w) * px) / 100, t = ((high - h) * py) / 100;
  return { l, t, r: l + w, b: t + h };
}

/** How far to the right a picture goes in a window that's wider than it, from 0 to 1, when a panel starts at `edge`. You're in the middle of your picture, and need about a third of its height to yourself. */
export function sideways(wide: number, high: number, shape: number, edge: number): number {
  const w = Math.min(wide, high * shape), left = wide - w; return left < 1 ? 1 : clamp((edge - 0.17 * high - w / 2) / left, 0, 1);
}

/** Where to stand, or to lie, before anybody is there: the biggest place in the picture that nothing covers. It's low, because your feet are. */
export function place(pic: Box, covers: Box[], floor: boolean): Spot {
  const room = { l: pic.l + GAP, t: pic.t + GAP, r: pic.r - GAP, b: pic.b - GAP }, cut = covers.map(c => ({ l: c.l - GAP, t: c.t - GAP, r: c.r + GAP, b: c.b + GAP })).filter(c => meet(c, room)), middle = (pic.l + pic.r) / 2, high = pic.b - pic.t;
  let best: Spot | null = null, most = 0;
  for (const l of [room.l, ...cut.map(c => c.r)]) for (const r of [room.r, ...cut.map(c => c.l)]) for (const t of [room.t, ...cut.map(c => c.b)]) for (const b of [room.b, ...cut.map(c => c.t)]) {
    if (l < room.l || r > room.r || t < room.t || b > room.b || r - l < 60 || b - t < 60 || cut.some(c => meet(c, { l, t, r, b }))) continue;
    const along = floor ? r - l : Math.min(b - t, high * MOST), across = floor ? b - t : r - l, long = Math.min(along, across / SLIM) / 2, short = Math.min(across / 2, long * FULL), rx = floor ? long : short, ry = floor ? short : long;
    const x = clamp(middle, l + rx, r - rx), worth = long * (1 - (0.4 * Math.abs(x - middle)) / (pic.r - pic.l) - (0.4 * (pic.b - b)) / high);
    if (worth > most) { most = worth; best = { x, y: b - ry, rx, ry }; }
  }
  return best ?? (covers.length ? place(pic, [], floor) : { x: middle, y: (pic.t + pic.b) / 2, rx: high * 0.2, ry: high * 0.4 });
}

/** Where somebody stands: the spot between their feet in the window's pixels, and how many pixels a metre is there. */
export interface Stand { x: number; y: number; size: number }
/** The biggest somebody can stand in the window with nothing covering them, up to the size they have, and as near to where they are as that goes. Their parts are in metres from between their feet, to the right and up. */
export function fitting(win: Box, covers: Box[], parts: Box[], at: Stand): Stand | null {
  const cut = covers.map(c => ({ l: c.l + 0.01, t: c.t + 0.01, r: c.r - 0.01, b: c.b - 0.01 })), all = { l: win.l - 0.01, t: win.t - 0.01, r: win.r + 0.01, b: win.b + 0.01 };
  for (let size = at.size; size > at.size * 0.3; size *= 0.97) {
    const body = parts.map(p => ({ l: p.l * size, t: -p.t * size, r: p.r * size, b: -p.b * size }));
    const clear = (x: number, y: number) => body.every(p => { const b = { l: x + p.l, t: y + p.t, r: x + p.r, b: y + p.b }; return b.l >= all.l && b.r <= all.r && b.t >= all.t && b.b <= all.b && !cut.some(c => meet(c, b)); });
    // The nearest place always has them where they are, or right up against something.
    const xs = [at.x, ...body.flatMap(p => [win.l - p.l, win.r - p.r, ...covers.flatMap(c => [c.l - p.r, c.r - p.l])])], ys = [at.y, ...body.flatMap(p => [win.t - p.t, win.b - p.b, ...covers.flatMap(c => [c.t - p.b, c.b - p.t])])];
    let best: Stand | null = null, least = Infinity; for (const x of xs) for (const y of ys) { const far = Math.hypot(x - at.x, y - at.y); if (far < least && clear(x, y)) { least = far; best = { x, y, size }; } }
    if (best) return best;
  }
  return null;
}

/** Whether the small picture covers you or your ring. Once it has made way, it stays away until there's real room again, so it doesn't flicker while you shift about. */
export function covered(small: Box, { x, y, rx, ry }: Spot, away: boolean): boolean {
  const gap = away ? 3 * GAP : GAP / 2; return meet(small, { l: x - rx - gap, t: y - ry - gap, r: x + rx + gap, b: y + ry + gap });
}

const SEEN = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32], mid = (a: P, b: P) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }), past = (a: P, b: P, k: number) => ({ x: b.x + (b.x - a.x) * k, y: b.y + (b.y - a.y) * k });
type P = { x: number; y: number };
/** The parts of you that are in view, in the picture's pixels. The tracker has no point for the top of your head, so that comes from your ears, or from your back when your face doesn't show. */
export function points({ image, world }: { image: P[]; world: { visibility: number }[] }): P[] {
  const sees = (...at: number[]) => at.every(i => world[i].visibility > 0.5), parts = SEEN.filter(i => sees(i)).map(i => image[i]); if (!sees(11, 12)) return parts;
  const neck = mid(image[11], image[12]), ears = sees(7) && sees(8) ? mid(image[7], image[8]) : sees(7) ? image[7] : sees(8) ? image[8] : null;
  if (ears) parts.push(past(neck, ears, 0.55)); else if (sees(23, 24)) parts.push(past(mid(image[23], image[24]), neck, 0.63));
  return parts;
}

/** Around you: every part of you that's in view, with some room. Null when that's too little to go by. */
export function around(parts: { x: number; y: number }[], pic: Box): Spot | null {
  if (parts.length < 4) return null;
  const xs = parts.map(p => p.x), ys = parts.map(p => p.y), [l, r, t, b] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)], [x, y] = [(l + r) / 2, (t + b) / 2], more = Math.max(r - l, b - t) * 0.075 + 6;
  let rx = (r - l) / 2 + more, ry = (b - t) / 2 + more;
  for (let i = 0; i < 20; i++) { // its ends are round, so somebody with their feet wide needs a bigger one
    rx = Math.max(rx, ry * SLIM); ry = Math.max(ry, rx * SLIM); const end = Math.min(rx, ry);
    if (parts.every(p => Math.hypot(Math.max(0, Math.abs(p.x - x) - rx + end), Math.max(0, Math.abs(p.y - y) - ry + end)) < end - more * 0.4)) break;
    rx *= 1.04; ry *= 1.04;
  }
  const [a, c, d, e] = [clamp(x - rx, pic.l + 4, pic.r - 4), clamp(x + rx, pic.l + 4, pic.r - 4), clamp(y - ry, pic.t + 4, pic.b - 4), clamp(y + ry, pic.t + 4, pic.b - 4)];
  return Math.min(c - a, e - d) < 48 ? null : { x: (a + c) / 2, y: (d + e) / 2, rx: (c - a) / 2, ry: (e - d) / 2 };
}

/** Its line, from the top and clockwise, so it fills like a clock. */
export function outline({ x, y, rx, ry }: Spot): string {
  const r = Math.min(rx, ry), n = (v: number) => String(Math.round(v * 10) / 10), arc = (to: number, at: number) => `A${n(r)} ${n(r)} 0 0 1 ${n(to)} ${n(at)}`, [l, e, t, b] = [x - rx, x + rx, y - ry, y + ry];
  return rx > ry ? `M${n(x)} ${n(t)}H${n(e - r)}${arc(e - r, b)}H${n(l + r)}${arc(l + r, t)}H${n(x)}Z` : `M${n(x)} ${n(t)}${arc(e, t + r)}V${n(b - r)}${arc(l, b - r)}V${n(t + r)}${arc(x, t)}Z`;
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
  /** While there's nobody in it, it's a dashed line. */
  draw(svg: SVGSVGElement, empty: boolean) {
    const d = this.at ? outline(this.at) : ''; for (const p of svg.children) p.setAttribute('d', d);
    svg.toggleAttribute('data-empty', empty); svg.toggleAttribute('data-none', this.fill < 0.004); svg.toggleAttribute('data-full', this.fill > 0.995); svg.style.setProperty('--fill', this.fill.toFixed(3));
  }
  clear(svg: SVGSVGElement) { this.at = null; this.fill = 0; this.draw(svg, false); }
}
