// Looks after the light. In a dark room a webcam turns itself up, which fills the picture with grain, and grain is what makes the
// tracker lose people. Taking it out helps far more than a brighter picture does. In good light the picture isn't touched.

export interface Pixels { data: Uint8ClampedArray; width: number; height: number }
/** What's wrong with the light: too little of it, a window or lamp behind you, or something in front of the camera. */
export type Wrong = 'dark' | 'behind' | 'covered';
/** What it found out about the light. */
export interface Reading { grain: number; bright: number; cleaning: boolean; wrong: Wrong | null }

export const LIGHT = {
  grainy: 3.2, fine: 2.2, // grain, in shades of 255, that starts the cleaning and that ends it
  still: 1.25, moving: 2.6, // how much a square changes, against grain alone: up to the first it's still, from the second on it moves
  least: 0.2, // how much of a new picture goes into a square that's still
  jump: 9, // a change of the whole picture, in shades, that means somebody touched the light
  dim: 30, // a picture darker than this needs more light, however clean it is
  every: 1000, // milliseconds between looks while the light is good
};
const CELL = 4, LONG = 640; // the picture is judged in squares this wide, and shrunk to this before it's cleaned
const AFRESH = 1.88, SETTLED = 1.4; // how far two grainy pictures differ, and a grainy one from a cleaned one, for each shade of grain
// Grain is everywhere, movement isn't, so grain is measured in the calmest twentieth of the picture. Over 15 videos with light and grain
// added to them, those squares changed by this share of what the usual square did when nothing moved.
const CALM = 0.05, SHARE = 0.6;
const luma = (r: number, g: number, b: number) => 0.3 * r + 0.59 * g + 0.11 * b;

/** A copy that can be sent out of the worker. */
export const reading = ({ grain, bright, cleaning, wrong }: Reading): Reading => ({ grain, bright, cleaning, wrong });

export class Light implements Reading {
  /** How grainy the picture is, in shades of 255. */
  grain = 0;
  /** How bright, from 0 to 255. */
  bright = 128;
  cleaning = false;
  wrong: Wrong | null = null;
  private old: Float32Array | null = null; private w = 0; private h = 0; private change = new Float32Array(0); private smooth = new Float32Array(0); private pictures = 0;

  /** Takes the grain out of the picture, in place, if it needs that. Call it with pictures that follow each other. Says whether it could
   *  compare this one with the last. */
  clean(p: Pixels): boolean {
    const { data, width: w, height: h } = p, across = Math.floor(w / CELL), down = Math.floor(h / CELL);
    if (w !== this.w || h !== this.h || !this.old) { this.w = w; this.h = h; this.old = new Float32Array(w * h * 3); this.change = new Float32Array(across * down); this.smooth = new Float32Array(across * down); this.pictures = 0; this.cleaning = false; }
    const was = this.bright; this.judge(data, w, h);
    if (!this.pictures++ || Math.abs(this.bright - was) > LIGHT.jump) { this.keep(data); this.pictures = 1; return false; }
    const usual = this.compare(data, across, down), grain = usual / (this.cleaning ? SETTLED : AFRESH);
    this.grain += (grain - this.grain) * (this.pictures === 2 ? 1 : 0.2);
    const cleaned = this.cleaning; this.cleaning = this.grain > (cleaned ? LIGHT.fine : LIGHT.grainy);
    if (this.wrong === null && this.cleaning) this.wrong = 'dark'; // the camera made up for the missing light
    if (this.cleaning) this.settle(data, across, down, Math.max(1, cleaned ? usual : (usual * SETTLED) / AFRESH)); else this.keep(data);
    return true;
  }
  /** The next picture doesn't follow the last one. */
  skip() { this.pictures = 0; }

  private keep(data: Uint8ClampedArray) { const old = this.old!; for (let i = 0, j = 0; i < data.length; i += 4, j += 3) { old[j] = data[i]; old[j + 1] = data[i + 1]; old[j + 2] = data[i + 2]; } }

  /** Brightness, and what's wrong with it. One pixel in seven is plenty. */
  private judge(data: Uint8ClampedArray, w: number, h: number) {
    let sum = 0, n = 0, low = 0, high = 0; for (let i = 0; i < w * h * 4; i += 28) { const v = luma(data[i], data[i + 1], data[i + 2]); sum += v; n++; if (v < 45) low++; if (v > 225) high++; }
    this.bright = sum / n;
    this.wrong = this.bright < 8 ? 'covered' : high > 0.2 * n && low > 0.15 * n ? 'behind' : this.bright < LIGHT.dim ? 'dark' : null;
  }

  /** How far each square is from the last picture. Gives back how much of that is grain. */
  private compare(data: Uint8ClampedArray, across: number, down: number): number {
    const { old, w, change } = this, counts = new Uint32Array(512);
    for (let cy = 0, c = 0; cy < down; cy++) for (let cx = 0; cx < across; cx++, c++) {
      let sum = 0;
      for (let y = cy * CELL; y < (cy + 1) * CELL; y++) for (let x = cx * CELL, i = (y * w + x) * 4, j = (y * w + x) * 3; x < (cx + 1) * CELL; x++, i += 4, j += 3) {
        const r = Math.abs(data[i] - old![j]), g = Math.abs(data[i + 1] - old![j + 1]), b = Math.abs(data[i + 2] - old![j + 2]); sum += r > g ? (r > b ? r : b) : g > b ? g : b;
      }
      change[c] = sum / (CELL * CELL); counts[Math.min(511, (change[c] * 4) | 0)]++;
    }
    let left = change.length * CALM, i = 0; while (i < 511 && (left -= counts[i]) > 0) i++;
    return (i + 0.5) / 4 / SHARE;
  }

  /** Still squares take in a little of the new picture, so their grain averages out. Moving ones take all of it, so nothing smears. */
  private settle(data: Uint8ClampedArray, across: number, down: number, usual: number) {
    const { old, w, h, change, smooth } = this, slope = 1 / (LIGHT.moving - LIGHT.still);
    for (let cy = 0, c = 0; cy < down; cy++) for (let cx = 0; cx < across; cx++, c++) { let sum = 0, n = 0; for (let y = Math.max(0, cy - 1); y <= Math.min(down - 1, cy + 1); y++) for (let x = Math.max(0, cx - 1); x <= Math.min(across - 1, cx + 1); x++) { sum += change[y * across + x]; n++; } smooth[c] = sum / n; }
    for (let y = 0; y < h; y++) {
      const row = Math.min(down - 1, (y / CELL) | 0) * across;
      for (let x = 0, i = y * w * 4, j = y * w * 3; x < w; x++, i += 4, j += 3) {
        const moved = (smooth[row + Math.min(across - 1, (x / CELL) | 0)] / usual - LIGHT.still) * slope, k = moved > 1 ? 1 : moved > LIGHT.least ? moved : LIGHT.least;
        data[i] = old![j] += (data[i] - old![j]) * k; data[i + 1] = old![j + 1] += (data[i + 1] - old![j + 1]) * k; data[i + 2] = old![j + 2] += (data[i + 2] - old![j + 2]) * k;
      }
    }
  }
}

type Picture = ImageBitmap | HTMLCanvasElement | OffscreenCanvas;
/** Stands between the camera and the tracker: hands on the picture as it is in good light, and a cleaned one in the dark. */
export class Lens {
  readonly light = new Light();
  private ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null = null; private due = -Infinity;
  /** What the tracker got to see instead of the last picture, if that needed cleaning. */
  get cleaned() { return this.light.cleaning ? this.ctx!.canvas : null; }
  through(shot: Picture, at: number): Picture {
    const { light } = this; if (!light.cleaning && at < this.due) return shot;
    const shrink = Math.min(1, LONG / Math.max(shot.width, shot.height)), w = Math.round(shot.width * shrink), h = Math.round(shot.height * shrink);
    this.ctx ??= (typeof document === 'undefined' ? new OffscreenCanvas(w, h) : document.createElement('canvas')).getContext('2d', { willReadFrequently: true }) as CanvasRenderingContext2D;
    const { ctx } = this, { canvas } = ctx; if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    ctx.drawImage(shot, 0, 0, w, h); const p = ctx.getImageData(0, 0, w, h), compared = light.clean(p);
    if (light.cleaning) { ctx.putImageData(p, 0, 0); return canvas; }
    if (compared) { this.due = at + LIGHT.every; light.skip(); } // grain shows between two pictures in a row, so while the light is good it takes two and then waits
    return shot;
  }
}
