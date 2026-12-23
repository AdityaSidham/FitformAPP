// One hand held up for two seconds means "go on". It only listens between sets, where it can't be mistaken for a rep.
import { mid, type Frame } from './geometry';
import { seen } from './sight';

const HOLD = 2, SLIP = 0.25, WAIT = 1.5; // seconds to hold, seconds it may be lost for a moment, and seconds to wait for it to come down
export class RaisedHand {
  /** 0 to 1: how much of the two seconds is done. */
  progress = 0; private t = 0; private off = 0; private armed = false; private done = 0;
  /** Your hand has to come down before it counts again. */
  reset() { this.progress = 0; this.armed = false; this.done = 0; }
  /** Long enough. Now it can come down. */
  get full() { return this.done > 0; }
  /** True once, when it's been up long enough and has come down again, so lowering it can't look like a rep. */
  update(f: Frame | null): boolean {
    if (!f) { if (!this.done) this.progress = 0; return false; }
    const dt = Math.min(0.2, Math.max(0, f.t - this.t)); this.t = f.t;
    const p = f.image, tall = Math.abs(mid(p[11], p[12]).y - mid(p[23], p[24]).y) || 1, high = ([15, 16] as const).map(i => seen(f, i) > 0.5 && p[i].y < Math.min(p[7].y, p[8].y) - 0.12 * tall), one = high[0] !== high[1], low = p[high[0] ? 16 : 15].y > mid(p[11], p[12]).y;
    if (this.done) { if ((high[0] || high[1]) && f.t - this.done < WAIT) return false; this.reset(); return true; }
    if (!high[0] && !high[1]) this.armed = true;
    if (this.armed && one && low) { this.off = 0; this.progress += dt / HOLD; } else if ((this.off += dt) > SLIP) this.progress = 0;
    if (this.progress < 1) return false;
    this.progress = 1; this.done = f.t; return false;
  }
}
