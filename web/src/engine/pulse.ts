// Finds reps in one number that rises as you go into a rep and falls as you come back. It looks for clear turns rather than
// fixed heights, and adjusts to how far you go, because no two people, and no two cameras, give the same range.

export const PULSE = {
  least: 0.2, // the smallest swing that can be a rep, from 0 (start position) to 1 (far end)
  share: 0.45, // of your usual swing: a turn has to be at least this clear
  recent: 3, // how many of your last reps say what's usual
  quick: 0.3, // seconds: nobody does a whole rep faster than this
  blur: 0.07, // seconds of smoothing
  ride: 0.6, // seconds without a clear view that a rep survives
  long: 12, // seconds: longer than this and you stopped in the middle
};
export type PulseTuning = typeof PULSE;
export type PulseEvent = { type: 'start'; t: number } | { type: 'turn'; t: number } | { type: 'rep'; start: number; peak: number; end: number; size: number };

const middle = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];

export class Pulse {
  /** Smoothed, 0 to 1. */
  value = NaN;
  /** True from the start of a rep until it has clearly turned back. */
  moving = false;
  private last = -Infinity; private ended = -Infinity;
  private low = { v: Infinity, t: 0 }; private high = { v: -Infinity, t: 0 };
  private turned = false;
  private sizes: number[] = [];
  constructor(private k: PulseTuning = PULSE) {}

  /** How clear a turn has to be, for this person. */
  get needs(): number { return this.sizes.length < 2 ? this.k.least : Math.max(this.k.least, this.k.share * middle(this.sizes.slice(-this.k.recent))); }

  /** `p` is null when the camera has no clear view. */
  update(t: number, p: number | null): PulseEvent[] {
    const { k } = this, out: PulseEvent[] = [];
    if (p === null) { if (t - this.last > k.ride) this.drop(); return out; }
    const dt = t - this.last;
    if (dt > k.ride) this.drop();
    this.last = t;
    const v = (this.value = Number.isNaN(this.value) ? p : this.value + (p - this.value) * (1 - Math.exp(-dt / k.blur))), { needs } = this;

    if (!this.moving) {
      if (v <= this.low.v + 0.03) this.low = { v: Math.min(v, this.low.v), t };
      if (v - this.low.v < needs) return out;
      this.moving = true; this.turned = false; this.high = { v, t };
      out.push({ type: 'start', t: this.low.t });
    }
    if (v > this.high.v) { this.high = { v, t }; this.turned = false; }
    if (t - this.low.t > k.long) { this.drop(); return out; }
    if (!this.turned && v < this.high.v - 0.3 * needs) { this.turned = true; out.push({ type: 'turn', t: this.high.t }); }
    if (v < this.high.v - needs && t - this.low.t >= k.quick && t - this.ended >= k.quick) {
      // Half in and half out: a rep's size is the average of both.
      const size = this.high.v - (this.low.v + v) / 2;
      this.sizes.push(this.high.v - this.low.v); this.ended = t;
      out.push({ type: 'rep', start: this.low.t, peak: this.high.t, end: t, size });
      this.moving = false; this.low = { v, t };
    }
    return out;
  }

  /** Starts again, but remembers how far you go. */
  forget() { this.drop(); this.last = -Infinity; }

  private drop() { this.moving = false; this.turned = false; this.low = { v: Infinity, t: this.last }; this.value = NaN; }
}
