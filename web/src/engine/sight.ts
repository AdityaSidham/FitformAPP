// What the camera can really see of you. The tracker always answers, even for legs far below the edge of the picture.
import { clamp01, type Frame } from './geometry';

const EDGE = 0.01; // share of the picture: a point this close to the edge doesn't count as inside
const LEGS = [[25, 27], [26, 28]] as const, UPPER = [[11, 13], [12, 14]] as const;
const GONE = 0.5, BACK = 0.4; // seconds out of view before it counts as gone, and in view before it's back

/** How well a point is seen: what the tracker says, and nothing at all when it's outside the picture. */
export function seen(f: Frame, i: number): number {
  const p = f.image[i], [w, h] = f.size ?? [0, 0];
  return f.size && (p.x < w * EDGE || p.x > w * (1 - EDGE) || p.y < h * EDGE || p.y > h * (1 - EDGE)) ? 0 : clamp01(f.world[i].visibility);
}

/** Follows whether your legs are in view. One leg is enough: from the side it hides the other. */
export class Sight {
  legs = true; private since: number | null = null;
  update(f: Frame): boolean {
    const least = this.legs ? 0.35 : 0.55, now = LEGS.some(leg => leg.every(i => seen(f, i) > least)) || !UPPER.some(arm => arm.every(i => seen(f, i) > 0.5)); // hidden altogether is another matter
    if (now === this.legs) { this.since = null; return this.legs; }
    this.since ??= f.t;
    if (f.t - this.since >= (this.legs ? GONE : BACK)) { this.legs = now; this.since = null; }
    return this.legs;
  }
}
