// One Euro filter (Casiez et al., 2012): steady when you hold still, quick when you move.
import type { Frame, Landmark } from './geometry';

class OneEuro {
  private x?: number; private dx = 0; private t = 0;
  constructor(private minCutoff: number, private beta: number) {}
  next(x: number, t: number): number {
    if (this.x === undefined) { this.x = x; this.t = t; return x; }
    const dt = Math.max(1e-3, t - this.t);
    this.t = t;
    const mix = (cutoff: number) => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));
    this.dx += mix(1) * ((x - this.x) / dt - this.dx);
    this.x += mix(this.minCutoff + this.beta * Math.abs(this.dx)) * (x - this.x);
    return this.x;
  }
}

/** Smooths the world landmarks. The picture overlay stays raw so it sticks to the body. */
export class PoseFilter {
  private f: OneEuro[] = [];
  private last = -Infinity;
  apply(frame: Frame): Frame {
    if (frame.t - this.last > 0.5) this.f = []; // tracking dropped out, so start fresh
    this.last = frame.t;
    const world: Landmark[] = frame.world.map((p, i) => {
      const at = (k: number, v: number) => (this.f[i * 3 + k] ??= new OneEuro(1.7, 6)).next(v, frame.t);
      return { x: at(0, p.x), y: at(1, p.y), z: at(2, p.z), visibility: p.visibility };
    });
    return { ...frame, world };
  }
}
