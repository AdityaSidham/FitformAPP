// Turns one frame into the numbers the rep model reads. The same code makes its training data, so the two can't drift apart.
import { describe, N, scaleOf } from './features';
import type { Frame, Landmark } from './geometry';

/** Shoulder to elbow, elbow to wrist, hip to knee, knee to ankle, for the left side. The right side is one further on. */
const LIMBS = [[11, 13], [13, 15], [23, 25], [25, 27]] as const, JOINTS = [11, 13, 15, 23, 25, 27];
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));

/** How many numbers there are. */
export const LOOKS = N + LIMBS.length * 2 * 3 + 6 + JOINTS.length * 2;
/** Which number is the same thing on the other side of the body, so the model can be shown everybody mirrored too. */
export const MIRRORED: number[] = (() => {
  const m = Array.from({ length: LOOKS }, (_, i) => i), swap = (a: number, b = a + 1) => { m[a] = b; m[b] = a; };
  for (let i = 0; i < 12; i += 2) swap(i);
  for (let i = 0; i < LIMBS.length; i++) for (let k = 0; k < 3; k++) swap(N + i * 6 + k, N + i * 6 + 3 + k);
  for (let i = 0; i < JOINTS.length; i++) swap(LOOKS - JOINTS.length * 2 + i * 2);
  return m;
})();

/** `scale` is pixels per metre at the body. */
export function look({ world: w, image: p }: Pick<Frame, 'world' | 'image'>, scale = scaleOf(p, w)): Float64Array {
  const out = new Float64Array(LOOKS), { x } = describe({ world: w, image: p }, scale);
  x.forEach((v, i) => { out[i] = clamp(v, -3, 3); });
  out[15] = out[16] = 0; out[18] = Math.abs(out[18]); out[17] = Math.abs(out[17]); // where you are in the picture, and which side you turn to, say nothing about the exercise
  let at = N;
  // How each limb lies in the picture itself, which the camera sees far better than depth: how far down it points, how far across, and how it points towards the camera.
  for (const [a, b] of LIMBS) for (const s of [0, 1]) {
    const from = p[a + s], to = p[b + s], long = scale * 0.35;
    out[at++] = clamp((to.y - from.y) / long, -2, 2); out[at++] = clamp(Math.abs(to.x - from.x) / long, 0, 2); out[at++] = clamp((w[b + s].z - w[a + s].z) / 0.35, -2, 2);
  }
  const mean = (q: Landmark[], a: number, k: 'x' | 'y' | 'z') => (q[a][k] + q[a + 1][k]) / 2, trunk = scale * 0.5;
  const dx = mean(p, 23, 'x') - mean(p, 11, 'x'), dy = mean(p, 23, 'y') - mean(p, 11, 'y');
  out[at++] = clamp(dy / trunk, -2, 2); out[at++] = clamp(Math.abs(dx) / trunk, 0, 2); // the trunk
  out[at++] = clamp((mean(p, 27, 'y') - mean(p, 23, 'y')) / scale, -2, 2); // hips over ankles
  out[at++] = clamp((mean(p, 15, 'y') - mean(p, 11, 'y')) / scale, -2, 2); // shoulders over hands
  out[at++] = clamp(Math.abs(p[11].x - p[12].x) / scale / 0.35, 0, 2); // how square you are to the camera
  out[at++] = clamp((mean(p, 11, 'y') - p[0].y) / scale / 0.3, -2, 2); // head over shoulders
  for (const j of JOINTS) for (const s of [0, 1]) out[at++] = clamp(w[j + s].visibility, 0, 1);
  return out;
}

/** Reads a whole recording frame by frame, holding the scale steady so that it doesn't add movement of its own. */
export class Looker {
  private scale = 0; private last = 0;
  read(f: Frame): Float64Array {
    const now = scaleOf(f.image, f.world), dt = f.t - this.last; this.last = f.t;
    this.scale = this.scale && dt < 1.5 ? this.scale + (now - this.scale) * (1 - Math.exp(-dt * 0.8)) : now;
    return look(f, this.scale);
  }
}
