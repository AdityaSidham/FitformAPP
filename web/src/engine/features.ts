// One frame as a list of numbers that say how the body is bent, whoever it is and wherever the camera stands.
import { J, angleAt, len, mid, sub, trunkLean, type Frame, type Landmark } from './geometry';

/** Joint angles in quarter turns, and distances against your own size. Left and right sit next to each other. */
export const NAMES = ['elbowL', 'elbowR', 'armL', 'armR', 'hipL', 'hipR', 'kneeL', 'kneeR', 'handL', 'handR', 'footL', 'footR', 'lean', 'feet', 'hands', 'chest', 'seat', 'tilt', 'twist'] as const;
export type Feature = (typeof NAMES)[number];
export const N = NAMES.length;
export type Vec = Float64Array;
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));

/** Pixels per metre at the body. Works in any position, even lying towards the camera. */
export function scaleOf(image: Landmark[], w: Landmark[]): number {
  const wide = (p: Landmark[]) => { let mx = 0, my = 0, s = 0; const n = p.length - 11; for (let i = 11; i < p.length; i++) { mx += p[i].x / n; my += p[i].y / n; } for (let i = 11; i < p.length; i++) s += (p[i].x - mx) ** 2 + (p[i].y - my) ** 2; return Math.sqrt(s / n); };
  return wide(image) / Math.max(0.02, wide(w));
}

/** `scale` is pixels per metre, held steady over time so that it doesn't add movement of its own. */
export function describe({ world: w, image }: Pick<Frame, 'world' | 'image'>, scale = scaleOf(image, w)): { x: Vec; seen: Vec } {
  const x = new Float64Array(N), seen = new Float64Array(N), trunk = Math.max(0.2, len(sub(mid(w[11], w[12]), mid(w[23], w[24]))));
  const sees = (...i: number[]) => Math.min(...i.map(k => w[k].visibility));
  for (const s of [0, 1]) {
    const [sh, el, wr, hi, kn, an] = [J.shoulder[s], J.elbow[s], J.wrist[s], J.hip[s], J.knee[s], J.ankle[s]];
    const put = (i: number, value: number, ...by: number[]) => { x[i + s] = value; seen[i + s] = sees(...by); };
    put(0, angleAt(w[sh], w[el], w[wr]) / 90, sh, el, wr);
    put(2, angleAt(w[hi], w[sh], w[el]) / 90, hi, sh, el);
    put(4, angleAt(w[sh], w[hi], w[kn]) / 90, sh, hi, kn);
    put(6, angleAt(w[hi], w[kn], w[an]) / 90, hi, kn, an);
    put(8, (image[sh].y - image[wr].y) / scale / 0.75, sh, wr);
    put(10, (0.6 * (w[an].y - w[hi].y)) / trunk, hi, an);
  }
  x[12] = trunkLean(w) / 90; seen[12] = sees(11, 12, 23, 24);
  x[13] = (0.6 * len(sub(w[27], w[28]))) / trunk; seen[13] = sees(27, 28);
  x[14] = (0.6 * len(sub(w[15], w[16]))) / trunk; seen[14] = sees(15, 16);
  // How high the shoulders and hips are in the picture. In a push-up or pull-up that says more than any joint.
  x[15] = -(image[11].y + image[12].y) / 2 / scale / 0.5; seen[15] = Math.max(w[11].visibility, w[12].visibility);
  x[16] = -(image[23].y + image[24].y) / 2 / scale / 0.5; seen[16] = Math.max(w[23].visibility, w[24].visibility);
  // Bending sideways, and turning the shoulders against the hips.
  const s = sub(w[11], w[12]), h = sub(w[23], w[24]), up = sub(mid(w[11], w[12]), mid(w[23], w[24])), wide = Math.max(0.05, len(h));
  x[17] = (2 / Math.PI) * Math.asin(clamp((up.x * h.x + up.y * h.y + up.z * h.z) / (wide * trunk), -1, 1)); seen[17] = seen[12];
  const turn = Math.atan2(s.z, s.x) - Math.atan2(h.z, h.x);
  x[18] = (2 / Math.PI) * Math.atan2(Math.sin(turn), Math.cos(turn)); seen[18] = seen[12];
  return { x, seen };
}
