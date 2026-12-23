// Keeps a weight outside the body. It uses the athlete's own skin, so the bar rests on the thigh you see and not on a guess of it.
// Pure maths, so the tests can run it without a screen.
import { Matrix4, Quaternion, Vector3 } from 'three';
import { along, BONES, REST, type BoneName, type Build, type Posture } from './skeleton';

/** The parts a weight can touch. Arms are left out: they carry it. */
export type Part = 'legs' | 'trunk' | 'head';
const PART = (b: string): Part | null => (/^(thigh|shin)/.test(b) ? 'legs' : /^(hips|spine|chest|clavicle)/.test(b) ? 'trunk' : /^(neck|head)/.test(b) ? 'head' : null);

/** What the mesh file says about the body: places in the starting pose in metres, four bones and weights for each, and the triangles. */
export interface Skin { points: ArrayLike<number>; bones: ArrayLike<number>; weights: ArrayLike<number>; names: readonly string[]; faces: ArrayLike<number> }

/** Something round pushed along `way`. A bar runs along `axis` past both sides of the body. A ball is one end of a dumbbell. */
export interface Solid { at: Vector3; axis?: Vector3; size: number }

/** Beyond its own size a solid pushes a little less for every centimetre further away. It makes a bar glide past the chin instead of jumping round it. */
const SLOPE = 1.5, AROUND = 0.1, KNEE = SLOPE / Math.hypot(1, SLOPE);

export class Surface {
  /** The skin where it is now, in the same order as `part`. */
  private now: Float32Array; private rest: Float32Array; private bone: Uint8Array; private weight: Float32Array;
  private edges: Record<Part, Uint16Array>;

  constructor(build: Build, skin: Skin) {
    const of = skin.names.map(n => BONES.indexOf(n.replace('_', '.') as BoneName)), many = skin.points.length / 3, place = new Int32Array(many).fill(-1), kept: number[] = [], part: Part[] = [];
    for (let i = 0; i < many; i++) {
      const pull: Partial<Record<Part, number>> = {}; let arm = 0;
      for (let k = 0; k < 4; k++) { const w = skin.weights[i * 4 + k], p = PART(skin.names[skin.bones[i * 4 + k]]); if (p) pull[p] = (pull[p] ?? 0) + w; else arm += w; }
      const best = (Object.entries(pull) as [Part, number][]).sort((a, b) => b[1] - a[1])[0];
      if (best && arm < 0.5) { place[i] = kept.length; kept.push(i); part.push(best[0]); }
    }
    this.rest = new Float32Array(kept.flatMap(i => [0, 1, 2].map(k => skin.points[i * 3 + k])));
    this.bone = new Uint8Array(kept.flatMap(i => [0, 1, 2, 3].map(k => Math.max(0, of[skin.bones[i * 4 + k]]))));
    this.weight = new Float32Array(kept.flatMap(i => { const w = [0, 1, 2, 3].map(k => skin.weights[i * 4 + k]), all = w.reduce((a, b) => a + b, 0); return w.map(x => x / all); }));
    this.now = new Float32Array(this.rest.length);
    const seen = new Set<number>(), out: Record<Part, number[]> = { legs: [], trunk: [], head: [] };
    for (let f = 0; f < skin.faces.length; f += 3) for (let k = 0; k < 3; k++) {
      const a = place[skin.faces[f + k]], b = place[skin.faces[f + ((k + 1) % 3)]]; if (a < 0 || b < 0) continue;
      const key = Math.min(a, b) * 65536 + Math.max(a, b); if (seen.has(key)) continue;
      seen.add(key); out[part[a]].push(a, b);
    }
    this.edges = { legs: new Uint16Array(out.legs), trunk: new Uint16Array(out.trunk), head: new Uint16Array(out.head) };
    this.starting = REST[build]; this.origin = BONES.map(b => REST[build][b]);
  }
  private origin: Vector3[]; private starting: Record<BoneName, Vector3>; private w = new Vector3(); private m = BONES.map(() => new Float32Array(12)); private r = new Matrix4();

  /** Moves the skin to a posture. */
  follow({ at, turn, stretch }: Posture) {
    BONES.forEach((b, i) => {
      if (!/^(hips|spine|chest|clavicle|upperArm|neck|head|thigh|shin|foot)/.test(b)) return; // nothing kept here moves with the hands
      const e = this.r.makeRotationFromQuaternion(turn[b]).elements, d = stretch[b] === 1 ? null : along(b, this.starting), o = this.origin[i], t = at[b], m = this.m[i];
      if (d) { // longer along the limb, no thicker
        const q = stretch[b] - 1; this.w.set(e[0] * d.x + e[4] * d.y + e[8] * d.z, e[1] * d.x + e[5] * d.y + e[9] * d.z, e[2] * d.x + e[6] * d.y + e[10] * d.z).multiplyScalar(q);
        for (const [c, x] of [d.x, d.y, d.z].entries()) { e[c * 4] += this.w.x * x; e[c * 4 + 1] += this.w.y * x; e[c * 4 + 2] += this.w.z * x; }
      }
      m[0] = e[0]; m[1] = e[4]; m[2] = e[8]; m[3] = t.x - (e[0] * o.x + e[4] * o.y + e[8] * o.z);
      m[4] = e[1]; m[5] = e[5]; m[6] = e[9]; m[7] = t.y - (e[1] * o.x + e[5] * o.y + e[9] * o.z);
      m[8] = e[2]; m[9] = e[6]; m[10] = e[10]; m[11] = t.z - (e[2] * o.x + e[6] * o.y + e[10] * o.z);
    });
    const { rest, now, bone, weight } = this;
    for (let i = 0, j = 0; i < rest.length; i += 3, j += 4) {
      const x = rest[i], y = rest[i + 1], z = rest[i + 2]; let a = 0, b = 0, c = 0;
      for (let k = 0; k < 4; k++) { const w = weight[j + k]; if (w === 0) continue; const m = this.m[bone[j + k]]; a += w * (m[0] * x + m[1] * y + m[2] * z + m[3]); b += w * (m[4] * x + m[5] * y + m[6] * z + m[7]); c += w * (m[8] * x + m[9] * y + m[10] * z + m[11]); }
      now[i] = a; now[i + 1] = b; now[i + 2] = c;
    }
  }

  /** How far `solid` has to move along `way` to touch this part from outside, or 0 when it's already clear. */
  push(solid: Solid, way: Vector3, part: Part): number {
    const { now } = this, list = this.edges[part], { at, axis, size: R } = solid, far = R + AROUND;
    // For a bar, only the distance across it matters. For a ball, both do.
    const n = axis ? axis.clone().cross(way).normalize() : new Vector3(-way.z, 0, way.x), u = axis ? null : (n.lengthSq() < 1e-6 ? n.set(1, 0, 0) : n.normalize(), way.clone().cross(n));
    let most = 0;
    const reach = (d: number) => (d < KNEE * R ? Math.sqrt(R * R - d * d) : R * Math.hypot(1, SLOPE) - SLOPE * d);
    for (let e = 0; e < list.length; e += 2) {
      const a = list[e] * 3, b = list[e + 1] * 3, ax = now[a] - at.x, ay = now[a + 1] - at.y, az = now[a + 2] - at.z, bx = now[b] - at.x, by = now[b + 1] - at.y, bz = now[b + 2] - at.z;
      const h0 = ax * n.x + ay * n.y + az * n.z, h1 = bx * n.x + by * n.y + bz * n.z;
      if ((h0 > far && h1 > far) || (h0 < -far && h1 < -far)) continue;
      const t0 = ax * way.x + ay * way.y + az * way.z, t1 = bx * way.x + by * way.y + bz * way.z;
      if (Math.max(t0, t1) + R * 1.81 < most) continue;
      const s0 = u ? ax * u.x + ay * u.y + az * u.z : 0, s1 = u ? bx * u.x + by * u.y + bz * u.z : 0;
      // The ends, the middle, and where the edge passes closest.
      const run = h1 - h0, cross = u ? s1 - s0 : 0, close = run || cross ? Math.min(1, Math.max(0, -(h0 * run + s0 * cross) / (run * run + cross * cross))) : 0;
      for (const k of [0, 0.5, 1, close]) {
        const h = h0 + run * k, s = s0 + cross * k, d = u ? Math.hypot(h, s) : Math.abs(h); if (d > far) continue;
        const need = t0 + (t1 - t0) * k + reach(d); if (need > most) most = need;
      }
    }
    return most;
  }

  /** The deepest any skin is inside a solid. For the tests: it looks along every edge in small steps. */
  depth(solid: Solid): number {
    let worst = 0; const p = new Vector3(), a = new Vector3(), b = new Vector3();
    for (const part of ['legs', 'trunk', 'head'] as Part[]) { const list = this.edges[part]; for (let e = 0; e < list.length; e += 2) {
      a.fromArray(this.now, list[e] * 3).sub(solid.at); b.fromArray(this.now, list[e + 1] * 3).sub(solid.at);
      for (let k = 0; k <= 1; k += 0.125) { p.lerpVectors(a, b, k); if (solid.axis) p.addScaledVector(solid.axis, -p.dot(solid.axis)); worst = Math.max(worst, solid.size - p.length()); }
    } }
    return worst;
  }
  /** How far the skin reaches past a bar's centre, along `way`. More than 0 means the body is in front of the bar. For the tests. */
  ahead(at: Vector3, axis: Vector3, way: Vector3, part: Part): number {
    let most = -9; const list = this.edges[part], n = axis.clone().cross(way).normalize(), { now } = this;
    for (let e = 0; e < list.length; e += 2) {
      const a = new Vector3().fromArray(now, list[e] * 3).sub(at), b = new Vector3().fromArray(now, list[e + 1] * 3).sub(at), h0 = a.dot(n), h1 = b.dot(n);
      if (h0 * h1 <= 0 && h0 !== h1) most = Math.max(most, a.lerp(b, h0 / (h0 - h1)).dot(way));
    }
    return most;
  }
}

const FRONT = new Vector3(0, 0, 1), LEFT = new Vector3(1, 0, 0);
/** Which way the front of the body faces: the chest's own way, and level with the floor. */
export function facing(p: Posture): { chest: Vector3; ahead: Vector3; left: Vector3 } {
  const chest = FRONT.clone().applyQuaternion(p.turn.chest), hips = FRONT.clone().applyQuaternion(p.turn.hips), level = chest.clone().add(hips).setY(0);
  if (level.lengthSq() < 0.05) level.copy(LEFT).applyQuaternion(p.turn.chest).cross(new Vector3(0, 1, 0));
  return { chest, ahead: level.normalize(), left: LEFT.clone().applyQuaternion(p.turn.chest) };
}
export const turnTo = (along: Vector3) => new Quaternion().setFromUnitVectors(LEFT, along);
