// Moves each joint only as far as it can be believed. A clear joint goes straight through. An unclear one keeps its place on
// the body, measured from the joint above it, and drifts slowly to wherever the tracker thinks it is. The tracker says how sure
// it is, but an unsure guess that moves smoothly is usually right too. One that shakes isn't.
import { Quaternion, Vector3 } from 'three';
import { clamp01, type Frame, type Landmark } from './geometry';
import { seen } from './sight';

/** The joint each one hangs from: a wrist from its elbow, an elbow from its shoulder. The rest stand on their own. */
const FROM: Record<number, number> = { 13: 11, 14: 12, 15: 13, 16: 14, 17: 15, 19: 15, 21: 15, 18: 16, 20: 16, 22: 16, 25: 23, 26: 24, 27: 25, 28: 26, 29: 27, 31: 27, 30: 28, 32: 28 };
/** Joints before the ones that hang from them. */
const ORDER = [...Array.from({ length: 33 }, (_, i) => i).filter(i => FROM[i] === undefined), 13, 14, 25, 26, 15, 16, 27, 28, 17, 18, 19, 20, 21, 22, 29, 30, 31, 32];

export const STEADY = {
  unsure: 0.65, sure: 0.97, // how certain the tracker says it is, from "don't follow" to "follow at once"
  guess: [0.3, 0.6], // below the first, even a smooth guess isn't followed. From the second on it is
  shake: [40, 150], // how sharply a limb changes course, in radians a second squared, from "smooth" to "shaking"
  slow: 1, fast: 200, // how quickly a joint closes the gap, per second, at either end
  turn: [1.5, 20], // the fastest a limb may turn, in radians a second. Nobody's arm is quicker than the second
  doubt: 18, trust: 4.3, // doubt comes quickly and trust comes back slowly, per second
  gap: 0.5, // seconds without a picture before starting afresh
};
interface Limb { way: Vector3; speed: Vector3; shake: number }

export class Steady {
  /** How far each joint is believed, from 0 to 1. */
  readonly trust = new Float64Array(33);
  private sure = new Float64Array(33); private at: Vector3[] | null = null; private t = 0; private limbs: Record<number, Limb> = {};

  apply(f: Frame): Frame {
    const S = STEADY, dt = f.t - this.t, w = f.world, raw = (i: number) => new Vector3(w[i].x, w[i].y, w[i].z), from = (i: number) => (FROM[i] === undefined ? raw(i) : raw(i).sub(raw(FROM[i]))); this.t = f.t;
    const certain = (i: number) => Math.min(seen(f, i), FROM[i] === undefined ? 1 : seen(f, FROM[i])), slope = (x: number, a: number, b: number) => clamp01((x - a) / (b - a));
    if (!this.at || dt > S.gap || dt <= 0) { this.at = w.map((_, i) => from(i)); w.forEach((_, i) => { this.sure[i] = certain(i); this.trust[i] = slope(this.sure[i], S.unsure, S.sure); }); this.limbs = {}; return f; }
    const world: Landmark[] = Array(33);
    for (const i of ORDER) {
      const c = certain(i), was = this.at[i], now = from(i), hangs = FROM[i] !== undefined;
      this.sure[i] += (c - this.sure[i]) * (1 - Math.exp(-dt * (c < this.sure[i] ? S.doubt : S.trust)));
      let k = slope(this.sure[i], S.unsure, S.sure);
      if (hangs) k += (1 - k) * slope(this.sure[i], S.guess[0], S.guess[1]) * (1 - slope(this.shaking(i, now, dt), S.shake[0], S.shake[1]));
      this.trust[i] = k;
      const part = 1 - Math.exp(-dt * S.slow * (S.fast / S.slow) ** k);
      if (!hangs) was.lerp(now, part);
      else {
        // Limbs turn about the joint above. Moving their ends in a straight line would shrink them half way.
        const long = was.length(), a = was.clone().normalize(), b = now.clone().normalize(), far = a.angleTo(b), most = S.turn[0] * (S.turn[1] / S.turn[0]) ** k * dt;
        if (long > 1e-6 && now.lengthSq() > 1e-12) was.copy(a.applyQuaternion(new Quaternion().slerp(new Quaternion().setFromUnitVectors(a, b), far < 1e-6 ? 1 : Math.min(part, most / far)))).multiplyScalar(long + (now.length() - long) * part * k); else was.copy(now);
      }
      const base = hangs ? world[FROM[i]] : null;
      world[i] = { x: was.x + (base?.x ?? 0), y: was.y + (base?.y ?? 0), z: was.z + (base?.z ?? 0), visibility: w[i].visibility };
    }
    return { ...f, world };
  }
  reset() { this.at = null; }

  /** How sharply this limb has been changing course. A shake shows at once and is forgotten slowly. */
  private shaking(i: number, now: Vector3, dt: number): number {
    const way = now.clone().normalize(), l = this.limbs[i]; if (!l) { this.limbs[i] = { way, speed: new Vector3(), shake: 0 }; return 0; }
    const speed = way.clone().sub(l.way).divideScalar(dt), sharp = Math.min(800, speed.distanceTo(l.speed) / dt);
    l.shake += (sharp - l.shake) * (1 - Math.exp(-dt * (sharp > l.shake ? 25 : 3))); l.way = way; l.speed = speed;
    return l.shake;
  }
}
