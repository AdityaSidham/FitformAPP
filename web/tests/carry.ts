// Measures how a weight sits in an athlete's hands against the real surface of their body.
import { Vector3 } from 'three';
import { facing, type Surface } from '../src/engine/contact';
import type { ExerciseId } from '../src/engine/exercises';
import type { Posture, Side, Skeleton } from '../src/engine/skeleton';
import { rimOf, sizeOf } from '../src/scene/bar';
import { hold, paired, type Around, type Hold } from '../src/scene/hold';

const BAR = 0.0146, SIDES: Side[] = ['L', 'R'], DEG = 180 / Math.PI;
/** The same choices the scene makes for each exercise. */
export function around(sk: Skeleton, skin: Surface, ex: ExerciseId, how: Hold, kg: number, copied = false): Around {
  const wide = ({ press: 1.8, curl: 1.1 } as Partial<Record<ExerciseId, number>>)[ex] ?? 1.35;
  return { skin, wide: wide * sk.rest['upperArm.L'].x, floor: how === 'back' ? 0 : paired(how) ? sizeOf(kg).size : rimOf(kg), ends: sizeOf(kg), close: !copied && ex === 'deadlift' && how === 'over' };
}
/** In centimetres and degrees: how far the weight is inside the body, how far the hands are from it, where each hand is
 *  along the bar, how far the wrist bends away from the forearm, and how low the weight is under the floor. */
export function carry(sk: Skeleton, skin: Surface, p: Posture, how: Hold, about: Around) { // `skin` is the whole round body. The scene works with a lighter one, in `about`
  const held = hold(sk, p, how, about); skin.follow(p);
  const { ahead, chest } = facing(p), size = about.ends!.size, along = held.map(h => new Vector3(1, 0, 0).applyQuaternion(h.turn)), flat = (way: Vector3, a: Vector3) => way.clone().addScaledVector(a, -way.dot(a)).normalize();
  const inside = Math.max(0, ...held.flatMap((h, i) => paired(how) ? [-1, 1].map(k => skin.depth({ at: h.at.clone().addScaledVector(along[i], k * about.ends!.out), size }))
    : how === 'back' ? [skin.depth({ at: h.at, axis: along[i], size: BAR })] : [BAR + skin.ahead(h.at, along[i], flat(chest, along[i]), 'trunk'), BAR + skin.ahead(h.at, along[i], flat(ahead, along[i]), 'legs')]));
  const grip = SIDES.map((s, i) => { const off = sk.held(p, s).sub(held[paired(how) ? i : 0].at), a = along[paired(how) ? i : 0], x = off.dot(a); return { x: x * 100, off: off.addScaledVector(a, -x).length() * 100 }; });
  const wrist = SIDES.map(s => sk.rest[`finger21.${s}`].clone().add(sk.rest[`finger51.${s}`]).multiplyScalar(0.5).sub(sk.rest[`hand.${s}`]).applyQuaternion(p.turn[`hand.${s}`]).angleTo(p.at[`hand.${s}`].clone().sub(p.at[`foreArm.${s}`])) * DEG);
  /** Skin that's really inside the metal, whichever side of the body the weight is on. */
  const deep = Math.max(0, ...held.flatMap((h, i) => paired(how) ? [inside] : [skin.depth({ at: h.at, axis: along[i], size: BAR })])) * 100;
  const under = Math.max(0, ...held.map(h => about.floor! - h.at.y)) * 100;
  return { inside: Number.isFinite(inside) ? inside * 100 : 0, deep, off: Math.max(...grip.map(g => g.off)), at: grip.map(g => g.x), wrist: Math.max(...wrist), under, height: held[0].at.y };
}
