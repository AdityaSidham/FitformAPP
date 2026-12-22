// Puts the weight where the exercise carries it, and the hands around it.
import { Quaternion, Vector3 } from 'three';
import { fingers, type Grip, type Posture, type Side, type Skeleton } from '../engine/skeleton';

/** `back`: across the shoulders. `over` and `under`: in the hands, by which way the palms face. `each`: one dumbbell a hand. `none`: empty hands. */
export type Hold = 'back' | 'over' | 'under' | 'each' | 'none';
export interface Held { at: Vector3; turn: Quaternion }

const SIDES: Side[] = ['L', 'R'], LEFT = new Vector3(1, 0, 0);
/** Where the bar rests on the upper back, from the base of the neck in the starting pose. */
const SHELF = new Vector3(0, -0.055, -0.128);

export function hold(sk: Skeleton, p: Posture, how: Hold): Held[] {
  if (how === 'none') { SIDES.forEach(s => fingers(sk, p, s, sk.pressing(p, s) ? -1 : 0.12)); return []; }
  const chest = LEFT.clone().applyQuaternion(p.turn.chest), hands = SIDES.map(s => sk.held(p, s));
  let out: Held[];
  if (how === 'each') {
    const grips: Partial<Record<Side, Grip>> = {}, spots: Partial<Record<Side, Vector3>> = {};
    const along = new Vector3(0, 0, 1).applyQuaternion(p.turn.chest).setY(0).normalize();
    SIDES.forEach((s, i) => { grips[s] = { along, under: s === 'L' }; spots[s] = hands[i]; });
    sk.reach(p, spots, grips);
    out = SIDES.map(s => ({ at: sk.held(p, s), turn: new Quaternion().setFromUnitVectors(LEFT, along) }));
  } else {
    const back = how === 'back', along = back ? chest : hands[0].clone().sub(hands[1]).lerp(chest, 0.35).normalize();
    const centre = back ? p.at.neck.clone().add(SHELF.clone().applyQuaternion(p.turn.chest)) : hands[0].clone().add(hands[1]).multiplyScalar(0.5);
    if (!back) { // the bar goes in front of the face, never through it
      const ahead = new Vector3(0, 0, 1).applyQuaternion(p.turn.chest).setY(0).normalize(), face = p.at.head.clone().add(new Vector3(0, 0.08, 0)), gap = centre.clone().sub(face).dot(ahead), level = Math.max(0, 1 - Math.max(0, Math.abs(centre.y - face.y) - 0.12) / 0.14);
      if (gap < 0.17) centre.addScaledVector(ahead, (0.17 - gap) * level);
    }
    const wide = back ? sk.rest['upperArm.L'].x * 1.95 : Math.min(0.6, Math.max(0.16, hands[0].distanceTo(hands[1]) / 2)), grip = { along, under: how === 'under' };
    sk.reach(p, { L: centre.clone().addScaledVector(along, wide), R: centre.clone().addScaledVector(along, -wide) }, { L: grip, R: grip });
    out = [{ at: centre, turn: new Quaternion().setFromUnitVectors(LEFT, along) }];
  }
  SIDES.forEach(s => fingers(sk, p, s, 0.92, 0));
  return out;
}
