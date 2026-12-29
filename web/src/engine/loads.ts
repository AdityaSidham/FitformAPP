// What a squat asks of the knees, the hips and the lower back. It's worked out from balance: how heavy every part of the body and the bar is,
// times how far that is from the joint. That's what holding still takes. A real rep also slows down and speeds up, so this is an estimate.
import { Vector3 } from 'three';
import { joint, type Build, type Points, type Posture } from './skeleton';

type Limb = 'upper' | 'fore' | 'hand' | 'thigh' | 'shin' | 'foot';
/** An average body: its weight and height, what share of the weight each part has, and how far along the part that weight sits. From de Leva 1996. */
interface Body { kg: number; tall: number; share: Record<Limb | 'trunk' | 'head', number>; middle: Record<Limb | 'trunk', number> }
const AVERAGE: Record<Build, Body> = {
  man: { kg: 73, tall: 1.741, share: { head: 0.0694, trunk: 0.4346, upper: 0.0271, fore: 0.0162, hand: 0.0061, thigh: 0.1416, shin: 0.0433, foot: 0.0137 }, middle: { trunk: 0.431, upper: 0.5772, fore: 0.4574, hand: 0.79, thigh: 0.4095, shin: 0.4459, foot: 0.4415 } },
  woman: { kg: 61.9, tall: 1.735, share: { head: 0.0668, trunk: 0.4257, upper: 0.0255, fore: 0.0138, hand: 0.0056, thigh: 0.1478, shin: 0.0481, foot: 0.0129 }, middle: { trunk: 0.3782, upper: 0.5754, fore: 0.4559, hand: 0.7474, thigh: 0.3612, shin: 0.4416, foot: 0.4014 } },
};
/** How long each part is, as a share of someone's height. From Drillis and Contini 1966, as printed in Winter's book. The hand is counted to the knuckles. */
const LONG: Record<Limb | 'trunk', number> = { thigh: 0.245, shin: 0.246, foot: 0.152, trunk: 0.288, upper: 0.186, fore: 0.146, hand: 0.05 }, ANKLE = 0.039;
/** From the middle to a hip and to a shoulder, as a share of the height too, and how much of the foot is behind the ankle. */
const HIP = 0.05, SHOULDER = 0.104, BEHIND = 0.25;
/** Where the bar lies: that far above the shoulders and behind them. */
const BAR = { up: 0.04, back: 0.11 };
/** The joint above the pelvis, that far up from the hips. The trunk's weight above it, and how far up that sits. */
export const LOW = { up: 0.17, share: 0.75, middle: 0.62 };
/** Thighs go this far apart at most, each counted from straight ahead. A trunk leans this far at most, and folds until there's this much left between it and the thighs. All in degrees. */
const OPEN = 60, LEAN = 75, FOLD = 30;
const G = 9.81, RAD = Math.PI / 180, v = (x = 0, y = 0, z = 0) => new Vector3(x, y, z), clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

/** Who squats. Without a weight and a height, somebody average. */
export interface Who { build: Build; kg?: number; tall?: number }
/** How they stand. Angles are in degrees from upright, and a thigh at 90 has the hips level with the knees. */
export interface Stand { thigh: number; shin: number; /** From ankle to ankle, in metres. */ stance: number; /** What the bar weighs. */ bar: number; /** How far the feet turn out. Wider stances turn them out more, unless you say so here. */ toes?: number }
export interface Loads { knee: number; hip: number; back: number }
export interface Squat {
  /** The 33 points the tracker would see, in metres: x to the lifter's left, y up from the floor, z forward. */
  points: Points;
  /** Every part that has weight. `above` ones rest on the hips. */
  parts: { kg: number; at: Vector3; above: boolean }[];
  kg: number; /** How far the back leans forward, in degrees. */ lean: number; /** Where the bar is, and the joint the lower back is judged at. */ bar: Vector3; low: Vector3;
  /** Where the floor pushes back: under the middle of the foot, or further back when the trunk is folded as far as it goes. Behind the heels nothing holds them any more, and they fall backwards. */
  under: Vector3; falls: boolean; /** How hard each foot pushes sideways, as a share of how hard it pushes down. */ push: number;
  /** In N·m: each knee and each hip seen from the side, then what each joint has to hold in all directions. The back's is for both sides together. */
  side: { knee: number; hip: number }; loads: Loads;
}

/** Squats usually start here. The shins lean as they did in 20 lifters nobody held back: Sinclair 2022. */
export const START: Stand = { thigh: 90, shin: 35, stance: 0.4, bar: 100 };

/** How far the feet turn out by themselves. */
export const turned = (stance: number) => 10 + 50 * Math.max(0, stance - 0.15);
/** How far the knees are past the toes, in metres. */
export const past = (build: Build, shin: number) => AVERAGE[build].tall * (LONG.shin * Math.sin(shin * RAD) - (1 - BEHIND) * LONG.foot);
/** The shins' lean that brings the knees right over the toes. */
export const OVER_TOES = Math.asin(((1 - BEHIND) * LONG.foot) / LONG.shin) / RAD;
/** How far the hips are above the knees, in metres. */
export const rise = (build: Build, thigh: number) => AVERAGE[build].tall * LONG.thigh * Math.cos(thigh * RAD);
/** The other way round: the angle that brings the hips that far above the knees, or the knees that far past the toes. */
export const thighAt = (build: Build, up: number) => Math.acos(clamp(up / (AVERAGE[build].tall * LONG.thigh), -1, 1)) / RAD, shinAt = (build: Build, past: number) => Math.asin(clamp((past / AVERAGE[build].tall + (1 - BEHIND) * LONG.foot) / LONG.shin, -1, 1)) / RAD;

/** One leg, the left: the foot flat on the floor, then shin and thigh at their angles. The knee goes where the toes point, as far as the hip lets it. */
function leg(tall: number, { thigh, shin, stance, toes = turned(stance) }: Stand) {
  const way = v(Math.sin(toes * RAD), 0, Math.cos(toes * RAD)), ankle = v(stance / 2, ANKLE * tall, 0), floor = v(ankle.x, 0, 0), x = HIP * tall, along = LONG.shin * tall * Math.sin(shin * RAD), reach = LONG.thigh * tall * Math.sin(thigh * RAD);
  const out = clamp((x + reach * Math.sin(OPEN * RAD) - ankle.x) / along, -1, way.x), knee = v(ankle.x + along * out, ankle.y + LONG.shin * tall * Math.cos(shin * RAD), along * Math.sqrt(1 - out * out));
  const hip = v(x, knee.y + LONG.thigh * tall * Math.cos(thigh * RAD), knee.z - Math.sqrt(Math.max(0, reach ** 2 - (knee.x - x) ** 2))), on = (k: number) => floor.clone().addScaledVector(way, k * LONG.foot * tall);
  return { ankle, knee, hip, heel: on(-BEHIND), tip: on(1 - BEHIND) };
}

/** How far the knee is bent, in degrees. */
const bendOf = ({ ankle, knee, hip }: Pick<ReturnType<typeof leg>, 'ankle' | 'knee' | 'hip'>) => 180 - hip.clone().sub(knee).angleTo(ankle.clone().sub(knee)) / RAD;
/** Halves the way to the answer until it's there. `more` says whether it's further up. */
const find = (lo: number, hi: number, more: (x: number) => boolean) => { for (let i = 0; i < 50; i++) { const x = (lo + hi) / 2; if (more(x)) lo = x; else hi = x; } return (lo + hi) / 2; };

/** Somebody holding still in a squat, with a bar on their back. The trunk leans as far as it has to for all the weight to be over the middle of the feet. */
export function squat(who: Who, stand: Stand): Squat {
  const { share, middle, ...body } = AVERAGE[who.build], kg = who.kg ?? body.kg, tall = who.tall ?? body.tall, m = (k: number) => (k * tall) / 1.74, { ankle, knee, hip, heel, tip } = leg(tall, stand), between = (a: Vector3, b: Vector3, k: number) => a.clone().lerp(b, k);
  const legs = [{ kg: share.thigh * kg, at: between(hip, knee, middle.thigh) }, { kg: share.shin * kg, at: between(knee, ankle, middle.shin) }, { kg: share.foot * kg, at: between(heel, tip, middle.foot).setY(m(0.03)) }];
  const upper = (lean: number) => {
    const at = (up: number, front: number) => v(0, hip.y + up * Math.cos(lean * RAD) - front * Math.sin(lean * RAD), hip.z + up * Math.sin(lean * RAD) + front * Math.cos(lean * RAD)), top = at(LONG.trunk * tall, 0), bar = at(LONG.trunk * tall + m(BAR.up), -m(BAR.back));
    const head = top.clone().add(v(0, Math.cos((lean / 2) * RAD), Math.sin((lean / 2) * RAD)).multiplyScalar(m(0.195))), shoulder = top.clone().setX(SHOULDER * tall), wrist = at(LONG.trunk * tall - m(0.02), -m(BAR.back - 0.02)).setX(SHOULDER * tall + m(0.18)), knuckles = bar.clone().setX(wrist.x);
    const elbow = joint(shoulder, wrist, LONG.upper * tall, LONG.fore * tall, at(-1, -0.2).sub(at(0, 0)).setX(0.3)), arm = [[share.upper, between(shoulder, elbow, middle.upper)], [share.fore, between(elbow, wrist, middle.fore)], [share.hand, between(wrist, knuckles, middle.hand)]] as const;
    return { bar, top, head, shoulder, elbow, wrist, knuckles, low: at(LONG.trunk * tall * LOW.up, 0), belly: at(LONG.trunk * tall * LOW.middle, 0), parts: [{ kg: share.trunk * kg, at: at(LONG.trunk * tall * (1 - middle.trunk), 0) }, { kg: share.head * kg, at: head }, ...arm.map(([k, a]) => ({ kg: 2 * k * kg, at: a.clone().setX(0) })), { kg: stand.bar, at: bar }] };
  };
  const down = kg + stand.bar, forward = (parts: { kg: number; at: Vector3 }[]) => parts.reduce((n, p) => n + p.kg * p.at.z, 0), centre = (lean: number) => (forward(upper(lean).parts) + 2 * forward(legs)) / down, along = knee.clone().sub(hip);
  const most = find(0, LEAN, x => v(0, Math.cos(x * RAD), Math.sin(x * RAD)).angleTo(along) / RAD > FOLD), lean = find(-45, most, x => centre(x) < (heel.z + tip.z) / 2), up = upper(lean), falls = centre(lean) < heel.z;
  const under = between(heel, tip, clamp((centre(lean) - heel.z) / (tip.z - heel.z), 0, 0.5));

  // Each foot carries half of it all. What a joint holds is what the floor does to the leg below it, less that part's own weight.
  const half = (down * G) / 2, holds = (at: Vector3, below: typeof legs, push: number) => below.reduce((sum, p) => sum.add(p.at.clone().sub(at).cross(v(0, -p.kg * G, 0))), under.clone().sub(at).cross(v(-push, half, 0)));
  // How hard the feet push sideways can't be told from balance. People do what's easiest for hips and knees together, or close to it.
  const [h0, k0] = [holds(hip, legs, 0), holds(knee, legs.slice(1), 0)], [h1, k1] = [holds(hip, legs, 1).sub(h0), holds(knee, legs.slice(1), 1).sub(k0)], push = -(h0.dot(h1) + k0.dot(k1)) / (h1.lengthSq() + k1.lengthSq());
  const atHip = h0.addScaledVector(h1, push), atKnee = k0.addScaledVector(k1, push), hinge = ankle.clone().sub(knee).cross(hip.clone().sub(knee)).normalize();
  const back = G * (LOW.share * share.trunk * kg * (up.belly.z - up.low.z) + up.parts.slice(1).reduce((n, p) => n + p.kg * (p.at.z - up.low.z), 0));

  const points: Points = Array.from({ length: 33 }, () => v()), put = (i: number, p: Vector3) => { points[i] = p.clone(); points[i + 1] = p.clone().setX(-p.x); }, face = v(0, -Math.sin((lean / 2) * RAD), Math.cos((lean / 2) * RAD)), crown = v(0, face.z, -face.y), on = (x: number, a: number, b: number) => up.head.clone().addScaledVector(face, m(a)).addScaledVector(crown, m(b)).setX(m(x));
  points[0] = on(0, 0.12, 0); for (const i of [1, 2, 3]) { points[i] = on(0.03, 0.09, 0.03); points[i + 3] = on(-0.03, 0.09, 0.03); } put(7, on(0.075, 0.02, 0.01)); put(9, on(0.025, 0.1, -0.05));
  put(11, up.shoulder); put(13, up.elbow); put(15, up.wrist); for (const i of [17, 19, 21]) put(i, up.knuckles); put(23, hip); put(25, knee); put(27, ankle); put(29, heel); put(31, tip);
  const other = (p: Vector3) => p.clone().setX(-p.x);
  return {
    points, kg, lean, bar: up.bar, low: up.low, under, falls, push: push / half, side: { knee: atKnee.dot(hinge), hip: -atHip.x }, loads: { knee: atKnee.length(), hip: atHip.length(), back: Math.abs(back) },
    parts: [...legs.flatMap(p => [{ ...p, above: false }, { kg: p.kg, at: other(p.at), above: false }]), ...up.parts.map(p => ({ ...p, above: true }))],
  };
}

/** What a drawing of the squat needs: the joints on the lifter's right, and the spot on the floor all the weight is over. */
export interface Joints { ankle: Vector3; knee: Vector3; hip: Vector3; low: Vector3; neck: Vector3; bar: Vector3; under: Vector3 }
/** How far along the feet that spot is, from 0 at the heels to 1 at the toes. */
export const alongFoot = ({ points: p, under }: Squat) => (under.z - p[30].z) / (p[32].z - p[30].z);
export const jointsOf = ({ points: p, low, bar, under }: Squat): Joints => ({ ankle: p[28], knee: p[26], hip: p[24], low, neck: p[11].clone().add(p[12]).multiplyScalar(0.5), bar, under: v(0, 0, under.z) });

/** How somebody stood at the bottom of their reps, from a film of each one: the middle one of what the lowest moments say, so one odd rep changes nothing. */
export function lowest(reps: Posture[][]): Pick<Stand, 'thigh' | 'shin' | 'stance'> | null {
  const mean = (f: (s: 'L' | 'R') => number) => (f('L') + f('R')) / 2, up = v(0, 1, 0), lows = reps.filter(r => r.length).map(r => r.map(({ at }) => ({
    thigh: mean(s => at[`thigh.${s}`].clone().sub(at[`shin.${s}`]).angleTo(up) / RAD), shin: mean(s => at[`shin.${s}`].clone().sub(at[`foot.${s}`]).angleTo(up) / RAD), stance: Math.hypot(at['foot.L'].x - at['foot.R'].x, at['foot.L'].z - at['foot.R'].z),
  })).reduce((a, b) => (b.thigh > a.thigh ? b : a)));
  if (!lows.length) return null; const middle = (k: 'thigh' | 'shin' | 'stance') => lows.map(l => l[k]).sort((a, b) => a - b)[lows.length >> 1]; return { thigh: middle('thigh'), shin: middle('shin'), stance: middle('stance') };
}

/** The same with the knees bent that far, in degrees, however low that takes the hips. */
export function bent(who: Who, bend: number, stand: Omit<Stand, 'thigh'>): Squat {
  const tall = who.tall ?? AVERAGE[who.build].tall; return squat(who, { ...stand, thigh: find(5, 150, thigh => bendOf(leg(tall, { ...stand, thigh })) < bend) });
}
