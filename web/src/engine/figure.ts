// A drawn lifter for the demo and the tests: joint angles in, camera landmarks out. No video involved.
import type { ExerciseId } from './exercises';
import type { Frame, Landmark } from './geometry';

export interface Move {
  exercise: ExerciseId;
  /** The angle this exercise is judged by, such as the knee in a squat. */
  angle: number;
  /** Trunk lean in degrees, for the exercises done standing. */
  lean: number;
  /** Knees pushed in, as a share of stance width. */
  cave?: number;
  /** Upper arm forward of where it belongs, degrees. */
  drift?: number;
  /** Hips below (or, negative, above) the straight line of a push-up or plank, in metres. */
  sag?: number;
  /** Empty hands: the arms go wherever they'd go without a bar. */
  empty?: boolean;
}
export interface Camera { yaw: number; width: number; height: number; noise?: () => number }

const L = { shin: 0.43, thigh: 0.42, trunk: 0.5, neck: 0.19, upper: 0.29, fore: 0.26, foot: 0.2, hips: 0.12, shoulders: 0.18, stance: 0.2 };
const rad = (d: number) => (d * Math.PI) / 180, sin = (d: number) => Math.sin(rad(d)), cos = (d: number) => Math.cos(rad(d));
export type P = [number, number, number]; // x to the lifter's left, y up, z forward
const add = (a: P, b: P, k = 1): P => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const away = (a: P, b: P) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
/** How far apart a limb's ends are when its middle joint is at angle `a`. */
const span = (l1: number, l2: number, a: number) => Math.sqrt(l1 * l1 + l2 * l2 - 2 * l1 * l2 * cos(a));

/** The middle joint of a limb from `a` to `c`, bent towards `way`. */
export function bend(a: P, c: P, l1: number, l2: number, way: P): P {
  const d = Math.min(away(a, c), l1 + l2 - 1e-4), u = add(c, a, -1).map(x => x / Math.max(1e-6, away(a, c))) as P, k = (l1 * l1 - l2 * l2 + d * d) / (2 * d);
  const dot = way[0] * u[0] + way[1] * u[1] + way[2] * u[2], side = add(way, u, -dot), n = Math.hypot(...side) || 1;
  return add(add(a, u, k), side, Math.sqrt(Math.max(0, l1 * l1 - k * k)) / n);
}
/** The input that makes `f` equal `want`, for an `f` that only rises or only falls. */
function solveFor(f: (x: number) => number, want: number, lo: number, hi: number): number {
  const up = f(hi) > f(lo);
  for (let i = 0; i < 30; i++) { const m = (lo + hi) / 2; if (f(m) < want === up) lo = m; else hi = m; }
  return (lo + hi) / 2;
}
const corner = (a: P, b: P, c: P) => { const u = add(a, b, -1), w = add(c, b, -1); return (Math.acos(Math.max(-1, Math.min(1, (u[0] * w[0] + u[1] * w[1] + u[2] * w[2]) / (Math.hypot(...u) * Math.hypot(...w))))) * 180) / Math.PI; };

export function pose(m: Move): P[] {
  const pts: P[] = Array.from({ length: 33 }, () => [0, 0, 0]), ex = m.exercise;
  // The body from the side: hips, shoulders and which way the spine points and the chest faces.
  let hip: P, chest: P, spine: P, front: P;
  const trunk = (from: P, lean: number, len = L.trunk) => { spine = [0, cos(lean), sin(lean)]; front = [0, -sin(lean), cos(lean)]; return add(from, spine, len); };
  const legs = (s: number, side: number, ankle: P, way: P, flat = true) => {
    pts[27 + s] = ankle; pts[25 + s] = bend(pts[23 + s], ankle, L.thigh, L.shin, way);
    pts[29 + s] = flat ? [ankle[0], 0, ankle[2] - 0.05] : add(ankle, [0, 0.05, -0.04]); pts[31 + s] = flat ? [ankle[0] * 1.15, 0, ankle[2] + L.foot] : [ankle[0], 0, ankle[2] + 0.1];
    void side;
  };
  const each = (f: (s: number, side: number) => void) => { f(0, 1); f(1, -1); };
  /** `across` runs from the index finger to the little one. Without it the hand follows the forearm. */
  const arm = (s: number, elbow: P, wrist: P, knuckle: P = [0, 0.05, 0], across: P = [0, 0, 0]) => { pts[13 + s] = elbow; pts[15 + s] = wrist; [0.5, -0.5, -0.7].forEach((k, h) => { pts[17 + 2 * h + s] = add(add(wrist, knuckle), across, k); }); };
  const torso = () => each((s, side) => { pts[23 + s] = add(hip, [side * L.hips, 0, 0]); pts[11 + s] = add(chest, [side * L.shoulders, 0, 0]); });

  if (ex === 'pushup' || ex === 'plank') { // face down, head towards +z
    const long = L.shin + L.thigh + L.trunk, up = ex === 'plank' ? L.upper + 0.05 : 0.04 + Math.sqrt(span(L.upper, L.fore, m.angle) ** 2 - 0.09 ** 2 - 0.03 ** 2), ankle: P = [0, 0.11, -0.72], lift = Math.asin((up - 0.11) / long);
    const line = (d: number): P => [0, 0.11 + Math.sin(lift) * d, ankle[2] + Math.cos(lift) * d];
    chest = line(long); hip = add(line(L.shin + L.thigh), [0, -1, 0], m.sag ?? 0); spine = add(chest, hip, -1).map(x => x / away(chest, hip)) as P; front = [0, -spine[2], spine[1]];
    torso();
    each((s, side) => {
      const a: P = [side * 0.09, 0.11, ankle[2]], k = pts[23 + s];
      pts[27 + s] = a; pts[25 + s] = add(k, add(a, k, -1), L.thigh / (L.thigh + L.shin)); pts[29 + s] = add(a, [0, 0.06, -0.06]); pts[31 + s] = [a[0], 0, a[2] + 0.04];
      const sh = pts[11 + s];
      if (ex === 'plank') arm(s, [sh[0], 0.05, sh[2]], [sh[0] * 0.75, 0.04, sh[2] + L.fore], [0, 0, 0.07], [side * 0.06, 0, 0]);
      else { const hand: P = [side * 0.27, 0.04, chest[2] - 0.03]; arm(s, bend(sh, hand, L.upper, L.fore, [side * 0.75, 0, -1]), hand, [0, -0.015, 0.08], [side * 0.06, 0, 0]); }
    });
  } else if (ex === 'situp' || ex === 'bridge') { // face up, head towards -z
    const ankle = (side: number): P => [side * 0.13, 0.07, 0.42];
    if (ex === 'situp') { hip = [0, 0.11, 0]; chest = trunk(hip, -m.angle); }
    else {
      const at = (h: number): P => [0, h, -0.02], blades: P = [0, 0.1, -0.02 - L.trunk], knee = (h: number) => bend(add(at(h), [L.hips, 0, 0]), ankle(1), L.thigh, L.shin, [0, 1, 0.6]);
      const chestAt = (h: number): P => add(at(h), add(blades, at(h), -1), L.trunk / away(blades, at(h)));
      const h = solveFor(x => corner(add(chestAt(x), [L.hips, 0, 0]), add(at(x), [L.hips, 0, 0]), knee(x)), m.angle, 0.1, 0.42);
      hip = at(h); chest = chestAt(h); spine = add(chest, hip, -1).map(x => x / away(chest, hip)) as P;
    }
    spine = add(chest, hip, -1).map(x => x / away(chest, hip)) as P; front = [0, -spine[2], spine[1]];
    torso();
    each((s, side) => {
      legs(s, side, ankle(side), [0, 1, 0.6]);
      const sh = pts[11 + s];
      if (ex === 'bridge') arm(s, [side * 0.27, 0.05, sh[2] + 0.27], [side * 0.3, 0.04, sh[2] + 0.52], [0, 0, 0.07], [side * 0.06, 0, 0]);
      else { const hand = add(add(chest, [-side * 0.1, 0, 0]), add(front, spine, -0.35), 0.12); arm(s, bend(sh, hand, L.upper, L.fore, add([side * 0.4, 0, 0], add(front, spine, -1.4))), hand, [-side * 0.06, 0, 0]); }
    });
  } else { // on your feet
    const stance = ex === 'deadlift' || ex === 'row' ? 0.13 : ex === 'jack' ? 0.1 + 0.32 * (1 - (m.cave ?? 0)) * Math.max(0, Math.min(1, (m.angle - 20) / 135)) : ex === 'lunge' ? 0.11 : L.stance;
    let bendBy = ex === 'squat' ? 180 - m.angle : ex === 'row' ? 32 : 4, shin = Math.min(33, bendBy * 0.36), thigh = bendBy - shin, lean = m.lean; // your heels lift once the shin leans further than that, so the rest of the way down is all hip
    if (ex === 'deadlift') { const b = 180 - m.angle; thigh = b * 0.36; shin = b * 0.08; lean = b * 0.64 + m.lean; bendBy = thigh + shin; }
    const kneeY = L.shin * cos(shin), kneeZ = L.shin * sin(shin);
    hip = [0, kneeY + L.thigh * cos(thigh), kneeZ - L.thigh * sin(thigh)];
    if (ex === 'jack') hip[1] = 0.07 + Math.sqrt(0.84 ** 2 - (stance - L.hips) ** 2) - 0.005;
    if (ex === 'lunge') { const d = span(L.thigh, L.shin, m.angle); hip = [0, 0.07 + Math.sqrt(Math.max(0.01, d * d - 0.36 ** 2)), 0]; }
    chest = trunk(hip, lean);
    torso();
    each((s, side) => {
      const sh = pts[11 + s];
      if (ex === 'lunge') { const lead = s === 0; legs(s, side, lead ? [side * stance, 0.07, 0.36] : [side * stance, 0.14, -0.44], lead ? [0, 0.2, 1] : [0, -0.3, 1], lead); }
      else if (ex === 'jack') legs(s, side, [side * stance, 0.07, 0], [side * 0.3, 0, 1]);
      else {
        const x = side * stance;
        pts[27 + s] = [x, 0.07, 0]; pts[29 + s] = [x, 0, -0.05]; pts[31 + s] = [x * 1.15, 0, L.foot];
        pts[25 + s] = [x * (1 - (m.cave ?? 0)), kneeY, kneeZ];
      }
      const e = m.angle;
      if (ex === 'press') { // forearms stay upright and the elbow angle opens
        const elbow: P = [sh[0] + side * L.upper * sin(e), sh[1] - L.upper * cos(e), sh[2]];
        arm(s, elbow, add(elbow, [0, L.fore, 0]));
      } else if (ex === 'curl') {
        const a = (m.drift ?? 5) - lean, f = a + (180 - e), elbow: P = [sh[0] + side * 0.03, sh[1] - L.upper * cos(a), sh[2] + L.upper * sin(a)];
        arm(s, elbow, add(elbow, [0, -L.fore * cos(f), L.fore * sin(f)]));
      } else if (ex === 'row') { // forearms hang straight down while the elbows travel up and back
        const a = 180 - e, elbow: P = [sh[0] + side * (0.02 + 0.05 * sin(a)), sh[1] - L.upper * cos(a), sh[2] - L.upper * sin(a)];
        arm(s, elbow, add(elbow, [0, -L.fore, 0]), [0, -0.07, 0]);
      } else if (ex === 'raise' || ex === 'jack') {
        const out = (d: number): P => [side * sin(d), -cos(d) * cos(lean), -cos(d) * sin(lean)], elbow = add(sh, out(e), L.upper);
        arm(s, elbow, add(elbow, out(ex === 'jack' ? e + 8 : e - 8), L.fore), add([0, 0, 0], out(e), 0.07));
      } else if (ex === 'deadlift') {
        const f = m.drift ?? 0, d: P = [0, -cos(f), sin(f)], elbow = add(sh, d, L.upper);
        arm(s, elbow, add(elbow, d, L.fore), [0, -0.07, 0]);
      } else if (ex === 'lunge' || (m.empty && m.angle > 168)) {
        const d: P = [side * 0.1, -1, 0.05], elbow = add(sh, d, L.upper);
        arm(s, elbow, add(elbow, [side * 0.02, -0.99, 0.1], L.fore), [0, -0.07, 0]);
      } else if (m.empty) { // a squat with nothing on your back: the arms come up in front for balance
        const up = Math.min(1, (168 - m.angle) / 45), d: P = [side * 0.12 * (1 - up), -1 + up, 0.05 + 0.95 * up], n = Math.hypot(...d), elbow = add(sh, d, L.upper / n);
        arm(s, elbow, add(elbow, [-side * 0.15 * up, d[1] + 0.03, d[2] + 0.05], L.fore / Math.hypot(0.15 * up, d[1] + 0.03, d[2] + 0.05)), add([0, 0, 0], d, 0.07 / n));
      } else arm(s, [side * (L.shoulders + 0.12), sh[1] - 0.22, sh[2] - 0.06], [side * (L.shoulders + 0.1), sh[1] + 0.02, sh[2] - 0.04]); // hands on the bar at the shoulders
    });
  }
  // The head follows the spine, but looks ahead more than the chest does.
  const lying = ex === 'pushup' || ex === 'plank' || ex === 'situp' || ex === 'bridge', up = (lying ? spine! : [0, 1.6 + spine![1], spine![2]].map((x, _, a) => x / Math.hypot(...(a as P)))) as P, face: P = [0, -up[2], up[1]];
  void front!;
  const head = add(add(chest!, up, L.neck), face, 0.04);
  for (let i = 1; i <= 6; i++) pts[i] = add(add(head, [i <= 3 ? 0.03 : -0.03, 0, 0]), add([0, 0, 0], up, 0.03), 1).map((x, k) => x + face[k] * 0.06) as P;
  pts[0] = add(head, face, 0.09);
  each((s, side) => { pts[7 + s] = add(add(head, [side * 0.075, 0, 0]), up, 0.011); pts[9 + s] = add(add(head, [side * 0.025, 0, 0]), add([0, 0, 0], face, 0.07), 1).map((x, k) => x - up[k] * 0.05) as P; });
  return pts;
}

/** Points the camera at the figure and returns what MediaPipe would report for it. */
export const film = (t: number, m: Move, cam: Camera): Frame => shoot(t, pose(m), cam);
/** Turns 33 body points (x left, y up, z forward, in metres) into what the tracker would report. */
export function shoot(t: number, pts: P[], cam: Camera): Frame {
  const c = Math.cos(rad(cam.yaw)), s = Math.sin(rad(cam.yaw)), n = cam.noise ?? (() => 0);
  const hip = pts[23].map((v, i) => (v + pts[24][i]) / 2);
  // Facing the camera, your left is on the camera's right, and forward is towards it (smaller z).
  const see = ([x, y, z]: number[]) => ({ x: x * c + z * s, y: -y, z: x * s - z * c });
  const h = see(hip), scale = cam.height * 0.4;
  const world: Landmark[] = pts.map(p => { const q = see(p); return { x: q.x - h.x + n(), y: q.y - h.y + n(), z: q.z - h.z + n() * 2, visibility: 0.95 }; });
  const image: Landmark[] = pts.map(p => { const q = see(p); return { x: cam.width / 2 + q.x * scale, y: cam.height * 0.93 + q.y * scale, z: q.z, visibility: 0.95 }; });
  return { t, image, world };
}

export interface ScriptedRep { peak: number; down: number; up: number; pause?: number; lean?: number; cave?: number; drift?: number; swing?: number; sag?: number; /** The angle between reps, when it isn't the usual one. */ from?: number }
/** The usual angles between reps and at full range. */
export const RESTING: Record<ExerciseId, number> = { squat: 174, press: 75, curl: 165, deadlift: 176, row: 160, lunge: 158, raise: 12, pushup: 168, jack: 14, situp: 80, bridge: 118, plank: 180 };
export const PEAK: Record<ExerciseId, number> = { squat: 84, press: 170, curl: 40, deadlift: 88, row: 72, lunge: 92, raise: 88, pushup: 78, jack: 158, situp: 18, bridge: 172, plank: 180 };
const LEAN: Partial<Record<ExerciseId, [number, number]>> = { squat: [6, 42], deadlift: [2, 2], row: [52, 52], lunge: [4, 10] };

/** The lifter part of the way into a rep: 0 at the start and 1 at the far end. */
export function partway(exercise: ExerciseId, k: number, r: Partial<ScriptedRep> = {}): Move {
  const rest = r.from ?? RESTING[exercise], [l0, l1] = LEAN[exercise] ?? [3, 3];
  return { exercise, angle: rest + ((r.peak ?? PEAK[exercise]) - rest) * k, lean: l0 + (l1 - l0 + (r.lean ?? 0) + (r.swing ?? 0)) * k, cave: (r.cave ?? 0) * k, drift: (exercise === 'curl' ? 5 : 0) + (r.drift ?? 0) * k, sag: exercise === 'plank' ? r.sag : (r.sag ?? 0) * k };
}

/** The lifter at time `t` of a set made of `reps`. Returns null after the last one. */
export function perform(exercise: ExerciseId, reps: ScriptedRep[], t: number): Move | null {
  const ease = (k: number) => k * k * (3 - 2 * k);
  for (const r of reps) {
    const pause = r.pause ?? 0.5, whole = r.down + r.up + pause;
    if (t < whole) return partway(exercise, t < r.down ? ease(t / r.down) : t < r.down + r.up ? ease(1 - (t - r.down) / r.up) : 0, r);
    t -= whole;
  }
  return null;
}
export const still = (exercise: ExerciseId): Move => partway(exercise, 0);
