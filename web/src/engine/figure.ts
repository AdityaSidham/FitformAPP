// A drawn lifter for the demo and the tests: joint angles in, camera landmarks out. No video involved.
import type { ExerciseId } from './exercises';
import type { Frame, Landmark } from './geometry';

export interface Move {
  exercise: ExerciseId;
  /** Knee angle for a squat, elbow angle for a press or curl. */
  angle: number;
  /** Trunk lean in degrees. */
  lean: number;
  /** Knees pushed in, as a share of stance width. */
  cave?: number;
  /** Upper arm forward of the trunk in a curl, degrees. */
  drift?: number;
}
export interface Camera { yaw: number; width: number; height: number; noise?: () => number }

const L = { shin: 0.43, thigh: 0.42, trunk: 0.5, neck: 0.19, upper: 0.29, fore: 0.26, foot: 0.2, hips: 0.12, shoulders: 0.18, stance: 0.2 };
const rad = (d: number) => (d * Math.PI) / 180;
type P = [number, number, number]; // x to the lifter's left, y up, z forward

export function pose(m: Move): P[] {
  const pts: P[] = Array.from({ length: 33 }, () => [0, 0, 0]);
  const bend = m.exercise === 'squat' ? 180 - m.angle : 4, shin = rad(bend * 0.36), thigh = rad(bend * 0.64);
  const kneeY = L.shin * Math.cos(shin), kneeZ = L.shin * Math.sin(shin);
  const hipY = kneeY + L.thigh * Math.cos(thigh), hipZ = kneeZ - L.thigh * Math.sin(thigh), lean = rad(m.lean);
  const shY = hipY + L.trunk * Math.cos(lean), shZ = hipZ + L.trunk * Math.sin(lean);
  const headY = shY + L.neck * Math.cos(lean * 0.5), headZ = shZ + L.neck * Math.sin(lean * 0.5) + 0.06;
  for (let i = 0; i <= 10; i++) pts[i] = [i === 0 ? 0 : (i % 2 ? 0.03 : -0.03), headY + (i > 8 ? -0.04 : 0.02), headZ];
  pts[0] = [0, headY, headZ + 0.05];
  for (const s of [0, 1]) pts[7 + s] = [s === 0 ? 0.075 : -0.075, headY + 0.02, headZ - 0.06];
  for (const s of [0, 1]) {
    const side = s === 0 ? 1 : -1, x = side * L.stance, e = rad(m.angle);
    const knee: P = [x * (1 - (m.cave ?? 0)), kneeY, kneeZ], shoulder: P = [side * L.shoulders, shY, shZ];
    pts[27 + s] = [x, 0.07, 0]; pts[29 + s] = [x, 0, -0.05]; pts[31 + s] = [x * 1.15, 0, L.foot];
    pts[25 + s] = knee; pts[23 + s] = [side * L.hips, hipY, hipZ]; pts[11 + s] = shoulder;
    let elbow: P, wrist: P;
    if (m.exercise === 'press') { // forearms stay upright and the elbow angle opens
      elbow = [shoulder[0] + side * L.upper * Math.sin(e), shoulder[1] - L.upper * Math.cos(e), shoulder[2]];
      wrist = [elbow[0], elbow[1] + L.fore, elbow[2]];
    } else if (m.exercise === 'curl') {
      const arm = rad(m.drift ?? 5) - lean, fore = arm + (Math.PI - e);
      elbow = [shoulder[0] + side * 0.03, shoulder[1] - L.upper * Math.cos(arm), shoulder[2] + L.upper * Math.sin(arm)];
      wrist = [elbow[0], elbow[1] - L.fore * Math.cos(fore), elbow[2] + L.fore * Math.sin(fore)];
    } else { // hands on the bar at the shoulders
      elbow = [side * (L.shoulders + 0.12), shoulder[1] - 0.22, shoulder[2] - 0.06];
      wrist = [side * (L.shoulders + 0.1), shoulder[1] + 0.02, shoulder[2] - 0.04];
    }
    pts[13 + s] = elbow; pts[15 + s] = wrist;
    for (const h of [17, 19, 21]) pts[h + s] = [wrist[0], wrist[1] + 0.05, wrist[2]];
  }
  return pts;
}

/** Points the camera at the figure and returns what MediaPipe would report for it. */
export function film(t: number, m: Move, cam: Camera): Frame {
  const pts = pose(m), c = Math.cos(rad(cam.yaw)), s = Math.sin(rad(cam.yaw)), n = cam.noise ?? (() => 0);
  const hip = pts[23].map((v, i) => (v + pts[24][i]) / 2);
  // Facing the camera, your left is on the camera's right, and forward is towards it (smaller z).
  const see = ([x, y, z]: number[]) => ({ x: x * c + z * s, y: -y, z: x * s - z * c });
  const h = see(hip), scale = cam.height * 0.4;
  const world: Landmark[] = pts.map(p => { const q = see(p); return { x: q.x - h.x + n(), y: q.y - h.y + n(), z: q.z - h.z + n() * 2, visibility: 0.95 }; });
  const image: Landmark[] = pts.map(p => { const q = see(p); return { x: cam.width / 2 + q.x * scale, y: cam.height * 0.93 + q.y * scale, z: q.z, visibility: 0.95 }; });
  return { t, image, world };
}

export interface ScriptedRep { peak: number; down: number; up: number; pause?: number; lean?: number; cave?: number; drift?: number; swing?: number }
export const RESTING: Record<ExerciseId, number> = { squat: 174, press: 75, curl: 165 };

/** The lifter at time `t` of a set made of `reps`. Returns null after the last one. */
export function perform(exercise: ExerciseId, reps: ScriptedRep[], t: number): Move | null {
  const rest = RESTING[exercise], ease = (k: number) => k * k * (3 - 2 * k);
  for (const r of reps) {
    const pause = r.pause ?? 0.5, whole = r.down + r.up + pause;
    if (t < whole) {
      const k = t < r.down ? ease(t / r.down) : t < r.down + r.up ? ease(1 - (t - r.down) / r.up) : 0;
      const usual = exercise === 'squat' ? 6 + 36 * k : 3;
      return { exercise, angle: rest + (r.peak - rest) * k, lean: usual + ((r.lean ?? 0) + (r.swing ?? 0)) * k, cave: (r.cave ?? 0) * k, drift: 5 + (r.drift ?? 0) * k };
    }
    t -= whole;
  }
  return null;
}
export const still = (exercise: ExerciseId): Move => ({ exercise, angle: RESTING[exercise], lean: exercise === 'squat' ? 6 : 3 });
