// What each exercise measures, and what counts as a rep or a fault.
import { J, angleAt, bothSides, len, mid, sub, trunkLean, type Landmark } from './geometry';

export type ExerciseId = 'squat' | 'deadlift' | 'press' | 'curl' | 'row' | 'lunge' | 'raise' | 'pushup' | 'jack' | 'situp' | 'bridge' | 'plank';
export type FaultId =
  | 'shallow' | 'knees' | 'lean' | 'dive' | 'lockout' | 'arch' | 'short' | 'swing' | 'elbows'
  | 'hinge' | 'stand' | 'away' | 'pull' | 'rise' | 'raise' | 'chest' | 'sag' | 'pike' | 'reach' | 'wide' | 'sit' | 'drive';

/** Everything read from one frame. Angles in degrees. Lengths are a share of the body's own, so size and distance don't matter. */
export interface Measures {
  lean: number; elbow: number; knee: number; hip: number;
  /** Upper arm against the trunk: 0 hanging by your side, 180 straight overhead. */
  arm: number;
  /** The more bent knee of the two. */
  lead: number;
  /** How far the hips hang below the line from shoulders to ankles. Negative is above it. */
  sag: number;
  /** Gap between the feet, against the length of a leg. */
  feet: number;
  /** How far the arms slope away from hanging straight down. */
  hang: number;
}

/** Everything measured over one rep. Times in seconds. */
/** A rep that may have gone this many degrees further than any frame shows wasn't seen well enough to time, or to compare others with. */
export const BLUR = 12;

export interface Rep {
  full: boolean;
  start: number; peak: number; end: number;
  /** The longest gap between frames on the way in and at the turn. Timings can't be trusted to better than this. */
  gap: number;
  /** The driving joint's angle at its furthest point. */
  extreme: number;
  /** How many degrees further it could have gone between two frames. Close to 0 when the camera keeps up. */
  missed: number;
  /** At the start, at the furthest point, and the most and least reached in between. */
  first: Measures; far: Measures; most: Measures; least: Measures;
  /** The best the body got back to after the rep. */
  back: Measures;
  /** Knee gap at the deepest point divided by the gap when standing. Undefined unless you face the camera. */
  kneeRatio?: number;
}

export type Hold = 'back' | 'over' | 'under' | 'each' | 'none';
export interface Exercise {
  id: ExerciseId;
  name: string;
  /** What the weight is and how it's held. Left out when the exercise has no weighted version. */
  weight?: { hold: Hold; start: number; most: number; step: number };
  /** True when it can be done with empty hands. */
  free: boolean;
  /** Where to stand so the camera can judge it. */
  stand: 'side' | 'front' | 'angle';
  /** Landmarks the camera must see, as [left, right] pairs. One good side is enough. */
  needs: readonly (readonly number[])[];
  /** Which measurement drives the rep. */
  drive: keyof Measures;
  /** -1 when the angle closes as you work (squat, curl), 1 when it opens (press). */
  dir: 1 | -1;
  /** In order: back at the start, moving, a real attempt, full range. */
  rest: number; begin: number; attempt: number; full: number;
  /** The depth slider: the easiest and hardest target. */
  depth?: [number, number];
  /** Say the number at the hard end (press lockout) or once you're back at the start (squat, curl). */
  countAt: 'peak' | 'return';
  /** True when the way in is the lowering half, as in a squat. */
  lowersFirst: boolean;
  /** Timed instead of counted. The position is right while `drive` stays past `full`. */
  timed?: boolean;
  /** False when the body isn't in a position this exercise uses, such as arms hanging during a press. */
  valid(m: Measures, w: Landmark[]): boolean;
  /** Worst first. `usual` is how far you leaned in the first reps of the set, or Infinity when there's nothing to compare with. */
  faults(rep: Rep, usual: number): FaultId[];
}

/** Average height of a pair of joints, up being positive. */
const height = (w: Landmark[], pair: readonly number[]) => -(w[pair[0]].y + w[pair[1]].y) / 2;
const DOWN = { x: 0, y: 1, z: 0 }, ZERO = { x: 0, y: 0, z: 0 };
const pick = (...list: (FaultId | false)[]) => list.filter(Boolean) as FaultId[];

export function measure(w: Landmark[]): Measures {
  const shoulders = mid(w[J.shoulder[0]], w[J.shoulder[1]]), hips = mid(w[J.hip[0]], w[J.hip[1]]), ankles = mid(w[J.ankle[0]], w[J.ankle[1]]);
  const knees = [0, 1].map(s => angleAt(w[J.hip[s]], w[J.knee[s]], w[J.ankle[s]])), line = sub(ankles, shoulders), long = len(line) || 1, to = sub(hips, shoulders);
  const along = (to.x * line.x + to.y * line.y + to.z * line.z) / (long * long), on = { x: shoulders.x + line.x * along, y: shoulders.y + line.y * along, z: shoulders.z + line.z * along }, off = sub(hips, on);
  const leg = [0, 1].reduce((sum, s) => sum + len(sub(w[J.hip[s]], w[J.knee[s]])) + len(sub(w[J.knee[s]], w[J.ankle[s]])), 0) / 2 || 1;
  const better = w[J.wrist[0]].visibility >= w[J.wrist[1]].visibility ? 0 : 1;
  return {
    lean: trunkLean(w), elbow: bothSides(w, J.shoulder, J.elbow, J.wrist), knee: bothSides(w, J.hip, J.knee, J.ankle), hip: bothSides(w, J.shoulder, J.hip, J.knee), arm: bothSides(w, J.hip, J.shoulder, J.elbow),
    lead: Math.min(...knees), sag: (len(off) * Math.sign(off.y || 1)) / long, feet: len(sub(w[J.ankle[0]], w[J.ankle[1]])) / leg,
    hang: angleAt(sub(w[J.wrist[better]], w[J.shoulder[better]]), ZERO, DOWN),
  };
}

const LEGS = [J.shoulder, J.hip, J.knee, J.ankle] as const, ARMS = [J.hip, J.shoulder, J.elbow, J.wrist] as const;
/** Past this the hips are out of line in a push-up or plank. */
const SAG = 0.075, PIKE = -0.095;

export const EXERCISES: Record<ExerciseId, Exercise> = {
  squat: {
    id: 'squat', name: 'Squat', weight: { hold: 'back', start: 60, most: 200, step: 2.5 }, free: true, stand: 'angle', needs: LEGS,
    drive: 'knee', dir: -1, rest: 155, begin: 145, attempt: 132, full: 100, depth: [115, 75], countAt: 'return', lowersFirst: true,
    valid: m => m.lean < 85,
    faults: (r, usual) => pick(
      !r.full && 'shallow',
      r.kneeRatio !== undefined && r.kneeRatio < 0.75 && 'knees',
      (r.far.lean > 62 || r.far.lean > usual + 16) && 'lean',
      r.full && r.missed < BLUR && r.peak - r.start < 0.5 - r.gap / 2 && 'dive',
    ),
  },
  deadlift: {
    id: 'deadlift', name: 'Deadlift', weight: { hold: 'over', start: 80, most: 240, step: 2.5 }, free: false, stand: 'side', needs: [...LEGS, J.wrist],
    drive: 'hip', dir: -1, rest: 155, begin: 145, attempt: 130, full: 112, countAt: 'return', lowersFirst: true,
    valid: (m, w) => height(w, J.wrist) < height(w, J.shoulder) - 0.2 && m.lean < 100,
    faults: r => pick(!r.full && 'hinge', r.far.hang > 24 && r.far.lean > 25 && 'away', r.back.hip < 163 && 'stand'),
  },
  press: {
    id: 'press', name: 'Shoulder press', weight: { hold: 'over', start: 30, most: 120, step: 2.5 }, free: false, stand: 'angle', needs: ARMS,
    drive: 'elbow', dir: 1, rest: 105, begin: 115, attempt: 128, full: 158, countAt: 'peak', lowersFirst: false,
    valid: (_, w) => height(w, J.wrist) > height(w, J.shoulder) - 0.05,
    faults: (r, usual) => pick(!r.full && 'lockout', (r.most.lean > 24 || r.most.lean > Math.max(14, usual + 10)) && 'arch'),
  },
  curl: {
    id: 'curl', name: 'Curl', weight: { hold: 'under', start: 25, most: 80, step: 2.5 }, free: false, stand: 'angle', needs: ARMS,
    drive: 'elbow', dir: -1, rest: 148, begin: 135, attempt: 100, full: 55, countAt: 'return', lowersFirst: false,
    valid: (m, w) => height(w, J.wrist) < height(w, J.shoulder) + 0.12 && m.lean < 45,
    faults: r => pick(!r.full && 'short', r.most.lean - r.first.lean > 14 && 'swing', r.far.arm > 42 && 'elbows'),
  },
  row: {
    id: 'row', name: 'Bent-over row', weight: { hold: 'over', start: 40, most: 140, step: 2.5 }, free: false, stand: 'side', needs: ARMS,
    drive: 'elbow', dir: -1, rest: 145, begin: 134, attempt: 115, full: 95, countAt: 'return', lowersFirst: false,
    valid: m => m.lean > 22,
    faults: r => pick(!r.full && 'pull', r.first.lean - r.least.lean > 16 && 'rise'),
  },
  lunge: {
    id: 'lunge', name: 'Lunge', weight: { hold: 'each', start: 10, most: 40, step: 1 }, free: true, stand: 'side', needs: LEGS,
    drive: 'lead', dir: -1, rest: 141, begin: 134, attempt: 124, full: 108, depth: [120, 88], countAt: 'return', lowersFirst: true,
    valid: m => m.lean < 70,
    faults: r => pick(!r.full && 'shallow', r.far.lean > 32 && 'lean'),
  },
  raise: {
    id: 'raise', name: 'Lateral raise', weight: { hold: 'each', start: 6, most: 25, step: 1 }, free: false, stand: 'front', needs: ARMS,
    drive: 'arm', dir: 1, rest: 32, begin: 40, attempt: 54, full: 74, countAt: 'return', lowersFirst: false,
    valid: m => m.elbow > 110 && m.lean < 40,
    faults: r => pick(!r.full && 'raise', r.most.lean - r.first.lean > 13 && 'swing'),
  },
  pushup: {
    id: 'pushup', name: 'Push-up', free: true, stand: 'side', needs: [J.shoulder, J.elbow, J.wrist, J.hip],
    drive: 'elbow', dir: -1, rest: 146, begin: 137, attempt: 120, full: 100, depth: [115, 75], countAt: 'return', lowersFirst: true,
    valid: (m, w) => m.lean > 48 && height(w, J.wrist) < height(w, J.shoulder),
    faults: r => pick(!r.full && 'chest', r.far.sag > SAG && 'sag', r.far.sag < PIKE && 'pike'),
  },
  jack: {
    id: 'jack', name: 'Jumping jack', free: true, stand: 'front', needs: LEGS,
    drive: 'arm', dir: 1, rest: 45, begin: 60, attempt: 85, full: 128, countAt: 'return', lowersFirst: false,
    valid: m => m.lean < 40,
    faults: r => pick(!r.full && 'reach', r.full && r.most.feet - r.least.feet < 0.22 && 'wide'),
  },
  situp: {
    id: 'situp', name: 'Sit-up', free: true, stand: 'side', needs: [J.shoulder, J.hip, J.knee],
    drive: 'lean', dir: -1, rest: 66, begin: 58, attempt: 50, full: 36, countAt: 'return', lowersFirst: false,
    valid: m => m.knee < 150,
    faults: r => pick(!r.full && 'sit'),
  },
  bridge: {
    id: 'bridge', name: 'Glute bridge', free: true, stand: 'side', needs: [J.shoulder, J.hip, J.knee],
    drive: 'hip', dir: 1, rest: 138, begin: 144, attempt: 150, full: 160, countAt: 'return', lowersFirst: false,
    valid: m => m.lean > 48 && m.knee < 140,
    faults: r => pick(!r.full && 'drive'),
  },
  plank: {
    id: 'plank', name: 'Plank', free: true, stand: 'side', needs: [J.shoulder, J.hip, J.knee, J.ankle], timed: true,
    drive: 'hip', dir: 1, rest: 120, begin: 130, attempt: 140, full: 150, countAt: 'return', lowersFirst: false,
    valid: (m, w) => m.lean > 55 && m.knee > 140 && height(w, J.shoulder) > height(w, J.wrist),
    faults: r => pick(r.far.sag > SAG && 'sag', r.far.sag < PIKE && 'pike'),
  },
};
export const ALL = Object.values(EXERCISES);

/** The exercise with your own depth as the target. */
export function withDepth(ex: Exercise, depth?: number): Exercise {
  if (!ex.depth || depth === undefined) return ex;
  const full = Math.min(ex.depth[0], Math.max(ex.depth[1], depth));
  return { ...ex, full, attempt: Math.max(ex.attempt, full + 8) };
}

/** How well the camera sees the joints that matter, on its better side. 0 to 1. */
export function confidence(ex: Exercise, w: Landmark[]): number {
  return Math.max(...[0, 1].map(s => Math.min(...ex.needs.map(pair => w[pair[s]].visibility))));
}
