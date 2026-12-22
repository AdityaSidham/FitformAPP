// What each exercise measures, and what counts as a rep or a fault.
import { J, bothSides, trunkLean, type Landmark } from './geometry';

export type ExerciseId = 'squat' | 'press' | 'curl';
export type FaultId = 'shallow' | 'knees' | 'lean' | 'dive' | 'lockout' | 'arch' | 'short' | 'swing' | 'elbows';

/** Everything measured over one rep. Angles in degrees, times in seconds. */
export interface Rep {
  full: boolean;
  start: number; peak: number; end: number;
  /** The longest gap between frames on the way in. Timings can't be trusted to better than this. */
  gap: number;
  /** The driving joint's angle at its furthest point. */
  extreme: number;
  leanStart: number; leanPeak: number; leanMax: number;
  /** Knee gap at the deepest point divided by the gap when standing. Undefined unless you face the camera. */
  kneeRatio?: number;
  /** Angle between the upper arm and the trunk at the furthest point. */
  armPeak: number;
}

export interface Exercise {
  id: ExerciseId;
  name: string;
  /** Landmarks the camera must see, as [left, right] pairs. One good side is enough. */
  needs: readonly (readonly number[])[];
  /** The joint angle that drives the rep. */
  angle(w: Landmark[]): number;
  /** -1 when the angle closes as you work (squat, curl), 1 when it opens (press). */
  dir: 1 | -1;
  /** In order: back at the start, moving, a real attempt, full range. */
  rest: number; begin: number; attempt: number; full: number;
  /** Say the number at the hard end (press lockout) or once you're back at the start (squat, curl). */
  countAt: 'peak' | 'return';
  /** False when the body isn't in a position this exercise uses, such as arms hanging during a press. */
  valid(w: Landmark[]): boolean;
  /** Worst first. `usual` is your lean over the first two reps of the set, or Infinity until those are done. */
  faults(rep: Rep, usual: number): FaultId[];
}

const elbow = (w: Landmark[]) => bothSides(w, J.shoulder, J.elbow, J.wrist);
/** Average height of a pair of joints, up being positive. */
const height = (w: Landmark[], pair: readonly number[]) => -(w[pair[0]].y + w[pair[1]].y) / 2;

export const EXERCISES: Record<ExerciseId, Exercise> = {
  squat: {
    id: 'squat', name: 'Squat',
    needs: [J.shoulder, J.hip, J.knee, J.ankle],
    angle: w => bothSides(w, J.hip, J.knee, J.ankle),
    dir: -1, rest: 155, begin: 145, attempt: 132, full: 100, countAt: 'return',
    valid: w => trunkLean(w) < 85,
    faults: (r, usual) => [
      !r.full && 'shallow',
      r.kneeRatio !== undefined && r.kneeRatio < 0.75 && 'knees',
      (r.leanPeak > 62 || r.leanPeak > usual + 14) && 'lean',
      r.full && r.peak - r.start < 0.5 - r.gap / 2 && 'dive',
    ].filter(Boolean) as FaultId[],
  },
  press: {
    id: 'press', name: 'Shoulder press',
    needs: [J.hip, J.shoulder, J.elbow, J.wrist],
    angle: elbow,
    dir: 1, rest: 105, begin: 115, attempt: 128, full: 158, countAt: 'peak',
    valid: w => height(w, J.wrist) > height(w, J.shoulder) - 0.05,
    faults: (r, usual) => [
      !r.full && 'lockout',
      (r.leanMax > 24 || r.leanMax > Math.max(14, usual + 10)) && 'arch',
    ].filter(Boolean) as FaultId[],
  },
  curl: {
    id: 'curl', name: 'Curl',
    needs: [J.hip, J.shoulder, J.elbow, J.wrist],
    angle: elbow,
    dir: -1, rest: 148, begin: 135, attempt: 100, full: 55, countAt: 'return',
    valid: w => height(w, J.wrist) < height(w, J.shoulder) + 0.12,
    faults: r => [
      !r.full && 'short',
      r.leanMax - r.leanStart > 14 && 'swing',
      r.armPeak > 42 && 'elbows',
    ].filter(Boolean) as FaultId[],
  },
};

/** Upper arm against the trunk: 0 hanging by your side, 180 straight overhead. */
export const armAngle = (w: Landmark[]) => bothSides(w, J.hip, J.shoulder, J.elbow);

/** How well the camera sees the joints that matter, on its better side. 0 to 1. */
export function confidence(ex: Exercise, w: Landmark[]): number {
  return Math.max(...[0, 1].map(s => Math.min(...ex.needs.map(pair => w[pair[s]].visibility))));
}
