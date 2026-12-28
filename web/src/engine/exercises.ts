// What each exercise measures, and what counts as a rep or a fault.
import { J, angleAt, bothSides, len, mid, sub, trunkLean, type Landmark } from './geometry';

export type ExerciseId = 'squat' | 'deadlift' | 'press' | 'curl' | 'row' | 'lunge' | 'raise' | 'pushup' | 'jack' | 'situp' | 'bridge' | 'plank';
export type FaultId =
  | 'shallow' | 'knees' | 'lean' | 'lockout' | 'arch' | 'short' | 'swing' | 'elbows'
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

/** A rep that may have gone this many degrees further than any frame shows wasn't seen well enough to time, or to compare others with. */
export const BLUR = 12;

/** Everything measured over one rep. Times in seconds. */
export interface Rep {
  full: boolean;
  start: number; peak: number; end: number;
  /** The longest gap between frames on the way in and at the turn. Timings can't be trusted to better than this. */
  gap: number;
  /** The same for the way back. */
  gapBack: number;
  /** The driving joint's angle at its furthest point. */
  extreme: number;
  /** How many degrees further it could have gone between two frames. Close to 0 when the camera keeps up. */
  missed: number;
  /** At the start, at the furthest point, and the most and least reached in between. */
  first: Measures; far: Measures; most: Measures; least: Measures;
  /** The best the body got back to after the rep. */
  back: Measures;
  /** How far you were turned away from the camera, in degrees. 0 is facing it. */
  turned: number;
  /** The driving joint's angle in your own start position. */
  home: number;
  /** How well the ankles could be seen, 0 to 1. */
  feet: number;
  /** Knee gap at the deepest point divided by the gap when standing. Undefined unless you face the camera. */
  kneeRatio?: number;
  /** It counted, but how far the joint went couldn't be seen. */
  blind?: boolean;
}

/** What the camera says about a mistake: it was made, it wasn't, or null when that doesn't show from where it stands. */
export type Check = boolean | null;

/** What the app can promise, from sets by real people that somebody else had counted (eval/README.md).
 *  `checked`: it counts well enough to correct you too. `counts`: it doesn't yet, so it counts and says nothing about form.
 *  `new`: there were no such sets for this exercise. */
export type Trust = 'checked' | 'counts' | 'new';
/** A bar: `back` across the shoulders, `over` and `under` in the hands by which way the palms face.
 *  A pair of dumbbells: `each` with the palms facing in, `eachOver` and `eachUnder` like the bar. `none`: empty hands. */
export type Hold = 'back' | 'over' | 'under' | 'each' | 'eachOver' | 'eachUnder' | 'none';
export type Kit = 'bar' | 'pair';
/** In kilograms. For a pair of dumbbells it's the weight of one. */
export interface Gear { hold: Hold; start: number; least: number; most: number; step: number }
export interface Exercise {
  id: ExerciseId;
  name: string;
  /** What it can be done with, and how that's held. Left out when the exercise has no weighted version. */
  weight?: Partial<Record<Kit, Gear>>;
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
  /** Degrees short of full that still count. The camera isn't more exact than this. */
  grace: number;
  /** Both arms work together, and this is the joint they share: shoulder, elbow, wrist or hip, shoulder, elbow. One hand going up alone isn't a rep. */
  together?: readonly (readonly number[])[];
  /** The share of your height the hips have to drop, which is what tells a lunge from a step. */
  drop?: number;
  /** False when it was some other movement: drinking looks like a curl until you see where the elbows went. */
  real?(rep: Rep): boolean;
  /** Done on the floor, where a body changes shape too much to tell whether it's crossing the room. */
  lying?: boolean;
  /** False when the camera's side doesn't show how far the joint went. */
  judge?(rep: Rep): boolean;
  trust: Trust;
  /** What the rep network calls it, when it has learned this exercise from real people. */
  net?: string;
  /** The depth slider: the easiest and hardest target. */
  depth?: [number, number];
  /** Say the number at the hard end (press lockout) or once you're back at the start (squat, curl). */
  countAt: 'peak' | 'return';
  /** True when the way in is the lowering half, as in a squat. */
  lowersFirst: boolean;
  /** Meant to be quick, so nothing about it is too fast. */
  brisk?: boolean;
  /** Timed instead of counted. The position is right while `drive` stays past `full`. */
  timed?: boolean;
  /** False when the body isn't in a position this exercise uses, such as arms hanging during a press. */
  valid(m: Measures, w: Landmark[]): boolean;
  /** Every mistake it has, worst first. `usual` is how far you leaned in the first reps of the set, or Infinity when there's nothing to compare with. */
  checks(rep: Rep, usual: number): Partial<Record<FaultId, Check>>;
}

/** Average height of a pair of joints, up being positive. */
const height = (w: Landmark[], pair: readonly number[]) => -(w[pair[0]].y + w[pair[1]].y) / 2;
const DOWN = { x: 0, y: 1, z: 0 }, ZERO = { x: 0, y: 0, z: 0 };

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
const ELBOW = [J.shoulder, J.elbow, J.wrist] as const, ARM = [J.hip, J.shoulder, J.elbow] as const;
/** From straight ahead the camera can't tell leaning forward from standing tall. */
const side = (r: Rep) => (r.turned ?? 90) > 25;
/** Past this the hips are out of line in a push-up or plank. */
const bar = (hold: Hold, start: number, most: number): Gear => ({ hold, start, least: 20, most, step: 2.5 }), pair = (hold: Hold, start: number, most: number): Gear => ({ hold, start, least: 1, most, step: 1 });
/** The way an exercise is loaded: with the kit asked for if it has one, otherwise with the only one it has. */
export const gear = (ex: ExerciseId, kit: Kit = 'bar'): Gear | undefined => { const w = EXERCISES[ex].weight; return w?.[kit] ?? w?.bar ?? w?.pair; };
export const kits = (ex: ExerciseId): Kit[] => (['bar', 'pair'] as Kit[]).filter(k => EXERCISES[ex].weight?.[k]);

const SAG = 0.075, PIKE = -0.095;

export const EXERCISES: Record<ExerciseId, Exercise> = {
  squat: {
    id: 'squat', name: 'Squat', trust: 'checked', weight: { bar: bar('back', 60, 200), pair: pair('each', 10, 50) }, free: true, stand: 'angle', needs: LEGS,
    drive: 'knee', dir: -1, rest: 155, begin: 145, attempt: 132, full: 100, grace: 8, net: 'squat', depth: [115, 75], countAt: 'return', lowersFirst: true,
    valid: m => m.lean < 85,
    checks: (r, usual) => ({
      shallow: !r.full,
      knees: r.kneeRatio === undefined ? null : r.kneeRatio < 0.75,
      lean: side(r) && r.far.lean < 78 ? r.far.lean > 64 || r.far.lean > usual + 18 : null, // past 78 it's the tracker that fell over
    }),
  },
  deadlift: {
    id: 'deadlift', name: 'Deadlift', trust: 'new', weight: { bar: bar('over', 80, 240), pair: pair('eachOver', 15, 60) }, free: false, stand: 'side', needs: [...LEGS, J.wrist],
    drive: 'hip', dir: -1, rest: 155, begin: 145, attempt: 130, full: 112, grace: 5, countAt: 'return', lowersFirst: true,
    valid: (m, w) => height(w, J.wrist) < height(w, J.shoulder) - 0.2 && m.lean < 100,
    checks: r => ({ hinge: !r.full, away: side(r) ? r.far.hang > 26 && r.far.lean > 25 : null, stand: r.back.hip < 163 && r.back.hip < r.home - 4 }),
  },
  press: {
    id: 'press', name: 'Shoulder press', trust: 'new', weight: { bar: bar('over', 30, 120), pair: pair('eachOver', 8, 50) }, free: false, stand: 'angle', needs: ARMS,
    drive: 'elbow', dir: 1, rest: 105, begin: 115, attempt: 128, full: 158, grace: 8, together: ELBOW, countAt: 'peak', lowersFirst: false,
    valid: (_, w) => height(w, J.wrist) > height(w, J.shoulder) - 0.05,
    checks: (r, usual) => ({ lockout: !r.full, arch: side(r) ? r.most.lean > 24 || r.most.lean > Math.max(14, usual + 10) : null }),
  },
  curl: {
    id: 'curl', name: 'Curl', trust: 'new', weight: { bar: bar('under', 25, 80), pair: pair('eachUnder', 6, 40) }, free: false, stand: 'angle', needs: ARMS,
    drive: 'elbow', dir: -1, rest: 148, begin: 135, attempt: 100, full: 55, grace: 10, together: ELBOW, real: r => r.far.arm < 62 && r.far.lean - r.first.lean < 32, countAt: 'return', lowersFirst: false,
    valid: (m, w) => height(w, J.wrist) < height(w, J.shoulder) + 0.12 && m.lean < 45,
    checks: r => ({ short: !r.full, swing: r.most.lean - r.first.lean > (side(r) ? 16 : 21), elbows: r.far.arm > 44 }),
  },
  row: {
    id: 'row', name: 'Bent-over row', trust: 'new', weight: { bar: bar('over', 40, 140), pair: pair('each', 10, 60) }, free: false, stand: 'side', needs: ARMS,
    drive: 'elbow', dir: -1, rest: 145, begin: 134, attempt: 115, full: 95, grace: 6, together: ELBOW, countAt: 'return', lowersFirst: false,
    valid: m => m.lean > 22,
    checks: r => ({ pull: !r.full, rise: side(r) ? r.first.lean - r.least.lean > 16 : null }),
  },
  lunge: {
    id: 'lunge', name: 'Lunge', trust: 'new', weight: { pair: pair('each', 10, 50) }, free: true, stand: 'side', needs: LEGS,
    drive: 'lead', dir: -1, rest: 141, begin: 134, attempt: 124, full: 108, grace: 4, drop: 0.1, real: r => r.far.lean < 48, depth: [120, 88], countAt: 'return', lowersFirst: true,
    valid: m => m.lean < 70,
    checks: r => ({ shallow: !r.full, lean: side(r) ? r.far.lean > 34 : null }),
  },
  raise: {
    id: 'raise', name: 'Lateral raise', trust: 'new', weight: { pair: pair('each', 6, 25) }, free: false, stand: 'front', needs: ARMS,
    drive: 'arm', dir: 1, rest: 32, begin: 40, attempt: 54, full: 74, grace: 3, together: ARM, countAt: 'return', lowersFirst: false,
    valid: m => m.elbow > 110 && m.lean < 40,
    checks: r => ({ raise: !r.full }), // you face the camera, and from there it can't see swinging
  },
  pushup: {
    id: 'pushup', name: 'Push-up', trust: 'counts', free: true, stand: 'side', needs: [J.shoulder, J.elbow, J.wrist, J.hip],
    drive: 'elbow', dir: -1, rest: 146, begin: 137, attempt: 120, full: 100, grace: 8, net: 'pushup', lying: true, judge: r => r.turned > 40, depth: [115, 75], countAt: 'return', lowersFirst: true,
    valid: (m, w) => m.lean > 48 && height(w, J.wrist) < height(w, J.shoulder),
    checks: r => ({ chest: !r.full, sag: r.far.sag > SAG, pike: r.far.sag < PIKE }),
  },
  jack: {
    id: 'jack', name: 'Jumping jack', trust: 'checked', free: true, stand: 'front', needs: ARMS,
    drive: 'arm', dir: 1, rest: 45, begin: 60, attempt: 85, full: 128, grace: 12, net: 'jack', brisk: true, countAt: 'return', lowersFirst: false,
    valid: m => m.lean < 40,
    checks: r => ({ reach: !r.full, wide: r.full && r.turned < 45 && r.feet > 0.6 && r.gap < 0.16 ? r.most.feet - r.least.feet < 0.24 : null }),
  },
  situp: {
    id: 'situp', name: 'Sit-up', trust: 'counts', free: true, stand: 'side', needs: [J.shoulder, J.hip, J.knee],
    drive: 'lean', dir: -1, rest: 66, begin: 58, attempt: 50, full: 36, grace: 6, net: 'situp', lying: true, judge: r => r.turned > 50 && r.first.lean > 62 && r.extreme < 56, countAt: 'return', lowersFirst: false,
    valid: m => m.knee < 150,
    checks: r => ({ sit: !r.full }),
  },
  bridge: {
    id: 'bridge', name: 'Glute bridge', trust: 'new', free: true, stand: 'side', needs: [J.shoulder, J.hip, J.knee],
    drive: 'hip', dir: 1, rest: 138, begin: 144, attempt: 150, full: 160, grace: 4, lying: true, countAt: 'return', lowersFirst: false,
    valid: m => m.lean > 48 && m.knee < 140,
    checks: r => ({ drive: !r.full }),
  },
  plank: {
    id: 'plank', name: 'Plank', trust: 'new', free: true, stand: 'side', needs: [J.shoulder, J.hip, J.knee, J.ankle], timed: true,
    drive: 'hip', dir: 1, rest: 120, begin: 130, attempt: 140, full: 150, grace: 0, countAt: 'return', lowersFirst: false,
    valid: (m, w) => m.lean > 55 && m.knee > 140 && height(w, J.shoulder) > height(w, J.wrist),
    checks: r => ({ sag: r.far.sag > SAG, pike: r.far.sag < PIKE }),
  },
};
export const ALL = Object.values(EXERCISES);

/** The exercise with your own depth as the target. */
export function withDepth(ex: Exercise, depth?: number): Exercise {
  if (!ex.depth || depth === undefined) return ex;
  const full = Math.min(ex.depth[0], Math.max(ex.depth[1], depth));
  return { ...ex, full, attempt: Math.max(ex.attempt, full + 8) };
}

/** The mistakes in a rep, worst first. */
export const mistakes = (ex: Exercise, r: Rep, usual: number) => (Object.entries(ex.checks(r, usual)) as [FaultId, Check][]).filter(([, made]) => made).map(([id]) => id);
/** Mistakes that stop a rep from counting. */
export const RANGE: FaultId[] = ['shallow', 'lockout', 'short', 'hinge', 'pull', 'raise', 'chest', 'reach', 'sit', 'drive'];

const QUICK = 0.5, FALL = 0.35; // seconds
/** Quick on the way down. A third of the squats in real workout videos are, so it's worth a tip and no more. */
export const rushed = (ex: Exercise, r: Rep) => ex.lowersFirst && r.full && r.missed < BLUR && r.peak - r.start < QUICK - r.gap / 2;
/** Went down about as fast as falling would take, or let the weight do that. */
export function dropped(ex: Exercise, r: Rep): Check {
  if (ex.brisk || r.blind || r.missed >= BLUR) return null;
  return (ex.lowersFirst ? r.peak - r.start + r.gap / 2 : r.end - r.peak + r.gapBack / 2) < FALL ? (r.full ? true : null) : false; // a short way down takes less time anyway
}

/** How well the camera sees the joints that matter, on its better side. 0 to 1. */
export function confidence(ex: Exercise, w: Landmark[]): number {
  return Math.max(...[0, 1].map(s => Math.min(...ex.needs.map(pair => w[pair[s]].visibility))));
}
