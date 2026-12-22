import type { ExerciseId, FaultId } from '../src/engine/exercises';
import type { ScriptedRep } from '../src/engine/figure';

export const VIEW = { side: 90, angle: 40, front: 0 };
/** One way to get each fault wrong. */
export const WRONG: [ExerciseId, FaultId, Partial<ScriptedRep>][] = [
  ['squat', 'shallow', { peak: 118 }], ['squat', 'knees', { cave: 0.45 }], ['squat', 'lean', { lean: 26 }], ['squat', 'dive', { down: 0.3 }],
  ['deadlift', 'hinge', { peak: 122 }], ['deadlift', 'stand', { from: 161 }], ['deadlift', 'away', { drift: 38 }],
  ['press', 'lockout', { peak: 140 }], ['press', 'arch', { lean: -30 }],
  ['curl', 'short', { peak: 80 }], ['curl', 'swing', { swing: 24 }], ['curl', 'elbows', { drift: 48 }],
  ['row', 'pull', { peak: 106 }], ['row', 'rise', { lean: -26 }], ['lunge', 'shallow', { peak: 116 }], ['lunge', 'lean', { lean: 34 }],
  ['raise', 'raise', { peak: 63 }], ['raise', 'swing', { swing: 20 }], ['pushup', 'chest', { peak: 110 }], ['pushup', 'sag', { sag: 0.17 }], ['pushup', 'pike', { sag: -0.2 }],
  ['jack', 'reach', { peak: 108 }], ['jack', 'wide', { cave: 0.9 }], ['situp', 'sit', { peak: 44 }], ['bridge', 'drive', { peak: 154 }],
];
