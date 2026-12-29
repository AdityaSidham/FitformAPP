// The drawn lifter's workout, for the demo and the tests: it makes mistakes, hears about them and fixes them.
import { film, perform, still, type Camera, type ScriptedRep } from './figure';
import type { Frame } from './geometry';
import type { Block, Session } from './session';

export const DEMO: { plan: Block[]; sets: ScriptedRep[][] } = {
  plan: [{ exercise: 'squat', sets: 2, reps: 6, rest: 20, weight: 100 }, { exercise: 'curl', sets: 1, reps: 5, rest: 10, weight: 30 }],
  sets: [
    [{ peak: 88, down: 1.4, up: 1.1 }, { peak: 116, down: 1.2, up: 1, pause: 2.4 }, { peak: 86, down: 1.5, up: 1.2, pause: 1 }, { peak: 86, down: 1.5, up: 1.2, cave: 0.45, pause: 1 }, { peak: 86, down: 1.5, up: 1.2, cave: 0.45, pause: 2.4 }, { peak: 84, down: 1.5, up: 1.2 }, { peak: 79, down: 1.5, up: 1.4 }], // the last one is the best
    [{ peak: 85, down: 1.4, up: 1 }, { peak: 82, down: 1.4, up: 1 }, { peak: 78, down: 1.4, up: 1 }, { peak: 82, down: 1.4, up: 1 }, { peak: 85, down: 1.4, up: 1.1 }, { peak: 90, down: 1.4, up: 1.4, lean: 9 }], // the third is the best, and the last one is a tired one
    [{ peak: 38, down: 0.9, up: 1.1 }, { peak: 38, down: 0.9, up: 1.1, swing: 26, pause: 1 }, { peak: 38, down: 0.9, up: 1.1, swing: 26, pause: 1.6 }, { peak: 37, down: 1, up: 1.2 }, { peak: 37, down: 1, up: 1.2 }],
  ],
};

/** Follows a session the way a person would: waits to be called ready, lifts, then rests. */
export class DrawnLifter {
  private set = -1;
  private began: number | null = null;
  constructor(private session: Session, private sets: ScriptedRep[][], private camera: Camera, private delay = 0.6) {}

  /** `listening` holds the first rep until the coach has finished talking. */
  frame(t: number, listening = false): Frame {
    const { phase, current: { exercise } } = this.session;
    if (phase !== 'ready' && phase !== 'set') this.began = null;
    else if (this.began === null && !listening) { this.set++; this.began = t + this.delay; }
    const move = this.began !== null && t >= this.began ? perform(exercise, this.sets[this.set] ?? [], t - this.began) : null;
    return film(t, move ?? still(exercise), this.camera);
  }
}

/** Free mode's demo: squats with one short rep, then jumping jacks, with no word about what's coming. */
export function wander(t: number, camera: Camera): Frame {
  const squats: ScriptedRep[] = [84, 84, 85, 84, 112, 85, 84].map(peak => ({ peak, down: 1.2, up: 1 })), jacks: ScriptedRep[] = Array.from({ length: 9 }, () => ({ peak: 158, down: 0.55, up: 0.55, pause: 0.12 })), from = 6.5, then = 32;
  const move = t < from ? null : t < then ? perform('squat', squats, t - from) : perform('jack', jacks, t - then);
  return film(t, move ?? still(t < then - 2 ? 'squat' : 'jack'), camera);
}
