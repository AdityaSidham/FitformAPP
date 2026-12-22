// The drawn lifter's workout, for the demo and the tests: it makes mistakes, hears about them and fixes them.
import { film, perform, still, type Camera, type ScriptedRep } from './figure';
import type { Frame } from './geometry';
import type { Block, Session } from './session';

export const DEMO: { plan: Block[]; sets: ScriptedRep[][] } = {
  plan: [{ exercise: 'squat', sets: 2, reps: 4, rest: 13 }, { exercise: 'curl', sets: 1, reps: 4, rest: 10 }],
  sets: [
    [{ peak: 88, down: 1.2, up: 0.9 }, { peak: 116, down: 1, up: 0.8, pause: 0.9 }, { peak: 119, down: 1, up: 0.8, pause: 1.2 }, { peak: 86, down: 1.3, up: 1, pause: 1.1 }, { peak: 84, down: 1.3, up: 1 }, { peak: 84, down: 1.3, up: 1.3 }],
    [{ peak: 86, down: 1.3, up: 0.9 }, { peak: 84, down: 1.3, up: 0.9 }, { peak: 83, down: 1.3, up: 1 }, { peak: 82, down: 1.4, up: 1.4 }],
    [{ peak: 38, down: 0.9, up: 1.1 }, { peak: 38, down: 0.9, up: 1.1, swing: 26, pause: 1.1 }, { peak: 37, down: 1, up: 1.2, pause: 1 }, { peak: 37, down: 1, up: 1.2 }],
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
