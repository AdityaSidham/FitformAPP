// Decides whether to speak about form, and about what. Less is more: one thing at a time.
import type { FaultId } from './exercises';

const EVERY = 2; // reps between form cues
const REPEATS = 3; // times to say the same thing in a set before letting it go

export class CuePicker {
  private rep = 0;
  private lastCue = -EVERY;
  private said = new Map<FaultId, number>();
  private open: FaultId | null = null; // the fault we last spoke about and haven't seen fixed

  /** Returns a line key, or null to stay quiet. Faults come worst first. */
  next(faults: FaultId[], full: boolean): string | null {
    this.rep++;
    const fault = faults[0];
    if (!fault) {
      if (!this.open) return null;
      this.open = null;
      return 'praise.fixed';
    }
    // A rep that didn't count always gets a reason. Silence would leave you guessing.
    if (full && this.rep - this.lastCue < EVERY) return null;
    const times = this.said.get(fault) ?? 0;
    if (full && times >= REPEATS) return null;
    this.said.set(fault, times + 1);
    this.lastCue = this.rep;
    this.open = fault;
    return `cue.${fault}`;
  }
}
