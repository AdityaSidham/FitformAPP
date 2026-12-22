// Decides whether to speak about form, and about what. Less is more: one thing at a time, and only when it's sure.
import type { FaultId } from './exercises';

const EVERY = 2; // reps between form cues
const REPEATS = 3; // times to say the same thing in a set before letting it go
const RECENT = 3; // a mistake has to show in two of this many reps before it's called one

export class CuePicker {
  private rep = 0;
  private lastCue = -EVERY;
  private said = new Map<FaultId, number>();
  private open: FaultId | null = null; // the fault we last spoke about and haven't seen fixed
  private recent: FaultId[][] = [];

  /** `line` is a line key, or null to stay quiet. `sure` lists the mistakes that are clear enough to show. Faults come worst first. */
  next(faults: FaultId[], full: boolean): { line: string | null; sure: FaultId[] } {
    this.rep++;
    this.recent.push(faults); if (this.recent.length > RECENT) this.recent.shift();
    // Any camera is wrong now and then, so one odd rep isn't a mistake yet. A rep that didn't count always gets a reason.
    const sure = faults.filter((f, i) => (!full && i === 0) || this.recent.filter(r => r.includes(f)).length >= 2), fault = sure[0], quiet = { line: null, sure };
    if (!fault) {
      if (!this.open || faults.includes(this.open)) return quiet;
      this.open = null;
      return { line: 'praise.fixed', sure };
    }
    if (full && this.rep - this.lastCue < EVERY) return quiet;
    const times = this.said.get(fault) ?? 0;
    if (full && times >= REPEATS) return quiet;
    this.said.set(fault, times + 1);
    this.lastCue = this.rep;
    this.open = fault;
    return { line: `cue.${fault}`, sure };
  }
}
