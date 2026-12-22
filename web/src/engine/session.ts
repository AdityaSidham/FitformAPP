// Runs the workout: set up, count, coach, rest, repeat. Takes poses in, gives out things to say and show.
import { CuePicker } from './cues';
import { BLUR, EXERCISES, confidence, measure, withDepth, type ExerciseId, type FaultId, type Rep } from './exercises';
import { Clean } from './clean';
import { J, type Frame } from './geometry';
import { RepCounter } from './reps';

/** `reps` is seconds for a timed exercise. `depth` is the target angle and `weight` is in kilograms. */
export interface Block { exercise: ExerciseId; sets: number; reps: number; rest: number; depth?: number; weight?: number }

/** The facts about one set. The coach may only quote numbers found in here. */
export interface SetSummary {
  exercise: ExerciseId; name: string;
  set: number; sets: number;
  target: number; reps: number; notCounted: number;
  /** Counted in seconds instead of reps. */
  timed?: boolean;
  /** Average angle of the driving joint at its furthest point, and the angle that counts as full. */
  range: number; fullRange: number;
  /** Seconds to lower and to lift, averaged. */
  lowerSeconds: number; liftSeconds: number;
  /** How much slower the last lift was than the fastest, in percent. */
  slowdown: number;
  faults: Partial<Record<FaultId, number>>;
  mainFault: FaultId | null;
}

export type Phase = 'framing' | 'ready' | 'set' | 'rest' | 'done';
export type SessionEvent =
  | { type: 'say'; line: string; urgent?: boolean }
  | { type: 'phase'; phase: Phase }
  | { type: 'rep'; rep: Rep; faults: FaultId[]; reps: number }
  /** A timed exercise going wrong, or coming right again. */
  | { type: 'form'; faults: FaultId[] }
  | { type: 'summary'; summary: SetSummary; previous?: SetSummary };

const HOLD = 1; // seconds of clear view before we call you ready
const NUDGE = 7; // seconds between "step back" reminders
const IDLE = 9; // seconds without moving that end a set early

const mean = (v: number[]) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0);
const BROKEN = 1.2; // seconds out of position before the clock stops
const PAUSED = 6; // seconds: longer than this and you stopped mid-rep, which says nothing about tempo
const round = (v: number, places = 0) => Math.round(v * 10 ** places) / 10 ** places;

export class Session {
  phase: Phase = 'framing';
  block = 0; set = 1; reps = 0;
  restEnds = 0;
  counter!: RepCounter;
  readonly summaries: SetSummary[] = [];

  private cues!: CuePicker;
  private log: { rep: Rep; faults: FaultId[] }[] = [];
  private clearSince: number | null = null;
  private lastNudge = 0;
  private lastMove = 0;
  private warned = false;
  private started = false;
  private held = 0; private before = 0; private brokeAt: number | null = null; private calls = new Set<string>(); private wrong: { fault: FaultId; since: number; told: number } | null = null;

  /** Pass `clean: null` when the frames have been cleaned already. */
  constructor(readonly plan: Block[], private clean: Clean | null = new Clean()) { this.prepare(); }

  get current(): Block { return this.plan[this.block]; }
  exercise = EXERCISES.squat;

  private prepare() {
    this.exercise = withDepth(EXERCISES[this.current.exercise], this.current.depth);
    this.held = 0; this.brokeAt = null; this.calls.clear(); this.wrong = null;
    this.counter = new RepCounter(this.exercise);
    this.cues = new CuePicker();
    this.log = []; this.reps = 0; this.clearSince = null; this.warned = false;
  }

  /** Feed one camera frame. `frame` is null when nobody is in view. */
  tick(t: number, frame: Frame | null): SessionEvent[] {
    const out: SessionEvent[] = [];
    if (this.phase === 'done') return out;
    if (!this.started) {
      this.started = true;
      this.lastNudge = t + 3; // give the welcome time to finish
      out.push({ type: 'phase', phase: 'framing' }, { type: 'say', line: `intro.${this.current.exercise}` });
    }
    const f = frame && (this.clean?.apply(frame) ?? frame);
    if (this.phase === 'framing') this.framing(t, f, out);
    else if (this.phase === 'ready' || this.phase === 'set') this.lifting(t, f, out);
    else this.resting(t, out);
    return out;
  }

  /** Ends the rest early, or ends the set early when lifting. */
  skip(t: number): SessionEvent[] {
    const out: SessionEvent[] = [];
    if (this.phase === 'rest') this.nextSet(t, out);
    else if (this.phase === 'set' || this.phase === 'ready') this.finishSet(t, out, 'set.early');
    return out;
  }

  private to(phase: Phase, out: SessionEvent[]) { this.phase = phase; out.push({ type: 'phase', phase }); }

  private framing(t: number, f: Frame | null, out: SessionEvent[]) {
    const clear = f !== null && confidence(this.exercise, f.world) >= 0.65;
    if (clear) {
      this.clearSince ??= t;
      if (t - this.clearSince >= HOLD) {
        out.push({ type: 'say', line: 'ready' });
        this.lastMove = t;
        this.to('ready', out);
      }
      return;
    }
    this.clearSince = null;
    if (t - this.lastNudge > NUDGE) {
      this.lastNudge = t;
      out.push({ type: 'say', line: f ? `frame.${this.exercise.needs.includes(J.ankle) ? 'feet' : this.exercise.needs.includes(J.knee) ? 'body' : 'arms'}` : 'frame.nobody' });
    }
  }

  private lifting(t: number, f: Frame | null, out: SessionEvent[]) {
    if (this.exercise.timed) return this.holding(t, f, out);
    for (const e of f ? this.counter.update(f) : []) {
      this.lastMove = t;
      if (e.type === 'start' && this.phase === 'ready') this.to('set', out);
      if (e.type === 'count') {
        this.reps++;
        out.push({ type: 'say', line: `count.${this.reps}`, urgent: true });
      }
      if (e.type === 'rep') this.judge(t, e.rep, out);
      if (this.phase === 'rest' || this.phase === 'done') return;
    }
    if (this.phase === 'set' && !this.counter.moving && t - this.lastMove > IDLE) this.finishSet(t, out, 'set.early');
  }

  /** A plank: the clock runs while you're in position, and stops when you're not. */
  private holding(t: number, f: Frame | null, out: SessionEvent[]) {
    const dt = Math.min(0.3, t - this.before), goal = this.current.reps, m = f && confidence(this.exercise, f.world) >= 0.45 ? measure(f.world) : null, on = !!m && this.exercise.valid(m, f!.world);
    this.before = t;
    if (on) {
      if (this.phase === 'ready') { this.lastMove = t; this.to('set', out); return; }
      this.brokeAt = null; this.lastMove = t; this.held += dt; this.reps = Math.min(goal, Math.floor(this.held));
      const fault = this.exercise.faults({ far: m } as Rep, Infinity)[0] ?? null;
      if (fault !== (this.wrong?.fault ?? null)) { this.wrong = fault && { fault, since: t, told: -Infinity }; if (!fault) out.push({ type: 'form', faults: [] }); }
      if (this.wrong && t - this.wrong.since > 1 && t - this.wrong.told > 8) {
        this.wrong.told = t; this.slips.push(this.wrong.fault);
        out.push({ type: 'form', faults: [this.wrong.fault] }, { type: 'say', line: `cue.${this.wrong.fault}` });
      }
      const call = (at: number, line: string) => { if (this.held >= at && !this.calls.has(line)) { this.calls.add(line); out.push({ type: 'say', line }); } };
      if (goal >= 30) call(goal / 2, 'hold.half');
      if (goal >= 20) call(goal - 10, 'hold.ten');
      if (this.held >= goal) this.finishSet(t, out, 'set.done');
    } else if (this.phase === 'set') {
      this.brokeAt ??= t;
      if (t - this.brokeAt > BROKEN && !this.calls.has('hold.lost')) { this.calls.add('hold.lost'); out.push({ type: 'say', line: 'hold.lost' }); }
      if (t - this.brokeAt > IDLE) this.finishSet(t, out, 'set.early');
    }
  }
  private slips: FaultId[] = [];

  /** The most you leaned in the first two reps the camera saw to the bottom, or Infinity until there are two. */
  get usual(): number { return this.expect(); }
  /** The same, for a rep as deep as this one. Nobody can squat deeper without leaning more: about half a degree for each degree at the knee. */
  private expect(rep?: Rep): number {
    const clear = this.log.filter(l => l.rep.missed < BLUR).slice(0, 2).map(l => l.rep), press = this.exercise.id === 'press';
    if (clear.length < 2 || (rep && rep.missed >= BLUR)) return Infinity; // nothing to compare, or not seen well enough to
    return Math.max(...clear.map(r => (press ? r.most : r.far).lean)) + (rep && !press ? 0.5 * Math.max(0, mean(clear.map(r => r.extreme)) - rep.extreme) : 0);
  }

  private judge(t: number, rep: Rep, out: SessionEvent[]) {
    const faults = this.exercise.faults(rep, this.expect(rep));
    this.log.push({ rep, faults });
    out.push({ type: 'rep', rep, faults, reps: this.reps });
    if (this.reps >= this.current.reps) return this.finishSet(t, out, 'set.done');
    const cue = this.cues.next(faults, rep.full);
    if (rep.full && this.reps === this.current.reps - 1) out.push({ type: 'say', line: 'last' });
    else if (cue) out.push({ type: 'say', line: cue });
    else if (rep.full && this.grinding()) out.push({ type: 'say', line: 'grind' });
  }

  private liftTime(r: Rep) { return this.exercise.lowersFirst ? r.end - r.peak : r.peak - r.start; }
  private lowerTime(r: Rep) { return this.exercise.lowersFirst ? r.peak - r.start : r.end - r.peak; }

  /** Slowing down is the best sign from video that you're close to your limit. */
  private grinding() {
    const lifts = this.log.filter(l => l.rep.full).map(l => this.liftTime(l.rep)).filter(s => s < PAUSED), last = lifts[lifts.length - 1];
    return lifts.length >= 3 && last > 1.2 && last > 1.6 * Math.min(...lifts);
  }

  private finishSet(t: number, out: SessionEvent[], line: string) {
    out.push({ type: 'say', line });
    const ex = this.exercise, full = this.log.filter(l => l.rep.full).map(l => l.rep), all = this.log.map(l => l.rep);
    const lifts = full.map(r => this.liftTime(r)).filter(s => s < PAUSED), lowers = all.map(r => this.lowerTime(r)).filter(s => s < PAUSED), faults: SetSummary['faults'] = {};
    for (const l of this.log) for (const id of l.faults) faults[id] = (faults[id] ?? 0) + 1;
    if (ex.timed) for (const id of this.slips) faults[id] = (faults[id] ?? 0) + 1;
    const slipped = this.slips.length > 0; this.slips = [];
    const worst = (Object.entries(faults) as [FaultId, number][]).sort((a, b) => b[1] - a[1])[0];
    const summary: SetSummary = {
      exercise: ex.id, name: ex.name, set: this.set, sets: this.current.sets,
      target: this.current.reps, reps: this.reps, notCounted: all.length - full.length,
      range: round(mean(all.map(r => r.extreme))), fullRange: ex.full,
      lowerSeconds: round(mean(lowers), 1), liftSeconds: round(mean(lifts), 1),
      slowdown: lifts.length >= 3 ? Math.max(0, round((lifts[lifts.length - 1] / Math.min(...lifts) - 1) * 100)) : 0,
      faults, mainFault: worst && (worst[1] >= 2 || slipped) ? worst[0] : null, ...(ex.timed && { timed: true }),
    };
    const previous = [...this.summaries].reverse().find(s => s.exercise === ex.id);
    const did = all.length > 0 || (ex.timed && this.reps > 0);
    if (did) this.summaries.push(summary);
    if (this.set >= this.current.sets && this.block >= this.plan.length - 1) {
      if (did) out.push({ type: 'summary', summary, previous });
      out.push({ type: 'say', line: 'finish' });
      return this.to('done', out);
    }
    this.restEnds = t + this.current.rest;
    this.to('rest', out);
    if (did) out.push({ type: 'summary', summary, previous });
  }

  private resting(t: number, out: SessionEvent[]) {
    if (!this.warned && this.current.rest >= 25 && this.restEnds - t <= 10) {
      this.warned = true;
      out.push({ type: 'say', line: 'rest.ten' });
    }
    if (t >= this.restEnds) this.nextSet(t, out);
  }

  private nextSet(t: number, out: SessionEvent[]) {
    if (this.set < this.current.sets) { this.set++; out.push({ type: 'say', line: this.set === this.current.sets ? 'next.last' : 'next.set' }); }
    else { this.block++; this.set = 1; out.push({ type: 'say', line: `intro.${this.current.exercise}` }); }
    this.prepare();
    this.lastNudge = t;
    this.to('framing', out);
  }
}
