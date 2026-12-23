// Runs the workout: set up, count, coach, rest, repeat. Takes poses in, gives out things to say and show.
import { CuePicker } from './cues';
import { BLUR, EXERCISES, confidence, measure, rushed, withDepth, type Exercise, type ExerciseId, type FaultId, type Kit, type Rep } from './exercises';
import { Clean } from './clean';
import { J, type Frame, type Landmark } from './geometry';
import { RepCounter } from './reps';

/** `reps` is seconds for a timed exercise. `depth` is the target angle and `weight` is in kilograms, of the whole bar or of each dumbbell. */
export interface Block { exercise: ExerciseId; sets: number; reps: number; rest: number; depth?: number; weight?: number; kit?: Kit }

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
  /** `faults` is everything this rep may have got wrong. `sure` is what's clear enough to show and talk about. */
  | { type: 'rep'; rep: Rep; faults: FaultId[]; sure: FaultId[]; reps: number }
  /** A good rep that was a little hurried: advice, not a mistake. */
  | { type: 'tip'; tip: 'slower' }
  /** What the camera still needs before you can start. Null once it sees everything. */
  | { type: 'view'; needs: Need | null }
  /** A timed exercise going wrong, or coming right again. */
  | { type: 'form'; faults: FaultId[] }
  | { type: 'summary'; summary: SetSummary; previous?: SetSummary };

/** Which part of you is missing, or which way to go. */
export type Need = 'nobody' | 'feet' | 'knees' | 'hips' | 'arms' | 'back' | 'left' | 'right' | 'still';
const CLEAR = 0.5; // how sure the tracker has to be of a joint before you can start
const NUDGE = 7; // seconds between "step back" reminders
const EARLY = 1.5; // seconds between two good reps that mean you've started without waiting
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
  private view: Need | null | undefined; private wants: { needs?: Need | null; t: number } = { t: 0 }; private early: number[] = []; private tipped = false; private hurried = 0;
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
    this.log = []; this.reps = 0; this.view = undefined; this.early = []; this.tipped = false; this.hurried = 0; this.warned = false;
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

  /** Counting starts once you've held the start position for a moment, so walking into place and bending down never count.
   *  Somebody who just gets going is let in after two good reps. */
  private framing(t: number, f: Frame | null, out: SessionEvent[]) {
    const { exercise: ex } = this, needs = f ? missing(ex, f) : 'nobody', events = f && !ex.timed ? this.counter.update(f) : [];
    const still = !!f && (ex.timed ? confidence(ex, f.world) >= CLEAR && ex.valid(measure(f.world), f.world) : this.counter.still);
    if (needs === null || needs === 'still') for (const e of events) { if (e.type === 'start') this.early = this.early.filter(x => t - x < EARLY); if (e.type === 'count') this.early.push(t); }
    if (this.early.length >= 2) {
      this.reps = this.early.length; this.lastMove = t;
      this.look(null, out); this.to('ready', out); this.to('set', out);
      out.push({ type: 'say', line: `count.${this.reps}`, urgent: true });
      return;
    }
    if (needs === null && still) {
      this.look(null, out);
      out.push({ type: 'say', line: 'ready' });
      this.lastMove = t;
      this.to('ready', out);
      return;
    }
    const now = needs ?? 'still';
    this.look(now, out, t);
    if (t - this.lastNudge > NUDGE) { this.lastNudge = t; out.push({ type: 'say', line: `frame.${LINES[now] ?? now}` }); }
  }
  /** Tells the screen what's missing. Something has to stay missing for a moment first, or the words would flicker. */
  private look(needs: Need | null, out: SessionEvent[], t = Infinity) {
    if (needs !== this.wants.needs) this.wants = { needs, t };
    if (needs === this.view || (this.view !== undefined && t - this.wants.t < 0.4)) return;
    this.view = needs; out.push({ type: 'view', needs });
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
    const faults = this.exercise.trust === 'counts' ? [] : this.exercise.faults(rep, this.expect(rep));
    this.log.push({ rep, faults });
    const said = this.cues.next(faults, rep.full);
    out.push({ type: 'rep', rep, faults, sure: said.sure, reps: this.reps });
    if (this.reps >= this.current.reps) return this.finishSet(t, out, 'set.done');
    const { line: cue } = said;
    if (rep.full && this.reps === this.current.reps - 1) out.push({ type: 'say', line: 'last' });
    else if (cue) out.push({ type: 'say', line: cue });
    else if (rep.full && this.grinding()) out.push({ type: 'say', line: 'grind' });
    // Going down fast is worth one tip in a set, and only when it keeps happening.
    this.hurried = rushed(this.exercise, rep) ? this.hurried + 1 : 0;
    if (this.hurried >= 2 && !this.tipped && !cue && this.reps < this.current.reps - 1) { this.tipped = true; out.push({ type: 'tip', tip: 'slower' }, { type: 'say', line: 'tip.slower' }); }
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
    // A mistake seen once, in a rep that counted, may have been the camera's.
    for (const id of Object.keys(faults) as FaultId[]) if (faults[id] === 1 && !this.log.some(l => !l.rep.full && l.faults.includes(id))) delete faults[id];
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

const LINES: Partial<Record<Need, string>> = { knees: 'body', hips: 'body' };
/** The part of the body the camera can't see well enough to start, or which way to step. Only the joints this exercise uses matter. */
export function missing(ex: Exercise, { world: w, image: p, size }: Frame): Need | null {
  const seen = (pair: readonly number[]) => Math.max(w[pair[0]].visibility, w[pair[1]].visibility), out = (l: Landmark, k: number) => (size ? (l[k ? 'y' : 'x'] - (k ? size[1] : size[0]) / 2) / (k ? size[1] : size[0]) : 0);
  if (confidence(ex, w) >= CLEAR) return null;
  if (size) {
    // The body is half out of the picture. The picture isn't mirrored, so its left edge is on your right.
    const x = [11, 12, 23, 24].map(i => out(p[i], 0)), mean = x.reduce((a, b) => a + b, 0) / 4;
    if (mean < -0.36) return 'left'; if (mean > 0.36) return 'right';
    if (out(p[J.nose], 1) < -0.5 && ex.needs.includes(J.shoulder) && seen(J.ankle) < CLEAR) return 'back';
  }
  const weak = ex.needs.filter(pair => seen(pair) < CLEAR);
  if (weak.includes(J.hip)) return 'hips';
  if (weak.includes(J.knee)) return 'knees';
  if (weak.includes(J.ankle)) return 'feet';
  return weak.length ? 'arms' : 'still';
}
