import { describe, expect, it } from 'vitest';
import { film, perform, still, type Camera } from '../src/engine/figure';
import type { ExerciseId } from '../src/engine/exercises';
import type { Frame } from '../src/engine/geometry';
import { RaisedHand } from '../src/engine/raise';
import { Session, type SessionEvent } from '../src/engine/session';

const CAMERA: Camera = { yaw: 12, width: 640, height: 720 }, FPS = 25;
/** Someone who lifts once they're told to. `see` can hide them, or their legs, at any moment. */
function train(exercise: ExerciseId, see: (t: number) => 'all' | 'nobody' | 'upper' = () => 'all', until = 40, act?: (s: Session, t: number) => SessionEvent[]) {
  const s = new Session([{ exercise, sets: 2, reps: 5, rest: 20, ...(exercise === 'press' && { weight: 30 }) }]), log: (SessionEvent & { t: number })[] = [], peak = exercise === 'squat' ? 84 : 172; let began = -1;
  for (let i = 0; i < until * FPS && s.phase !== 'done'; i++) {
    const t = i / FPS, saw = see(t); if (s.phase === 'ready' && began < 0) began = t + 0.5; if (s.phase === 'rest') began = -1;
    const move = began >= 0 && t > began ? perform(exercise, Array.from({ length: 30 }, () => ({ peak, down: 1, up: 1, pause: 0.6 })), t - began) : null, f: Frame = film(t, move ?? still(exercise), CAMERA);
    const cut = (f.image[23].y + f.image[25].y) / 2; f.size = [640, saw === 'upper' ? cut : 720];
    for (const e of [...s.tick(t, saw === 'nobody' ? null : f), ...(act?.(s, t) ?? [])]) log.push({ ...e, t });
  }
  return { s, log, pauses: log.filter(e => e.type === 'pause').map(e => ({ why: (e as { why: string | null }).why, t: e.t })) };
}

describe('pausing', () => {
  it('pauses when you leave the picture, and goes on when you are back', () => {
    const { pauses, s } = train('squat', t => (t > 7 && t < 14 ? 'nobody' : 'all'), 30);
    expect(pauses.map(p => p.why)).toEqual(['nobody', null]); expect(pauses[0].t).toBeCloseTo(10, 0); expect(pauses[1].t).toBeLessThan(15.5); expect(s.summaries[0].reps).toBe(5);
  });
  it('pauses at once when it is no longer sure of you, unless you told it to carry on', () => {
    const s = new Session([{ exercise: 'squat', sets: 1, reps: 5, rest: 20 }]), look = (from: number, to: number, why: 'nobody' | null) => { const out: SessionEvent[] = []; for (let t = from; t < to; t += 1 / FPS) out.push(...s.tick(t, why ? null : film(t, still('squat'), CAMERA), why)); return out; };
    look(0, 4, null); expect(s.phase).toBe('ready'); expect(look(4, 4.1, 'nobody').filter(e => e.type === 'pause')).toEqual([{ type: 'pause', why: 'nobody' }]);
    s.resume(5, true); look(5, 5.5, 'nobody'); expect(s.paused).toBeNull();
  });
  it('pauses a squat when your legs are out of view, but not a shoulder press', () => {
    const away = (t: number) => (t > 7 && t < 12 ? 'upper' : 'all') as 'upper' | 'all';
    expect(train('squat', away, 30).pauses.map(p => p.why)).toEqual(['legs', null]);
    const press = train('press', away, 30); expect(press.pauses).toEqual([]); expect(press.s.summaries[0].reps).toBe(5);
  });
  it('counts nothing while you have it paused, and the rest clock waits too', () => {
    let paused = false, counted = -1;
    const { s, log } = train('squat', () => 'all', 60, (s, t) => {
      if (!paused && s.phase === 'set' && s.reps === 2) { paused = true; counted = t; return s.pause(t); }
      return s.paused && t > counted + 6 ? s.resume(t) : [];
    });
    expect(log.filter(e => e.type === 'rep' && e.t > counted + 0.1 && e.t < counted + 6)).toEqual([]); expect(s.summaries[0].reps).toBe(5);
    const r = new Session([{ exercise: 'squat', sets: 2, reps: 1, rest: 20 }]); r.phase = 'rest'; r.restEnds = 30; r.tick(10, null); r.pause(12); expect(r.restLeft(25)).toBe(18); r.resume(25); expect(r.restLeft(25)).toBe(18); r.moreRest(15); expect(r.restLeft(25)).toBe(33);
  });
  it('keeps the reps of a set you stop half way', () => {
    const { s } = train('squat', () => 'all', 9); expect(s.phase).toBe('set'); const n = s.reps; expect(n).toBeGreaterThan(0); s.stop(); expect(s.summaries.map(x => x.reps)).toEqual([n]);
  });
});

describe('a raised hand', () => {
  const frame = (t: number, up: 'none' | 'one' | 'both'): Frame => { const f = film(t, still('raise'), CAMERA); f.size = [640, 720]; for (const [i, on] of [[0, up !== 'none'], [1, up === 'both']] as const) if (on) { f.image[15 + i] = { ...f.image[15 + i], y: f.image[7].y - 70 }; } return f; };
  const run = (h: RaisedHand, from: number, secs: number, up: 'none' | 'one' | 'both') => { let n = 0; for (let t = from; t < from + secs; t += 0.04) if (h.update(frame(t, up))) n++; return n; };
  it('goes on after two seconds, once', () => { const h = new RaisedHand(); expect(run(h, 0, 1, 'none')).toBe(0); expect(run(h, 1, 1.8, 'one')).toBe(0); expect(h.progress).toBeGreaterThan(0.8); expect(run(h, 2.8, 5, 'one')).toBe(1); });
  it('ignores a wave, both hands up, and a hand that was already up', () => {
    const h = new RaisedHand(); expect(run(h, 0, 4, 'one')).toBe(0); expect(run(h, 4, 1, 'none') + run(h, 5, 1, 'one') + run(h, 6, 1, 'none') + run(h, 7, 1, 'one') + run(h, 8, 1, 'none') + run(h, 9, 4, 'both')).toBe(0);
  });
});
