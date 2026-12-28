import { Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { PEAK, film, perform, pose, shoot, still, type P, type ScriptedRep } from '../src/engine/figure';
import type { Frame } from '../src/engine/geometry';
import type { Side } from '../src/engine/skeleton';
import { Clean, Facing } from '../src/engine/clean';
import { Steady } from '../src/engine/steady';
import { Mirror } from '../src/engine/track';

const VIEW = { yaw: 0, width: 640, height: 720 }, deg = (r: number) => (r * 180) / Math.PI;
const trust = (f: Frame, by: number, ...only: number[]): Frame => ({ ...f, world: f.world.map((p, i) => (only.length && !only.includes(i) ? { ...p } : { ...p, visibility: by })) });
const way = (f: Frame, a: number, b: number) => new Vector3(f.world[b].x - f.world[a].x, f.world[b].y - f.world[a].y, f.world[b].z - f.world[a].z);
function* squats(n = 2, fps = 25): Generator<Frame> { const reps: ScriptedRep[] = Array.from({ length: n }, () => ({ peak: PEAK.squat, down: 1.2, up: 1 })); for (let t = 0; t < 1 + n * 2.9; t += 1 / fps) yield trust(film(t, (t > 1 ? perform('squat', reps, t - 1) : null) ?? still('squat'), VIEW), 0.99); }

describe('steadying what the tracker is unsure of', () => {
  it('leaves joints it sees clearly alone', () => {
    const s = new Steady(), off: number[] = [];
    for (const f of squats()) { const g = s.apply(f); if (f.t > 0.5) for (const [a, b] of [[23, 25], [25, 27], [11, 13], [13, 15]]) off.push(deg(way(f, a, b).angleTo(way(g, a, b)))); }
    expect(off.reduce((a, b) => a + b, 0) / off.length).toBeLessThan(1); expect(Math.max(...off)).toBeLessThan(4);
  });
  it('holds a forearm still while the tracker keeps changing its mind', () => {
    const s = new Steady(), f0 = trust(film(0, still('curl'), VIEW), 0.99); let was: Vector3 | null = null, most = 0;
    for (let i = 0; i < 90; i++) {
      const f = trust({ ...f0, t: i / 30, world: f0.world.map(p => ({ ...p })) }, i > 30 ? 0.3 : 0.99, 15, 17, 19, 21);
      if (i > 30 && i % 2) for (const k of [15, 17, 19, 21]) f.world[k].y = 2 * f.world[13].y - f.world[k].y; // straight up instead of straight down
      const now = way(s.apply(f), 13, 15); if (was && i > 40) most = Math.max(most, deg(now.angleTo(was))); was = now;
    }
    expect(most).toBeLessThan(6);
  });
  it('carries an unsure hand along with the arm it belongs to', () => {
    const s = new Steady(), f0 = trust(film(0, still('curl'), VIEW), 0.99), long = way(f0, 13, 15).length(); let g = f0;
    for (let i = 0; i < 60; i++) {
      const f = trust({ ...f0, t: i / 30, world: f0.world.map(p => ({ ...p })) }, i > 15 ? 0.2 : 0.99, 15, 17, 19, 21), up = Math.max(0, i - 20) * 0.01;
      f.world[13].y -= up; g = s.apply(f); // the elbow rises, and the tracker leaves the hand behind
    }
    expect(way(g, 13, 15).length()).toBeLessThan(long * 1.35); expect(Math.abs(g.world[13].y - (f0.world[13].y - 0.39))).toBeLessThan(0.02);
  });
  it('catches up within half a second once it can see again', () => {
    const s = new Steady(), f0 = trust(film(0, still('curl'), VIEW), 0.99); let left = 0;
    for (let i = 0; i <= 75; i++) {
      const f = trust({ ...f0, t: i / 30, world: f0.world.map(p => ({ ...p })) }, i > 15 && i < 60 ? 0.2 : 0.99, 15);
      if (i > 15) { f.world[15].x = f.world[13].x + 0.26; f.world[15].y = f.world[13].y; } // the forearm went out to the side
      left = deg(way(s.apply(f), 13, 15).angleTo(way(f, 13, 15)));
    }
    expect(left).toBeLessThan(4);
  });
  it('starts afresh after a gap', () => {
    const s = new Steady(), f = trust(film(0, still('squat'), VIEW), 0.3); s.apply(f);
    const later: Frame = { ...f, t: 3, world: f.world.map(p => ({ ...p, y: p.y + 0.2 })) }; expect(s.apply(later).world[15].y).toBeCloseTo(later.world[15].y, 5);
  });
});

/** The athlete after half a second of looking at one posture. */
function copy(change: (p: P[]) => void, angle = 95, lean = 25): Mirror {
  const p = pose({ exercise: 'squat', angle, lean, empty: true }); change(p); const m = new Mirror(), f = trust(shoot(0, p, VIEW), 0.99);
  for (let i = 0; i < 15; i++) { m.update({ ...f, t: i / 30 }); m.step(1 / 30); }
  return m;
}
const turned = (m: Mirror, bone: 'hips' | 'chest', x: number, y: number, z: number) => new Vector3(x, y, z).applyQuaternion(m.shown!.turn[bone]);
describe('positions a body can\'t take', () => {
  it('never bends a knee backwards', () => {
    // Hips and ankles are where they should be, but the tracker has put both knees behind them.
    const m = copy(p => { for (const s of [0, 1]) { const [hip, knee, ankle] = [p[23 + s], p[25 + s], p[27 + s]], k = (hip[1] - knee[1]) / (hip[1] - ankle[1]); knee[2] = 2 * (hip[2] + (ankle[2] - hip[2]) * k) - knee[2]; } });
    for (const s of ['L', 'R'] as Side[]) { const { at } = m.shown!, line = at[`foot.${s}`].clone().sub(at[`thigh.${s}`]).normalize(), knee = at[`shin.${s}`].clone().sub(at[`thigh.${s}`]); expect(knee.addScaledVector(line, -knee.dot(line)).normalize().dot(turned(m, 'hips', 0, 0, 1))).toBeGreaterThan(0.3); }
  });
  it('never twists the chest further round than a back can', () => {
    const m = copy(p => { const mid = [0, 1, 2].map(k => (p[11][k] + p[12][k]) / 2), a = 1.9; for (const i of [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]) { const [x, z] = [p[i][0] - mid[0], p[i][2] - mid[2]]; p[i][0] = mid[0] + x * Math.cos(a) + z * Math.sin(a); p[i][2] = mid[2] - x * Math.sin(a) + z * Math.cos(a); } }, 165);
    const up = turned(m, 'hips', 0, 1, 0), flat = (v: Vector3) => v.addScaledVector(up, -v.dot(up)); expect(deg(flat(turned(m, 'chest', 1, 0, 0)).angleTo(flat(turned(m, 'hips', 1, 0, 0))))).toBeLessThan(56);
  });
  it('never swings a thigh far behind the body', () => {
    const m = copy(p => { p[25] = [p[23][0], p[23][1] - 0.2, p[23][2] - 0.38]; p[27] = [p[23][0], p[23][1] - 0.4, p[23][2] - 0.76]; p[29] = [p[27][0], p[27][1] - 0.06, p[27][2]]; p[31] = [p[27][0], p[27][1] - 0.15, p[27][2] + 0.1]; }, 170, 0);
    const { at } = m.shown!, thigh = at['shin.R'].clone().sub(at['thigh.R']); // the reflection swaps sides
    expect(deg(Math.atan2(-thigh.dot(turned(m, 'hips', 0, 0, 1)), -thigh.dot(turned(m, 'hips', 0, 1, 0))))).toBeLessThan(44);
  });
  it('still lets knees go where knees go', () => {
    // Feet wide and knees well out, as in a sumo squat.
    const m = copy(q => { for (const s of [0, 1]) { const side = s ? -1 : 1; q[27 + s][0] = side * 0.42; q[29 + s][0] = side * 0.4; q[31 + s][0] = side * 0.55; q[25 + s][0] = side * 0.45; } });
    const { at } = m.shown!; for (const s of ['L', 'R'] as Side[]) expect(Math.abs(at[`shin.${s}`].x - at[`thigh.${s}`].x)).toBeGreaterThan(0.2);
  });
});

describe('legs that go out of the picture', () => {
  it('ease away instead of swapping in one frame', () => {
    const m = new Mirror(); let was: Record<Side, Vector3> | null = null, most = 0;
    for (const f of squats(2, 30)) {
      const cut = f.t > 2.2 ? Math.max(f.image[23].y, f.image[24].y) + 20 : 720; m.update({ ...f, size: [640, cut] }); // at the bottom of the first rep the legs leave the picture
      for (let i = 0; i < 2; i++) { const p = m.step(1 / 60)!, now = Object.fromEntries((['L', 'R'] as Side[]).map(s => [s, p.at[`shin.${s}`].clone().sub(p.at[`thigh.${s}`])])) as Record<Side, Vector3>; if (was && f.t > 1.9 && m.legs > 0.05) for (const s of ['L', 'R'] as Side[]) most = Math.max(most, deg(now[s].angleTo(was[s]))); was = now; }
    }
    expect(m.legs).toBe(0); expect(most).toBeLessThan(4.5);
  });
});

describe('which way you face', () => {
  const other = (i: number) => (i === 0 ? 0 : i <= 3 ? i + 3 : i <= 6 ? i - 3 : i % 2 ? i + 1 : i - 1);
  /** What the tracker does when it takes your front for your back: the picture looks the same, but left is right and near is far. */
  const mistaken = (f: Frame): Frame => ({ ...f, image: f.image.map((_, i) => f.image[other(i)]), world: f.world.map((_, i) => ({ ...f.world[other(i)], z: -f.world[other(i)].z })) });
  const ahead = (f: Frame) => { const l = way(f, 12, 11).add(way(f, 24, 23)), up = way(f, 23, 11).add(way(f, 24, 12)); return l.cross(up).normalize(); };
  const film2 = (t: number, yaw: number) => trust(film(t, still('curl'), { ...VIEW, yaw }), 0.99);

  it('undoes a front taken for a back', () => {
    const s = new Facing();
    for (let i = 0; i < 60; i++) { const f = film2(i / 30, 20), wrong = (i > 20 && i < 27) || i === 40 || i === 42, g = s.apply(wrong ? mistaken(f) : f); for (const k of [11, 15, 16, 25]) { expect(g.world[k].x, `frame ${i}`).toBeCloseTo(f.world[k].x, 5); expect(g.world[k].z, `frame ${i}`).toBeCloseTo(f.world[k].z, 5); expect(g.image[k].x).toBeCloseTo(f.image[k].x, 5); } }
  });
  it('lets you turn round', () => {
    const s = new Facing(); let g = film2(0, 0);
    for (let i = 0; i < 60; i++) g = s.apply(film2(i / 30, Math.min(180, Math.max(0, i - 15) * 9))); // half a turn in two thirds of a second
    expect(deg(ahead(g).angleTo(ahead(film2(0, 180))))).toBeLessThan(1);
  });
  it('believes the tracker when it insists', () => {
    const s = new Facing(); let since = -1;
    for (let i = 0; i < 90; i++) { const f = mistaken(film2(i / 30, 20)), g = s.apply(i < 15 ? film2(i / 30, 20) : f); if (since < 0 && i >= 15 && g.world[11].x === f.world[11].x) since = i; }
    expect((since - 15) / 30).toBeGreaterThan(0.5); expect((since - 15) / 30).toBeLessThan(1.2);
  });
  it('keeps the whole chain calm: one flip hardly moves the athlete', () => {
    const m = new Mirror(), clean = new Clean(); let was: Vector3 | null = null, most = 0;
    for (let i = 0; i < 90; i++) { const f = film2(i / 30, 25); m.update(clean.apply(i > 40 && i < 46 ? mistaken(f) : f)); for (let k = 0; k < 2; k++) { m.step(1 / 60); const now = turned(m, 'hips', 1, 0, 0); if (was && i > 30) most = Math.max(most, deg(now.angleTo(was))); was = now; } }
    expect(most).toBeLessThan(1);
  });
  it('swaps the hands along with everything else', () => {
    const s = new Facing(); s.apply({ ...film2(0, 20), hands: [0.9, 0.1], curl: [1, 0] }); const g = s.apply({ ...mistaken(film2(1 / 30, 20)), hands: [0.1, 0.9], curl: [0, 1] });
    expect(g.hands).toEqual([0.9, 0.1]); expect(g.curl).toEqual([1, 0]);
  });
});

describe('finding you again after a gap', () => {
  /** How far any limb strays from a smooth path through 0.4 seconds of its own movement, at worst. */
  const twitch = (ways: Vector3[][]) => Math.max(...ways.map(way => Math.max(...way.slice(12, -12).map((v, k) => {
    const near = way.slice(k, k + 25), path = near.reduce((s, x, i) => s.addScaledVector(x, (121420 - 1300 * (i - 12) ** 2) / 1345500), new Vector3()); // a parabola through 25 pictures
     return deg(v.angleTo(path)); }))));
  const LIMBS = [['upperArm.L', 'foreArm.L'], ['foreArm.L', 'hand.L'], ['thigh.L', 'shin.L'], ['shin.L', 'foot.L'], ['hips', 'neck']] as const;
  function after(gap: number, to: (t: number) => Frame) {
    const m = new Mirror(), ways: Vector3[][] = LIMBS.map(() => []), from = 1; let next = 0;
    for (let t = 0; t < 3.5; t += 1 / 60) { if (t >= next) { next += 1 / 30; if (t < from || t > from + gap) m.update(t < from ? trust(film(t, still('squat'), VIEW), 0.99) : to(t)); } const p = m.step(1 / 60)!; LIMBS.forEach(([a, b], i) => ways[i].push(p.at[b].clone().sub(p.at[a]).normalize())); }
    return { most: twitch(ways), m };
  }
  const low = (t: number) => trust(shoot(t, pose({ exercise: 'squat', angle: 70, lean: 35, empty: true }), VIEW), 0.99);
  it('eases into where you are now, instead of snapping there', () => { expect(after(0.7, low).most).toBeLessThan(9); });
  it('still gets there in under a second', () => {
    const { m } = after(0.7, low), want = new Mirror(); for (let i = 0; i < 60; i++) { want.update(low(i / 30)); want.step(1 / 30); }
    for (const [a, b] of LIMBS) expect(deg(m.shown!.at[b].clone().sub(m.shown!.at[a]).angleTo(want.shown!.at[b].clone().sub(want.shown!.at[a])))).toBeLessThan(4);
  });
  it('never throws the trunk over faster than a body goes', () => {
    // The tracker suddenly has you lying down.
    const m = new Mirror(); let was: Vector3 | null = null, most = 0;
    for (let i = 0; i < 90; i++) { m.update(trust(film(i / 30, still(i < 30 ? 'squat' : 'pushup'), VIEW), 0.99)); for (let k = 0; k < 2; k++) { const p = m.step(1 / 60)!, now = p.at.neck.clone().sub(p.at.hips).normalize(); if (was) most = Math.max(most, now.angleTo(was) * 60); was = now; } }
    expect(most).toBeLessThan(8.5);
  });
});
