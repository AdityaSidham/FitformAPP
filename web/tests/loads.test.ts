import { Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { APART, apart, DEEP, deep, FREE, FRY, fry, HELD, held, PUSHED, pushed, stood, STOOD } from '../eval/studies';
import { lowest, OVER_TOES, past, rise, squat, START, type Stand } from '../src/engine/loads';
import { Skeleton, type Build, type Posture } from '../src/engine/skeleton';

const BUILDS: Build[] = ['man', 'woman'];
/** Every corner of what the sliders can do, and the middle. */
const GRID: Stand[] = [60, 90, 112].flatMap(thigh => [12, 27, 42].flatMap(shin => [0.2, 0.45, 0.7].flatMap(stance => [20, 100, 200].map(bar => ({ thigh, shin, stance, bar })))));
/** How far open the angle between thigh and trunk still is, in degrees. */
const fold = (p: Vector3[]) => { const hips = p[23].clone().add(p[24]).multiplyScalar(0.5), up = p[11].clone().add(p[12]).multiplyScalar(0.5).sub(hips); return (up.angleTo(p[25].clone().sub(p[23])) * 180) / Math.PI; };
const angle = (a: Vector3, b: Vector3) => (Math.atan2(b.z - a.z, b.y - a.y) * 180) / Math.PI;

describe('a squat held still', () => {
  it('keeps all the weight over the middle of the feet, or over the heels when the back is folded as far as it goes', () => {
    let middle = 0, heels = 0;
    for (const build of BUILDS) for (const s of GRID) {
      const { parts, points: p, under, falls, lean } = squat({ build }, s), all = parts.reduce((n, x) => n + x.kg, 0), z = parts.reduce((n, x) => n + x.kg * x.at.z, 0) / all, half = (p[29].z + p[31].z) / 2; if (falls) { expect(z).toBeLessThan(p[29].z + 0.001); continue; }
      expect(z, JSON.stringify(s)).toBeCloseTo(under.z, 3); expect(p[29].y).toBeCloseTo(0, 6); expect(p[31].y).toBeCloseTo(0, 6); if (under.z > half - 1e-4) middle++; else { heels++; expect(fold(p) < 30.5 || lean > 74.5, JSON.stringify(s)).toBe(true); }
    }
    expect(middle).toBeGreaterThan(heels * 3); expect(heels).toBeGreaterThan(0);
  });
  it('knows when somebody would fall backwards: deep, with upright shins and next to nothing on the bar', () => {
    for (const build of BUILDS) {
      expect(squat({ build }, START).falls).toBe(false); expect(squat({ build }, { ...START, thigh: 100, shin: 8, bar: 0 }).falls).toBe(true);
      expect(squat({ build }, { ...START, thigh: 100, shin: 8, bar: 120 }).falls).toBe(false); // the bar pulls them forward
      for (const s of GRID) expect(fold(squat({ build }, s).points), JSON.stringify(s)).toBeGreaterThan(29.5); // a chest can't go through the thighs
    }
  });
  it('counts every part of the body once', () => {
    for (const build of BUILDS) { const { parts, kg } = squat({ build }, { ...START, bar: 60 }); expect(parts.reduce((n, x) => n + x.kg, 0)).toBeCloseTo(kg + 60, 1); }
  });
  it('puts the same load on the hips, counted from the floor up or from the bar down', () => {
    for (const build of BUILDS) for (const s of GRID) {
      const { parts, points: p, side, falls } = squat({ build }, s); if (falls) continue; const above = parts.filter(x => x.above).reduce((n, x) => n + x.kg * 9.81 * (x.at.z - p[23].z), 0);
      expect(2 * side.hip, JSON.stringify(s)).toBeCloseTo(above, 1);
    }
  });
  it('gets harder everywhere with more on the bar', () => {
    for (const build of BUILDS) { const a = squat({ build }, START).loads, b = squat({ build }, { ...START, bar: START.bar + 20 }).loads; expect(b.knee).toBeGreaterThan(a.knee * 1.05); expect(b.hip).toBeGreaterThan(a.hip * 1.05); expect(b.back).toBeGreaterThan(a.back * 1.05); }
  });
  it('knows where the knees are over the toes and the hips level with the knees', () => {
    for (const build of BUILDS) {
      expect(past(build, OVER_TOES)).toBeCloseTo(0, 6); expect(past(build, 40)).toBeGreaterThan(0.03); expect(rise(build, 90)).toBeCloseTo(0, 6); expect(rise(build, 112)).toBeLessThan(-0.1);
      const { points: p } = squat({ build }, { ...START, thigh: 90, shin: OVER_TOES }); expect(p[25].z).toBeCloseTo(p[31].z, 3); expect(p[23].y).toBeCloseTo(p[25].y, 3);
    }
  });
});

describe('against what laboratories measured', () => {
  it('holding the knees back takes as much off them as in the 2012 study, and puts more on the hips, but less than they measured', () => {
    for (const [i, h] of held().entries()) { expect(Math.abs(h.knee - HELD.knee[i]), `knees ${h.knee.toFixed(1)}`).toBeLessThan(5); expect(h.hip, `hips ${h.hip.toFixed(1)}`).toBeGreaterThan(0); expect(HELD.hip[i] - h.hip).toBeLessThan(11); }
  });
  it('a bar as heavy as the lifter loads the knees within the range of the 2003 study', () => {
    const { free, held: back } = fry(); expect(Math.abs(free - FRY.free[0]), `free ${free.toFixed(0)}`).toBeLessThan(FRY.free[1]); expect(Math.abs(back - FRY.held[0]), `held back ${back.toFixed(0)}`).toBeLessThan(FRY.held[1]);
  });
  it('a wide stance asks more of the knees, as in the 2001 study, and less of the hips, as in the 2018 one', () => { // the 2001 study measured more for the hips too, and the README says so
    expect(APART.wide).toBeGreaterThan(APART.narrow); const { knee, hip } = apart(), side = (stance: number) => STOOD.find(s => s.stance === stance && s.toes === 21 && s.bar === 0.5)!; expect(knee).toBeGreaterThan(0);
    expect(hip).toBeLessThan(0); expect(side(0.48).hip).toBeLessThan(side(0.24).hip); expect(side(0.24).hip).toBeLessThan(side(0.091).hip);
  });
  it('follows nine ways to stand, with and without weight, in the 2018 study', () => {
    const mine = stood(), r = (k: 'knee' | 'hip') => { const a = STOOD.map(s => s[k]), b = mine.map(m => m[k]), [x, y] = [a, b].map(l => l.reduce((n, v) => n + v, 0) / l.length); return a.reduce((n, v, i) => n + (v - x) * (b[i] - y), 0) / Math.sqrt(a.reduce((n, v) => n + (v - x) ** 2, 0) * b.reduce((n, v) => n + (v - y) ** 2, 0)); };
    expect(r('knee')).toBeGreaterThan(0.85); expect(r('hip')).toBeGreaterThan(0.85);
  });
  it('misses that deep squats loaded the knees more in the 2013 study, because it keeps the shins as they are', () => { // the lab and the README say so
    const mine = deep(); expect(mine).toHaveLength(3); for (const [i, change] of mine.entries()) { expect(DEEP[i].change).toBeGreaterThan(5); expect(change).toBeGreaterThan(-8); expect(change).toBeLessThan(2); }
  });
  it('pushes the feet apart about as hard as 20 lifters did', () => {
    for (const [i, p] of pushed().entries()) expect(Math.abs(p - PUSHED.push[i]), `stance ${PUSHED.stance[i]}: ${(100 * p).toFixed(1)}%`).toBeLessThan(0.04);
  });
});

describe('somebody’s own squat', () => {
  /** The athlete going down into a squat and up again. */
  const film = (build: Build, s: Stand): Posture[] => { const sk = new Skeleton(build); return [0, 0.5, 0.9, 1, 0.8, 0.2].map(k => sk.solve(squat({ build }, { ...s, thigh: s.thigh * k, shin: s.shin * k }).points)); };
  it('is read from the lowest moment', () => {
    for (const build of BUILDS) for (const s of [START, { ...START, thigh: 72, shin: 25, stance: 0.55 }, { ...START, thigh: 108, shin: 40, stance: 0.3 }]) { const got = lowest([film(build, s)])!; expect(Math.abs(got.thigh - s.thigh), JSON.stringify([s, got])).toBeLessThan(3); expect(Math.abs(got.shin - s.shin)).toBeLessThan(3); expect(Math.abs(got.stance - s.stance)).toBeLessThan(0.04); }
  });
  it('is the middle one of several reps, so one odd rep changes nothing', () => { const usual = film('man', START), odd = film('man', { ...START, thigh: 60, shin: 12, stance: 0.7 }); expect(lowest([usual, odd, usual])).toEqual(lowest([usual])); });
  it('is nothing without a film', () => { expect(lowest([])).toBeNull(); expect(lowest([[]])).toBeNull(); });
});

describe('the lab', () => {
  it('starts like people squat when nobody holds them back: thighs level, shins as measured', () => { expect(START.thigh).toBe(90); expect(START.shin).toBe(FREE); });
  it('gives the athlete the same angles', () => {
    for (const build of BUILDS) { const sk = new Skeleton(build); for (const s of GRID) {
      const { points, lean } = squat({ build }, s), at = sk.solve(points).at, mid = (n: string) => at[`${n}.L` as 'shin.L'].clone().add(at[`${n}.R` as 'shin.R']).multiplyScalar(0.5);
      expect(Math.abs(angle(mid('thigh'), mid('upperArm')) - lean), JSON.stringify(s)).toBeLessThan(2.5);
      const shin = at['shin.L'].clone().sub(at['foot.L']); expect(Math.abs((shin.angleTo(new Vector3(0, 1, 0)) * 180) / Math.PI - s.shin)).toBeLessThan(2.5);
      expect(Math.abs((at['thigh.L'].y - at['shin.L'].y) / at['thigh.L'].distanceTo(at['shin.L']) - Math.cos((s.thigh * Math.PI) / 180))).toBeLessThan(0.05);
    } }
  });
});
