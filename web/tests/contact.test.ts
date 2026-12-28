import { Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { Clean } from '../src/engine/clean';
import { EXERCISES, kits, type ExerciseId } from '../src/engine/exercises';
import { PEAK, film, partway, perform, pose } from '../src/engine/figure';
import type { Frame } from '../src/engine/geometry';
import { Skeleton, type Build } from '../src/engine/skeleton';
import { Mirror } from '../src/engine/track';
import { hold } from '../src/scene/hold';
import { copyPosture } from '../src/scene/show';
import { around, carry } from './carry';
import { squatClip } from './clip';
import { skinOf } from './skin';
import { VIEW } from './wrong';

const BUILDS: Build[] = ['man', 'woman'], skins = Object.fromEntries(BUILDS.map(b => [b, skinOf(b)])) as Record<Build, ReturnType<typeof skinOf>>, bodies = Object.fromEntries(BUILDS.map(b => [b, skinOf(b, true)])) as typeof skins;
const cases = BUILDS.flatMap(build => (Object.keys(EXERCISES) as ExerciseId[]).flatMap(ex => kits(ex).map(kit => ({ build, ex, kit, ...EXERCISES[ex].weight![kit]! }))));
type Got = ReturnType<typeof carry>;
const most = (l: Got[], k: 'inside' | 'off' | 'wrist' | 'under') => Math.max(...l.map(g => g[k])), slide = (l: Got[]) => Math.max(...[0, 1].map(i => Math.max(...l.map(g => g.at[i])) - Math.min(...l.map(g => g.at[i]))));
function noise(size: number) { let s = 7; return () => { s = (s * 48271) % 2147483647; return (s / 2147483647 - 0.5) * 2 * size; }; }

describe('the weight and the body', () => {
  it.each(cases)('$build, $ex with $kit: outside the body, in the hands, wrists straight', ({ build, ex, hold: how, start }) => {
    const sk = new Skeleton(build), got: Got[] = [];
    for (let k = 0; k <= 1.001; k += 0.1) {
      const p = sk.solve(pose(partway(ex, k, { peak: ex === 'deadlift' ? 74 : PEAK[ex] })).map(q => new Vector3(...q))); p.at.hips.y -= sk.lowest(p); sk.place(p.at, p.turn, p.stretch, sk.shape, p.at.hips.clone());
      got.push(carry(sk, bodies[build], p, how, around(sk, skins[build], ex, how, start)));
    }
    expect(most(got, 'inside')).toBeLessThan(0.5); expect(most(got, 'under')).toBeLessThan(0.1);
    expect(most(got, 'off')).toBeLessThan(0.5); expect(slide(got)).toBeLessThan(1);
    if (ex === 'press') expect(most(got, 'wrist')).toBeLessThan(12);
  });

  /** Your movement through a shaky camera, copied by the athlete. */
  function mirrored(build: Build, frames: Iterable<Frame>, ex: ExerciseId, how: (typeof cases)[0]['hold'], kg: number) {
    const m = new Mirror(build), clean = new Clean(), got: Got[] = []; let n = 0;
    for (const raw of frames) { m.update(clean.apply(raw)); m.step(1 / 50); m.step(1 / 50); if (n++ > 15) got.push(carry(m.sk, bodies[build], copyPosture(m.shown!), how, around(m.sk, skins[build], ex, how, kg, true))); }
    return got;
  }
  it.each(cases)('$build, $ex with $kit, copied from a shaky camera', ({ build, ex, hold: how, start }) => {
    const frames: Frame[] = [], cam = { yaw: VIEW[EXERCISES[ex].stand], width: 640, height: 720, noise: noise(0.008) };
    for (let t = 0; t < 2.4; t += 1 / 25) { const m = perform(ex, [{ peak: PEAK[ex], down: 1.2, up: 1 }], t); if (m) frames.push(film(t, m, cam)); }
    const got = mirrored(build, frames, ex, how, start);
    expect(most(got, 'inside')).toBeLessThan(0.5); expect(most(got, 'under')).toBeLessThan(0.1);
    if (how !== 'back') { expect(most(got, 'off')).toBeLessThan(0.5); expect(slide(got)).toBeLessThan(1); }
  });
  it.each(BUILDS)('%s: a bar on the back lies level, with the shoulders under it, however far the camera tips them', build => {
    const sk = new Skeleton(build), about = around(sk, skins[build], 'squat', 'back', 60), deg = 180 / Math.PI;
    for (const k of [0, 0.5, 1]) for (const tip of [-0.4, -0.1, 0.1, 0.4]) {
      const pts = pose(partway('squat', k, { peak: PEAK.squat })).map(q => new Vector3(...q)), hips = pts[23].clone().add(pts[24]).multiplyScalar(0.5); // the shoulders and arms, tipped sideways round the hips
      pts.forEach((q, i) => { if (i < 23) q.sub(hips).applyAxisAngle(new Vector3(0, 0, 1), tip).add(hips); });
      const p = sk.solve(pts), seen = Math.asin(new Vector3(1, 0, 0).applyQuaternion(p.turn.chest).y) * deg, bar = hold(sk, p, 'back', about)[0], slope = (way: Vector3) => Math.asin(way.y) * deg, tilt = slope(new Vector3(1, 0, 0).applyQuaternion(bar.turn)), shoulders = slope(p.at['upperArm.L'].clone().sub(p.at['upperArm.R']).normalize());
      const at = `down ${k}, tipped ${(tip * deg).toFixed(0)} degrees`; expect(Math.abs(seen), at).toBeGreaterThan(4);
      expect(Math.abs(tilt), at).toBeLessThan(5); expect(Math.abs(shoulders - tilt), at).toBeLessThan(3); expect(tilt * tip, at).toBeGreaterThan(0); // still a little the way they tip
      for (const s of ['L', 'R'] as const) expect(sk.held(p, s).distanceTo(bar.at.clone().addScaledVector(new Vector3(1, 0, 0).applyQuaternion(bar.turn), (s === 'L' ? 1 : -1) * sk.rest['upperArm.L'].x * 1.95)), at).toBeLessThan(0.02);
      const body = bodies[build]; body.follow(p); expect(body.depth({ at: bar.at, axis: new Vector3(1, 0, 0).applyQuaternion(bar.turn), size: 0.0146 }) * 100, at).toBeLessThan(0.5);
    }
  });
  it.each(BUILDS)('%s: a real squat with a bar and with dumbbells', build => {
    for (const how of ['back', 'each'] as const) expect(most(mirrored(build, squatClip(), 'squat', how, 20), 'inside'), how).toBeLessThan(0.5);
  });
});
