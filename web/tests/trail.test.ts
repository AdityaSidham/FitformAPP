// The line a weight draws in the air during a replay, and two films side by side.
import { Quaternion, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { partway, pose } from '../src/engine/figure';
import { Skeleton } from '../src/engine/skeleton';
import { calmer, Trail, type Spot } from '../src/scene/trail';
import { copyPosture } from '../src/engine/skeleton';
import { during, facing, furthest, turnedBy, type Moment } from '../src/scene/show';

const flat = new Quaternion(), v = (x: number, y: number, z: number) => new Vector3(x, y, z);
/** A bar that goes straight down, a few centimetres lower every moment. */
const down = (n: number, z = 0): Spot[][] => Array.from({ length: n }, (_, i) => [{ at: v(0, 1.4 - i * 0.05, z), turn: flat }]);
const SIDE = v(6, 1, 0), OTHER = v(-6, 1, 0), FRONT = v(0, 1, 6);
const settle = (t: Trail, eye: Vector3, px = 1) => { for (let i = 0; i < 120; i++) t.tick(1 / 60, eye, px, false); };

describe('the way the weight went', () => {
  it('runs through the end of the bar that’s closer to you, and changes ends when you look from the other side', () => {
    const t = new Trail(); t.draw(down(11), [], true); t.reach(1); settle(t, SIDE);
    expect(t.shown.mine[0].map(p => p.x)).toEqual(Array(11).fill(expect.closeTo(1.1, 6))); expect(t.shown.mine[0].map(p => p.y.toFixed(2)).slice(0, 3)).toEqual(['1.40', '1.35', '1.30']);
    settle(t, OTHER); expect(t.shown.mine[0][5].x).toBeCloseTo(-1.1, 6); expect(t.group.visible).toBe(true);
  });
  it('stays away from the front, where it would only cross your face', () => {
    const t = new Trail(); t.draw(down(11), [], true); t.reach(1); settle(t, FRONT); expect(t.group.visible).toBe(false); settle(t, SIDE); expect(t.group.visible).toBe(true);
  });
  it('is there from every side for dumbbells, one line for each', () => {
    const pair: Spot[][] = down(11).map(([s]) => [{ at: s.at.clone().setX(0.3), turn: flat }, { at: s.at.clone().setX(-0.3), turn: flat }]), t = new Trail(); t.draw(pair, [], false); t.reach(1);
    for (const eye of [SIDE, FRONT, OTHER]) { settle(t, eye); expect(t.group.visible).toBe(true); expect(t.shown.mine.map(p => p[4].x)).toEqual([expect.closeTo(0.3, 6), expect.closeTo(-0.3, 6)]); }
  });
  it('gets as long as the replay has got, and never shorter again', () => {
    const t = new Trail(); t.draw(down(11), down(11, 0.1), true); settle(t, SIDE); expect(t.drawn).toBe(0); t.reach(0.5); expect(t.drawn).toBe(0.5); t.reach(0.2); expect(t.drawn).toBe(0.5); t.reach(1); expect(t.drawn).toBe(1);
    t.draw(down(11), [], true); expect(t.drawn).toBe(0); t.clear(); settle(t, SIDE); expect(t.group.visible).toBe(false);
  });
  it('is as wide on a sharp screen as on any other', () => { const t = new Trail(); t.draw(down(11), [], true); settle(t, SIDE, 1); const one = t.width; settle(t, SIDE, 2); expect(t.width).toBeCloseTo(one * 2, 6); expect(one).toBeGreaterThan(2); });
  it('leaves out the camera’s trembling, but not where the weight turned', () => {
    const shaky = Array.from({ length: 21 }, (_, i) => v(0, 1 - Math.sin((i / 20) * Math.PI) * 0.5, (i % 2 ? 1 : -1) * 0.004)), calm = calmer(shaky);
    expect(Math.max(...calm.slice(1, -1).map(p => Math.abs(p.z)))).toBeLessThan(0.0005); expect(calm[0]).toEqual(shaky[0]); expect(calm[20]).toEqual(shaky[20]); expect(Math.min(...calm.map(p => p.y))).toBeLessThan(0.51);
  });
});

describe('films of a rep', () => {
  const sk = new Skeleton('man'), at = (k: number) => { const p = sk.solve(pose(partway('squat', k)).map(q => new Vector3(...q))); p.at.hips.y -= sk.lowest(p); sk.place(p.at, p.turn, p.stretch, sk.shape, p.at.hips.clone()); return p; };
  /** Down for a second, up for half of one. */
  const film: Moment[] = Array.from({ length: 31 }, (_, i) => ({ t: 8 + i * 0.05, p: at(i <= 20 ? i / 20 : (30 - i) / 10) }));
  it('show any moment, also between two pictures and past the ends', () => {
    expect(during(film, 0).at.hips.y).toBeCloseTo(film[0].p.at.hips.y, 6); expect(during(film, 1).at.hips.y).toBeCloseTo(film[30].p.at.hips.y, 6); expect(during(film, 1.2).at.hips.y).toBeCloseTo(film[30].p.at.hips.y, 6);
    const half = during(film, 10.5 / 30).at.hips.y; expect(half).toBeLessThan(film[10].p.at.hips.y); expect(half).toBeGreaterThan(film[11].p.at.hips.y);
  });
  it('know when the body was furthest from how it started', () => { expect(furthest(film)).toBeCloseTo(9, 6); });
  it('can be turned to face the same way as another', () => {
    const p = film[12].p, round = turnedBy(copyPosture(p), 40); expect(facing(round) - facing(p)).toBeCloseTo(40, 4); expect(round.at.hips.y).toBeCloseTo(p.at.hips.y, 6);
    const far = (q: typeof p) => q.at['hand.L'].distanceTo(q.at['foot.R']); expect(far(round)).toBeCloseTo(far(p), 6);
  });
});
