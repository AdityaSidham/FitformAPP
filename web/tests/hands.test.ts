import { Euler, Quaternion, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { Pace, Wrists, boxOf, isHand, turnOf, type Spots } from '../src/engine/hands';
import { film, still } from '../src/engine/figure';
import { Skeleton, toPoints } from '../src/engine/skeleton';

const KNUCKLES: Record<number, [number, number]> = { 0: [0, 0], 5: [0.95, 0.27], 9: [1, 0.02], 13: [0.94, -0.2], 17: [0.85, -0.4] }, SCALE = 400, PALM = 0.093, DEG = 180 / Math.PI;
/** What a camera sees of a hand pointing this way. */
const seen = (along: Vector3, across: Vector3, x = 300, y = 300): Spots => ({ at: Array.from({ length: 21 }, (_, i) => { const [a, b] = KNUCKLES[i] ?? [1.2, 0]; return [x + PALM * SCALE * (along.x * a + across.x * b), y + PALM * SCALE * (along.y * a + across.y * b)]; }), sure: Array(21).fill(0.5) });

describe('which way a hand points', () => {
  it('finds it from a flat picture, for wrists bent up to 45 degrees any way', () => {
    const fore = new Vector3(0.1, -1, 0.15).normalize(), off: number[] = [];
    for (const x of [-45, -20, 0, 20, 45]) for (const y of [-80, -40, 0, 40, 80]) for (const z of [-30, 0, 30]) {
      const arm = new Quaternion().setFromUnitVectors(new Vector3(0, -1, 0), fore), q = arm.multiply(new Quaternion().setFromEuler(new Euler(x / DEG, y / DEG, z / DEG, 'YXZ'))), along = new Vector3(0, -1, 0).applyQuaternion(q), across = new Vector3(1, 0, 0).applyQuaternion(q);
      const t = turnOf(seen(along, across), fore, SCALE, { along, across }); off.push(t.along.angleTo(along) * DEG);
    }
    off.sort((a, b) => a - b); expect(off[Math.floor(off.length * 0.9)]).toBeLessThan(8);
  });
  it('turns away what is no hand, or is outside the picture', () => {
    const f = film(0, { ...still('press') }, { yaw: 0, width: 640, height: 720 }), box = boxOf(f.image, 0)!, w = f.image[15], e = f.image[13], up = new Vector3(w.x - e.x, w.y - e.y, 0).normalize(), good = seen(up, new Vector3(-up.y, up.x, 0), w.x, w.y);
    expect(isHand(good, box, f.image, 0, [640, 720])).toBe(true);
    expect(isHand({ ...good, sure: Array(21).fill(0.15) }, box, f.image, 0, [640, 720])).toBe(false);
    expect(isHand(good, box, f.image, 0, [640, Math.round(w.y)])).toBe(false);
    expect(isHand(seen(up.clone().negate(), new Vector3(1, 0, 0), w.x, w.y), box, f.image, 0, [640, 720])).toBe(false);
  });
  it('rests longer when the body tracker slows down, and less once it recovers', () => {
    const p = new Pace(), run = (slow: number, n = 200) => { for (let i = 0; i < n; i++) p.body(i % 2 ? 25 + slow : 25, i % 2 === 1); };
    run(0); expect(p.rest).toBe(0.6); run(20); expect(p.rest).toBeGreaterThan(3); run(0, 600); expect(p.rest).toBeLessThan(0.7);
  });
  it('keeps wrists straight until a hand is clear, and lets go when it is lost', () => {
    const w = new Wrists(), sk = new Skeleton('man'), base = film(0, still('press'), { yaw: 0, width: 640, height: 720 }), fore = new Vector3(base.world[15].x - base.world[13].x, base.world[15].y - base.world[13].y, base.world[15].z - base.world[13].z).normalize(), side = new Vector3(1, 0, 0).addScaledVector(fore, -fore.x).normalize(), along = fore.clone().applyAxisAngle(side.clone().cross(fore), 0.5), across = side.clone().applyAxisAngle(side.clone().cross(fore), 0.5);
    const bend = (t: number) => { const f = w.apply({ ...base, t }), p = sk.solve(toPoints(f.world), undefined, { L: f.hands![0], R: f.hands![1] }); return [p.turn['hand.L'].angleTo(p.turn['foreArm.L']) * DEG, f.hands![0]]; };
    expect(bend(0)[0]).toBeLessThan(1);
    for (let t = 0.1; t < 1; t += 0.1) { w.see({ ...base, t }, 0, seen(along, across), SCALE); bend(t); }
    const usual = bend(1)[0], flip = across.clone().negate(); w.see({ ...base, t: 1 }, 0, seen(along, flip), SCALE);
    const [there, sure] = bend(1); expect(sure).toBeGreaterThan(0.6); expect(there).toBeGreaterThan(15); expect(Math.abs(there - usual)).toBeLessThan(15); // one flipped look changes little
    for (let t = 1; t < 2.2; t += 1 / 30) bend(t);
    expect(bend(2.2)[0]).toBeLessThan(3);
  });
});
