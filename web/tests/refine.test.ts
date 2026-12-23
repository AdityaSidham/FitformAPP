import { type BufferGeometry, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { refine } from '../src/scene/refine';
import { meshOf } from './skin';

/** Edges that only one triangle uses, by place: a crack adds some. */
function open(g: BufferGeometry) {
  const p = g.attributes.position, ids = new Map<string, number>(), id = (i: number) => { const k = [p.getX(i), p.getY(i), p.getZ(i)].map(x => Math.round(x * 2e4)).join(); if (!ids.has(k)) ids.set(k, ids.size); return ids.get(k)!; }, count = new Map<string, number>(), f = g.index!.array;
  for (let i = 0; i < f.length; i += 3) for (let k = 0; k < 3; k++) { const a = id(f[i + k]), b = id(f[i + ((k + 1) % 3)]); if (a !== b) { const e = a < b ? `${a},${b}` : `${b},${a}`; count.set(e, (count.get(e) ?? 0) + 1); } }
  return [...count.values()].filter(n => n === 1).length;
}

describe.each(['man', 'woman'])('a rounder %s', build => {
  const { g, size } = meshOf(build as 'man'), once = refine(g), twice = refine(once);
  it('has four times the triangles each time', () => { expect(once.index!.count).toBe(g.index!.count * 4); expect(twice.index!.count).toBe(g.index!.count * 16); });
  it('has no new cracks', () => { expect(open(once)).toBe(open(g) * 2); });
  it('keeps the old corners and stays within 1 cm of the old surface', () => {
    const p = g.attributes.position, q = once.attributes.position, f = g.index!.array, h = once.index!.array, a = new Vector3(), b = new Vector3(), m = new Vector3(); let far = 0;
    for (let i = 0; i < p.count; i++) expect(q.getX(i)).toBe(p.getX(i));
    for (let t = 0; t < f.length; t += 3) for (const [k, l, at] of [[0, 1, 1], [1, 2, 5], [2, 0, 2]]) { a.fromBufferAttribute(p, f[t + k]); b.fromBufferAttribute(p, f[t + l]); far = Math.max(far, m.fromBufferAttribute(q, h[t * 4 + at]).distanceTo(a.add(b).multiplyScalar(0.5)) * size); }
    expect(far).toBeLessThan(0.01);
  });
  it('shares each corner between bones fully', () => { const w = twice.attributes.skinWeight; for (let i = 0; i < w.count; i++) expect(Math.abs(w.getX(i) + w.getY(i) + w.getZ(i) + w.getW(i) - 1)).toBeLessThan(0.01); });
});
