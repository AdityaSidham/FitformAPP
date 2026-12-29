// The barbell, and the see-through blue copy of it for the body that shows the right way.
import { Box3, Group } from 'three';
import { describe, expect, test, vi } from 'vitest';
import { Barbell } from '../src/scene/bar';
import { blueprint } from '../src/scene/show';

// The numbers on the plates are painted on a canvas. There is none here, and what they say doesn't matter.
const brush = new Proxy({}, { get: (_, k) => (k === 'measureText' ? () => ({ width: 10 }) : () => {}), set: () => true });
vi.stubGlobal('document', { createElement: () => ({ getContext: () => brush }) });

const loaded = (...totals: number[]) => { const bar = new Barbell(); bar.load(totals[0], true); for (const kg of totals.slice(1)) { bar.load(kg); bar.tick(1 / 60); } return bar; };
/** Every part from its left end to its right end and how high it reaches, in millimetres. */
const parts = (g: Group) => { g.updateMatrixWorld(true); return g.children.map(c => { const { min, max } = new Box3().setFromObject(c); return [min.x, max.x, max.y].map(v => Math.round(v * 1000)).join(' '); }).sort(); };
const copy = (bar: Barbell) => parts(blueprint({ kind: 'back', group: new Group().add(bar.group), bar }).children[0] as Group);

describe('the blue copy of the bar', () => {
  test('has every plate on, even while they’re still sliding onto the real one', () => { expect(copy(loaded(60, 100))).toEqual(copy(loaded(100))); });
  test('leaves out plates that are on their way off', () => { expect(copy(loaded(100, 60))).toEqual(copy(loaded(60))); });
  test('leaves the real bar as it is', () => { const bar = loaded(60, 100), was = parts(bar.group); copy(bar); expect(parts(bar.group)).toEqual(was); });
});

describe('loading the bar at once', () => {
  const atOnce = (...totals: number[]) => { const bar = loaded(...totals); bar.load(totals[totals.length - 1], true); return parts(bar.group); };
  test('puts every plate in its place, even when they were already on their way', () => { expect(atOnce(60, 100)).toEqual(parts(loaded(100).group)); });
  test('takes the old plates off, even when they were already leaving', () => { expect(atOnce(100, 60)).toEqual(parts(loaded(60).group)); });
});
