import { describe, expect, it } from 'vitest';
import { canvasFor, part } from '../src/scene/stage';

/** The canvas of a window of 1280 by 760 points, with a pixel for each. */
const HAS = { x: 1280, y: 760 };

describe('the part of the canvas a picture gets', () => {
  it('is all of it, pixel for pixel, when that is just right', () => { expect(part(HAS, 1, HAS)).toEqual({ ratio: 1, wide: 1280, tall: 760, w: 1280, h: 760, short: false }); });
  it('is smaller for fewer pixels, and stretched over the same place', () => {
    const p = part(HAS, 0.6, HAS); expect([p.wide, p.tall, p.short]).toEqual([768, 456, false]);
    // You see 1280 by 760 points of the page. Half a pixel is left out at the far edges, or the unused ones beside it would shine through.
    expect((1280 * HAS.x) / p.w).toBeCloseTo(767.5, 1); expect((760 * HAS.y) / p.h).toBeCloseTo(455.5, 1);
  });
  it('is small for a small picture, so going back to the big one needs nothing', () => { const p = part({ x: 240, y: 150 }, 1, HAS); expect([p.wide, p.tall, p.short]).toEqual([240, 150, false]); });
  it('makes do with what there is in a bigger window, in the right proportions, and says it needs more', () => { const p = part({ x: 1600, y: 800 }, 1, HAS); expect([p.wide, p.tall, p.short]).toEqual([1280, 640, true]); expect(p.ratio).toBeCloseTo(0.8, 5); });
  it('does the same on a phone that was turned', () => { const p = part({ x: 844, y: 390 }, 2, { x: 780, y: 1688 }); expect([p.wide, p.short]).toEqual([780, true]); expect(p.wide / p.tall).toBeCloseTo(844 / 390, 1); });
  it('is all of a canvas that was made for it, also when that takes rounding', () => {
    for (const ratio of [1, 1.24, 1.3888, 1.5555, 1.8, 2]) for (const [x, y] of [[1512, 860], [1366, 768], [393.2, 851.6]]) { const has = canvasFor({ x, y }, ratio), p = part({ x, y }, ratio, has); expect([p.wide, p.tall, p.short], `${x} by ${y}, ${ratio}`).toEqual([has.x, has.y, false]); }
  });
});
