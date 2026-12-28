// Browsers keep sound off until a click. A click handled late, because the app was still loading, may not count as one.
import { beforeEach, describe, expect, test, vi } from 'vitest';

let asked = 0, works = false; const waiting: Record<string, (() => void)[]> = {};
class FakeAudio { state = 'suspended'; destination = {}; createGain() { return { connect() {} }; } resume() { asked++; if (!works) return new Promise<void>(() => {}); this.state = 'running'; return Promise.resolve(); } }
Object.assign(globalThis, { AudioContext: FakeAudio, addEventListener: (type: string, f: () => void) => { (waiting[type] ??= []).push(f); } });
const { Player } = await import('../src/voice/player');

beforeEach(() => { asked = 0; for (const k of Object.keys(waiting)) delete waiting[k]; vi.useFakeTimers(); });
describe('turning the sound on', () => {
  test('is done at once after a click', async () => { works = true; await new Player().unlock(); expect(asked).toBe(1); expect(waiting.pointerdown).toBeUndefined(); });
  test('never holds up the start, and tries again on the next press', async () => {
    works = false; const done = vi.fn(); void new Player().unlock().then(done); await vi.advanceTimersByTimeAsync(1000);
    expect(done).toHaveBeenCalled(); works = true; waiting.pointerdown[0](); expect(asked).toBe(2);
  });
});
