// Before the coach can speak: the sound has to be on, and the first line has to be there.
// Browsers keep sound off until a click. A click handled late, because the app was still loading, may not count as one.
import { beforeEach, describe, expect, test, vi } from 'vitest';

let asked = 0, works = false; const waiting: Record<string, (() => void)[]> = {};
class FakeAudio { state = 'suspended'; destination = {}; createGain() { return { connect() {} }; } decodeAudioData() { return Promise.resolve({ getChannelData: () => new Float32Array([1]), sampleRate: 24000 }); } suspend() { return Promise.resolve(); } resume() { asked++; if (!works) return new Promise<void>(() => {}); this.state = 'running'; return Promise.resolve(); } }
Object.assign(globalThis, { AudioContext: FakeAudio, addEventListener: (type: string, f: () => void) => { (waiting[type] ??= []).push(f); } });
const { Player } = await import('../src/voice/player');

/** A browser with these recordings, each a tenth of a second away. The list it gives back fills with every one that was fetched. */
function recordings(lines: Record<string, number>): string[] {
  const got: string[] = [], clips = Object.fromEntries(Object.entries(lines).map(([line, n]) => [line, Array.from({ length: n }, (_, i) => ({ file: `${line}-${i}.mp3`, text: line }))]));
  Object.assign(globalThis, { fetch: (url: string) => { const file = url.split('/').pop()!; if (file !== 'manifest.json') got.push(file); return Promise.resolve({ ok: true, json: async () => ({ clips }), arrayBuffer: () => new Promise(r => setTimeout(r, 100, new ArrayBuffer(8))) }); } }); return got;
}

beforeEach(() => { asked = 0; for (const k of Object.keys(waiting)) delete waiting[k]; vi.useFakeTimers(); });
describe('getting the coach ready', () => {
  const LINES = { 'count.1': 1, 'intro.squat': 2, 'intro.squat.pair': 1, 'intro.press': 2, 'intro.press.pair': 1, 'talk.got.8': 1 }, ready = async (p: InstanceType<typeof Player>, first: string) => { const done = vi.fn(); void p.load(first).then(done); await vi.advanceTimersByTimeAsync(90); expect(done).not.toHaveBeenCalled(); await vi.advanceTimersByTimeAsync(20); expect(done).toHaveBeenCalled(); };
  test('waits for the line you hear first, every way of saying it', async () => {
    const got = recordings(LINES); await ready(new Player(), 'intro.squat'); expect(got.sort()).toEqual(['count.1-0.mp3', 'intro.squat-0.mp3', 'intro.squat-1.mp3', 'intro.squat.pair-0.mp3']);
  });
  test('does so for the next workout too, and fetches nothing twice', async () => {
    const got = recordings(LINES), p = new Player(); await ready(p, 'intro.squat'); const was = got.length; await ready(p, 'intro.press'); expect(got.slice(was).sort()).toEqual(['intro.press-0.mp3', 'intro.press-1.mp3', 'intro.press.pair-0.mp3']);
    await p.load('intro.squat'); expect(got.length).toBe(was + 3);
  });
  test('gets the other exercises’ introductions while you get into position, so none is late, and doesn’t wait for them', async () => {
    const got = recordings(LINES), p = new Player(), done = vi.fn(); void p.load('intro.squat', ['intro.press']).then(done); await vi.advanceTimersByTimeAsync(110); expect(done).toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(500); expect(got.filter(f => f.startsWith('intro.press')).sort()).toEqual(['intro.press-0.mp3', 'intro.press-1.mp3', 'intro.press.pair-0.mp3']); expect(got).not.toContain('talk.got.8-0.mp3');
  });
});
describe('lending its voice to a video', () => {
  test('gives the recording that was asked for, or none when the coach is silent or never recorded it', async () => {
    const got = recordings({ 'count.1': 1, 'set.done': 3 }), p = new Player(), ask = async (line: string, take?: number) => { const s = p.sound(line, take); await vi.advanceTimersByTimeAsync(120); return s; }; void p.load('count.1'); await vi.advanceTimersByTimeAsync(400); got.length = 0;
    expect(await ask('count.1')).toMatchObject({ from: 0 }); expect(await ask('set.done', 1)).not.toBeNull(); expect(await ask('count.99')).toBeNull(); expect(got).toEqual([]); // it had them already
    p.mode = 'silent'; expect(await ask('count.1')).toBeNull();
  });
});
describe('turning the sound on', () => {
  test('is done at once after a click', async () => { works = true; await new Player().unlock(); expect(asked).toBe(1); expect(waiting.pointerdown).toBeUndefined(); });
  test('never holds up the start, and tries again on the next press', async () => {
    works = false; const done = vi.fn(); void new Player().unlock().then(done); await vi.advanceTimersByTimeAsync(1000);
    expect(done).toHaveBeenCalled(); works = true; waiting.pointerdown[0](); expect(asked).toBe(2);
  });
});
