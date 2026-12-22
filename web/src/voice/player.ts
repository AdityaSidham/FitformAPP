// The coach's mouth. Recorded clips are decoded ahead of time, so they start at once. Live lines stream in while you rest.
import script from '../../../voice/lines.json';

export interface Said { line: string; text: string; by: 'clip' | 'live' | 'browser'; /** From the coach's decision to the first sound, in ms. */ delay: number; /** From the camera frame, so tracking is included. */ fromFrame: number; /** True when it had to let another line finish. */ waited: boolean }
interface Clip { sound: AudioBuffer; from: number; text: string }
interface Item { line: string; asked: number; expires: number; play(): Promise<void> }

const RATE = 24000; // what Gemini streams
const SHORT = /^(cue\.|praise|grind|last)/; // worthless a moment later, so never kept waiting for long
const plain = (s: string) => s.replace(/\s*<[^>]+>\s*/g, ' ').trim();
const wait = (ms: number) => new Promise<void>(r => setTimeout(r, ms));

// Browsers load their voices the first time you ask, so ask before anyone presses start.
if ('speechSynthesis' in window) speechSynthesis.getVoices();

/** Where the sound really begins. mp3 files start with a little silence, and that would add to the delay. */
function onset(b: AudioBuffer): number {
  const d = b.getChannelData(0);
  let i = 0;
  while (i < d.length && Math.abs(d[i]) < 0.008) i++;
  return i === d.length ? 0 : Math.max(0, i / b.sampleRate - 0.01);
}

export class Player {
  onSaid: (s: Said) => void = () => {};
  /** False when no clips have been recorded yet. The browser's own voice reads the lines instead. */
  recorded = false;
  private ctx = new AudioContext({ latencyHint: 'interactive' });
  private out = this.ctx.createGain();
  private clips = new Map<string, Clip[]>();
  private turn = new Map<string, number>();
  private queue: Item[] = [];
  private busy = false;
  private stopCurrent: (() => void) | null = null;

  constructor() { this.out.connect(this.ctx.destination); }

  /** Call from a click. Browsers keep sound off until then. */
  async unlock() { await this.ctx.resume(); }
  set muted(m: boolean) { this.out.gain.value = m ? 0 : 1; this.quiet = m; }
  private quiet = false;
  get talking() { return this.busy || this.queue.length > 0; }

  async load(): Promise<void> {
    const r = await fetch('/voice/manifest.json').catch(() => null);
    if (!r?.ok || !r.headers.get('content-type')?.includes('json')) return;
    const { clips } = (await r.json()) as { clips: Record<string, { file: string; text: string }[]> };
    await Promise.all(Object.entries(clips).flatMap(([line, list]) => list.map(async ({ file, text }) => {
      const sound = await this.ctx.decodeAudioData(await (await fetch(`/voice/${file}`)).arrayBuffer());
      this.clips.set(line, [...(this.clips.get(line) ?? []), { sound, from: onset(sound), text }]);
    })));
    this.recorded = this.clips.size > 0;
  }

  /** Says a line. `now` clears whatever is playing, which only the rep count may do. `frame` is when its camera frame arrived. */
  say(line: string, now = false, frame = performance.now()) {
    if (now) this.hush();
    const asked = performance.now();
    this.add({ line, asked, expires: asked + (SHORT.test(line) ? 1200 : 20000), play: () => this.playLine(line, asked, frame) });
  }

  /** Plays speech from the coach server once it's this line's turn. Falls back to a recorded line if the first sound takes too long. */
  live(reply: Promise<Response | null>, instead: string, stillResting: () => boolean) {
    const asked = performance.now();
    this.add({ line: 'live', asked, expires: Infinity, play: async () => {
      const r = await reply.catch(() => null);
      if (!stillResting()) { void r?.body?.cancel(); return; }
      if (!r?.ok || !r.body || !(await this.playStream(r, asked))) { if (stillResting()) await this.playLine(instead, asked); }
    } });
  }

  hush() { this.queue = []; this.stopCurrent?.(); }

  private add(item: Item) { this.queue.push(item); if (!this.busy) void this.drain(); }
  private async drain() {
    this.busy = true;
    for (let item; (item = this.queue.shift()); ) if (performance.now() <= item.expires) await item.play().catch(e => console.error('voice:', e));
    this.busy = false;
  }

  private pick<T>(line: string, list: T[]): T {
    const i = this.turn.get(line) ?? Math.floor(Math.random() * list.length);
    this.turn.set(line, i + 1);
    return list[i % list.length];
  }
  private get lag() { return ((this.ctx.outputLatency || 0) + (this.ctx.baseLatency || 0)) * 1000; }

  private times(asked: number, frame = asked, more = 0) {
    const now = performance.now();
    return { delay: now - asked + more, fromFrame: now - frame + more, waited: now - asked > 60 };
  }

  private playLine(line: string, asked: number, frame = asked): Promise<void> {
    const clips = this.clips.get(line);
    if (!clips) return this.browserVoice(line, asked, frame);
    const { sound, from, text } = this.pick(line, clips);
    return new Promise(done => {
      const node = this.ctx.createBufferSource(), gain = this.ctx.createGain();
      node.buffer = sound;
      node.connect(gain).connect(this.out);
      const finish = () => { this.stopCurrent = null; done(); };
      node.onended = finish;
      this.stopCurrent = () => { node.onended = null; gain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.015); node.stop(this.ctx.currentTime + 0.08); finish(); };
      node.start(0, from);
      this.onSaid({ line, text, by: 'clip', ...this.times(asked, frame, this.lag) });
    });
  }

  private browserVoice(line: string, asked: number, frame: number): Promise<void> {
    const list = (script.lines as Record<string, string[]>)[line];
    if (!list) return Promise.resolve();
    const text = plain(this.pick(line, list));
    const told = () => this.onSaid({ line, text, by: 'browser', ...this.times(asked, frame) });
    const reading = 250 + text.length * 55;
    if (!('speechSynthesis' in window) || !speechSynthesis.getVoices().length || this.quiet) { told(); return this.pause(reading); } // subtitles only
    return new Promise(done => {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = 'en-US'; u.rate = 1.1;
      const timer = setTimeout(() => finish(), reading + 3000), finish = () => { clearTimeout(timer); this.stopCurrent = null; done(); };
      u.onstart = told; u.onend = finish; u.onerror = finish;
      this.stopCurrent = () => { u.onend = null; speechSynthesis.cancel(); finish(); };
      speechSynthesis.speak(u);
    });
  }
  private pause(ms: number): Promise<void> {
    return new Promise(done => { const finish = () => { this.stopCurrent = null; done(); }; this.stopCurrent = finish; void wait(ms).then(finish); });
  }

  /** Resolves true once the whole line has played, false if no sound arrived. */
  private async playStream(r: Response, asked: number): Promise<boolean> {
    const reader = r.body!.getReader(), gain = this.ctx.createGain(), text = decodeURIComponent(r.headers.get('x-coach-text') ?? '');
    gain.connect(this.out);
    let at = 0, odd: Uint8Array | null = null, stopped = false;
    this.stopCurrent = () => { stopped = true; gain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.015); void reader.cancel(); };
    const patience = setTimeout(() => { if (!at) void reader.cancel(); }, 9000);
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done || stopped) break;
        const bytes: Uint8Array = odd ? new Uint8Array([...odd, ...value]) : value; // a sample can be cut in two
        odd = bytes.length % 2 ? bytes.slice(-1) : null;
        const n = bytes.length >> 1;
        if (!n) continue;
        const view = new DataView(bytes.buffer, bytes.byteOffset), sound = this.ctx.createBuffer(1, n, RATE), data = sound.getChannelData(0);
        for (let i = 0; i < n; i++) data[i] = view.getInt16(i * 2, true) / 32768;
        const node = this.ctx.createBufferSource();
        node.buffer = sound;
        node.connect(gain);
        if (!at) { // a short head start, because the sound arrives in bursts
          at = this.ctx.currentTime + 0.2;
          this.onSaid({ line: 'live', text, by: 'live', ...this.times(asked, asked, 200 + this.lag) });
        }
        at = Math.max(at, this.ctx.currentTime + 0.02);
        node.start(at);
        at += sound.duration;
      }
    } catch { /* the stream broke: whatever arrived still plays */ }
    clearTimeout(patience);
    while (at && !stopped && this.ctx.currentTime < at) await wait(40);
    this.stopCurrent = null;
    return at > 0 || stopped;
  }
}
