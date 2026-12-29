// The coach's mouth. Short lines are decoded ahead of time, so they start at once. The rest load when they're needed.
import { folder } from '../folder';

export interface Said { line: string; text: string; /** From the coach's decision to the first sound, in ms. */ delay: number; /** From the camera frame, so tracking is included. */ fromFrame: number; /** True when it had to let another line finish. */ waited: boolean }
interface Clip { file: string; text: string; sound?: Promise<{ audio: AudioBuffer; from: number } | null> }
interface Item { line: string; expires: number; play(): Promise<void> }

const HOME = `${folder('voice')}/`;
const FIRST = /^(count\.\d$|count\.1\d$|ready|frame\.|last)/, LATE = /^(talk\.|intro\.|check\.|free\.name|count\.[2-5]\d)/;
const WHOLE = /^free\.(got|name|new)/; // introduces a movement, so it's never cut off by a count
const SHORT = /^(cue\.|praise|grind|last|pause\.)/; // worthless a moment later, so never kept waiting for long

/** Where the sound really begins. mp3 files start with a little silence, and that would add to the delay. */
function onset(b: AudioBuffer): number {
  const d = b.getChannelData(0);
  let i = 0;
  while (i < d.length && Math.abs(d[i]) < 0.008) i++;
  return i === d.length ? 0 : Math.max(0, i / b.sampleRate - 0.01);
}

/** How much the coach says. Numbers only means the count and nothing else. */
export type Mode = 'full' | 'numbers' | 'silent';
const NUMBERS = /^(count\.|free\.got)/;

export class Player {
  mode: Mode = 'full';
  onSaid: (s: Said) => void = () => {};
  private ctx = new AudioContext({ latencyHint: 'interactive' });
  private out = this.ctx.createGain();
  private clips = new Map<string, Clip[]>();
  private turn = new Map<string, number>();
  private queue: Item[] = [];
  private busy = false;
  private stopCurrent: (() => void) | null = null;
  private current = '';

  /** Silent and asleep until `unlock`. */
  constructor() { this.out.connect(this.ctx.destination); this.ctx.suspend().catch(() => {}); }

  /** Call from a click. Browsers keep sound off until then. If they don't take this for one, the next press turns it on, and nobody waits for it. */
  async unlock() {
    await Promise.race([this.ctx.resume(), new Promise(r => setTimeout(r, 600))]);
    if (this.ctx.state !== 'running') for (const press of ['pointerdown', 'keydown']) addEventListener(press, () => { void this.ctx.resume(); }, { once: true });
  }
  has(line: string) { return this.clips.has(line); }
  get talking() { return this.busy || this.queue.length > 0; }

  /** Gets every line you'd hear mid-set ready to play, `soon`, the one you hear first, and after those the ones in `then`. */
  async load(soon: string, then: string[] = []): Promise<void> {
    if (!this.clips.size) {
      const r = await fetch(`${HOME}manifest.json`);
      if (!r.ok) throw new Error(`voice list: ${r.status}`);
      this.clips = new Map(Object.entries(((await r.json()) as { clips: Record<string, Clip[]> }).clips));
    }
    // Wait only for what's needed first. The rest arrives while you get into position.
    const all = [...this.clips].flatMap(([line, list]) => list.map(c => ({ line, c }))), is = (line: string, one: string) => line === one || line.startsWith(`${one}.`), now = (line: string) => FIRST.test(line) || is(line, soon);
    const later = [...all.filter(x => !now(x.line) && !LATE.test(x.line)), ...all.filter(x => !now(x.line) && then.some(l => is(x.line, l)))];
    await Promise.all(all.filter(x => now(x.line)).map(x => this.fetch(x.c)));
    void Promise.all(Array.from({ length: 6 }, async () => { for (let x; (x = later.shift()); ) await this.fetch(x.c); }));
  }
  /** A line's recording, and where in it the first sound is, for a video. Null when there's none, or when the coach is silent. */
  async sound(line: string, take = 0) { const c = this.mode === 'silent' ? undefined : this.clips.get(line)?.[take]; return c ? this.fetch(c) : null; }
  /** Null when a clip won't load. Its words still show on screen. */
  private fetch(c: Clip) {
    return (c.sound ??= fetch(HOME + c.file).then(async r => {
      if (!r.ok) throw new Error(`${c.file}: ${r.status}`);
      const audio = await this.ctx.decodeAudioData(await r.arrayBuffer());
      return { audio, from: onset(audio) };
    }).catch(e => { console.warn('voice:', e); c.sound = undefined; return null; }));
  }

  /** Says a line. `now` clears whatever is playing, which only the rep count may do. It can't cut off a movement's introduction: then it's said straight after, or not at all if that's too late. `frame` is when its camera frame arrived. */
  say(line: string, now = false, frame = performance.now()) {
    if (this.mode === 'silent' || (this.mode === 'numbers' && !NUMBERS.test(line))) return;
    const wait = now && [this.current, ...this.queue.map(i => i.line)].some(l => WHOLE.test(l));
    if (now && !wait) this.hush();
    const clip = this.pick(line), asked = performance.now();
    if (!clip) return console.warn('voice: no recording for', line);
    void this.fetch(clip);
    this.queue.push({ line, expires: asked + (wait ? 350 : SHORT.test(line) ? 1200 : 30000), play: () => this.play(line, clip, asked, frame) });
    if (!this.busy) void this.drain();
  }
  /** Lets you hear how loud it is, whatever the mode. */
  test() { const m = this.mode; this.mode = 'full'; this.say('check.sound', true); this.mode = m; }
  hush() { this.queue = []; this.stopCurrent?.(); }

  private async drain() {
    this.busy = true;
    for (let item; (item = this.queue.shift()); ) if (performance.now() <= item.expires) { this.current = item.line; await item.play().catch(e => console.error('voice:', e)); this.current = ''; }
    this.busy = false;
  }
  private pick(line: string): Clip | undefined {
    const list = this.clips.get(line);
    if (!list) return undefined;
    const i = this.turn.get(line) ?? Math.floor(Math.random() * list.length);
    this.turn.set(line, i + 1);
    return list[i % list.length];
  }

  private async play(line: string, clip: Clip, asked: number, frame: number): Promise<void> {
    const began = performance.now();
    let hushed = false;
    this.stopCurrent = () => { hushed = true; };
    const sound = await this.fetch(clip);
    if (hushed) return;
    const lag = ((this.ctx.outputLatency || 0) + (this.ctx.baseLatency || 0)) * 1000, now = performance.now();
    this.onSaid({ line, text: clip.text, delay: now - asked + lag, fromFrame: now - frame + lag, waited: began - asked > 60 });
    await new Promise<void>(done => {
      const finish = () => { this.stopCurrent = null; done(); };
      if (!sound) { const t = setTimeout(finish, 300 + clip.text.length * 55); this.stopCurrent = () => { clearTimeout(t); finish(); }; return; }
      const node = this.ctx.createBufferSource(), gain = this.ctx.createGain();
      node.buffer = sound.audio;
      node.connect(gain).connect(this.out);
      node.onended = finish;
      this.stopCurrent = () => { node.onended = null; gain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.015); node.stop(this.ctx.currentTime + 0.08); finish(); };
      node.start(0, sound.from);
    });
  }
}
