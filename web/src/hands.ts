// Runs the hand tracker beside the body tracker: close-ups go out when it's free, and each camera frame comes back with the hands turned right.
import { boxOf, isHand, Pace, Wrists, type Box } from './engine/hands';
import { scaleOf } from './engine/features';
import type { Frame } from './engine/geometry';
import { folder } from './folder';
import type { HandAnswer, HandAsk } from './hands.worker';
import type { Shot } from './pose';

const TOO_SLOW = 260, asked = new URLSearchParams(location.search).get('hands'); // `off`, for testing
export class Hands {
  private worker: Worker | null = null; private ready = false; private busy = false; private free = 0; private next: 0 | 1 = 0; private wrists = new Wrists(); private pace = new Pace(); private times: number[] = [];
  private asked: { id: number; side: 0 | 1; box: Box; frame: Frame; size: [number, number] } | null = null; private id = 0;
  /** What happened, for the test page. */
  state = asked === 'off' ? 'off' : 'not started'; looks = 0; clear = 0;
  /** The usual time for one close-up, in milliseconds. */
  get usual() { return [...this.times].sort((a, b) => a - b)[this.times.length >> 1] ?? NaN; }

  /** Loads it once. Without it everything else still works, and wrists stay straight. */
  start() {
    if (this.worker || this.state === 'off' || typeof OffscreenCanvas === 'undefined') return;
    this.state = 'loading';
    const send = (m: HandAsk) => this.worker?.postMessage(m);
    this.worker = new Worker(new URL('./hands.worker.ts', import.meta.url), { type: 'module' });
    this.worker.onerror = e => { e.preventDefault(); this.stop(`off, ${e.message || 'the worker did not start'}`); };
    this.worker.onmessage = ({ data }: MessageEvent<HandAnswer>) => {
      if ('failed' in data) { this.stop(`off, ${data.failed}`); return; }
      if ('ready' in data) { this.ready = true; this.state = 'on'; return; }
      const a = this.asked; this.busy = false; this.free = performance.now() + Math.min(700, data.took * this.pace.rest);
      this.times.push(data.took); if (this.times.length > 24) this.times.shift();
      if (this.times.length > 11 && this.usual > TOO_SLOW) { this.stop(`off, too slow here at ${Math.round(this.usual)} ms`); return; }
      if (!a || a.id !== data.id) return;
      const k = a.box.size / 256, spots = { at: data.at.map(([x, y]): [number, number] => [a.box.x + x * k, a.box.y + y * k]), sure: data.sure }, good = isHand(spots, a.box, a.frame.image, a.side, a.size);
      this.looks++; if (good) this.clear++;
      this.wrists.see(a.frame, a.side, good ? spots : null, scaleOf(a.frame.image, a.frame.world));
    };
    send({ folder: new URL(folder('hands'), document.baseURI).href });
  }
  private stop(why: string) { console.warn('hand tracker:', why); this.worker?.terminate(); this.worker = null; this.ready = false; this.state = why; this.wrists = new Wrists(); }
  /** Forgets the last person. */
  reset() { this.wrists = new Wrists(); this.asked = null; this.looks = this.clear = 0; }

  /** Takes a frame as the body tracker found it, the picture it came from, and how long finding it took. */
  apply(f: Frame, shot: Shot, took: number): Frame {
    if (this.ready) this.pace.body(took, this.busy);
    if (this.ready && !this.busy && performance.now() >= this.free) {
      const first = this.next, side = ([first, (1 - first) as 0 | 1] as const).find(s => boxOf(f.image, s));
      if (side !== undefined) {
        const box = boxOf(f.image, side)!, x = Math.round(box.x), y = Math.round(box.y), size = Math.round(box.size), id = ++this.id;
        this.next = (1 - side) as 0 | 1; this.busy = true; this.asked = { id, side, box: { x, y, size }, frame: f, size: [shot.width, shot.height] };
        createImageBitmap(shot, x, y, size, size, { resizeWidth: 256, resizeHeight: 256, resizeQuality: 'medium' }).then(cut => { if (this.worker) this.worker.postMessage({ id, shot: cut } satisfies HandAsk, [cut]); else cut.close(); }, () => { this.busy = false; });
      }
    }
    return this.wrists.apply(f);
  }
}
