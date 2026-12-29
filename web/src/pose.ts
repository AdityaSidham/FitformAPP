// The camera and the body tracker. The video is processed here in the browser and goes nowhere else.
import type { Frame } from './engine/geometry';
import { folder } from './folder';
import { reading, type Reading } from './light';
import type { Answer, Ask } from './pose.worker';
import type { Body, Chip } from './tracker';

export type Shot = ImageBitmap | HTMLCanvasElement;
export interface Tracker {
  /** Where it runs, for the test page. */
  readonly place: 'background' | 'page'; readonly chip: Chip;
  /** Finds the body in what the video shows right now, and hands back that picture. With `both`, also the cleaned one it looked at, when it was too dark. */
  look(video: HTMLVideoElement, at: number, both?: boolean): Promise<{ body: Body | null; shot: Shot; took: number; light: Reading; clean?: Shot }>;
  /** Call when nobody is mid-set. It's the only time the tracker may try something that holds things up. */
  pause(): void;
}

const asked = new URLSearchParams(location.search).get('tracker'); // page, cpu or gpu, for testing
const files = () => new URL(folder('pose'), document.baseURI).href;
const fixed: Chip | undefined = asked === 'cpu' ? 'CPU' : asked === 'gpu' ? 'GPU' : undefined;
let tracker: Promise<Tracker> | null = null;

export function loadPose(): Promise<Tracker> {
  return (tracker ??= (asked === 'page' ? onPage() : inBackground().catch(e => { console.warn('tracker: running on the page instead,', e); return onPage(); })).catch(e => { tracker = null; throw e instanceof Error ? e : new Error('the tracker’s files didn’t load'); /* a script tag only says that something went wrong */ }));
}

/** One worker with the tracker running on one chip. */
interface Runner { chip: Chip; times: number[]; look: Tracker['look']; stop(): void }
async function runner(chip: Chip): Promise<Runner> {
  const worker = new Worker(new URL('./pose.worker.ts', import.meta.url), { type: 'module' });
  let heard: ((a: Answer) => void) | null = null;
  worker.onmessage = (e: MessageEvent<Answer>) => { const h = heard; heard = null; h?.(e.data); };
  worker.onerror = e => { e.preventDefault(); const h = heard; heard = null; h?.({ failed: e.message || 'the worker did not start' }); };
  const ask = <T extends Answer>(m: Ask, hand: Transferable[] = []) => new Promise<T>((yes, no) => { heard = a => ('failed' in a ? no(new Error(a.failed)) : yes(a as T)); worker.postMessage(m, hand); });
  const started = await ask<{ ready: Chip }>({ folder: files(), chip }).catch(e => { worker.terminate(); throw e; }), times: number[] = [];
  return {
    chip: started.ready, times, stop: () => worker.terminate(),
    look: async (video, at, both = false) => {
      const shot = await createImageBitmap(video), found = await ask<Extract<Answer, { shot: ImageBitmap }>>({ shot, at, both }, [shot]);
      if (found.body) { times.push(found.took); if (times.length > ENOUGH) times.shift(); } // an empty picture is quicker, so it says nothing
      return found;
    },
  };
}

const ENOUGH = 24, KEEPS_UP = 30; // frames to judge by, and the milliseconds that still allow 30 a second
const typical = (r: Runner) => (r.times.length < ENOUGH ? NaN : [...r.times].sort((a, b) => a - b)[ENOUGH >> 1]);
const remembered = { get: () => { try { return localStorage.getItem('tracker') === 'GPU' ? 'GPU' as const : 'CPU' as const; } catch { return 'CPU' as const; } }, set: (c: Chip) => { try { localStorage.setItem('tracker', c); } catch { /* private window */ } } };

/** Runs on the processor, which leaves the graphics chip to the 3D scene. If that turns out too slow for 30 frames a second, it tries the graphics
 *  chip in the next rest, because starting it can hold everything up for seconds, and then stays with whichever is quicker. */
async function inBackground(): Promise<Tracker> {
  if (typeof OffscreenCanvas === 'undefined' || typeof createImageBitmap === 'undefined') throw new Error('no background drawing in this browser');
  let now = await runner(fixed ?? remembered.get()), other: Runner | null = null, tried = !!fixed || now.chip === 'GPU';
  return {
    place: 'background', get chip() { return now.chip; },
    look: async (video, at, both) => {
      const found = await now.look(video, at, both), t = typical(now);
      if (other && !Number.isNaN(t)) { const slower = t < 0.8 * typical(other) ? other : now; now = slower === now ? other : now; slower.stop(); other = null; remembered.set(now.chip); }
      return found;
    },
    pause: () => { if (!tried && typical(now) > KEEPS_UP) { tried = true; void runner('GPU').then(r => { if (r.chip === 'GPU') { other = now; now = r; } else r.stop(); }, () => {}); } },
  };
}

async function onPage(): Promise<Tracker> {
  const { start } = await import('./tracker'), finder = await start(files(), fixed), shot = document.createElement('canvas'), ctx = shot.getContext('2d')!;
  return {
    place: 'page', chip: finder.chip,
    look: async (video, at, both) => {
      if (shot.width !== video.videoWidth || shot.height !== video.videoHeight) { shot.width = video.videoWidth; shot.height = video.videoHeight; }
      ctx.drawImage(video, 0, 0);
      const began = performance.now(), body = finder.find(shot, at);
      return { body, shot, took: performance.now() - began, light: reading(finder.light), clean: (both && (finder.cleaned as HTMLCanvasElement | null)) || undefined };
    },
    pause: () => {},
  };
}

export class CameraError extends Error {}

export async function openCamera(video: HTMLVideoElement): Promise<void> {
  if (!navigator.mediaDevices?.getUserMedia) throw new CameraError('This browser can only use the camera on a secure (https) page.');
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } } });
  } catch (e) {
    const name = (e as DOMException).name;
    throw new CameraError(
      name === 'NotAllowedError' ? 'Camera access is blocked. Allow it from the icon next to the address, then start again.'
      : name === 'NotFoundError' ? 'No camera found. Plug one in, or watch the demo instead.'
      : name === 'NotReadableError' ? 'Another app is using the camera. Close it, then start again.'
      : 'The camera did not start. Reload the page and try again.');
  }
  await video.play();
}

export function closeCamera(video: HTMLVideoElement) {
  (video.srcObject as MediaStream | null)?.getTracks().forEach(t => t.stop());
  video.srcObject = null;
}

/** Calls back with a pose for each new video frame until the returned function is called. `shot` is the picture the pose belongs to, `now` when it was
 *  taken, `took` how long the tracker needed and `light` what the picture's light is like. While `both` says so, `clean` is what the tracker saw of a dark one.
 *  A frame that arrives while it's busy waits, and only the newest one does. */
export function watch(video: HTMLVideoElement, tracker: Tracker, each: (f: Frame | null, now: number, shot: Shot, took: number, light: Reading, clean?: Shot) => void, broken: (e: unknown) => void, both = () => false): () => void {
  let on = true, busy = false, waiting = false, last = -1;
  const next = () => { if (on) 'requestVideoFrameCallback' in video ? video.requestVideoFrameCallback(fresh) : requestAnimationFrame(fresh); };
  const fresh = () => { waiting = true; void look(); next(); };
  async function look() {
    const now = performance.now();
    if (!on || busy || !waiting || !video.videoWidth || now <= last) return;
    busy = true; waiting = false; last = now;
    try {
      const { body, shot, took, light, clean } = await tracker.look(video, now, both());
      if (on) each(body && { t: now / 1000, ...body }, now, shot, took, light, clean);
      for (const s of [shot, clean]) if (s && 'close' in s) s.close();
    } catch (e) { if (on) { on = false; broken(e); } return; }
    busy = false; void look();
  }
  next();
  return () => { on = false; };
}
