// The window a video of a set is made in, and shared or saved from. Closing it stops the work.
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

/** Whether this browser can write videos. */
export const canFilm = () => 'VideoEncoder' in window;
export type Make = (to: HTMLCanvasElement, on: (done: number) => void, signal: AbortSignal) => Promise<File>;

/** The one being made. Somebody who closes the window and asks again has to wait until that one has let go of the stage. */
let busy: Promise<unknown> = Promise.resolve();
/** Opens it and has the video made. With `calm` nothing moves while it's made, and it's up to you to play it. */
export function offer(make: Make, calm: boolean) {
  const box = $<HTMLDialogElement>('clip'), video = $<HTMLVideoElement>('clip-video'), bar = $<HTMLProgressElement>('clip-done'), save = $<HTMLAnchorElement>('clip-save'), share = $<HTMLButtonElement>('clip-share'), close = $<HTMLButtonElement>('clip-close'); if (box.open) return;
  const from = document.activeElement as HTMLElement | null, stop = new AbortController(); let url = '';
  const turn = (state: 'making' | 'ready' | 'failed', title: string, text: string) => { box.dataset.state = state; $('clip-title').textContent = title; $('clip-text').textContent = text; close.textContent = state === 'making' ? 'Cancel' : 'Close'; };
  turn('making', 'Making your video', 'It’s drawn from the 3D athlete, right here on your device. Your camera picture isn’t in it.'); bar.value = 0; share.hidden = true; box.toggleAttribute('data-calm', calm);
  close.onclick = () => box.close(); box.onclose = () => { stop.abort(); video.removeAttribute('src'); video.load(); if (url) URL.revokeObjectURL(url); if (from?.isConnected) from.focus({ preventScroll: true }); }; box.showModal(); close.focus();
  const made = busy.then(() => { stop.signal.throwIfAborted(); return make($<HTMLCanvasElement>('clip-canvas'), k => { bar.value = k; }, stop.signal); }); busy = made.catch(() => {});
  made.then(file => {
    if (stop.signal.aborted) return; url = URL.createObjectURL(file); video.src = save.href = url; save.download = file.name; if (!calm) video.play().catch(() => { video.muted = true; void video.play().catch(() => {}); }); // some browsers only let it speak after a click
    const can = !!navigator.canShare?.({ files: [file] }); share.hidden = !can; share.onclick = () => { navigator.share({ files: [file] }).catch(e => { if ((e as Error).name !== 'AbortError') console.warn('sharing:', e); }); }; save.className = can ? 'plain' : 'go';
    turn('ready', 'Your video is ready', 'It only leaves this device if you share it.'); (can ? share : save).focus();
  }, e => { if (stop.signal.aborted) return; console.warn('video:', e); turn('failed', 'That didn’t work', 'This browser couldn’t write the video. A new version of Chrome, Edge or Safari can.'); });
}
