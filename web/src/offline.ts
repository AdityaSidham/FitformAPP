// Training without internet. The page itself is kept by the browser's own helper, sw.ts, once it has opened. The big files only come when somebody asks for them (keep.ts).
/** The built page names its list of files. While developing there's none, and then nothing is kept. */
export const list = () => document.querySelector<HTMLMetaElement>('meta[name="files"]')?.content ?? '';
export const canKeep = () => !!list() && 'serviceWorker' in navigator && 'caches' in window;

/** Has the browser keep what the page opens with, and waits until it has. */
export async function keepPage() {
  const r = await navigator.serviceWorker.register('sw.js', { updateViaCache: 'none' }), next = r.installing; if (!next) return;
  await new Promise<void>((done, fail) => { next.addEventListener('statechange', () => { if (next.state === 'redundant') fail(new Error('the page couldn’t be kept')); else done(); }); });
}

/** Whether the site can be reached right now. sw.ts only answers when something is to be read, so this really asks. */
export const reached = () => fetch('./', { method: 'HEAD', cache: 'no-store' }).then(r => r.ok, () => false);

/** Somebody who asked for the big files once gets the changed ones by themselves after an update. */
const WISH = 'keep';
export const wish = { get on() { try { return localStorage.getItem(WISH) !== null; } catch { return false; } }, set on(v: boolean) { try { if (v) localStorage.setItem(WISH, '1'); else localStorage.removeItem(WISH); } catch { /* private window */ } } };

/** Chrome and Edge say when the site can be installed like an app, and wait until somebody wants to. */
interface Offer extends Event { prompt(): Promise<unknown> }
export const app = { offer: null as Offer | null };
export function hearOffer() { addEventListener('beforeinstallprompt', e => { e.preventDefault(); app.offer = e as Offer; }); addEventListener('appinstalled', () => { app.offer = null; }); }
