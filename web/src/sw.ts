// Keeps FitForm working without internet. What it takes to open the site is kept by itself. The tracker and the coach's voice are big, so they're only kept when somebody
// asks for it (keep.ts). Every file's address changes when the file does (vite.config.ts), so a kept copy is always the right one and never needs checking.
import { ALL, START, type Files } from './files';
import { keepHome } from './private';

/** The parts of a service worker used here. TypeScript only knows them together with things that clash with a page's. */
interface Later extends Event { waitUntil(work: Promise<unknown>): void }
interface Asked extends Event { request: Request; respondWith(answer: Promise<Response>): void }
const sw = self as unknown as { clients: { claim(): Promise<void> }; addEventListener(type: 'install' | 'activate', on: (e: Later) => void): void; addEventListener(type: 'fetch', on: (e: Asked) => void): void };
declare const LIST: string; // the address of this version's list of files, put in when the site is built

const home = new URL('./', location.href), full = (path: string) => new URL(path, home).href, kept = (at: string) => caches.match(at, { ignoreVary: true }), PATIENCE = 3000;
keepHome();
const files = async (): Promise<Files> => { const r = (await kept(full(LIST))) ?? (await fetch(full(LIST))); if (!r.ok) throw new Error(`files: ${r.status}`); return r.json(); };

sw.addEventListener('install', e => e.waitUntil((async () => {
  const c = await caches.open(START), have = new Set((await c.keys()).map(k => k.url)), { start } = await files(); await c.addAll([LIST, ...start].map(full).filter(at => !have.has(at)));
  // The page comes last, so there's never one without its files. If a newer one is out by now, its own sw.js will keep it.
  const page = await fetch(home.href, { cache: 'reload' }); if (!page.ok || !(await page.clone().text()).includes(LIST)) throw new Error('another version is out already'); await c.put(home.href, page);
})()));

// By now nobody has the old version open, so its files can go.
sw.addEventListener('activate', e => e.waitUntil((async () => {
  const { start, all } = await files(), wanted = new Map([[START, new Set([home.href, ...[LIST, ...start].map(full)])], [ALL, new Set(all.map(([path]) => full(path)))]]);
  await Promise.all([...wanted].map(async ([name, list]) => { if (!(await caches.has(name))) return; const c = await caches.open(name); await Promise.all((await c.keys()).filter(k => !list.has(k.url)).map(k => c.delete(k))); }));
  await sw.clients.claim();
})()));

/** FitForm's own page names its list of files. An error, or a network that wants you to sign in first, doesn't. */
const ours = async (r: Response | null) => (r?.ok && /name="files"/.test(await r.clone().text().catch(() => '')) ? r : null);
/** The newest page there is, or the kept one when the internet is gone, too slow or answers with something else. */
async function page(ask: Request): Promise<Response> {
  const answer = fetch(ask).catch(() => null), slow = new Promise<null>(r => setTimeout(r, PATIENCE, null));
  return (await Promise.race([answer.then(ours), slow])) ?? (await kept(home.href)) ?? (await answer) ?? Response.error();
}
sw.addEventListener('fetch', e => {
  const { request: ask } = e, at = new URL(ask.url); if (ask.method !== 'GET' || at.origin !== home.origin) return;
  if (ask.mode !== 'navigate') e.respondWith(kept(ask.url).then(r => r ?? fetch(ask))); else if ([home.pathname, `${home.pathname}index.html`].includes(at.pathname)) e.respondWith(page(ask));
});
