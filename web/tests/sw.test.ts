// The part that keeps FitForm working without internet, with a made-up browser around it: its store of files, the internet, and what the browser tells it.
import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';
import { ALL, START } from '../src/files';

const HOME = 'https://x.test/app/', LIST = 'files.2.json', FILES = { start: ['assets/app-2.js', 'home.b/first.webp'], all: [['pose.a/model.task', 9]] }, page = (list: string) => `<html><meta name="files" content="${list}"></html>`;
class Store { files = new Map<string, Response>(); keys = async () => [...this.files.keys()].map(url => ({ url })); put = async (url: string, r: Response) => { this.files.set(url, r); }; delete = async (k: { url: string }) => this.files.delete(k.url); match = async (url: string) => this.files.get(url)?.clone(); addAll = async (urls: string[]) => { for (const url of urls) { const r = await fetch(url); if (!r.ok) throw new TypeError(`${url}: ${r.status}`); this.files.set(url, r); } }; }
let stores: Map<string, Store>, on: Record<string, (e: unknown) => void>, web: Record<string, () => Response | Promise<Response>>, asked: string[], claimed: number;
const has = (name: string) => [...(stores.get(name)?.files.keys() ?? [])].map(u => u.slice(HOME.length)).sort(), read = async (r: Response | undefined) => (r ? r.text() : 'nothing'), keep = (name: string, path: string, text: string) => { (stores.get(name) ?? stores.set(name, new Store()).get(name)!).files.set(HOME + path, new Response(text)); };

beforeEach(async () => {
  stores = new Map(); on = {}; asked = []; claimed = 0; web = { '': () => new Response(page(LIST)), [LIST]: () => Response.json(FILES), 'assets/app-2.js': () => new Response('app 2'), 'home.b/first.webp': () => new Response('first'), 'pose.a/model.task': () => new Response('model') };
  vi.stubGlobal('caches', { has: async (n: string) => stores.has(n), open: async (n: string) => stores.get(n) ?? stores.set(n, new Store()).get(n)!, match: async (url: string) => { for (const s of stores.values()) { const r = await s.match(url); if (r) return r; } } });
  vi.stubGlobal('location', { href: `${HOME}sw.js` }); vi.stubGlobal('LIST', LIST); vi.stubGlobal('fetch', async (to: string | Request) => { const path = (typeof to === 'string' ? to : to.url).slice(HOME.length); asked.push(path); const f = web[path]; if (!f) return new Response('not here', { status: 404 }); return f(); });
  vi.stubGlobal('self', { location, clients: { claim: async () => { claimed++; } }, addEventListener: (type: string, f: (e: unknown) => void) => { on[type] = f; } }); vi.resetModules(); await import('../src/sw');
});
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });
/** What the browser does: it tells it something, and waits. */
const tell = async (type: 'install' | 'activate') => { let work: Promise<unknown> = Promise.resolve(); on[type]({ waitUntil: (w: Promise<unknown>) => { work = w; } }); await work; };
const ask = async (path: string, more: Partial<Request> = {}) => { let answer: Promise<Response> | undefined; on.fetch({ request: { url: path.startsWith('http') ? path : HOME + path, method: 'GET', mode: 'cors', ...more }, respondWith: (r: Promise<Response>) => { answer = r; } }); return answer ? read(await answer) : 'the browser’s own business'; };
const gone = () => { throw new TypeError('Failed to fetch'); }, offline = () => { for (const k of Object.keys(web)) web[k] = gone; }, visit = () => ask('', { mode: 'navigate' });

describe('keeping the page', () => {
  test('keeps what it opens with, and leaves the big files alone', async () => { await tell('install'); expect(has(START)).toEqual(['', 'assets/app-2.js', LIST, 'home.b/first.webp'].sort()); expect(has(ALL)).toEqual([]); });
  test('doesn’t get what it already has again', async () => { keep(START, 'home.b/first.webp', 'first'); await tell('install'); expect(asked).not.toContain('home.b/first.webp'); });
  test('keeps no page when one of its files can’t be had', async () => { delete web['assets/app-2.js']; await expect(tell('install')).rejects.toThrow(); expect(has(START)).not.toContain(''); });
  test('keeps no page of another version, because its files aren’t the ones it has', async () => { web[''] = () => new Response(page('files.3.json')); await expect(tell('install')).rejects.toThrow(); expect(has(START)).not.toContain(''); });
  test('throws away what the new version doesn’t need, and takes over', async () => { await tell('install'); keep(START, 'assets/app-1.js', 'app 1'); keep(ALL, 'pose.a/model.task', 'model'); keep(ALL, 'voice.old/1.mp3', 'one'); await tell('activate'); expect(has(START)).not.toContain('assets/app-1.js'); expect(has(START)).toContain('assets/app-2.js'); expect(has(ALL)).toEqual(['pose.a/model.task']); expect(claimed).toBe(1); });
});

describe('opening the page', () => {
  test('is the newest one when there’s internet', async () => { await tell('install'); web[''] = () => new Response(page('files.3.json')); expect(await visit()).toBe(page('files.3.json')); });
  test('is the kept one when there’s none', async () => { await tell('install'); offline(); expect(await visit()).toBe(page(LIST)); });
  test('is the kept one when the internet is too slow', async () => { await tell('install'); web[''] = () => new Promise(() => {}); vi.useFakeTimers(); const answer = visit(); await vi.advanceTimersByTimeAsync(3100); expect(await answer).toBe(page(LIST)); });
  test('waits for a slow internet when nothing is kept', async () => { web[''] = () => new Promise(r => setTimeout(r, 5000, new Response(page(LIST)))); vi.useFakeTimers(); const answer = visit(); await vi.advanceTimersByTimeAsync(5100); expect(await answer).toBe(page(LIST)); });
  test('is the kept one when something else answers, like an error or a page that isn’t FitForm', async () => { await tell('install'); web[''] = () => new Response('oops', { status: 503 }); expect(await visit()).toBe(page(LIST)); web[''] = () => new Response('<html>Sign in to this network</html>'); expect(await visit()).toBe(page(LIST)); });
  test('is whatever answers when nothing is kept', async () => { web[''] = () => new Response('oops', { status: 503 }); expect(await visit()).toBe('oops'); });
  test('works with index.html in the address too, and leaves other pages alone', async () => { await tell('install'); offline(); expect(await ask('index.html', { mode: 'navigate' })).toBe(page(LIST)); expect(await ask('LICENSE.html', { mode: 'navigate' })).toBe('the browser’s own business'); });
});

describe('the files', () => {
  test('come from the device when they’re kept, and nobody is asked', async () => { keep(ALL, 'pose.a/model.task', 'model'); asked = []; expect(await ask('pose.a/model.task')).toBe('model'); expect(asked).toEqual([]); });
  test('come from the internet when they aren’t', async () => { expect(await ask('pose.a/model.task')).toBe('model'); expect(asked).toEqual(['pose.a/model.task']); });
  test('of other sites, and anything that sends something, aren’t its business', async () => { expect(await ask('https://other.test/a')).toBe('the browser’s own business'); expect(await ask('a', { method: 'POST' })).toBe('the browser’s own business'); });
});
