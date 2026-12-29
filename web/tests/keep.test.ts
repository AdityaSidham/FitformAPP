// Keeping the site for use without internet: which files, and the download somebody asks for.
import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';
import { ALL, sort } from '../src/files';
import { Keeper, type Kept } from '../src/keep';
import { words } from '../src/ui/keep';

const f = (path: string, size = 10) => ({ path, size });
describe('which files are kept', () => {
  test('the page’s own by themselves, the tracker and the voice only when asked', () => {
    const { start, all } = sort([f('assets/app-1.js'), f('body.ab/man.glb'), f('pose.ab/pose_landmarker_full.task', 9), f('hands.ab/hand.onnx', 8), f('voice.ab/count-1.mp3', 7), f('assets/ort-1.wasm', 6), f('home.ab/first.webp')]);
    expect(start).toEqual(['assets/app-1.js', 'body.ab/man.glb', 'home.ab/first.webp']); expect(all).toEqual([['assets/ort-1.wasm', 6], ['hands.ab/hand.onnx', 8], ['pose.ab/pose_landmarker_full.task', 9], ['voice.ab/count-1.mp3', 7]]);
  });
  test('the coach’s words come with the page, so without the voice you can still read them', () => { const { start, all } = sort([f('voice.ab/manifest.json'), f('voice.ab/count-1.mp3')]); expect(start).toEqual(['voice.ab/manifest.json']); expect(all).toEqual([['voice.ab/count-1.mp3', 10]]); });
  test('not what only shops, search engines or old browsers need', () => { const { start, all } = sort(['index.html', 'sw.js', 'files.ab.json', 'preview.jpg', 'manifest.webmanifest', 'icons/512.png', 'hands.ab/LICENSE.txt', 'pose.ab/vision_wasm_internal.wasm', 'pose.ab/vision_wasm_internal.js', 'pose.ab/vision_wasm_module_internal.wasm'].map(p => f(p))); expect(start).toEqual([]); expect(all.map(a => a[0])).toEqual(['pose.ab/vision_wasm_module_internal.wasm']); });
});

/** A browser's store of files, as far as it's used here. */
class Store { files = new Map<string, Response>(); room = Infinity; keys = async () => [...this.files.keys()].map(url => ({ url })); put = async (url: string, r: Response) => { const b = await r.arrayBuffer(); if (b.byteLength > this.room) throw Object.assign(new Error('no room'), { name: 'QuotaExceededError' }); this.files.set(url, new Response(b, { headers: r.headers })); }; }
const HOME = 'https://x.test/app/', LIST = `${HOME}files.1.json`, sizes: Record<string, number> = { 'pose/a.task': 5000, 'pose/b.wasm': 3000, 'voice/c.mp3': 200, 'voice/d.mp3': 300, 'voice/e.mp3': 400 };
let stores: Map<string, Store>, asked: string[], listed: boolean, page: () => Promise<unknown>, down: (path: string) => boolean | 'halfway' | number, heard: Kept[];
beforeEach(() => {
  stores = new Map(); asked = []; listed = true; page = async () => {}; down = () => false; heard = [];
  vi.stubGlobal('caches', { has: async (n: string) => stores.has(n), open: async (n: string) => stores.get(n) ?? stores.set(n, new Store()).get(n)!, delete: async (n: string) => stores.delete(n) }); vi.stubGlobal('navigator', {}); vi.spyOn(console, 'warn').mockImplementation(() => {});
  vi.stubGlobal('fetch', async (url: string, how?: { signal?: AbortSignal }) => { how?.signal?.throwIfAborted(); const path = url.slice(HOME.length); if (url === LIST) return !listed ? new Response('not here', { status: 404 }) : Response.json({ start: [], all: Object.entries(sizes) }); asked.push(path); const off = down(path); if (off === true) throw new TypeError('Failed to fetch'); if (off === 'halfway') return new Response(new ReadableStream({ start: c => c.enqueue(new Uint8Array(sizes[path] / 2)), pull: c => c.error(new TypeError('network error')) }, { highWaterMark: 0 })); if (off) return new Response('', { status: off }); return new Response(new Uint8Array(sizes[path]), { headers: { 'content-type': `x/${path.split('.')[1]}` } }); });
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });
const keeper = (pauses = [0, 0, 0]) => new Keeper(LIST, HOME, () => page(), now => heard.push(now), pauses), times = (path: string) => asked.filter(p => p === path).length;

describe('the download', () => {
  test('gets every file, and says how far it is', async () => {
    const k = keeper(); await k.look(); expect(k.now).toEqual({ at: 'none', have: 0, all: 8900 }); await k.get(); expect(k.now).toEqual({ at: 'whole', have: 8900, all: 8900 });
    const kept = stores.get(ALL)!; expect([...kept.files.keys()].sort()).toEqual(Object.keys(sizes).map(p => HOME + p).sort()); expect(kept.files.get(`${HOME}voice/c.mp3`)!.headers.get('content-type')).toBe('x/mp3');
    const going = heard.filter(h => h.at === 'going').map(h => h.have); expect(going).toEqual([...going].sort((a, b) => a - b)); expect(going.at(-1)).toBe(8900);
  });
  test('goes on where it was after a break', async () => {
    const k = keeper(); down = p => p === 'voice/d.mp3'; await k.get(); expect(k.now.at).toBe('failed'); const had = stores.get(ALL)!.files.size; expect(had).toBe(4); expect(k.now.have).toBe(8600); // all the others got here meanwhile
    down = () => false; asked = []; await k.get(); expect(k.now.at).toBe('whole'); expect(asked).toHaveLength(5 - had);
  });
  test('a file that doesn’t arrive gets another try', async () => { const k = keeper(); down = p => p === 'voice/d.mp3' && times(p) < 4; await k.get(); expect(k.now.at).toBe('whole'); expect(times('voice/d.mp3')).toBe(4); expect(asked).toHaveLength(8); expect(heard.map(h => h.at)).not.toContain('failed'); });
  test('also when it breaks off halfway, and those bytes aren’t counted twice', async () => { const k = keeper(); down = p => p === 'pose/a.task' && times(p) < 3 && 'halfway'; await k.get(); expect(k.now).toEqual({ at: 'whole', have: 8900, all: 8900 }); expect(Math.max(...heard.map(h => h.have))).toBe(8900); });
  test('or when the server is too busy for a moment', async () => { const k = keeper(); down = p => p === 'voice/c.mp3' && times(p) < 2 && 503; await k.get(); expect(k.now.at).toBe('whole'); });
  test('it gives up after a few tries', async () => { const k = keeper(); down = p => p === 'voice/d.mp3'; await k.get(); expect(k.now.at).toBe('failed'); expect(times('voice/d.mp3')).toBe(4); });
  test('a file that’s gone means there’s a newer version, so it doesn’t ask again', async () => { const k = keeper(); down = p => p === 'voice/d.mp3' && 404; await k.get(); expect(k.now.at).toBe('old'); expect(times('voice/d.mp3')).toBe(1); });
  test('you can stop it while it waits for the next try', async () => { const k = keeper([60000]); down = p => p === 'voice/d.mp3'; const all = k.get(); await vi.waitFor(() => expect(times('voice/d.mp3')).toBe(1)); await new Promise(r => setTimeout(r, 20)); k.stop(); await all; expect(k.now.at).toBe('part'); expect(heard.map(h => h.at)).not.toContain('failed'); });
  test('stops when you say so, and that’s not a failure', async () => { const k: Keeper = new Keeper(LIST, HOME, page, now => { heard.push(now); if (now.at === 'going' && now.have > 0) k.stop(); }); await k.get(); expect(k.now.at).toBe('part'); expect(asked.length).toBeLessThan(5); expect(heard.map(h => h.at)).not.toContain('failed'); });
  test('says when there’s no room', async () => { const k = keeper(); await caches.open(ALL); stores.get(ALL)!.room = 4000; await k.get(); expect(k.now.at).toBe('full'); });
  test('is one download, however often you ask', async () => { const k = keeper(); await Promise.all([k.get(), k.get()]); expect(asked).toHaveLength(5); });
  test('can be thrown away again', async () => { const k = keeper(); await k.get(); await k.drop(); expect(stores.has(ALL)).toBe(false); expect(k.now).toEqual({ at: 'none', have: 0, all: 8900 }); });
  test('is no use without the page itself, so that comes first', async () => { page = async () => { throw new Error('another version is out already'); }; const k = keeper(); await k.get(); expect(k.now.at).toBe('failed'); expect(asked).toHaveLength(0); page = async () => {}; await k.get(); expect(k.now.at).toBe('whole'); });
  test('notices when a newer version has replaced this one, because the list of files is gone then', async () => { listed = false; const k = keeper(); await k.look().catch(() => {}); expect(k.now.at).toBe('old'); await k.get(); expect(k.now.at).toBe('old'); expect(asked).toHaveLength(0); });
  test('knows what’s here the next time you come', async () => { await keeper().get(); const k = keeper(); await k.look(); expect(k.now.at).toBe('whole'); });
});

describe('what the window says', () => {
  const at = (at: Kept['at'], have = 0) => words({ at, have, all: 66_812_345 });
  test('how big it is before you start, in whole megabytes', () => { expect(at('none').go).toBe('Download 67 MB'); expect(at('none').text).toContain('67 MB'); });
  test('nothing about a size it doesn’t know yet', () => { const w = words({ at: 'none', have: 0, all: 0 }); expect(w.text).not.toContain('0 MB'); expect(w.go).toBeNull(); });
  test('how far it is, and that it goes on from there', () => { expect(at('going', 30_600_000).much).toBe('31 of 67 MB'); expect(at('part', 30_600_000).text).toContain('31 of 67 MB'); expect(at('failed', 30_600_000).text).toContain('31 of 67 MB'); expect(at('failed').text).not.toContain('0 of'); });
  test('it’s only ready when everything is there', () => { for (const s of ['none', 'part', 'going', 'failed', 'full', 'old'] as const) expect(at(s, 66_700_000).title).not.toMatch(/ready/i); expect(at('whole', 66_812_345).title).toMatch(/ready/i); });
  test('there’s always a way on, except when it’s all there', () => { for (const s of ['none', 'part', 'going', 'failed', 'full', 'old'] as const) expect(at(s).go).toBeTruthy(); expect(at('whole').go).toBeNull(); });
});
