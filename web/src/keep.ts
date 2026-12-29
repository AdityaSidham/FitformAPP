// The download for use without internet. It only starts when somebody asks for it. sw.ts hands the kept files out.
import { ALL, type Files } from './files';

/** `have` and `all` are bytes. It's `old` when a newer version of the site has replaced the one in this tab. */
export interface Kept { at: 'none' | 'part' | 'going' | 'whole' | 'failed' | 'full' | 'old'; have: number; all: number }
const AT_ONCE = 4, add = (files: Files['all']) => files.reduce((n, [, size]) => n + size, 0);

export class Keeper {
  private stopper: AbortController | null = null; private files: Files['all'] = [];
  now: Kept = { at: 'none', have: 0, all: 0 };
  /** `list` is the address of the list of files, and the paths in it start at `home`. `page` keeps the page itself, because without it the rest is no use. */
  constructor(private list: string, private home: string, private page: () => Promise<unknown>, private on: (now: Kept) => void) {}
  private say(at: Kept['at'], have = this.now.have) { this.now = { at, have, all: add(this.files) }; this.on(this.now); }
  private url(path: string) { return new URL(path, this.home).href; }

  /** Looks how much of it is here already, and hands back what's missing. */
  async look(): Promise<Files['all']> {
    if (!this.files.length) { const r = await fetch(this.list); if (r.status === 404) this.say('old'); if (!r.ok) throw new Error(`files: ${r.status}`); this.files = ((await r.json()) as Files).all; }
    const have = new Set((await caches.has(ALL)) ? (await (await caches.open(ALL)).keys()).map(k => k.url) : []), missing = this.files.filter(([path]) => !have.has(this.url(path)));
    if (!this.stopper) this.say(!missing.length ? 'whole' : missing.length < this.files.length ? 'part' : 'none', add(this.files) - add(missing)); return missing;
  }
  /** Gets what's missing. What's already here stays, so after a break it goes on from there. */
  async get(): Promise<void> {
    if (this.stopper) return; const stop = (this.stopper = new AbortController()); let failed: unknown = null;
    try {
      const missing = await this.look(), cache = await caches.open(ALL); this.say('going'); await this.page(); let have = add(this.files) - add(missing); this.say('going', have);
      const work = async () => {
        for (let next; (next = missing.shift()); ) {
          const url = this.url(next[0]), r = await fetch(url, { signal: stop.signal }); if (!r.ok || !r.body) throw new Error(`${next[0]}: ${r.status}`);
          const count = new TransformStream<Uint8Array, Uint8Array>({ transform: (part, out) => { have += part.length; if (!stop.signal.aborted) this.say('going', have); out.enqueue(part); } });
          await cache.put(url, new Response(r.body.pipeThrough(count), { headers: { 'content-type': r.headers.get('content-type') ?? 'application/octet-stream' } }));
        }
      };
      await Promise.all(Array.from({ length: AT_ONCE }, () => work().catch(e => { failed ??= e; missing.length = 0; }))); // no new ones after that, but the ones on their way may still get here
    } catch (e) { failed = e; }
    const asked = stop.signal.aborted; stop.abort(); this.stopper = null; await this.look().catch(() => {}); if (failed && !asked && this.now.at !== 'old') { console.warn('keeping it:', failed); this.say((failed as Error).name === 'QuotaExceededError' ? 'full' : 'failed'); }
  }
  stop() { this.stopper?.abort(); }
  /** Throws it all away again. */
  async drop() { await caches.delete(ALL); await this.look(); }
}
