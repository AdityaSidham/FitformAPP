// The home page's words, numbers, pictures and links, checked against the project they talk about.
import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, test } from 'vitest';
import results from '../eval/results.json';
import voice from '../public/voice/manifest.json';
import { ALL, EXERCISES, type ExerciseId } from '../src/engine/exercises';
import pictures from '../src/ui/pictures.json';
import { LONG } from '../src/ui/rep';

const root = new URL('..', import.meta.url).pathname, html = readFileSync(`${root}index.html`, 'utf8'), LIVE = 'https://adityasidham.github.io/FitformAPP/';
const plain = (s: string) => s.replace(/<(script|style|svg)\b[\s\S]*?<\/\1>/g, ' ').replace(/<[^>]+>/g, ' ').replaceAll('&amp;', '&').replaceAll('&minus;', '-').replace(/\s+/g, ' ').trim();
const between = (open: string, close: string) => { const a = html.indexOf(open); expect(a, open).toBeGreaterThan(0); return html.slice(a, html.indexOf(close, a)); };
const home = between('<div class="home"', '<!-- the app -->'), foot = between('<footer', '</footer>'), said = plain(home + foot);
const MOVES = { hall: ALL.filter(e => e.weight).map(e => e.id), studio: ALL.filter(e => e.free).map(e => e.id) };
/** Every tag of this kind, with its attributes. */
const tags = (name: string, from = home + foot) => [...from.matchAll(new RegExp(`<${name}\\b([^>]*)>`, 'g'))].map(m => Object.fromEntries([...m[1].matchAll(/([\w-]+)(?:="([^"]*)")?/g)].map(a => [a[1], a[2] ?? ''])) as Record<string, string>);

describe('words', () => {
  test('sound like a person', () => {
    expect(said.match(/[—–→]/g) ?? []).toEqual([]);
    expect(said.match(/\b(leverag\w*|seamless\w*|empower\w*|unlock\w*|robust\w*|actionable|data-driven|solutions?|delve\w*|elevat\w*|testament|landscape|cutting-edge|revolution\w*|game-chang\w*|effortless\w*|not just)\b/gi) ?? []).toEqual([]);
    expect(said.match(/\b(?!LED\b)[A-Z]{4,}\b/g) ?? []).toEqual([]);
  });
  test('tell the whole story, beat by beat', () => {
    for (const line of ['Train with your double.', 'It copies you through your camera, counts your reps out loud, and shows you the right way when you slip.', 'First, it finds you.', 'Nothing counts until it’s sure.', 'Too high.', 'The part that’s off turns red.', 'Go to the blue.', 'That’s you, doing it right.', 'That one counts.', 'Half reps don’t.', 'Good lift. Your turn.', 'Free, no sign-up. Your video never leaves this device.']) expect(said).toContain(line);
  });
  test('have one main heading, and never skip a level', () => {
    const levels = [...home.matchAll(/<h([1-6])\b/g)].map(m => Number(m[1])); expect(levels.filter(l => l === 1).length).toBe(1); expect(levels[0]).toBe(1);
    levels.forEach((l, i) => { if (i) expect(l - levels[i - 1]).toBeLessThanOrEqual(1); });
  });
});

describe('pictures', () => {
  const all = [...tags('img', html), ...tags('source', html)];
  test('exist', () => { const files = all.flatMap(a => (a.src ?? a.srcset ?? '').split(',').map(s => s.trim().split(' ')[0])).filter(Boolean); expect(files.length).toBeGreaterThan(30); expect(files.filter(f => !f.startsWith('/') || !existsSync(`${root}public${f}`))).toEqual([]); });
  test('start with what the stage starts with: a dark arena if the opening is about to play, and otherwise the athlete, man or woman', () => {
    const code = /<script>\s*(\/\/ The first visit[\s\S]*?)<\/script>/.exec(html)?.[1] ?? ''; expect(code).not.toBe('');
    const shown = (kept: Record<string, string>, session: Record<string, string>, calm = false, search = '') => {
      const box = (v: Record<string, string>) => ({ getItem: (k: string) => v[k] ?? null }), parts = [...tags('source', html), ...tags('img', html)].slice(0, 2).map(a => ({ a, hasAttribute: (k: string) => k in a, getAttribute: (k: string) => a[k], setAttribute: (k: string, v: string) => { a[k] = v; } }));
      const window = { localStorage: box(kept), sessionStorage: box(session) } as { ARENA?: { dark: boolean } }; new Function('window', 'matchMedia', 'location', 'document', 'setTimeout', code)(window, () => ({ matches: calm }), { search }, { getElementById: () => ({ firstElementChild: { children: parts } }) }, () => 0);
      return [window.ARENA?.dark, ...parts.map(p => p.a.srcset ?? p.a.src)];
    };
    const seen = [shown({}, {}), shown({ athlete: 'woman' }, {}), shown({}, { opened: '1' }), shown({ athlete: 'woman' }, { opened: '1' }), shown({}, {}, true), shown({}, {}, false, '?still&test')];
    expect(seen).toEqual([[true, 'tall-dark', 'dark'], [true, 'tall-dark', 'dark'], [false, 'tall-man-bar', 'man-bar'], [false, 'tall-woman-bar', 'woman-bar'], [false, 'tall-man-bar', 'man-bar'], [false, 'tall-man-bar', 'man-bar']].map(([dark, ...l]) => [dark, ...l.map(n => `/home/arena-${n}.webp`)]));
    expect(seen.flatMap(([, ...files]) => files as string[]).filter(f => !existsSync(`${root}public${f}`))).toEqual([]);
  });
  test('are as big as the page says, so nothing jumps when they arrive', () => {
    const size = (file: string) => { const b = readFileSync(file), kind = b.toString('latin1', 12, 16); if (kind === 'VP8X') return [b.readUIntLE(24, 3) + 1, b.readUIntLE(27, 3) + 1]; if (kind === 'VP8L') { const v = b.readUInt32LE(21); return [(v & 0x3fff) + 1, ((v >> 14) & 0x3fff) + 1]; } return [b.readUInt16LE(26) & 0x3fff, b.readUInt16LE(28) & 0x3fff]; };
    const wrong = tags('img', html).filter(a => a.src?.endsWith('.webp')).map(a => ({ src: a.src, says: `${a.width} x ${a.height}`, is: size(`${root}public${a.src}`).join(' x ') })).filter(x => x.says !== x.is); expect(wrong).toEqual([]);
  });
  test('say what they show or that they show nothing new, and keep their place while they load', () => { for (const a of tags('img', html)) { expect(a, a.src).toHaveProperty('alt'); expect(Number(a.width), a.src).toBeGreaterThan(0); expect(Number(a.height), a.src).toBeGreaterThan(0); } });
});

describe('the line-up', () => {
  const list = tags('button', between('id="lineup"', '</section>')).filter(b => /^(hall|studio) /.test(b['data-go'] ?? '')), of = (room: string) => list.filter(b => b['data-go'].startsWith(room)).map(b => b['data-go'].split(' ')[1]);
  test('has every exercise the app has, in the same order', () => { expect(of('hall')).toEqual(MOVES.hall); expect(of('studio')).toEqual(MOVES.studio); });
  test('counts them right', () => { const n = new Set([...MOVES.hall, ...MOVES.studio]).size; expect(n).toBe(12); expect(said).toContain('Twelve exercises'); expect(Object.keys(EXERCISES).length).toBe(n); });
  test('shows them all at one scale', () => {
    for (const b of list) { const [room, ex] = b['data-go'].split(' '), p = pictures.moves[(room === 'hall' ? `${ex}-weight` : ex) as keyof typeof pictures.moves], at = Object.fromEntries((b.style ?? '').split(';').filter(Boolean).map(s => s.split(':').map(x => x.trim()))); expect(at, b['data-go']).toEqual({ '--w': String(p.w), '--foot': String(p.foot), '--left': String(p.left) }); }
  });
  test('says which ones only count for now', () => {
    const items = between('id="lineup"', '</section>').split('<li').filter(li => /data-go="\w+ \w+"/.test(li)); expect(items.length).toBe(14);
    for (const li of items) { const id = /data-go="\w+ (\w+)"/.exec(li)![1] as ExerciseId, e = EXERCISES[id]; expect(plain(li), id).toContain(e.name); expect(/corrections are off/i.test(li), id).toBe(e.trust === 'counts'); }
  });
});

describe('numbers', () => {
  const { coached, free, calm } = results.test, near = (r: { clips: number; exact: number; offByOne: number }) => ({ exact: Math.round(r.exact * r.clips), within: Math.round(r.offByOne * r.clips), of: r.clips });
  const rows = between('<table class="scores"', '</table>').split('<tr').slice(1).filter(r => /data-of/.test(r));
  test('are the measured ones, one light for every video', () => {
    const want = { 'Jumping jack': near(coached['jumping jack']), Squat: near(coached.squat), 'Push-up': near(coached['push-up']), 'Sit-up': near(coached['sit-up']), 'Free mode': near(free.all) }, got: typeof want = {} as typeof want;
    for (const r of rows) { const a = tags('tr', `<tr${r}`)[0], name = plain(/<th[^>]*>([\s\S]*?)<\/th>/.exec(r)![1]) as keyof typeof want, exact = Number(a['data-exact']), within = exact + Number(a['data-near']), of = Number(a['data-of']); got[name] = { exact, within, of }; expect(plain(r)).toContain(`${within} of ${of}`); expect(plain(r)).toContain(`${exact} exactly right, ${within - exact} one rep off, ${of - within} wrong by more`); }
    expect(got).toEqual(want); expect(said).toContain(`all ${free.all.clips} videos`); expect(said).toMatch(/none of (them|these videos) helped/i); // these are the ones it was never tuned on
  });
  test('about twitching and the dark match too', () => {
    const six = ['push-up', 'front raise', 'jumping jack', 'squat', 'pull-up', 'sit-up'] as const, rate = (by: Record<string, { minutes: number; jumpsPerMinute: number }>) => Math.round(six.reduce((n, k) => n + by[k].jumpsPerMinute * by[k].minutes, 0) / six.reduce((n, k) => n + by[k].minutes, 0));
    const was = rate(results['test, how the athlete moved before the person check'].by), now = rate(calm.by), read = (f: string) => readFileSync(`${root}${f}`, 'utf8'); expect([was, now]).toEqual([15, 4]); expect(said).toContain(`from ${was} a minute to ${now}`); // never seen ones as well
    expect(read('../README.md')).toContain(`| ${now} a minute, down from ${was} |`); expect(read('eval/README.md')).toContain(`| **These six** | **${was}** | **${now}** |`);
    const { dark, empty } = results.light, pc = (x: number) => `${Math.round(x * 100)}%`; expect(said).toContain(`${pc(dark.now.found)} of pictures`); expect(said).toContain(`up from ${pc(dark.before.found)}`); expect(empty.now.sure).toBe(0);
  });
});

describe('facts', () => {
  test('about the coach and the exercises', () => { expect(said).toContain(`All ${Object.values(voice.clips).flat().length} lines`); expect(MOVES.studio.length).toBe(7); expect(said).toContain('Seven exercises need nothing'); });
  test('the page is as long as the rep needs', () => { expect(readFileSync(`${root}src/ui/home.css`, 'utf8')).toContain(`height: ${LONG + 100}vh`); });
});

describe('links and what others see when it’s shared', () => {
  test('lead to real addresses', () => { const links = tags('a').map(a => a.href); expect(links.length).toBeGreaterThan(4); expect(links.filter(h => !/^https:\/\/(github\.com\/AdityaSidham\/FitformAPP|adityasidham\.site)/.test(h) && !/^https:\/\/(github\.com|www\.kaggle\.com|developers\.google\.com|huggingface\.co)\//.test(h))).toEqual([]); });
  test('point to where the site is published', () => {
    const meta = Object.fromEntries(tags('meta', html).map(m => [m.property ?? m.name, m.content])); expect(meta['og:url']).toBe(LIVE); expect(meta['og:image']).toBe(`${LIVE}preview.jpg`); expect(existsSync(`${root}public/preview.jpg`)).toBe(true);
    expect(meta.description.length).toBeGreaterThan(70); expect(meta.description.length).toBeLessThan(165); expect(plain(between('<title>', '</title>')).length).toBeLessThan(60);
  });
});
