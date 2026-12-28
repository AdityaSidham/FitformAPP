// Measures how well the app finds people in dim and dark rooms, and that it never takes an empty room for somebody.
// It runs the app's own tracker, light and person checks in a real browser.
//   npm run eval:light -- folder    a folder made by eval/dark.py
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const root = new URL('..', import.meta.url).pathname, folder = process.argv[2], PAGES = Number(process.env.PAGES ?? 4), only = process.env.ONLY?.split(',');
if (!folder) { console.log('Say which folder: npm run eval:light -- folder-made-by-eval/dark.py'); process.exit(1); }
const clips = readdirSync(folder).sort(), versions = { light: 'enough light', dim: 'dim', dark: 'very dark', empty: 'empty room', 'empty-dark': 'very dark empty room' };
const ways = Object.fromEntries(Object.entries({ before: { find: 0.5, clean: false }, now: {} }).filter(([k]) => !only || only.includes(k)));

const server = await createServer({ root, logLevel: 'error', server: { port: 0, hmr: false } }); await server.listen();
const url = `http://localhost:${server.httpServer.address().port}/`, browser = await chromium.launch(), rows = [], jobs = clips.map(c => c);
async function work() {
  const page = await browser.newPage(); page.on('pageerror', e => console.error(String(e)));
  await page.route('**/pictures/**', r => { const [clip, version, n] = new URL(r.request().url()).pathname.split('/').slice(-3); r.fulfill({ body: readFileSync(`${folder}/${clip}/${version}/${n}`), contentType: 'image/jpeg' }); });
  await page.route('**/blank.html', r => r.fulfill({ body: '<!doctype html><title>eval</title>', contentType: 'text/html' })); await page.goto(`${url}blank.html`);
  await page.evaluate(async ({ url, ways }) => {
    const { start } = await import(/* @vite-ignore */ `${url}src/tracker.ts`), { Person } = await import(/* @vite-ignore */ `${url}src/engine/person.ts`);
    const finders = {}; for (const [name, how] of Object.entries(ways)) finders[name] = await start(`${url}pose`, 'CPU', how);
    const blank = Object.assign(document.createElement('canvas'), { width: 256, height: 256 }); blank.getContext('2d').fillRect(0, 0, 256, 256); let clock = performance.now() + 1000;
    window.run = async (clip, version) => {
      const shots = await Promise.all(Array.from({ length: 60 }, async (_, i) => createImageBitmap(await (await fetch(`${url}pictures/${clip}/${version}/${String(i).padStart(3, '0')}.jpg`)).blob()))), out = {};
      for (const [name, f] of Object.entries(finders)) {
        for (let i = 0; i < 3; i++) f.find(blank, (clock += 500)); clock += 2000; // forget the last clip
        const person = new Person(), bodies = []; let first = null, clear = 0, ms = 0;
        shots.forEach((shot, i) => { const from = performance.now(), body = f.find(shot, clock + (i * 1000) / 15); ms += performance.now() - from; bodies.push(body && { p: body.image.map(q => [q.x, q.y]), v: body.world.map(q => q.visibility) }); const g = person.check(i / 15, body && { t: i / 15, ...body, size: [shot.width, shot.height] }); if (g && !person.doubt) { clear++; first ??= i / 15; } });
        clock += 5000; out[name] = { bodies, first, clear, ms: ms / 60, light: { grain: f.light.grain, bright: f.light.bright, wrong: f.light.wrong, cleaning: f.light.cleaning } };
      }
      return out;
    };
  }, { url, ways });
  for (let clip; (clip = jobs.shift());) for (const version of Object.keys(versions)) rows.push({ clip, version, out: await page.evaluate(([c, v]) => window.run(c, v), [clip, version]) });
}
await Promise.all(Array.from({ length: Math.min(PAGES, clips.length) }, work)); await browser.close(); await server.close();

const JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28], first = Object.keys(ways)[0], results = {};
/** The share of joints within a fifth of the trunk's length from where they are in the same video with enough light. */
function right(good, got) {
  let n = 0, ok = 0;
  good.forEach((g, i) => { if (!g) return; const [a, b, c, d] = [11, 12, 23, 24].map(j => g.p[j]), trunk = Math.hypot((a[0] + b[0] - c[0] - d[0]) / 2, (a[1] + b[1] - c[1] - d[1]) / 2); for (const j of JOINTS) if (g.v[j] > 0.7) { n++; if (got[i] && Math.hypot(g.p[j][0] - got[i].p[j][0], g.p[j][1] - got[i].p[j][1]) < 0.2 * trunk) ok++; } });
  return n ? ok / n : NaN;
}
const mean = v => { const w = v.filter(x => !Number.isNaN(x)); return w.reduce((a, b) => a + b, 0) / w.length; }, pct = v => `${(100 * v).toFixed(1)}%`.padStart(7);
console.log(`${''.padEnd(22)} ${''.padEnd(8)}  found  joints right  sure within 4 s  pictures it's sure of   ms   grain  bright`);
for (const [version, title] of Object.entries(versions)) for (const way of Object.keys(ways)) {
  const v = rows.filter(r => r.version === version), light = c => rows.find(r => r.clip === c && r.version === 'light').out[first].bodies, o = v.map(r => r.out[way]);
  const r = { found: mean(o.map(x => x.bodies.filter(Boolean).length / 60)), ...(!version.startsWith('empty') && { right: mean(v.map(x => right(light(x.clip), x.out[way].bodies))) }), sure: mean(o.map(x => +(x.first !== null))), clear: mean(o.map(x => x.clear / 60)) };
  (results[version] ??= {})[way] = r; console.log(title.padEnd(22), way.padEnd(8), pct(r.found), (r.right === undefined ? '-' : pct(r.right)).padStart(10), pct(r.sure).padStart(15), pct(r.clear).padStart(18), mean(o.map(x => x.ms)).toFixed(0).padStart(12), mean(o.map(x => x.light.grain)).toFixed(1).padStart(7), mean(o.map(x => x.light.bright)).toFixed(0).padStart(6), Object.entries(o.reduce((s, x) => { s[x.light.wrong ?? 'fine'] = (s[x.light.wrong ?? 'fine'] ?? 0) + 1; return s; }, {})).map(e => e.join(' ')).join(', '));
}
if (process.env.JSON_OUT) writeFileSync(process.env.JSON_OUT, JSON.stringify(rows.map(r => ({ ...r, out: Object.fromEntries(Object.entries(r.out).map(([k, x]) => [k, { ...x, found: x.bodies.map(b => +!!b).join(''), bodies: undefined }])) })), null, 1));
if (!only) { const file = new URL('results.json', import.meta.url), all = JSON.parse(readFileSync(file)); all.light = { clips: clips.length, ...results }; writeFileSync(file, JSON.stringify(all, (k, v) => (typeof v === 'number' ? Math.round(v * 1000) / 1000 : v), 1) + '\n'); }
