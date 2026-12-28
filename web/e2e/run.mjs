// Builds the site, serves it from /FitformAPP/ as GitHub Pages does, and uses it in a real browser.
//   npm run e2e                                   everything that needs no camera
//   npm run e2e -- --only demo,free               just those
//   npm run e2e -- --clip set.mjpeg --reps 8      a filmed squat set, played as the camera
//                  --tracker page                 with the tracker on the page, as in browsers that can't run it in the background
//                  --keep file.json.gz            keeps the movement file it saves
// A clip has to be .mjpeg or .y4m: ffmpeg -i set.mp4 -r 30 -c:v mjpeg -q:v 4 set.mjpeg
import { createServer } from 'node:http';
import { copyFileSync, mkdirSync, readFileSync, statSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { parseArgs } from 'node:util';
import { gunzipSync } from 'node:zlib';
import { chromium } from 'playwright';
import { build } from 'vite';
import { film, SCENES } from './film.mjs';

const { values: opt } = parseArgs({ options: { clip: { type: 'string' }, reps: { type: 'string', default: '8' }, shots: { type: 'string', default: 'test-results' }, only: { type: 'string' }, built: { type: 'boolean' }, tracker: { type: 'string' }, keep: { type: 'string' }, hands: { type: 'string' } } });
const root = new URL('..', import.meta.url).pathname, HOME = '/FitformAPP/';
mkdirSync(opt.shots, { recursive: true });
if (!opt.built) await build({ root, logLevel: 'error' });

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.mp3': 'audio/mpeg', '.webp': 'image/webp', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml', '.woff2': 'font/woff2' };
const server = createServer((q, r) => {
  const path = decodeURIComponent(new URL(q.url, 'http://x').pathname);
  try {
    if (!path.startsWith(HOME)) throw new Error('outside');
    const file = join(root, 'dist', normalize(`/${path.slice(HOME.length) || 'index.html'}`)), data = readFileSync(file);
    r.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream' }).end(data);
  } catch { r.writeHead(404).end(); }
});
await new Promise(done => server.listen(0, '127.0.0.1', done));
const url = `http://127.0.0.1:${server.address().port}${HOME}`;

const failures = [];
const check = (name, ok, got) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${got === undefined ? '' : `: ${got}`}`); if (!ok) failures.push(name); };
const GL = ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'];
const big = { viewport: { width: 1280, height: 760 } }, small = { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true };

/** Opens the page. Without a graphics card, drawing 3D takes most of the machine, so the stage only draws for pictures. Everything else runs as normal. */
async function open({ args = [], context = big, search = '?still', quiet = /$^/, init, before } = {}) {
  const browser = await chromium.launch({ args: [...GL, '--autoplay-policy=no-user-gesture-required', ...args] }), errors = [], missing = [];
  const c = await browser.newContext(context), page = await c.newPage();
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error' && !/TfLite|INFO|GPU stall|GL Driver/.test(m.text()) && !quiet.test(`${m.text()} ${m.location().url}`)) errors.push(m.text()); });
  page.on('response', r => { if (r.status() >= 400 && !quiet.test(r.url())) missing.push(r.url()); });
  await before?.(page, c);
  await page.addInitScript(() => {
    const G = WebGL2RenderingContext.prototype; window.pen = true;
    for (const k of ['drawElements', 'drawArrays', 'drawElementsInstanced', 'drawArraysInstanced', 'clear']) { const keep = G[k]; G[k] = function (...a) { if (window.pen || this.canvas?.id !== 'stage') return keep.apply(this, a); }; }
    window.freeze = { on: false, worst: 0, after: '', ours: 0, what: '' }; { let was = performance.now(); (function f() { const n = performance.now(); if (freeze.on && n - was > freeze.worst) { freeze.worst = n - was; const e = window.heard?.at(-1); freeze.after = e ? `${e.type} ${e.line ?? e.phase ?? ''}`.trim() : 'loading'; } was = n; requestAnimationFrame(f); })();
      new PerformanceObserver(l => { for (const e of l.getEntries()) for (const s of e.scripts) if (freeze.on && s.duration > freeze.ours) { freeze.ours = s.duration; freeze.what = `${s.invoker} after ${window.heard?.at(-1)?.type}`; } }).observe({ type: 'long-animation-frame' }); }
    window.heard = []; document.addEventListener('coach', e => window.heard.push({ ...e.detail, at: performance.now() }));
  });
  if (init) await page.addInitScript(init);
  await page.goto(url + search);
  const until = (f, arg, timeout = 60000) => page.waitForFunction(f, arg, { timeout, polling: 60 });
  const pen = on => page.evaluate(v => { window.pen = v; }, on);
  return {
    browser, page, errors, missing, until, pen,
    ready: async () => { await until(() => heard.some(e => e.type === 'open') || document.body.dataset.flat !== undefined); await pen(false); },
    shot: async name => { await pen(true); await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))); await page.screenshot({ path: `${opt.shots}/${name}.png` }); await pen(false); },
    said: () => page.evaluate(() => heard.filter(e => e.type === 'said')),
    text: id => page.textContent(`#${id}`),
  };
}
/** A browser whose camera plays this file, or its own test picture. */
const filmed = file => ({ args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', ...(file ? [`--use-file-for-fake-video-capture=${file}`] : [])], context: { ...big, permissions: ['camera'] } });
const clean = (name, { errors, missing }) => check(`${name}: nothing broken on the page`, !errors.length && !missing.length, [...errors, ...missing].join('; ') || 'no errors');
const delays = (said, k = 'delay') => said.filter(s => !s.waited).map(s => s[k]).sort((a, b) => a - b);
const inOrder = (keys, order) => { let at = -1; return order.find(k => (at = keys.indexOf(k, at + 1)) < 0); };

const tests = {
  async opening() {
    const t = await open({ search: '' });
    await t.pen(false);
    await t.until(() => !document.getElementById('skip-intro').hidden);
    check('opening: starts in the studio', (await t.page.evaluate(() => document.body.dataset.room)) === 'studio');
    await t.until(() => heard.some(e => e.type === 'open'), null, 20000);
    check('opening: ends in the hall, ready to use', (await t.page.evaluate(() => document.body.dataset.room)) === 'hall' && await t.page.isVisible('#to-build') && await t.page.isHidden('#skip-intro'));
    await t.page.reload(); await t.until(() => heard.some(e => e.type === 'open'));
    check('opening: plays once a visit', await t.page.isHidden('#skip-intro'));
    await t.page.evaluate(() => sessionStorage.clear()); await t.page.reload(); await t.pen(false);
    await t.until(() => !document.getElementById('skip-intro').hidden);
    const before = Date.now(); await t.page.keyboard.press('Escape'); await t.until(() => heard.some(e => e.type === 'open'), null, 5000);
    check('opening: Escape skips it', true, `${Date.now() - before} ms`);
    clean('opening', t); await t.browser.close();
  },

  async builder() {
    for (const [name, context] of [['builder on a computer', big], ['builder on a phone', small]]) {
      const t = await open({ context }); await t.ready();
      await t.page.click('#to-build');
      const pick = async id => { if (await t.page.evaluate(() => document.body.dataset.view) === 'build') await t.page.click('#back'); await t.page.click(`[data-id=${id}]`); await t.page.click('#next'); }, outside = () => t.page.evaluate(() => [...document.querySelectorAll('button, input, h1, h2, p, output, select')].filter(e => e.checkVisibility({ visibilityProperty: true }) && e.getClientRects().length && !e.matches('.unseen')).filter(e => { const r = e.getBoundingClientRect(); return r.right > innerWidth + 1 || r.left < -4 || r.bottom > innerHeight + 1; }).map(e => e.id || e.textContent.slice(0, 20)));
      const moves = () => t.page.$$eval('#moves button', l => l.map(b => b.textContent).join(', ')), dials = () => t.page.$$eval('#dials output', l => l.map(o => o.textContent)), values = () => t.page.$$eval('#dials input', l => l.map(i => i.value).join()), hall = await moves();
      check(`${name}: exercises with weight`, hall === 'Squat, Deadlift, Shoulder press, Curl, Bent-over row, Lunge, Lateral raise', hall);
      const wide = await outside(); check(`${name}: nothing runs off the first step`, !wide.length, wide.join(', ') || 'all inside'); await pick('squat');
      const bad = [];
      for (const label of ['Weight', 'Depth', 'Sets', 'Reps', 'Rest']) {
        const input = t.page.locator(`#dials input[aria-label="${label}"]`), was = await values(); await input.focus();
        for (let i = 0; i < 6; i++) await t.page.keyboard.press('ArrowRight');
        const keyed = await values(); if (keyed === was) bad.push(`${label} by keys`);
        const box = await input.boundingBox();
        if (box.height < 38) bad.push(`${label} is only ${Math.round(box.height)} px tall`);
        const x = box.x + box.width * 0.2, y = box.y + box.height / 2;
        if (context.hasTouch) await t.page.touchscreen.tap(x, y); else { await t.page.mouse.move(box.x + box.width * 0.8, y); await t.page.mouse.down(); await t.page.mouse.move(x, y, { steps: 6 }); await t.page.mouse.up(); }
        if ((await values()) === keyed) bad.push(`${label} by ${context.hasTouch ? 'touch' : 'mouse'}`);
      }
      check(`${name}: every slider works by keys and by ${context.hasTouch ? 'touch' : 'mouse'}`, !bad.length, bad.join(', ') || (await dials()).join(', '));
      // Dumbbells for the same lift, with their own weight, set a step at a time.
      const bar = (await dials())[0]; await t.page.click('[data-kit=pair]'); await t.page.click('[aria-label="Less weight"]'); const pair = (await dials())[0]; await t.page.click('[data-kit=bar]'); const again = (await dials())[0]; await t.page.click('[data-kit=pair]');
      check(`${name}: dumbbells, with their own weight`, /each/.test(pair) && again === bar && (await dials())[0] === pair, `${bar}, then ${pair}`); await t.page.click('[data-kit=bar]');
      const kept = await dials(); await pick('press'); await t.page.click('#add'); await pick('squat');
      check(`${name}: remembers what you set`, (await dials()).join() === kept.join());
      check(`${name}: builds a longer workout`, /Shoulder press/.test(await t.page.textContent('.build[data-in=build] .plan li')) && (await t.text('start')) === 'Start workout');
      await t.page.click('#back'); await t.page.click('[data-to=studio]'); const free = await moves(); await t.page.click('#alert button'); const undone = await moves(); await t.page.click('[data-to=studio]');
      check(`${name}: changing to no weight can be undone`, undone === hall);
      await pick('squat'); check(`${name}: exercises without weight`, free === 'Squat, Lunge, Push-up, Jumping jack, Sit-up, Glute bridge, Plank' && !(await dials()).some(d => / kg/.test(d)), free);
      await pick('plank'); check(`${name}: a plank is timed`, /seconds/.test((await dials())[1]));
      await pick('squat'); const out = await outside();
      check(`${name}: nothing runs off the screen`, !out.length, out.join(', ') || 'all inside');
      await t.page.waitForTimeout(2500); await t.shot(name.replaceAll(' ', '-')); clean(name, t); await t.browser.close(); // the picture waits until the room has changed
    }
  },

  async rooms() {
    const t = await open({ search: '?still&test' }); await t.ready(); await t.page.click('#to-build'); const bad = [];
    const settle = to => t.until(to => fitform().stage.room === to && !fitform().stage.changing, to, 60000), lamp = async (to, how) => { await settle(to); const is = await t.page.evaluate(() => fitform().stage.lamp); if (is !== to) bad.push(`${how}: ${is}'s light in the ${to}`); };
    for (const to of ['studio', 'hall', 'studio', 'hall']) { await t.page.click(`[data-to=${to}]`); await lamp(to, `into the ${to}`); }
    await t.page.click('[data-to=studio]'); await t.page.waitForTimeout(500); await t.page.click('[data-to=hall]'); await lamp('hall', 'changing your mind halfway');
    check('rooms: each has its own light', !bad.length, bad.join(', ') || 'four changes, and one taken back halfway');
    clean('rooms', t); await t.browser.close();
  },
  async demo() { await workout('demo on a computer', {}); },
  async phone() { await workout('demo on a phone', { context: small }); },
  async calm() { await workout('demo with reduced motion', { context: { ...big, reducedMotion: 'reduce' }, search: '' }, true); },
  async flat() {
    await workout('demo without 3D', { args: ['--disable-3d-apis'], quiet: /WebGL/ }, true, async t => check('demo without 3D: shows the camera picture instead', (await t.page.evaluate(() => document.body.dataset.flat)) === '' && await t.page.isVisible('#camera')) || await t.until(() => Number(document.getElementById('number').textContent) > 0) && check('demo without 3D: the count still shows', true));
  },
  async silent() {
    await workout('demo without sound files', { quiet: /mp3|voice/, before: p => p.route('**/voice/*.mp3', r => r.abort()) }, true, async t => {
      await t.until(() => heard.some(e => e.type === 'rep')); await t.page.waitForTimeout(300);
      check('demo without sound files: the words still show', (await t.text('words')).length > 2, await t.text('words'));
    });
  },

  async free() {
    for (const [name, context] of [['free mode on a computer', big], ['free mode on a phone', small]]) {
      const t = await open({ context, search: '?still&demo=free' }); await t.ready();
      await t.until(() => heard.some(e => e.type === 'maybe'));
      await t.until(() => heard.some(e => e.type === 'rep' && e.compared.range < 0.85)); check(`${name}: shows a short rep against your best`, /%/.test(await t.text('best-range')), await t.text('best-range'));
      await t.until(() => heard.filter(e => e.type === 'movement').length > 1); await t.page.waitForTimeout(5000);
      const names = await t.page.evaluate(() => heard.filter(e => e.type === 'movement').map(e => e.set.name)), keys = (await t.said()).map(s => s.line);
      check(`${name}: names both movements`, names.join() === 'Squat,Jumping jack', names.join(', '));
      const lost = inOrder(keys, ['free.intro', 'free.got.3', 'free.name.squat', 'count.5', 'count.6', 'free.got.3', 'free.name.jack', 'count.7']);
      check(`${name}: says the right things in order`, !lost, lost ? `no ${lost} in ${keys.join(' ')}` : keys.join(' '));
      const said = await t.said(), cut = said.filter((s, i) => /got|name/.test(s.line) && said[i + 1]?.at - s.at < 900).map(s => s.line);
      check(`${name}: finishes introducing each movement`, !cut.length, cut.length ? `cut off: ${cut.join(' ')}` : 'none cut off');
      await t.shot(name.replaceAll(' ', '-')); // last, because drawing a picture freezes a machine without a graphics card
      await t.page.click('#end'); const rows = await t.page.$$eval('#sets li', l => l.map(x => x.textContent));
      check(`${name}: ends with both movements`, rows.length === 2 && /7 reps/.test(rows[0]), rows.join(' | '));
      clean(name, t); await t.browser.close();
    }
  },

  async refused() {
    const t = await open({ args: ['--deny-permission-prompts'], quiet: /camera/i }); await t.ready();
    await t.page.click('#to-build'); await t.page.click('#next'); await t.page.click('#start'); await t.until(() => document.getElementById('alert').textContent.length > 10);
    check('no camera: says what to do, and stays on the builder', (await t.page.evaluate(() => document.body.dataset.view)) === 'build', await t.text('alert'));
    clean('no camera', t); await t.browser.close();
  },

  /** The home page: one rep that follows the scroll, then the rest of the page. */
  async home() {
    const HIGH = 760, beats = t => t.page.$$eval('.beat', l => l.map(b => Number(getComputedStyle(b).opacity)));
    /** Scrolls to a point of the rep, from 0 to 1, and waits for the page to catch up. */
    const scrollTo = async (t, p) => { await t.page.evaluate(p => { const r = document.getElementById('rep'); scrollTo({ top: r.offsetTop + p * (r.offsetHeight - innerHeight), behavior: 'instant' }); }, p); await t.until(p => Math.abs(home.at - p) < 0.002, p, 20000); };

    // Words and picture, on an ordinary home connection.
    const quick = async () => {
      const t = await open({ search: '?still', before: async (page, c) => { const s = await c.newCDPSession(page); await s.send('Network.enable'); await s.send('Network.emulateNetworkConditions', { offline: false, latency: 40, downloadThroughput: 10e6 / 8, uploadThroughput: 5e6 / 8 }); await page.addInitScript(() => { window.paints = []; new PerformanceObserver(l => { for (const e of l.getEntries()) paints.push([Math.round(e.startTime), e.element?.tagName ?? e.name, Math.round(e.size ?? 0)]); }).observe({ type: 'largest-contentful-paint', buffered: true }); }); } });
      await t.page.waitForTimeout(1200); const { paints, fonts } = await t.page.evaluate(() => ({ paints, fonts: performance.getEntriesByType('resource').filter(r => /woff2/.test(r.name)).map(r => Math.round(r.responseEnd)) }));
      check('home: words and picture within a second', paints.length > 0 && paints.at(-1)[0] < 1000 && paints.some(p => p[1] === 'IMG') && Math.max(...fonts) < 1000, `${paints.map(p => `${p[1]} at ${p[0]} ms`).join(', ')}, letters at ${Math.max(...fonts)} ms`);
      clean('home on an ordinary connection', t); await t.browser.close();
    };

    /** The words, for three speeds of scrolling. */
    const words = async () => {
      const t = await open({ search: '?still&test' }); await t.ready(); const long = await t.page.evaluate(() => { const r = document.getElementById('rep'); return r.offsetHeight - innerHeight; });
      const flick = async step => { await t.page.evaluate(() => scrollTo({ top: 0, behavior: 'instant' })); await t.until(() => home.at < 0.001); await t.page.mouse.move(300, 300); const seen = []; for (let y = 0; y < long; y += step) { await t.page.mouse.wheel(0, step); await t.page.waitForTimeout(400); seen.push(await beats(t)); } return seen; };
      const slow = await flick(120), run = i => slow.reduce(([now, best], b) => { const n = b[i] > 0.98 ? now + 1 : 0; return [n, Math.max(best, n)]; }, [0, 0])[1], runs = [0, 1, 2, 3, 4, 5].map(run);
      check('home: every beat stays long enough to read', runs.length === 6 && runs.every(n => n >= 5), `${runs.join(', ')} turns of the wheel at full strength`);
      const both = slow.filter(b => b.filter(o => o > 0.05).length > 1).length; check('home: one beat at a time', !both, `${both} moments with two`);
      for (const step of [240, 360]) { const seen = await flick(step), lost = [0, 1, 2, 3, 4, 5].filter(i => !seen.some(b => b[i] > 0.98)); check(`home: scrolling ${step} pixels at a time skips nothing`, !lost.length, lost.length ? `lost ${lost}` : 'all six'); }
      clean('home words', t); await t.browser.close();
    };

    /** What the athlete does, what the lines show, and what the page costs while it scrolls. */
    const story = async () => {
      const t = await open({ search: '?still&test' }); await t.ready(); const mid = i => t.page.evaluate(i => (home.bands[i][0] + home.bands[i][1]) / 2, i), lines = () => t.page.evaluate(() => { const y = id => document.getElementById(id).getBoundingClientRect().top, base = document.querySelector('[data-beat="2"] .base').getBoundingClientRect().bottom; return { hip: y('hip'), knee: y('knee'), base, tone: document.querySelector('.levels').dataset.tone, sign: fitform().stage.places.hall.words, reps: document.getElementById('reps').textContent, lamps: fitform().stage.lamps.map(l => l.material.emissiveIntensity > 0) }; });
      await scrollTo(t, await mid(2)); await t.page.waitForTimeout(900); const high = await lines(); check('home: too high means the hip is over the knee, in red, and the words stand on that line', high.knee - high.hip > 40 && high.tone === 'red' && Math.abs(high.base - high.hip) < 4 && high.sign === 'Too high', JSON.stringify(high));
      await scrollTo(t, await mid(3)); await t.page.waitForTimeout(900); const low = await lines(); check('home: at the blue the hip is as low as the knee', low.hip - low.knee > -3 && low.tone === 'blue' && low.sign === 'Go to the blue', JSON.stringify(low));
      await scrollTo(t, 0.69); const before = await lines(); await scrollTo(t, await mid(4)); const after = await lines(); check('home: it counts once he stands', before.reps === '0' && after.reps === '1', `${before.reps}, then ${after.reps}`);
      await scrollTo(t, await mid(5)); await t.page.waitForTimeout(300); const end = await lines(); check('home: three white lights at the end', end.lamps.every(Boolean) && end.sign === 'Good lift', JSON.stringify(end.lamps));
      await scrollTo(t, 0); check('home: it all runs backwards', (await beats(t))[0] === 1 && (await lines()).lamps.every(l => !l));
      // Something you can press is never hidden from the keyboard.
      await t.page.focus('[data-beat="5"] [data-go]'); await t.until(() => Number(getComputedStyle(document.querySelector('[data-beat="5"]')).opacity) > 0.98, null, 8000).catch(() => {}); check('home: the keyboard brings its own words along', (await beats(t))[5] > 0.98);
      // The cost: our own code, while the page scrolls from top to bottom. Drawing is left out, because there's no graphics card here.
      await t.page.evaluate(() => scrollTo({ top: 0, behavior: 'instant' })); await t.page.waitForTimeout(1500); await t.page.evaluate(() => { freeze.ours = 0; freeze.on = true; }); const all = await t.page.evaluate(() => document.documentElement.scrollHeight);
      for (let y = 0; y < all; y += 240) { await t.page.mouse.wheel(0, 240); await t.page.waitForTimeout(90); } const froze = await t.page.evaluate(() => { freeze.on = false; return freeze; });
      check('home: nothing blocks for 50 ms while it scrolls', froze.ours < 50, `at most ${Math.round(froze.ours)} ms${froze.what && ` (${froze.what})`}`); clean('home story', t); await t.browser.close();
    };

    /** Every way on from the home page, and back to where you were. */
    const ways = async () => {
      const t = await open(); await t.ready(); const view = () => t.page.evaluate(() => document.body.dataset.view), back = async () => { await t.page.goBack(); await t.until(() => document.body.dataset.view === 'hello'); };
      const all = await t.page.$$eval('[data-go]', l => l.map((b, i) => (b.dataset.i = i, [i, b.dataset.go, b.closest('[hidden]') !== null]))), bad = [];
      for (const [i, to, hidden] of all) { if (hidden || to === 'free') continue; await t.page.evaluate(i => document.querySelector(`[data-i="${i}"]`).click(), i); await t.page.waitForTimeout(120); const now = await view(), [room, ex] = to.split(' '), got = await t.page.evaluate(() => [document.body.dataset.room, document.getElementById('build-title').textContent]);
        if (ex ? now !== 'build' || got[0] !== room : now !== { build: 'pick', demo: 'live', past: 'past' }[to]) bad.push(`${to} went to ${now} in the ${got[0]}`); await back(); }
      check('home: every button goes where it says', all.length > 16 && !bad.length, bad.join(', ') || `${all.length} buttons`);
      const dead = await t.page.$$eval('.home a, .foot a, .top a', l => l.filter(a => !/^https:\/\//.test(a.getAttribute('href')) && !a.matches('.brand')).map(a => a.outerHTML)); check('home: every link leads somewhere', !dead.length, dead.join(' ') || 'all links');
      await t.page.evaluate(() => document.getElementById('lineup').scrollIntoView({ behavior: 'instant' })); await t.page.waitForTimeout(200); const was = await t.page.evaluate(() => scrollY); await t.page.evaluate(() => document.querySelector('[data-go="hall deadlift"]').click()); await t.until(() => document.body.dataset.view === 'build'); check('home: picking an exercise opens its settings', /Deadlift/.test(await t.text('build-title')));
      await back(); await t.page.waitForTimeout(150); const now = await t.page.evaluate(() => scrollY); check('home: Back returns to where you were', was > 1000 && Math.abs(now - was) < 4, `${Math.round(was)}, then ${Math.round(now)}`);
      await t.page.evaluate(() => document.querySelector('[data-go="hall deadlift"]').click()); await t.page.click('#home'); await t.until(() => document.body.dataset.view === 'hello'); await t.page.waitForTimeout(150); check('home: Home returns to the top', (await t.page.evaluate(() => scrollY)) === 0);
      clean('home ways', t); await t.browser.close();
    };

    /** The still version: small screens, less motion, no 3D. */
    const still = async () => {
      const t = await open(), wide = () => t.page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth), scrolls = () => t.page.evaluate(() => document.documentElement.dataset.scrolls !== undefined), clear = () => t.page.$$eval('.beat', l => l.every(b => getComputedStyle(b).opacity === '1' && b.checkVisibility())); await t.ready();
      check('home: a computer gets the scrolled version', await scrolls()); const over = [];
      await t.page.emulateMedia({ reducedMotion: 'reduce' }); await t.page.waitForTimeout(300); check('home: asking for less motion changes it at once', !(await scrolls()) && await clear()); await t.page.emulateMedia({ reducedMotion: 'no-preference' }); await t.page.waitForTimeout(300); check('home: and back', await scrolls());
      for (const [width, height] of [[375, 812], [375, 667], [768, 1024], [1280, 800], [1920, 1080]]) { await t.page.setViewportSize({ width, height }); await t.page.waitForTimeout(250); if (await wide() > 0) over.push(`${width}: ${await wide()} px`); if (width < 1000 && (await scrolls() || !(await clear()))) over.push(`${width}: not the still version`); }
      check('home: nothing sticks out sideways, and small screens get the still version', !over.length, over.join(', ') || '375, 768, 1280 and 1920 wide'); clean('home still', t); await t.browser.close();
      const f = await open({ args: ['--disable-3d-apis'], quiet: /WebGL/ }); await f.ready(); check('home: without 3D you get the pictures', (await f.page.evaluate(() => document.documentElement.dataset.scrolls)) === undefined && await f.page.$$eval('.beat', l => l.every(b => b.checkVisibility({ opacityProperty: true }))) && await f.page.isVisible('#still')); await f.page.click('#to-build'); check('home: and it still leads on', (await f.page.evaluate(() => document.body.dataset.view)) === 'pick'); clean('home without 3D', f); await f.browser.close();
    };

    /** Compares the words with the brightest thing behind them, in the middle of every beat and halfway to its edges. */
    const read = async () => {
      const t = await open({ search: '?still&test' }); await t.ready(); const poor = [];
      for (let i = 0; i < 6; i++) for (const at of [0.35, 0.5, 0.8]) { await scrollTo(t, await t.page.evaluate(([i, at]) => home.bands[i][0] + (home.bands[i][1] - home.bands[i][0]) * at, [i, at])); await t.page.waitForTimeout(600); for (const [text, ratio] of await legible(t, `[data-beat="${i}"], #cue`)) if (ratio < 3.5) poor.push(`beat ${i + 1} at ${at}: "${text}" ${ratio.toFixed(1)}`); }
      check('home: words stand out from the worst pixel behind them, 3.5 to 1', !poor.length, poor.join('; ') || 'all six beats'); clean('home words over the arena', t); await t.browser.close();
    };
    await quick(); await Promise.all([words(), story()]); await Promise.all([ways(), still()]); await read(); void HIGH;
  },

  /** Finding your way: Home, Back and the browser's own Back, and what happens when you leave in the middle of something. */
  async ways() {
    const t = await open({ search: '?still&as-real' }); await t.ready();
    const view = () => t.page.evaluate(() => document.body.dataset.view), at = async (v, go) => { await go; await t.until(v => document.body.dataset.view === v, v, 5000).catch(() => {}); return (await view()) === v; }, focus = () => t.page.evaluate(() => document.activeElement.id);
    check('ways: Home and Back from each step', await at('pick', t.page.click('#to-build')) && (await focus()) === 'pick-title' && await at('build', t.page.click('#next')) && (await focus()) === 'build-title' && await at('pick', t.page.click('#back')) && await at('hello', t.page.click('#back')) && await at('pick', t.page.click('#to-build')) && await at('build', t.page.click('#next')) && await at('hello', t.page.click('#home')));
    check("ways: the browser's Back and Forward", await at('build', t.page.goBack()) && await at('pick', t.page.goBack()) && await at('build', t.page.goForward()) && await at('hello', t.page.click('#home')));
    check('ways: nothing to repeat or look back on yet', await t.page.isHidden('#repeat') && await t.page.isHidden('#to-past'));
    // In the middle of a set.
    await t.page.click('#to-demo'); await t.until(() => heard.filter(e => e.type === 'rep').length > 1); await t.page.click('#home');
    check('ways: leaving a set asks first, with the safe answer ready', await t.page.isVisible('#ask') && (await focus()) === 'ask-no' && (await view()) === 'live', await t.text('ask-title'));
    const reps = await t.text('number'); await t.page.waitForTimeout(2500); check('ways: everything waits while it asks', (await t.text('number')) === reps);
    await t.page.keyboard.press('Escape'); await t.page.waitForTimeout(300); check('ways: Escape keeps going', await t.page.isHidden('#ask') && await t.page.isHidden('#held') && (await view()) === 'live');
    await t.page.click('#pause'); check('ways: Pause says so, and offers one way on', await t.page.isVisible('#held-why') && (await t.text('held-why')) === 'Paused' && (await focus()) === 'resume');
    const kept = await t.text('number'); await t.page.waitForTimeout(3500); check('ways: nothing counts while it is paused', (await t.text('number')) === kept, `${kept} reps`); await t.page.click('#resume');
    await t.page.goBack(); await t.until(() => document.getElementById('ask').open); check("ways: the browser's Back asks too", (await view()) === 'live'); await t.page.click('#ask-yes'); await t.until(() => document.body.dataset.view === 'hello');
    check('ways: what you did is kept', /Saved 1 set/.test(await t.text('alert')) && await t.page.isVisible('#repeat') && await t.page.isVisible('#to-past'), await t.text('alert'));
    await t.page.click('#to-past'); const rows = await t.page.$$eval('#past li', l => l.map(x => x.textContent)); check('ways: past workouts lists it', rows.length === 1 && /Today/.test(rows[0]) && /Squat, set 1/.test(rows[0]), rows.join(' | '));
    await t.page.click('#past li button:has-text("Delete")'); const gone = await t.page.isVisible('#none'); await t.page.click('#alert button'); check('ways: a deleted workout can come back', gone && (await t.page.$$('#past li')).length === 1);
    await t.page.reload(); await t.ready(); check('ways: it is still there after a reload', await t.page.isVisible('#repeat') && (await view()) === 'hello');
    await t.page.click('#to-past'); await t.page.click('#wipe'); await t.page.click('#ask-yes'); await t.page.waitForTimeout(200); check('ways: Delete all asks, then empties the list', await t.page.isVisible('#none') && await t.page.evaluate(() => localStorage.getItem('fitform.past') === '[]')); await t.page.click('#home'); await t.until(() => document.body.dataset.view === 'hello'); check('ways: and Home stops offering it', await t.page.isHidden('#repeat'));
    // Rest.
    await t.page.click('#to-demo'); await t.until(() => document.body.dataset.view === 'rest' && Number(document.getElementById('number').textContent) > 10); const left = async () => Number(await t.text('number')), was = await left(); await t.page.click('#more'); await t.page.waitForTimeout(200); const more = await left();
    check('ways: 15 seconds more rest', more - was >= 13 && more - was <= 15, `${was}, then ${more}`);
    await t.page.click('#more-kg'); const kg = await t.text('kg'); await t.page.click('#skip'); await t.until(() => document.body.dataset.view === 'live'); check('ways: more weight for the next set', kg === '102.5 kg' && /102.5 kg/.test(await t.text('what')), kg);
    await t.page.click('#end'); await t.page.click('#ask-yes'); await t.until(() => document.body.dataset.view === 'done'); check('ways: ending shows and saves the results', /Saved/.test(await t.text('kept')), await t.text('done-title'));
    check('ways: Back from the results never starts anything', await at('hello', t.page.goBack())); clean('ways', t); await t.browser.close();
  },

  /** How much the coach says. Every sound goes through one place, so counting what starts there is counting what you hear. */
  async coach() {
    const init = () => { window.sounds = 0; const p = AudioBufferSourceNode.prototype, was = p.start; p.start = function (...a) { window.sounds++; return was.apply(this, a); }; };
    const one = async mode => {
      const t = await open({ init }); await t.ready(); await t.page.click('#to-build'); await t.page.click('#next'); await t.page.click(`[data-coach=${mode}]`); await t.page.click('#home'); await t.page.click('#to-demo');
      await t.until(() => heard.some(e => e.type === 'rep' && e.faults.includes('shallow'))); await t.page.waitForTimeout(400); const shown = await t.page.isVisible('#wrong');
      await t.until(() => document.body.dataset.view === 'rest'); await t.page.waitForTimeout(1500); const lines = (await t.said()).map(s => s.line), sounds = await t.page.evaluate(() => window.sounds);
      if (mode === 'silent') check('coach: silent makes no sound at all, and corrections stay on screen', !sounds && !lines.length && shown, `${sounds} sounds`);
      else check('coach: numbers only says nothing but the count', lines.length > 4 && lines.every(l => l.startsWith('count.')) && shown, lines.join(' '));
      await t.page.reload(); await t.ready(); check(`coach: ${mode} is remembered`, (await t.page.evaluate(() => document.getElementById('coach').value)) === mode);
      if (mode === 'silent') { await t.page.click('#to-demo'); await t.page.waitForTimeout(1500); await t.page.selectOption('#coach', 'full'); await t.until(() => window.sounds > 0); check('coach: changes in the middle of a workout', true); }
      clean(`coach ${mode}`, t); await t.browser.close();
    };
    await Promise.all([one('silent'), one('numbers')]);
  },

  /** The site's own athlete stands in for you: an empty room, then somebody who steps in, squats, walks off and comes back. */
  async person() {
    const { empty, comes, leaves, stands, squats } = SCENES, file = await film(chromium, root, `${opt.shots}/person.mjpeg`, [empty(6), comes, stands(3), squats(4), leaves, empty(6), comes, stands(3), squats(4), stands(1), leaves]);
    const one = async (name, start) => {
      const t = await open({ ...filmed(file), search: '?still&test' }); await t.ready(); await start(t); await t.until(() => /Sees you|Looking/.test(document.getElementById('readout').textContent), null, 40000);
      await t.page.waitForTimeout(3500); const early = await t.page.evaluate(() => ({ sure: heard.some(e => e.type === 'person'), reps: Number(document.getElementById('number').textContent), hint: document.getElementById('hint').textContent, see: document.querySelector('#readout p:nth-child(4)').textContent }));
      check(`${name}: an empty room starts nothing, and it says why`, !early.sure && !early.reps && /can’t see you/.test(early.hint), `${early.hint} ${early.see}`); return t;
    };
    const coached = async () => {
      const t = await one('somebody steps in', async t => { await t.page.click('#to-build'); await t.page.click('[data-to=studio]'); await t.page.click('[data-id=squat]'); await t.page.click('#next'); await t.page.locator('input[aria-label=Reps]').fill('12'); await t.page.click('#start'); });
      await t.until(() => heard.some(e => e.type === 'person' && e.state === 'sure'), null, 20000); await t.until(() => document.body.dataset.phase === 'ready' || document.body.dataset.phase === 'set', null, 8000); check('somebody steps in: it finds them and gets ready', true, await t.text('readout').then(x => x.match(/Sees you[^S]*/)?.[0]));
      await t.until(() => heard.some(e => e.type === 'pause' && e.why === 'nobody'), null, 30000); const first = Number(await t.text('number')); check('somebody walks off: it pauses and says so', first === 4 && await t.page.isVisible('#held-why'), `${await t.text('held-why')} after ${first} reps`);
      await t.page.waitForTimeout(1500); const meanwhile = Number(await t.text('number'));
      await t.until(() => { const p = heard.findIndex(e => e.type === 'pause' && e.why === 'nobody'); return heard.slice(p).some(e => e.type === 'pause' && !e.why); }, null, 25000); await t.until(() => Number(document.getElementById('number').textContent) >= 8, null, 20000).catch(() => {});
      const total = Number(await t.text('number')); check('somebody comes back: it goes on from where they were', meanwhile === 4 && total === 8, `${total} of 8 reps`); clean('somebody steps in', t); await t.browser.close();
    };
    const free = async () => {
      const t = await one('free mode', t => t.page.click('#to-free')); await t.until(() => heard.some(e => e.type === 'movement'), null, 45000); await t.until(() => Number(document.getElementById('number').textContent) >= 4, null, 15000).catch(() => {});
      check('free mode: finds somebody, then counts', Number(await t.text('number')) >= 4, `${await t.text('number')} reps of ${(await t.text('what')).toLowerCase()}`); clean('free mode with somebody', t); await t.browser.close();
    };
    await coached(); await free();
  },

  /** The same person in a dim room, and in one that's as good as black. */
  async dark() {
    const { stands, squats, empty } = SCENES;
    for (const [name, light, scenes] of [['a dim room', 0.05, [empty(3), stands(3), squats(4), stands(2)]], ['a dark room', 0.0026, [stands(4)]]]) {
      const file = await film(chromium, root, `${opt.shots}/${name.replaceAll(' ', '-')}.mjpeg`, scenes, { light }), t = await open({ ...filmed(file), search: '?still&test' }); await t.ready();
      await t.page.click('#to-build'); await t.page.click('[data-to=studio]'); await t.page.click('[data-id=squat]'); await t.page.click('#next'); await t.page.locator('input[aria-label=Reps]').fill('12'); await t.page.click('#start');
      if (light > 0.01) { await t.until(() => heard.filter(e => e.type === 'rep').length > 2, null, 60000).catch(() => {}); check(`${name}: still finds somebody and counts`, (await t.page.evaluate(() => heard.filter(e => e.type === 'rep').length)) > 2, await t.text('readout').then(x => x.match(/(Sees you|Looking).*?(?=Save|$)/)?.[0])); }
      else { await t.until(() => heard.some(e => e.type === 'said' && e.line === 'frame.dark'), null, 60000).catch(() => {}); check(`${name}: asks for light and starts nothing`, /too dark/.test(await t.text('hint')) && !(await t.page.evaluate(() => heard.some(e => e.type === 'rep'))) && (await t.said()).some(s => s.line === 'frame.dark'), await t.text('hint')); }
      clean(name, t); await t.browser.close();
    }
  },

  /** The browser's own test camera has nobody in it, which is enough to see where the tracker runs. */
  async tracker() {
    const { args, context } = filmed();
    for (const [name, want, before] of [['tracker', 'in the background'], ['tracker without background workers', 'on the page', p => p.route('**/pose.worker*', r => r.abort())]]) {
      const t = await open({ args, context, search: '?still&test', before, quiet: /pose\.worker/ }); await t.ready();
      await t.page.click('#to-build'); await t.page.click('#next'); await t.page.click('#start');
      await t.until(() => / ms each/.test(document.querySelector('#readout p + p').textContent), null, 40000).catch(() => {});
      const got = await t.page.textContent('#readout p + p'); check(`${name}: runs ${want}`, got.includes(want) && / ms each/.test(got), got);
      clean(name, t); await t.browser.close();
    }
  },

  async keys() {
    const t = await open(); await t.ready();
    const at = () => t.page.evaluate(() => { const e = document.activeElement; if (e === document.body) return { n: null }; const s = getComputedStyle(e), n = e.getAttribute('aria-label') ?? e.textContent.trim(); return { n, seen: s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) >= 2 || !!e.closest('.dial, .scrub')?.matches(':has(:focus-visible)') }; });
    const path = async n => { const out = []; for (let i = 0; i < n; i++) { await t.page.keyboard.press('Tab'); const x = await at(); if (x.n !== null) out.push(x); } return out; }; // null once Tab has left the page and starts again
    const hello = await path(5), dark = hello.filter(x => !x.seen).map(x => x.n);
    check('keyboard: reaches everything on the first screen, and shows where you are', !dark.length && ['Set up a workout', 'Free mode', 'Watch a demo'].every(n => hello.some(x => x.n === n)), dark.join(', ') || hello.map(x => x.n).join(', '));
    await t.page.focus('#to-build'); await t.page.keyboard.press('Enter'); const pick = await path(18);
    check('keyboard: reaches every exercise', !pick.some(x => !x.seen) && ['Home', 'Back', 'With weight', 'Deadlift', 'Next: weight and reps'].every(n => pick.some(x => x.n === n)), pick.map(x => x.n + (x.seen ? '' : ' (no outline)')).join(', '));
    await t.page.focus('#next'); await t.page.keyboard.press('Enter'); const build = await path(30);
    check('keyboard: reaches everything in the builder', !build.some(x => !x.seen) && ['Weight', 'Rest', 'Silent', 'Start squat'].every(n => build.some(x => x.n === n)), build.map(x => x.n + (x.seen ? '' : ' (no outline)')).join(', '));
    const poor = [];
    for (const [room, view] of [['hall', 'hello'], ['studio', 'hello'], ['hall', 'pick'], ['studio', 'pick'], ['hall', 'build'], ['studio', 'build']]) poor.push(...await contrast(t, room, view));
    check('contrast: at least 4.5 to 1, or 3 to 1 for large text', !poor.length, poor.join('; ') || 'all text');
    clean('keyboard', t); await t.browser.close();
  },
};

/** The demo workout from start to end. */
async function workout(name, options, short = false, also) {
  const t = await open(options); await t.ready();
  if (options.context?.reducedMotion) check(`${name}: goes straight to the first screen`, await t.page.isHidden('#skip-intro'));
  await t.page.click('#to-demo'); await also?.(t);
  await t.until(() => heard.some(e => e.type === 'rep' && e.faults.includes('shallow'))); await t.page.waitForTimeout(250);
  check(`${name}: points out the shallow rep`, await t.page.isVisible('#wrong') && (await t.text('wrong-what')) === 'Too shallow', await t.text('wrong-what'));
  if (!short) { await t.page.waitForTimeout(1300); await t.shot(`${name.replaceAll(' ', '-')}-mistake`); }
  await t.until(() => document.body.dataset.view === 'rest'); await t.page.waitForTimeout(400);
  const flat = await t.page.evaluate(() => document.body.dataset.flat !== undefined);
  check(`${name}: replays the rep to fix while you rest`, flat ? await t.page.isHidden('#replay') : /knees caving in/.test(await t.text('replay-title')), await t.text('replay-title'));
  if (!flat) {
    await t.page.click('[data-look=top]'); await t.page.locator('#scrub').focus(); await t.page.keyboard.press('ArrowRight');
    check(`${name}: scrubbing pauses the replay`, (await t.text('play')) === 'Play replay');
  }
  if (!short) { await t.page.waitForTimeout(900); await t.shot(`${name.replaceAll(' ', '-')}-rest`); await t.until(() => heard.some(e => e.type === 'said' && e.line.startsWith('talk.next')), null, 20000).catch(() => {}); }
  await t.page.click('#skip'); // straight to the next set
  if (short) { await t.page.click('#end'); }
  else {
    await t.until(() => heard.filter(e => e.type === 'summary').length > 1); await t.page.waitForTimeout(500); await t.page.click('#skip');
    await t.until(() => document.body.dataset.view === 'done');
  }
  const rows = await t.page.$$eval('#sets li', l => l.map(x => x.textContent)), title = await t.text('done-title');
  check(`${name}: ends with the results`, short ? title === '6 reps' : title === '17 reps' && rows.length === 3, `${title}: ${rows.join(' | ')}`);
  if (!short) {
    await t.shot(`${name.replaceAll(' ', '-')}-done`);
    const said = await t.said(), keys = said.map(s => s.line), d = delays(said), lost = inOrder(keys, ['intro.squat', 'ready', 'count.1', 'cue.shallow', 'count.2', 'praise.fixed', 'count.3', 'cue.knees', 'last', 'count.6', 'set.done', 'talk.all.6', 'next.last', 'count.6', 'intro.curl', 'cue.swing', 'last', 'finish']);
    check(`${name}: says the right things in order`, !lost, lost ? `no ${lost} in ${keys.join(' ')}` : `${keys.length} lines`);
    check(`${name}: cues start within 200 ms`, d.length > 10 && d.at(-1) <= 200, `median ${Math.round(d[d.length >> 1])} ms, slowest ${Math.round(d.at(-1))} ms, ${d.length} cues`);
  }
  clean(name, t); await t.browser.close();
}

/** Compares each piece of text with what is really behind it, from two pictures: one with the words and one without. */
async function contrast(t, room, view) {
  await t.page.evaluate(() => document.getElementById('home').click()); await t.until(() => document.body.dataset.view === 'hello'); await t.page.click('#to-build'); await t.page.click(`[data-to=${room}]`);
  if (view === 'hello') { await t.page.click('#home'); await t.until(() => document.body.dataset.view === 'hello'); } if (view === 'build') await t.page.click('#next'); await t.page.waitForTimeout(1600);
  const spots = await t.page.evaluate(() => [...document.querySelectorAll('button, p, h1, h2, output, .dial > span:first-child')].filter(e => e.checkVisibility({ opacityProperty: true }) && e.textContent.trim() && !e.matches('.unseen') && e.getClientRects().length).map(e => { const r = e.getBoundingClientRect(), s = getComputedStyle(e); return { text: e.textContent.trim().slice(0, 28), x: r.x, y: r.y, w: r.width, h: r.height, ink: s.color, size: parseFloat(s.fontSize), bold: Number(s.fontWeight) >= 700 }; }));
  await t.pen(true); await t.page.addStyleTag({ content: '.gone * { color: transparent !important; text-decoration-color: transparent !important; }' }); await t.page.evaluate(() => document.body.classList.add('gone')); await t.page.waitForTimeout(700);
  const picture = (await t.page.screenshot()).toString('base64'); await t.page.evaluate(() => document.body.classList.remove('gone')); await t.pen(false);
  return t.page.evaluate(async ({ picture, spots, where }) => {
    const im = new Image(); im.src = `data:image/png;base64,${picture}`; await im.decode();
    const c = Object.assign(document.createElement('canvas'), { width: im.width, height: im.height }), g = c.getContext('2d'); g.drawImage(im, 0, 0);
    const lum = p => { const [r, gr, b] = p.map(v => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * gr + 0.0722 * b; };
    return spots.flatMap(s => {
      const x = Math.max(0, Math.round(s.x)), y = Math.max(0, Math.round(s.y)), w = Math.min(im.width - x, Math.round(s.w)), h = Math.min(im.height - y, Math.round(s.h)); if (w < 2 || h < 2) return [];
      const d = g.getImageData(x, y, w, h).data, all = []; for (let i = 0; i < d.length; i += 28) all.push(lum([d[i], d[i + 1], d[i + 2]])); all.sort((a, b) => a - b);
      const [r, gr, b, a = 1] = s.ink.match(/[\d.]+/g).map(Number), ink = lum([r, gr, b]), ratio = v => (Math.max(v, ink) + 0.05) / (Math.min(v, ink) + 0.05), worst = Math.min(ratio(all[Math.floor(all.length * 0.05)]), ratio(all[Math.floor(all.length * 0.95)])) * (a < 1 ? a : 1);
      return worst < (s.size >= 24 || (s.bold && s.size >= 18.6) ? 3 : 4.5) ? [`${where}: "${s.text}" ${worst.toFixed(1)}`] : [];
    });
  }, { picture, spots, where: `${room} ${view}` });
}

/** For each piece of text inside `where`, its contrast with the most awkward pixel right behind it. */
async function legible(t, where) {
  const spots = await t.page.evaluate(where => [...document.querySelectorAll(where)].flatMap(b => [...b.querySelectorAll('h1, h2, p, button, output, .to-go'), ...(b.matches('p') ? [b] : [])]).filter(e => e.checkVisibility({ opacityProperty: true, visibilityProperty: true }) && Number(getComputedStyle(e.closest('.beat, #cue')).opacity) > 0.9 && e.textContent.trim() && !e.matches('.unseen, .go')).map(e => { const r = document.createRange(); r.selectNodeContents(e); const b = r.getBoundingClientRect(), s = getComputedStyle(e); return { text: e.textContent.trim().slice(0, 26), x: b.x, y: b.y, w: b.width, h: b.height, ink: s.color }; }), where);
  await t.pen(true); await t.page.addStyleTag({ content: '.gone :is(.beat, #cue) * , .gone #cue { color: transparent !important; text-shadow: none !important; text-decoration-color: transparent !important; } .gone .go { visibility: hidden; }' }); await t.page.evaluate(() => document.body.classList.add('gone')); await t.page.waitForTimeout(500);
  const picture = (await t.page.screenshot()).toString('base64'); await t.page.evaluate(() => document.body.classList.remove('gone')); await t.pen(false);
  return t.page.evaluate(async ({ picture, spots }) => {
    const im = new Image(); im.src = `data:image/png;base64,${picture}`; await im.decode(); const c = Object.assign(document.createElement('canvas'), { width: im.width, height: im.height }), g = c.getContext('2d'); g.drawImage(im, 0, 0);
    const lum = (r, gr, b) => { const [x, y, z] = [r, gr, b].map(v => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * x + 0.7152 * y + 0.0722 * z; };
    return spots.flatMap(s => { const x = Math.max(0, Math.round(s.x)), y = Math.max(0, Math.round(s.y)), w = Math.min(im.width - x, Math.round(s.w)), h = Math.min(im.height - y, Math.round(s.h)); if (w < 2 || h < 2) return []; const d = g.getImageData(x, y, w, h).data, [r, gr, b] = s.ink.match(/[\d.]+/g).map(Number), ink = lum(r, gr, b); let worst = 99; for (let i = 0; i < d.length; i += 4) { const v = lum(d[i], d[i + 1], d[i + 2]); worst = Math.min(worst, (Math.max(v, ink) + 0.05) / (Math.min(v, ink) + 0.05)); } return [[s.text, worst]]; });
  }, { picture, spots });
}

/** A filmed set, played as the camera, through the real body tracker. */
async function camera() {
  const reps = Number(opt.reps), t = await open({ ...filmed(opt.clip), search: `?still&test${opt.tracker ? `&tracker=${opt.tracker}` : ''}${opt.hands ? `&hands=${opt.hands}` : ''}` });
  await t.ready(); await t.page.waitForTimeout(700); await t.page.evaluate(() => { freeze.on = true; }); await t.page.click('#to-build'); // opening the builder loads the tracker
  await t.page.click('[data-to=studio]');
  await t.page.click('[data-id=squat]'); await t.page.click('#next');
  await t.page.locator('input[aria-label=Reps]').fill(String(reps)); await t.page.locator('input[aria-label=Sets]').fill('2');
  await t.page.click('#start');
  await t.until(() => heard.some(e => e.type === 'summary'), null, 75000).catch(() => {}); const froze = await t.page.evaluate(() => { freeze.on = false; return freeze; }); await t.page.waitForTimeout(3000); await t.shot('camera-rest');
  const said = await t.said(), d = delays(said), seen = delays(said, 'fromFrame'), set = await t.page.evaluate(() => heard.find(e => e.type === 'summary')?.summary), each = await t.page.evaluate(() => heard.filter(e => e.type === 'rep').map(({ rep: r, faults }) => `${r.extreme.toFixed(0)}° deep, ${r.far.lean.toFixed(0)}° lean${faults.length ? ` (${faults.join()})` : ''}, unseen ${r.missed.toFixed(0)}, gap ${r.gap.toFixed(2)}`));
  console.log(`     heard: ${said.map(s => s.text).join(' ')}`);
  console.log(`     each rep: ${each.join('; ')}`);
  check('real clip: counts every rep', set?.reps === reps && set.notCounted === 0, `${set?.reps} of ${reps}, ${set?.notCounted} not counted`);
  check('real clip: nothing holds up the page, from loading the tracker to the end of the set', froze.ours < 50 || opt.tracker === 'page', `our code never held it longer than ${Math.round(froze.ours)} ms${froze.what && ` (${froze.what})`}. Longest gap from anything on this machine: ${Math.round(froze.worst)} ms, after ${froze.after}`);
  // Expects a clean set. Film one, or read the list above to see whether a correction was fair.
  check('real clip: corrects nothing', !Object.keys(set?.faults ?? { none: 1 }).length, JSON.stringify(set?.faults));
  check('real clip: cues start within 200 ms', d.length > 0 && d.at(-1) <= 200, `median ${Math.round(d[d.length >> 1])} ms, slowest ${Math.round(d.at(-1))} ms (${said.filter(s => !s.waited).sort((a, b) => b.delay - a.delay)[0]?.line})`);
  console.log(`     from camera frame to sound: median ${Math.round(seen[seen.length >> 1])} ms on this machine`);
  // A picture freezes a machine without a graphics card for a second, so it waits for the second set, which isn't measured.
  await t.page.click('#skip'); await t.until(n => heard.filter(e => e.type === 'rep').length >= n, each.length + 2, 20000).catch(() => {}); await t.shot('camera-set');
  const [file] = await Promise.all([t.page.waitForEvent('download'), t.page.click('#readout button')]), saved = JSON.parse(gunzipSync(readFileSync(await file.path())).toString()), run = saved.runs[0];
  check('real clip: saves the movement, and only that', run.frames.length > 100 && run.events.some(e => e.type === 'summary') && saved.speed.length > 10 && Object.keys(run).join() === 'kind,demo,plan,size,frames,events', `${run.frames.length} frames, ${(statSync(await file.path()).size / 1e6).toFixed(1)} MB, tracker ${saved.tracker}, ${file.suggestedFilename()}`);
  if (opt.keep) copyFileSync(await file.path(), opt.keep);
  console.log(`     on the test page: ${await t.page.$$eval('#readout p', l => l.map(p => p.textContent).join('; '))}`);
  clean('real clip', t); await t.browser.close();
}

try {
  const names = opt.clip ? [] : opt.only ? opt.only.split(',') : Object.keys(tests), run = async n => { try { await tests[n](); } catch (e) { check(`${n}: finished`, false, e.message.split('\n')[0]); } };
  if (opt.clip) await camera();
  // A few at a time, so timings stay honest on a small machine.
  const queue = [...names]; await Promise.all(Array.from({ length: 3 }, async () => { for (let n; (n = queue.shift()); ) await run(n); }));
} finally { server.close(); }
console.log(failures.length ? `\n${failures.length} failed: ${failures.join(', ')}` : '\nAll passed');
process.exit(failures.length ? 1 : 0);
