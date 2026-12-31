// Builds the site, serves it from /FitformAPP/ as GitHub Pages does, and uses it in a real browser.
//   npm run e2e                                   everything that needs no camera
//   npm run e2e -- --only demo,free               just those
//   npm run e2e -- --clip set.mjpeg --reps 8      a filmed squat set, played as the camera
//                  --tracker page                 with the tracker on the page, as in browsers that can't run it in the background
//                  --keep file.json.gz            keeps the movement file it saves
//   npm run e2e -- --live https://…/FitformAPP/   the published site instead of a build of this folder
// A clip has to be .mjpeg or .y4m: ffmpeg -i set.mp4 -r 30 -c:v mjpeg -q:v 4 set.mjpeg
import { createServer } from 'node:http';
import { copyFileSync, mkdirSync, readFileSync, statSync } from 'node:fs';
import { connect } from 'node:net';
import { extname, join, normalize } from 'node:path';
import { isDeepStrictEqual, parseArgs } from 'node:util';
import { gunzipSync } from 'node:zlib';
import { ALL_FORMATS, BufferSource, Input } from 'mediabunny';
import { chromium } from 'playwright';
import { build } from 'vite';
import { app, launch } from '../tools/clock.mjs';
import { film, SCENES } from './film.mjs';

const { values: opt } = parseArgs({ options: { clip: { type: 'string' }, reps: { type: 'string', default: '8' }, shots: { type: 'string', default: 'test-results' }, only: { type: 'string' }, built: { type: 'boolean' }, tracker: { type: 'string' }, keep: { type: 'string' }, hands: { type: 'string' }, live: { type: 'string' } } });
const root = new URL('..', import.meta.url).pathname, HOME = '/FitformAPP/';
mkdirSync(opt.shots, { recursive: true });
if (!opt.built && !opt.live) await build({ root, logLevel: 'error' });

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.mp3': 'audio/mpeg', '.webp': 'image/webp', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.png': 'image/png', '.webmanifest': 'application/manifest+json' };
const built = path => readFileSync(join(root, 'dist', normalize(`/${path}`)));
/** Serves the built site. `edit` can change what's in a file, `wait` holds every file up by so many ms, and `off` really switches it off until `on`, at the same address. */
async function serve() {
  const it = { edit: (path, read) => read(path), wait: 0, asked: [], /** Every so many files, one breaks off halfway. */ drops: 0, broke: 0 }, s = createServer(async (q, r) => {
    const path = decodeURIComponent(new URL(q.url, 'http://x').pathname), file = path.slice(HOME.length) || 'index.html'; it.asked.push(file); if (it.wait) await new Promise(done => setTimeout(done, it.wait));
    try { if (!path.startsWith(HOME)) throw new Error('outside'); const data = Buffer.from(it.edit(file, built)), head = { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream', 'content-length': data.length }; if (it.drops && it.asked.length % it.drops === 0) { it.broke++; r.writeHead(200, head).write(data.subarray(0, data.length >> 1)); setTimeout(() => r.destroy(), 20); return; } r.writeHead(200, head).end(data); } catch { r.writeHead(404).end(); }
  });
  it.on = (port = s.port) => new Promise(done => s.listen(port, '127.0.0.1', () => { s.port = s.address().port; done(); })); it.off = () => new Promise(done => { s.close(done); s.closeAllConnections(); }); await it.on(0); it.url = `http://127.0.0.1:${s.port}${HOME}`; return it;
}
const server = await serve(), url = opt.live ?? server.url;

const failures = [];
const check = (name, ok, got) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${got === undefined ? '' : `: ${got}`}`); if (!ok) failures.push(name); };
const GL = ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'];
const big = { viewport: { width: 1280, height: 760 } }, small = { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true };

const COMPUTERS = [[1280, 680], [1366, 625], [1024, 576], [1440, 900], [1920, 1080], [1024, 768], [820, 1180], [768, 1024]], PHONES = [[390, 844], [430, 932], [375, 667], [360, 740], [932, 430], [667, 375], [740, 360], [844, 390]];

/** The rest of the internet, as far as the browser knows. It answers nobody and remembers who asked. Only a published site that's being checked gets through. */
async function outside() {
  const asked = [], s = createServer((q, r) => { asked.push(q.url); r.writeHead(403).end(); }).on('connect', (q, socket, head) => {
    socket.on('error', () => {}); if (opt.live && q.url === `${new URL(opt.live).hostname}:443`) return through(q.url, socket, head);
    asked.push(q.url); socket.end('HTTP/1.1 403 Forbidden\r\n\r\n');
  });
  await new Promise(done => s.listen(0, '127.0.0.1', done)); return { asked, port: s.address().port, close: () => s.close() };
}

/** Passes a connection on, through this machine's own proxy if it has one. */
function through(to, socket, head) {
  const by = process.env.HTTPS_PROXY && new URL(process.env.HTTPS_PROXY), [host, port] = to.split(':'), up = connect(by ? { host: by.hostname, port: by.port } : { host, port }, () => { if (by) up.write(`CONNECT ${to} HTTP/1.1\r\nHost: ${to}\r\n\r\n`); else socket.write('HTTP/1.1 200 OK\r\n\r\n'); if (head.length) up.write(head); up.pipe(socket); socket.pipe(up); });
  up.on('error', () => { socket.destroy(); }); socket.on('close', () => { up.destroy(); });
}

/** Opens the page. Without a graphics card, drawing 3D takes most of the machine, so the stage only draws for pictures. Everything else runs as normal. */
async function open({ at = url, args = [], context = big, search = '?still', quiet = /$^/, init, before, early = false } = {}) {
  const world = await outside(), browser = await chromium.launch({ args: [...GL, `--proxy-server=127.0.0.1:${world.port}`, '--autoplay-policy=no-user-gesture-required', ...args] }), errors = [], missing = []; browser.on('disconnected', world.close);
  const c = await browser.newContext({ serviceWorkers: 'block', ...context }), page = await c.newPage(); // only the checks without internet keep files for the next visit
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error' && !/TfLite|INFO|GPU stall|GL Driver/.test(m.text()) && !quiet.test(`${m.text()} ${m.location().url}`)) errors.push(m.text()); });
  page.on('response', r => { if (r.status() >= 400 && !quiet.test(r.url())) missing.push(r.url()); });
  await before?.(page, c);
  await page.addInitScript(() => {
    // With the pen off, nothing is drawn on the screen or into the shadows, because that takes long without a graphics card. What's drawn once while loading, like the light in a room, still is.
    const G = WebGL2RenderingContext.prototype, { bindFramebuffer: bind, viewport: port } = G; window.pen = true;
    G.bindFramebuffer = function (kind, into) { if (kind !== this.READ_FRAMEBUFFER) this.into = into; return bind.call(this, kind, into); }; G.viewport = function (x, y, w, h) { this.wide = w; return port.call(this, x, y, w, h); };
    for (const k of ['drawElements', 'drawArrays', 'drawElementsInstanced', 'drawArraysInstanced', 'clear']) { const keep = G[k]; G[k] = function (...a) { if (window.pen || !this.canvas?.closest?.('#stage') || (this.into && this.wide < 1000)) return keep.apply(this, a); }; }
    // A shader that's built in the middle of a drawing holds the picture up, so all of them have to be ready before that.
    const link = G.linkProgram; window.late = []; Error.stackTraceLimit = 30; G.linkProgram = function (p) { if (/\.draw \(/.test(new Error().stack)) { const f = this.getShaderSource(this.getAttachedShaders(p).at(-1)); late.push(`${/SHADER_NAME (.*)/.exec(f)?.[1] ?? ''} ${/SHADER_TYPE (.*)/.exec(f)?.[1] ?? 'shader'} ${window.heard?.length ? `after ${heard.at(-1).type}` : 'while opening'}`.trim()); } return link.call(this, p); };
    window.freeze = { on: false, worst: 0, after: '', ours: 0, what: '', all: [] }; { let was = 0; (function f() { const n = performance.now(); if (was && n - was > freeze.worst) { freeze.worst = n - was; const e = window.heard?.at(-1); freeze.after = e ? `${e.type} ${e.line ?? e.phase ?? ''}`.trim() : 'loading'; } was = freeze.on ? n : 0; requestAnimationFrame(f); })(); // counts from the first picture after it's switched on
      new PerformanceObserver(l => { for (const e of l.getEntries()) for (const s of e.scripts) { if (freeze.on) freeze.all.push({ at: s.startTime, ms: s.duration, what: s.sourceURL ? `${s.invoker.slice(-40)} at ${s.sourceCharPosition}` : s.invoker }); if (freeze.on && s.duration > freeze.ours) { freeze.ours = s.duration; freeze.what = `${s.invoker}${s.sourceURL && ` at ${s.sourceURL.split('/').pop()}:${s.sourceCharPosition}`} after ${window.heard?.at(-1)?.type}`; } } }).observe({ type: 'long-animation-frame' }); }
    window.sized = 0; { const d = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'width'); Object.defineProperty(HTMLCanvasElement.prototype, 'width', { ...d, set(v) { if (this.closest('#stage')) sized++; d.set.call(this, v); } }); } // how often the stage's canvas got another size
    window.heard = []; document.addEventListener('coach', e => window.heard.push({ ...e.detail, at: performance.now() }));
  });
  if (init) await page.addInitScript(init);
  await page.goto(at + search, { waitUntil: early ? 'commit' : 'load' });
  const until = (f, arg, timeout = 60000) => page.waitForFunction(f, arg, { timeout, polling: 60 });
  const pen = on => page.evaluate(v => { window.pen = v; }, on);
  return {
    browser, page, errors, missing, asked: world.asked, until, pen,
    // Without a graphics card the browser stands still for a second or two until the first whole picture is out, so that has to be over too.
    ready: async () => { await until(() => heard.some(e => e.type === 'open') || document.body.dataset.flat !== undefined); await pen(false); await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(done))))); },
    shot: async name => { await pen(true); await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))); await page.screenshot({ path: `${opt.shots}/${name}.png` }); await pen(false); },
    said: () => page.evaluate(() => heard.filter(e => e.type === 'said')),
    text: id => page.textContent(`#${id}`),
  };
}
/** A browser whose camera plays this file, or its own test picture. */
const filmed = file => ({ args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', ...(file ? [`--use-file-for-fake-video-capture=${file}`] : [])], context: { ...big, permissions: ['camera'] } });
const clean = async (name, { errors, missing, asked, page }) => { const late = await page.evaluate(() => window.late ?? []).catch(() => []); check(`${name}: every shader is ready before it's needed`, !late.length, [...new Set(late)].join(', ') || 'none was late'); check(`${name}: nothing broken on the page`, !errors.length && !missing.length, [...errors, ...missing].join('; ') || 'no errors'); check(`${name}: nothing was sent anywhere else`, !asked.length, [...new Set(asked)].join(', ') || 'no requests'); };
const delays = (said, k = 'delay') => said.filter(s => !s.waited).map(s => s[k]).sort((a, b) => a - b);
/** How clear each beat's words are. */
const beats = t => t.page.$$eval('.beat', l => l.map(b => Number(getComputedStyle(b).opacity)));
/** The ring of the camera check, how much of the picture it takes, and what's on top of it. Without `now` it may finish moving first. */
const ringOf = async (t, now = false) => { let last = ''; for (let i = 0; i < 20 && !now; i++) { const next = await t.page.evaluate(() => document.querySelector('#halo path').getAttribute('d') + document.getElementById('hint').textContent); if (next === last) break; last = next; await t.page.waitForTimeout(500); } return t.page.evaluate(() => { const b = document.querySelector('#halo path').getBBox(), ring = { l: b.x, t: b.y, r: b.x + b.width, b: b.y + b.height }, c = document.getElementById('camera'), k = Math.min(innerWidth / c.width, innerHeight / c.height); const hit = [...document.querySelectorAll('.top > *, .live > *, #swap, #to-see, #see')].filter(e => e.checkVisibility({ visibilityProperty: true, opacityProperty: true })).map(e => [e.id || e.className, e.getBoundingClientRect()]).filter(([, r]) => r.width && r.height && r.left < ring.r && r.right > ring.l && r.top < ring.b && r.bottom > ring.t).map(([n, r]) => `${n} ${[r.left, r.top, r.right, r.bottom].map(Math.round).join(' ')}`); return { ...Object.fromEntries(Object.entries(ring).map(([n, v]) => [n, Math.round(v)])), wide: b.width / (c.width * k), high: b.height / (c.height * k), hit, small: Math.round(document.getElementById('swap').getBoundingClientRect().top), words: Math.round(document.getElementById('hint').getBoundingClientRect().top) }; }); };
/** What runs into something else or out of the window, and what you can't press, on the screen you see right now. */
const clash = (t, only = '') => t.page.evaluate(async only => {
  await new Promise(done => requestAnimationFrame(() => { const wire = new MessageChannel(); wire.port1.onmessage = done; wire.port2.postMessage(0); })); // what's on the screen, and not something half done between two pictures
  const all = q => [...(document.querySelector('dialog[open]') ?? document.body).querySelectorAll(q)], said = [], clip = (a, b) => ({ l: Math.max(a.l, b.l), t: Math.max(a.t, b.t), r: Math.min(a.r, b.r), b: Math.min(a.b, b.b) }), box = e => { const r = e.getBoundingClientRect(); return { l: r.left, t: r.top, r: r.right, b: r.bottom }; };
  const seen = e => e.checkVisibility({ visibilityProperty: true, opacityProperty: true }) && !e.closest(`.unseen, .skip, [inert], #readout, option${only ? '' : ', .home'}`) && (!only || !e.closest('.home, .foot') || e.closest(only)), name = e => (e.id ? `#${e.id}` : e.ariaLabel || e.textContent.trim().slice(0, 18));
  const rolls = e => { const l = []; for (let p = e.parentElement; p && p !== document.body; p = p.parentElement) if (/auto|scroll|hidden/.test(getComputedStyle(p).overflowY)) l.push(p); return l; }, shown = (e, b) => rolls(e).reduce((b, p) => clip(b, box(p)), b);
  const words = all('*').filter(e => seen(e) && [...e.childNodes].some(n => n.nodeType === 3 && n.data.trim())).map(e => { const g = document.createRange(); g.selectNodeContents(e); let line = e; while (getComputedStyle(line).display.startsWith('inline') && line.parentElement) line = line.parentElement; const own = box(g), row = box(line); return { e, at: shown(e, { ...own, t: Math.max(own.t, row.t), b: Math.min(own.b, row.b) }) }; }).filter(({ at }) => at.r - at.l > 1 && at.b - at.t > 1);
  for (const { e, at } of words) if (at.l < -1 || at.t < -1 || at.r > innerWidth + 1 || at.b > innerHeight + 1) said.push(`${name(e)} runs out of the window`);
  words.forEach(({ e, at }, i) => { for (const o of words.slice(i + 1)) { const c = clip(at, o.at); if (c.r - c.l > 3 && c.b - c.t > 3 && !e.contains(o.e) && !o.e.contains(e)) said.push(`${name(e)} runs into ${name(o.e)}`); } });
  const small = document.getElementById('swap'); if (seen(small) && !document.querySelector('dialog[open]')) for (const { e, at } of words) { const c = clip(at, box(small)); if (c.r - c.l > 3 && c.b - c.t > 3 && !small.contains(e) && !e.closest('.halves')) said.push(`${name(e)} runs into the small picture`); }
  for (const e of all('button, a, select, input')) { if (!seen(e)) continue; const whole = box(e), at = clip(shown(e, whole), { l: 0, t: 0, r: innerWidth, b: innerHeight }), high = whole.b - whole.t; if (at.b - at.t < high * 0.5) { if (!rolls(e).some(p => /auto|scroll/.test(getComputedStyle(p).overflowY))) said.push(`${name(e)} is out of reach`); continue; } const on = document.elementFromPoint((at.l + at.r) / 2, (at.t + at.b) / 2); if (!on || (!e.contains(on) && !on.contains(e) && !e.closest('label')?.contains(on))) said.push(`${name(e)} is under ${on ? name(on) || on.className : 'nothing'}`); }
  for (const e of all('input[type=range]')) if (seen(e) && box(e).r - box(e).l < 80) said.push(`the slider ${name(e)} is only ${Math.round(box(e).r - box(e).l)} px long`);
  for (const f of all('#replay, #see, dialog[open]')) if (seen(f)) for (const { e, at } of words) if (f.contains(e) && (at.l < box(f).l - 1 || at.r > box(f).r + 1)) said.push(`${name(e)} sticks out of #${f.id}`);
  const [nav, tools] = ['.top nav', '.tools'].map(q => document.querySelector(q)); if (seen(nav) && seen(tools) && Math.abs(box(nav).t - box(tools).t) > 12) said.push('the top bar breaks into two rows');
  for (const li of all('.steps li')) if (seen(li) && box(li).b - box(li).t > 36) said.push(`the step “${name(li)}” breaks into several lines`);
  return [...new Set(said)];
}, only);
/** How much of the window the athlete takes up right now, from 0 to 1. */
const reach = t => t.page.evaluate(() => { const s = fitform(), at = Object.values(s.now.at).map(v => v.clone().project(s.stage.camera)), x = at.map(q => (q.x + 1) / 2), y = at.map(q => (1 - q.y) / 2); return { left: Math.min(...x), right: Math.max(...x), top: Math.min(...y), bottom: Math.max(...y) }; });
/** Scrolls to a point of the rep, from 0 to 1, and waits for the page to catch up. */
const scrollTo = async (t, p) => { await t.page.evaluate(p => { const r = document.getElementById('rep'); scrollTo({ top: r.offsetTop + p * (r.offsetHeight - innerHeight), behavior: 'instant' }); }, p); await t.until(p => Math.abs(home.at - p) < 0.002, p, 20000); };
const inOrder = (keys, order) => { let at = -1; return order.find(k => (at = keys.indexOf(k, at + 1)) < 0); };

const tests = {
  async opening() {
    // What's on the stage in every picture, from the first one on.
    const watch = () => { window.film = []; (function look() { const s = window.fitform?.(), on = document.body?.dataset.drawn !== undefined; if (s && on) film.push({ at: performance.now(), risen: s.risen, points: s.dots.group.visible, lamps: s.stage.key.intensity, sign: s.stage.hall.words, held: s.weight.grip === 1, over: heard.some(e => e.type === 'open') }); requestAnimationFrame(look); })(); };
    const start = more => open({ search: '?test', init: watch, ...more }), over = () => heard.some(e => e.type === 'open'), filmed = t => t.page.evaluate(() => film.map(f => ({ ...f, risen: Math.min(f.risen, 99) }))), picture = t => t.page.evaluate(() => [...document.querySelectorAll('#still img')].at(-1).currentSrc.split('/').pop());
    const plays = async (name, t, dark) => {
      const first = await picture(t); await t.pen(false); await t.until(() => film.length > 3); check(`${name}: you can already press everything`, await t.page.isVisible('#to-build') && await t.page.isEnabled('#to-build')); await t.until(over, null, 20000); await t.page.waitForTimeout(300); const film = await filmed(t), [begin] = film, end = film.at(-1), run = film.filter(f => !f.over);
      check(`${name}: starts in a dark, empty arena, and so does the picture before it`, begin.risen < 0 && begin.lamps < 20 && begin.sign === '' && run.every(f => f.held) && first.startsWith(dark), JSON.stringify({ ...begin, first }));
      const points = run.filter(f => f.points && f.risen < 0).length, back = run.filter((f, i) => i && f.risen < run[i - 1].risen).length, some = run.filter(f => f.risen > 0 && f.risen < 1.8).length; check(`${name}: the points come first, then he fills in from the feet up`, points > 5 && some > 5 && !back, `${points} pictures with only the points, ${some} of him filling in`);
      check(`${name}: ends with him in the light, under a sign that says who he is`, end.risen === 99 && !end.points && end.lamps > 170 && end.sign === 'Your double', JSON.stringify(end)); const long = run.at(-1).at - begin.at; check(`${name}: takes two and a half seconds`, long > 2200 && long < 3300, `${Math.round(long)} ms`);
    };
    const t = await start(); await plays('opening', t, 'arena-dark');
    // The words run past behind him, so they start clear of his arm. Drawn four times in the same moment: with and without him, with and without the words.
    await t.pen(true); const words = await t.page.evaluate(() => {
      const s = fitform(), { stage } = s, canvas = stage.renderer.domElement, { width: w, height: h } = canvas, quiet = stage.hall.led.uQuiet, now = quiet.value, from = Math.round(w * 0.775);
      const draw = (him, on) => { s.hero.group.visible = s.weight.group.visible = him; quiet.value = on ? now : 2; stage.draw(0); const g = new OffscreenCanvas(w, h).getContext('2d'); g.drawImage(canvas, 0, 0); return g.getImageData(from, 0, w - from, h).data; }, count = him => { const a = draw(him, true), b = draw(him, false); let n = 0; for (let i = 0; i < a.length; i += 4) if (a[i] - b[i] > 60) n++; return n; };
      const all = count(false), seen = count(true); draw(true, true); return { all, seen };
    }); await t.pen(false);
    check('opening: nothing of “Your double” is behind his arm when the sign lights up', words.all > 500 && words.seen > words.all * 0.97, `${words.seen} of ${words.all} pixels of the words are free`);
    await t.page.reload(); await t.until(() => film.length > 8); const again = await filmed(t); check('opening: plays once a visit, and after that he stands there from the first picture on', again.every(f => f.risen === 99 && f.lamps > 170 && f.held) && (await picture(t)).startsWith('arena-man-bar'), await picture(t));
    const anew = async () => { await t.page.evaluate(() => sessionStorage.clear()); await t.page.reload(); await t.pen(false); await t.until(() => film.length > 3); return Date.now(); };
    await anew(); await t.until(() => film.at(-1).points); await t.page.click('#to-build'); await t.page.waitForTimeout(400); const cut = (await filmed(t)).at(-1); check('opening: a button works in the middle of it, and the next screen shows the whole athlete in the light', cut.risen === 99 && cut.lamps > 170 && !cut.points && await t.page.isVisible('#next'), JSON.stringify(cut));
    let from = await anew(); await t.page.keyboard.press('Escape'); await t.until(over, null, 5000); const skipped = Date.now() - from; from = await anew(); await t.page.mouse.move(400, 400); await t.page.mouse.wheel(0, 400); await t.until(over, null, 8000); const hurried = Date.now() - from, down = await t.page.evaluate(() => scrollY);
    check('opening: Escape skips it, and scrolling hurries it', skipped < 1000 && hurried < 1500 && down > 300, `${skipped} and ${hurried} ms`); await clean('opening', t); await t.browser.close();
    const m = await start({ context: small }); await plays('opening on a phone', m, 'arena-tall-dark'); await clean('opening on a phone', m); await m.browser.close();

    // Nobody looks at an empty arena for long. The rest of the app comes late here.
    const slow = { before: page => page.route(/\/assets\/app-[^/]*\.js/, async r => { await new Promise(done => setTimeout(done, 9000)); await r.continue().catch(() => {}); }) }, soon = 3000, late = 5600;
    await Promise.all([
      (async () => { const s = await start({ ...slow, init: `localStorage.setItem('athlete', 'woman'); (${watch})();` }); await s.page.waitForTimeout(soon); const before = await picture(s); await s.page.waitForTimeout(late - soon); const after = await picture(s), seen = await s.page.evaluate(() => getComputedStyle([...document.querySelectorAll('#still img')].at(-1)).opacity); check('opening: if the 3D takes longer than four seconds, the athlete comes without it', before.startsWith('arena-dark') && after.startsWith('arena-woman-bar') && seen === '1', `${before}, then ${after}`); await s.pen(false); await s.until(over, null, 30000); check('opening: and it stays away then', (await filmed(s)).every(f => f.risen === 99)); await clean('opening, slow', s); await s.browser.close(); })(),
      (async () => { const f = await start({ args: ['--disable-3d-apis'], quiet: /WebGL/ }); await f.ready(); await f.page.waitForTimeout(1200); check('opening: without 3D the athlete is in the picture', (await picture(f)).startsWith('arena-man-bar'), await picture(f)); await clean('opening, no 3D', f); await f.browser.close(); })(),
    ]);
    // A tab in the background draws nothing, and the app isn't loaded before you come. This one is on its own, because it has to be quick then.
    const away = () => { const draw = requestAnimationFrame.bind(window), later = []; let gone = true; window.requestAnimationFrame = f => (gone ? later.push(f) : draw(f)); Object.defineProperty(document, 'hidden', { get: () => gone }); window.come = () => { gone = false; for (const f of later.splice(0)) draw(f); document.dispatchEvent(new Event('visibilitychange')); }; };
    const s = await start({ init: `(${away})(); (${watch})();` }); await s.page.waitForTimeout(late); const before = await picture(s); check('opening: a tab in the background waits for you with it', before.startsWith('arena-dark'), before);
    await s.page.evaluate(() => come()); await s.pen(false); await s.until(over, null, 30000); const film = await filmed(s); check('opening: and plays it when you come', film[0].risen < 0 && film.filter(f => f.points && f.risen < 0).length > 5, JSON.stringify(film[0])); await s.browser.close();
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
      const bar = (await dials())[0]; await t.page.click('[data-kit=pair]'); await t.page.click('#dials [aria-label="Less weight"]'); const pair = (await dials())[0]; await t.page.click('[data-kit=bar]'); const again = (await dials())[0]; await t.page.click('[data-kit=pair]');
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
      await t.page.waitForTimeout(2500); await t.shot(name.replaceAll(' ', '-')); await clean(name, t); await t.browser.close(); // the picture waits until the room has changed
    }
  },

  /** Changing the athlete: the last click wins, and the page doesn't stop for the new one's pictures. */
  async athletes() {
    const t = await open({ search: '?still&test' }); await t.ready(); await t.page.click('#to-build'); await t.page.waitForTimeout(3000); const who = () => t.page.evaluate(() => fitform().hero.build);
    await t.page.evaluate(() => { freeze.ours = 0; freeze.on = true; }); await t.page.click('[data-build=woman]'); await t.page.waitForFunction(() => fitform().hero.build === 'woman', null, { timeout: 15000 }).catch(() => {}); await t.page.waitForTimeout(700);
    const froze = await t.page.evaluate(() => { freeze.on = false; return freeze; }); check('athletes: nothing blocks for 50 ms when the other one steps up', await who() === 'woman' && froze.ours < 50, `${await who()}, at most ${Math.round(froze.ours)} ms${froze.what && ` (${froze.what})`}`);
    await t.page.evaluate(() => { for (const b of ['man', 'woman']) document.querySelector(`[data-build=${b}]`).click(); }); await t.page.waitForTimeout(2500); const on = await t.page.evaluate(() => document.querySelector('[data-build][aria-pressed=true]').dataset.build);
    check('athletes: the last of two quick clicks wins', on === 'woman' && await who() === 'woman', `the button says ${on}, on stage stands the ${await who()}`); await clean('athletes', t); await t.browser.close();
  },

  /** The page draws fewer pixels when it falls behind, and the canvas keeps its size for that. Only a bigger window changes it. That clears it, so it has to be drawn again before anybody sees it. */
  async blank() {
    const t = await open({ search: '?still&test', init: () => {
      window.blank = { now: false, changes: 0, seen: 0 }; const d = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'width');
      Object.defineProperty(HTMLCanvasElement.prototype, 'width', { ...d, set(v) { d.set.call(this, v); if (this.closest('#stage')) { blank.now = true; blank.changes++; } } });
      const G = WebGL2RenderingContext.prototype; for (const k of ['drawElements', 'drawArrays', 'drawElementsInstanced', 'drawArraysInstanced']) { const keep = G[k]; G[k] = function (...a) { if (this.canvas?.closest?.('#stage')) blank.now = false; return keep.apply(this, a); }; }
      const after = new MessageChannel(); after.port1.onmessage = () => { if (blank.now && document.body.dataset.drawn !== undefined) blank.seen++; }; (function f() { after.port2.postMessage(0); requestAnimationFrame(f); })(); // by the time the message arrives, the frame is on the screen
    } });
    await t.until(() => heard.some(e => e.type === 'open')); const now = () => t.page.evaluate(() => ({ ...blank, pixels: fitform().stage.pixels })), first = await now(); await t.until(n => fitform().stage.pixels < n * 0.7, first.pixels, 40000).catch(() => {});
    const fewer = await now(); await t.page.setViewportSize({ width: 1100, height: 700 }); await t.page.waitForTimeout(700); const smaller = await now();
    check('fewer pixels and a smaller window leave the canvas as it is', fewer.pixels < first.pixels * 0.7 && smaller.pixels < fewer.pixels && smaller.changes === first.changes, `${[first, fewer, smaller].map(s => (s.pixels / 1e6).toFixed(2)).join(', then ')} million pixels, ${smaller.changes - first.changes} changes`);
    await t.page.evaluate(() => { const { pace } = fitform().stage; pace.beat = () => null; pace.at = 1; }); // from here on, the computer keeps up
    for (const [width, height] of [[1500, 800], [1500, 1000]]) { await t.page.setViewportSize({ width, height }); await t.page.waitForTimeout(2500); }
    const got = await now(); check('the picture never goes blank when a bigger window needs a bigger canvas', got.changes === first.changes + 2 && !got.seen, `${got.changes - first.changes} changes, ${got.seen} empty pictures`); await clean('changing size', t); await t.browser.close();
  },
  /** The body tracker reads from the graphics card, and until it has what it wants, everybody who asks the card something has to wait. Pictures come late just then, so that's when the page changes their size. */
  async busy() {
    const t = await open({ search: '?still&test' }); await t.ready(); const other = await t.page.context().newPage();
    await other.evaluate(() => {
      const gl = Object.assign(document.createElement('canvas'), { width: 512, height: 512 }).getContext('webgl2'), p = gl.createProgram(), add = (kind, text) => { const s = gl.createShader(kind); gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(p, s); };
      add(gl.VERTEX_SHADER, `#version 300 es\nvoid main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }`);
      add(gl.FRAGMENT_SHADER, `#version 300 es\nprecision highp float; uniform float n; out vec4 o; void main() { vec4 a = gl_FragCoord; for (int i = 0; i < 400; i++) a = sin(a.yzwx + n + float(i)); o = a; }`);
      gl.linkProgram(p); gl.useProgram(p); const n = gl.getUniformLocation(p, 'n');
      window.read = times => { const from = performance.now(); for (let i = 0; i < times; i++) { gl.uniform1f(n, i); gl.drawArrays(gl.TRIANGLES, 0, 3); } gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)); return performance.now() - from; };
    });
    await other.evaluate(() => read(2)); const times = Math.ceil(1500 / ((await other.evaluate(() => read(8))) / 8)), now = () => performance.timeOrigin + performance.now();
    await t.page.evaluate(`window.clock = ${now}`); await other.evaluate(`window.clock = ${now}`);
    /** Does something in the middle of a long reading. If the page only got round to it at the end, it's done again. */
    const during = async f => {
      for (let i = 0; ; i++) {
        const reading = other.evaluate(n => { const at = clock(); read(n); return { at, end: clock() }; }, times); await t.page.waitForTimeout(200);
        const got = await t.page.evaluate(f, i), { at, end } = await reading, left = Math.round(end - got.at); if ((got.at > at && left > 600) || i === 9) return { ...got, left, when: `${Math.round(got.took)} ms, while the card was busy for another ${left} ms` }; await t.page.waitForTimeout(400);
      }
    };
    const shape = () => t.page.evaluate(() => { const { width, height } = document.querySelector('#stage canvas'), { stage } = fitform(), all = stage.renderer.getContext().getParameter(2978); return { width, height, drawn: [all[2], all[3]] }; }), was = await shape();
    const small = await during(i => { const show = fitform(), w = 1000 - i * 20, at = clock(); show.resize(w, 700); return { at, took: clock() - at, w, aspect: show.stage.camera.aspect, pixels: show.stage.pixels }; }), there = await shape();
    check('busy: a smaller picture doesn’t wait for the graphics card', small.left > 600 && small.took < 50 && Math.abs(small.aspect - small.w / 700) < 0.001 && small.pixels === there.drawn[0] * there.drawn[1] && Math.abs(there.drawn[0] / there.drawn[1] - small.w / 700) < 0.004, `${small.when}, ${there.drawn.join(' by ')} pixels`);
    check('busy: the canvas stays as it is for that', there.width === was.width && there.height === was.height, `${there.width} by ${there.height}`);
    const large = await during(i => { const show = fitform(), w = 1400 + i * 20, at = clock(); show.resize(w, 900); return { at, took: clock() - at, w, aspect: show.stage.camera.aspect }; });
    check('busy: a bigger window doesn’t wait for it either', large.left > 600 && large.took < 50 && Math.abs(large.aspect - large.w / 900) < 0.001, large.when);
    await t.until(w => document.querySelector('#stage canvas').width >= w * 0.99, large.w, 8000).catch(() => {}); const after = await shape();
    check('busy: it gets a bigger canvas as soon as the card is free', after.width >= large.w * 0.99 && Math.abs(after.width / after.height - large.w / 900) < 0.004, `${after.width} by ${after.height}`);
    const slow = await during(() => { // a second of late pictures. The stage is empty for them, because so many at once would be more than the browser can keep for the card
      const { stage } = fitform(), was = stage.ratio, had = stage.pixels, at = clock(); stage.pace = new stage.pace.constructor(); stage.pace.fit(was, was); stage.scene.visible = false; for (let i = 0; i < 60 && stage.ratio === was; i++) stage.draw(0.05); stage.scene.visible = true; return { at, took: clock() - at, fewer: stage.ratio < was && stage.pixels < had };
    }), less = await shape();
    check('busy: fewer pixels for a slow device don’t hold it up any longer', slow.left > 600 && slow.fewer && slow.took < 50 && less.width === after.width, `${slow.when}, then ${less.drawn.join(' by ')} pixels`);
    await clean('busy', t); await t.browser.close();
  },
  /** Making the sound output took longer than anything else on the click that starts a workout, because the browser looks up the computer's sound hardware for it. */
  async voice() {
    const t = await open({ init: () => { const Real = AudioContext; window.sounds = []; window.AudioContext = class extends Real { constructor(...a) { const from = performance.now(); super(...a); this.took = performance.now() - from; sounds.push(this); } }; } }); await t.ready();
    const state = () => t.page.evaluate(() => sounds.map(s => s.state).join()), first = await state(); await t.page.click('#to-build'); await t.until(() => sounds.length, null, 8000).catch(() => {}); await t.page.waitForTimeout(500); const before = await state();
    await t.page.click('[data-id=squat]'); await t.page.click('#next'); await t.page.click('#start'); await t.until(() => sounds.some(s => s.state === 'running'), null, 3000).catch(() => {}); const after = await state();
    check('voice: the sound is ready before you start, and asleep until then', first === '' && before === 'suspended' && after === 'running', `on the home page: ${first || 'none'}, while choosing: ${before || 'none'}, after the start: ${after || 'none'}`);
    const took = await t.page.evaluate(() => sounds[0].took); check('voice: making it doesn’t hold up the page', took < 20, `${took.toFixed(1)} ms`); await t.browser.close();
  },
  async rooms() {
    const t = await open({ search: '?still&test' }); await t.ready();
    const seen = await t.page.evaluate(async () => { const s = fitform().stage, m = s.mirror, keep = m.fromScene, seen = []; await s.prepare('studio'); m.fromScene = function (...a) { seen.push(...Object.keys(s.places).filter(k => s.places[k].group.visible), ...(a[0].environment ? ['light from elsewhere'] : [])); return keep.apply(this, a); }; await s.look(); m.fromScene = keep; return seen; });
    check('rooms: things in the gym only reflect the gym', seen.join() === 'studio', seen.join(', ')); await t.page.click('#to-build'); const bad = [];
    const settle = to => t.until(to => fitform().stage.room === to && !fitform().stage.changing, to, 60000), lamp = async (to, how) => { await settle(to); const is = await t.page.evaluate(() => fitform().stage.lamp); if (is !== to) bad.push(`${how}: ${is}'s light in the ${to}`); };
    for (const to of ['studio', 'hall', 'studio', 'hall']) { await t.page.click(`[data-to=${to}]`); await lamp(to, `into the ${to}`); }
    await t.page.click('[data-to=studio]'); await t.page.waitForTimeout(500); await t.page.click('[data-to=hall]'); await lamp('hall', 'changing your mind halfway');
    check('rooms: each has its own light', !bad.length, bad.join(', ') || 'four changes, and one taken back halfway');
    await clean('rooms', t); await t.browser.close();
  },
  async demo() { // after a lighter workout last week, so this one sets a new best
    await workout('demo on a computer', { search: '?still&as-real', init: () => { localStorage.setItem('fitform.past', JSON.stringify([{ at: Date.now() - 6e8, kind: 'workout', room: 'hall', reps: 5, rows: [{ name: 'Squat, set 1', count: '5 of 5', more: '60 kg.' }], sets: [{ ex: 'squat', reps: 5, kg: 60, kit: 'bar', marks: 'ggggg' }] }])); } }); await mistake('demo on a computer', {});
  },
  /** A set that ends before its first rep, because somebody stood still for too long. The rest screen says so, and doesn't show the set before. */
  async early() {
    const visit = async () => { const t = await open({ search: '?still&test' }); await t.ready(); await t.page.click('#to-demo'); return t; }, begun = t => t.until(() => ['ready', 'set'].includes(document.body.dataset.phase), null, 40000);
    const end = async t => { await t.page.evaluate(() => { document.getElementById('skip').click(); }); await t.until(() => document.body.dataset.view === 'rest', null, 4000).catch(() => {}); return t.page.evaluate(() => ({ view: document.body.dataset.view, says: document.getElementById('what').textContent, replay: document.getElementById('replay').checkVisibility(), he: fitform().act.kind })); };
    const a = await visit(); await begun(a); const first = await end(a); check('early: the first set ends without a rep, and the rest screen says so', isDeepStrictEqual(first, { view: 'rest', says: 'RestNo reps counted. Set 2 of 2 is next.', replay: false, he: 'perform' }), JSON.stringify(first)); await clean('early, first set', a); await a.browser.close();
    const b = await visit(); await begun(b); await b.until(() => heard.filter(e => e.type === 'rep').length > 1, null, 40000); const some = await end(b); check('early: a set with reps still shows them, and one again', some.view === 'rest' && /[1-9] reps? counted/.test(some.says) && some.replay && some.he === 'replay', JSON.stringify(some));
    await b.page.click('#skip'); await begun(b); const next = await end(b); check('early: the next one ends without a rep, and nothing is left of the set before', isDeepStrictEqual(next, { view: 'rest', says: 'RestNo reps counted. Curl is next.', replay: false, he: 'perform' }), JSON.stringify(next)); await clean('early, second set', b); await b.browser.close();
  },
  async phone() { await workout('demo on a phone', { context: small }); await mistake('demo on a phone', { context: small }); },
  async calm() { await workout('demo with reduced motion', { context: { ...big, reducedMotion: 'reduce' }, search: '' }, true); },
  async flat() {
    await workout('demo without 3D', { args: ['--disable-3d-apis'], quiet: /WebGL/ }, true, async t => check('demo without 3D: shows the camera picture instead', (await t.page.evaluate(() => document.body.dataset.flat)) === '' && await t.page.isVisible('#camera')) || await t.until(() => Number(document.getElementById('number').textContent) > 0) && check('demo without 3D: the count still shows', true));
  },
  async silent() {
    await workout('demo without sound files', { quiet: /mp3|voice/, before: p => p.route('**/voice.*/*.mp3', r => r.abort()) }, true, async t => {
      await t.until(() => heard.some(e => e.type === 'rep')); await t.page.waitForTimeout(300);
      check('demo without sound files: the words still show', (await t.text('words')).length > 2, await t.text('words'));
    });
  },

  async free() {
    for (const [name, context] of [['free mode on a computer', big], ['free mode on a phone', small]]) {
      const t = await open({ context, search: '?still&test&demo=free' }); await t.ready();
      await t.until(() => heard.some(e => e.type === 'maybe'));
      await t.until(() => heard.some(e => e.type === 'rep' && e.compared.range < 0.85)); check(`${name}: shows a short rep against your best`, /%/.test(await t.text('best-range')), await t.text('best-range')); check(`${name}: it stops guessing once it knows`, (await t.text('hint')) === '', await t.text('hint') || 'nothing left to say');
      await t.until(() => heard.filter(e => e.type === 'movement').length > 1);
      const [hands] = await Promise.all([t.page.evaluate(async () => { // where they are while they're over his head
        const s = fitform(), { left, bottom } = document.getElementById('to-see').getBoundingClientRect(), { top } = document.getElementById('swap').getBoundingClientRect(), seen = []; for (let i = 0; i < 80; i++) { const [l, r, head] = ['hand.L', 'hand.R', 'head'].map(n => { const q = s.now.at[n].clone().project(s.stage.camera); return { x: ((q.x + 1) / 2) * innerWidth, y: ((1 - q.y) / 2) * innerHeight }; }); if (Math.max(l.y, r.y) < head.y - 12) seen.push({ y: Math.max(l.y, r.y), both: [l, r] }); await new Promise(r => setTimeout(r, 50)); }
        const highest = Math.min(...seen.map(s => s.y)), up = seen.filter(s => s.y < highest + 12).flatMap(s => s.both); // and not just on their way there
        return { seen: up.length, most: Math.round(Math.max(...up.map(h => h.x))), hidden: up.filter(h => h.x > left - 8 && h.y > top - 8 && h.y < bottom + 8).length, left: Math.round(left) };
      }), t.page.waitForTimeout(5000)]);
      check(`${name}: both hands show at the top of a jumping jack`, hands.seen > 4 && !hands.hidden, `hidden ${hands.hidden} of ${hands.seen} times. They go to ${hands.most}, and the small picture starts at ${hands.left}`);
      const names = await t.page.evaluate(() => heard.filter(e => e.type === 'movement').map(e => e.set.name)), keys = (await t.said()).map(s => s.line);
      check(`${name}: names both movements`, names.join() === 'Squat,Jumping jack', names.join(', '));
      const lost = inOrder(keys, ['free.intro', 'free.got.3', 'free.name.squat', 'count.5', 'count.6', 'free.got.3', 'free.name.jack', 'count.7']);
      check(`${name}: says the right things in order`, !lost, lost ? `no ${lost} in ${keys.join(' ')}` : keys.join(' '));
      const said = await t.said(), cut = said.filter((s, i) => /got|name/.test(s.line) && said[i + 1]?.at - s.at < 900).map(s => s.line);
      check(`${name}: finishes introducing each movement`, !cut.length, cut.length ? `cut off: ${cut.join(' ')}` : 'none cut off');
      await t.shot(name.replaceAll(' ', '-')); // last, because drawing a picture freezes a machine without a graphics card
      await t.page.click('#end'); await t.page.waitForTimeout(900); const rows = await t.page.$$eval('#sets > li', l => l.map(x => x.textContent));
      check(`${name}: ends with both movements`, rows.length === 2 && /7 reps/.test(rows[0]), rows.join(' | '));
      const cols = await t.page.$$eval('#sets > [data-open] [role=radio]', l => l.map(c => c.getAttribute('aria-label'))); check(`${name}: compares every rep with your best one`, cols.length === 7 && cols.some(l => /your fullest one/.test(l)) && cols.some(l => /\d\d% as far/.test(l)), cols.join(' '));
      check(`${name}: any rep can be watched again`, await t.page.isVisible('#replay')); await t.shot(`${name.replaceAll(' ', '-')}-done`);
      const [stands, sits] = await t.page.evaluate(async () => { const at = async k => { fitform().scrub(k); await new Promise(r => setTimeout(r, 2500)); return fitform().levels.left; }; return [await at(0), await at(0.5)]; }); // how far the hips are above the knees
      check(`${name}: the film shows that rep, standing first and then down`, stands > 0.3 && sits < 0.25, `hips ${Math.round(stands * 100)} cm above the knees at the start, ${Math.round(sits * 100)} cm halfway`);
      await clean(name, t); await t.browser.close();
    }
  },

  async refused() {
    const t = await open({ args: ['--deny-permission-prompts'], quiet: /camera/i }); await t.ready();
    await t.page.click('#to-build'); await t.page.click('#next'); await t.page.click('#start'); await t.until(() => document.getElementById('alert').textContent.length > 10);
    check('no camera: says what to do, and stays on the builder', (await t.page.evaluate(() => document.body.dataset.view)) === 'build', await t.text('alert'));
    await clean('no camera', t); await t.browser.close();
  },

  /* The home page: one rep that follows the scroll, then the rest of the page. */
  // Words and picture, on an ordinary home connection.
  async homeSpeed() {
    for (const [name, context] of [['a computer', big], ['a phone', small]]) {
    const t = await open({ context, search: '', before: async (page, c) => { const s = await c.newCDPSession(page); await s.send('Network.enable'); await s.send('Network.emulateNetworkConditions', { offline: false, latency: 40, downloadThroughput: 10e6 / 8, uploadThroughput: 5e6 / 8 }); await page.addInitScript(() => { window.paints = []; new PerformanceObserver(l => { for (const e of l.getEntries()) paints.push([Math.round(e.startTime), e.element?.tagName ?? e.name, Math.round(e.size ?? 0)]); }).observe({ type: 'largest-contentful-paint', buffered: true });
      // The browser leaves pictures that fill the whole screen out of that list, so this one gets timed by name.
      new PerformanceObserver(l => { for (const e of l.getEntries()) paints.push([Math.round(e.renderTime || e.loadTime), 'IMG', 0]); }).observe({ type: 'element', buffered: true }); new MutationObserver(() => document.querySelector('#still img')?.setAttribute('elementtiming', 'still')).observe(document, { childList: true, subtree: true }); }); } });
    await t.page.waitForTimeout(1200); const { paints, fonts } = await t.page.evaluate(() => ({ paints, fonts: performance.getEntriesByType('resource').filter(r => /woff2/.test(r.name)).map(r => Math.round(r.responseEnd)) }));
    check(`home on ${name}: words and picture within a second`, paints.length > 0 && Math.max(...paints.map(p => p[0])) < 1000 && paints.some(p => p[1] === 'IMG') && Math.max(...fonts) < 1000, `${paints.map(p => `${p[1]} at ${p[0]} ms`).join(', ')}, letters at ${Math.max(...fonts)} ms`);
    await clean(`home on ${name} with an ordinary connection`, t); await t.browser.close();
    }
  },

  /** Somebody who scrolls straight away, while the stage and the other room are still being prepared. */
  async homeFirst() {
    const t = await open({ search: '?still', early: true, init: () => { window.longs = []; new PerformanceObserver(l => { for (const e of l.getEntries()) longs.push({ at: e.startTime, ms: e.duration }); }).observe({ type: 'longtask', buffered: true }); freeze.on = true; const G = WebGL2RenderingContext.prototype; for (const k of ['drawElements', 'drawArrays', 'drawElementsInstanced', 'drawArraysInstanced', 'clear']) G[k] = () => {}; /* the first of each kind takes over a second here, where the processor has to draw it */
      const { drawImage } = CanvasRenderingContext2D.prototype; let now = 0; window.most = 0; CanvasRenderingContext2D.prototype.drawImage = function (...a) { now += this.canvas.width * this.canvas.height / 1e6; most = Math.max(most, now); return drawImage.apply(this, a); }; (function f() { now = 0; requestAnimationFrame(f); })(); } }); await t.page.mouse.move(600, 400);
    for (let i = 0; i < 70; i++) { await t.page.mouse.wheel(0, i % 30 < 22 ? 120 : -240); await t.page.waitForTimeout(100); }
    // The gym isn't on this page, so it can wait until nobody scrolls. Whatever the page does then takes less than 50 ms at a time, painting included.
    const rest = await t.page.evaluate(() => performance.now()), gym = () => performance.getEntriesByType('resource').find(r => /gym\.glb/.test(r.name))?.startTime; await t.until(gym, null, 9000).catch(() => {}); const got = await t.page.evaluate(gym); check('home: the gym only gets ready once nobody scrolls', got > rest - 200, got ? `${Math.round(got - rest)} ms after the last turn of the wheel` : 'never'); await t.page.waitForTimeout(2500);
    const long = await t.page.evaluate(() => { const open = heard.find(e => e.type === 'open').at; return longs.filter(l => l.at > open + 100).map(l => `${Math.round(l.ms)} ms at ${((l.at - open) / 1000).toFixed(1)} s`); }); check('home: from then on the page never stands still for 50 ms, whatever is being prepared', !long.length, long.join(', ') || 'never'); // the very first picture doesn't count: without a graphics card, the browser reads it back into its memory
    const most = await t.page.evaluate(() => window.most); check('home: the sunlight for the gym is painted in small steps', most > 0 && most < 6, `at most ${most.toFixed(1)} million pixels between two pictures`);
    // Before the first words are there, nobody can scroll. Three shaders of three.js can't be prepared, which takes this long on a machine without a graphics card, once, while the stage loads.
    const { late, early } = await t.page.evaluate(() => { const first = performance.getEntriesByName('first-contentful-paint')[0].startTime, open = heard.find(e => e.type === 'open').at, most = l => l.sort((a, b) => b.ms - a.ms)[0] ?? { ms: 0, what: 'nothing' }; return { early: most(freeze.all.filter(s => s.at > first && s.at < open)), late: most(freeze.all.filter(s => s.at >= open)) }; }), say = s => `at most ${Math.round(s.ms)} ms (${s.what})`;
    check('home: nothing blocks for 50 ms if you scroll straight away', late.ms < 50, say(late)); check('home: and not while the stage loads either', early.ms > 0 && early.ms < 50, say(early));
    check('home: the stage opened in the meantime', await t.page.evaluate(() => heard.some(e => e.type === 'open'))); await clean('home first', t); await t.browser.close();
  },
  /** The words, for three speeds of scrolling. */
  async homeWords() {
    const t = await open({ search: '?still&test' }); await t.ready(); const long = await t.page.evaluate(() => { const r = document.getElementById('rep'); return r.offsetHeight - innerHeight; });
    const flick = async step => { await t.page.evaluate(() => scrollTo({ top: 0, behavior: 'instant' })); await t.until(() => home.at < 0.001); await t.page.mouse.move(300, 300); const seen = []; for (let y = 0; y < long; y += step) { await t.page.mouse.wheel(0, step); await t.page.waitForTimeout(400); seen.push(await beats(t)); } return seen; };
    const slow = await flick(120), run = i => slow.reduce(([now, best], b) => { const n = b[i] > 0.98 ? now + 1 : 0; return [n, Math.max(best, n)]; }, [0, 0])[1], runs = [0, 1, 2, 3, 4, 5].map(run);
    check('home: every beat stays long enough to read', runs.length === 6 && runs.every(n => n >= 5), `${runs.join(', ')} turns of the wheel at full strength`);
    const both = slow.filter(b => b.filter(o => o > 0.05).length > 1).length; check('home: one beat at a time', !both, `${both} moments with two`);
    for (const step of [240, 360]) { const seen = await flick(step), lost = [0, 1, 2, 3, 4, 5].filter(i => !seen.some(b => b[i] > 0.98)); check(`home: scrolling ${step} pixels at a time skips nothing`, !lost.length, lost.length ? `lost ${lost}` : 'all six'); }
    await clean('home words', t); await t.browser.close();
  },

  /** What the athlete does, what the lines show, and what the page costs while it scrolls. */
  async homeStory() {
    const t = await open({ search: '?still&test' }); await t.ready(); const mid = i => t.page.evaluate(i => (home.bands[i][0] + home.bands[i][1]) / 2, i), lines = () => t.page.evaluate(() => { const y = id => document.getElementById(id).getBoundingClientRect().top, base = document.querySelector('[data-beat="2"] .base').getBoundingClientRect().bottom; return { hip: y('hip'), knee: y('knee'), base, tone: document.querySelector('.levels').dataset.tone, sign: fitform().stage.places.hall.words, reps: document.getElementById('reps').textContent, lamps: fitform().stage.lamps.map(l => l.material.emissiveIntensity > 0) }; });
    await scrollTo(t, await mid(2)); await t.page.waitForTimeout(900); const high = await lines(); check('home: too high means the hip is over the knee, in red, and the words stand on that line', high.knee - high.hip > 40 && high.tone === 'red' && Math.abs(high.base - high.hip) < 4 && high.sign === 'Too high', JSON.stringify(high));
    await scrollTo(t, await mid(3)); await t.page.waitForTimeout(900); const low = await lines(); check('home: at the blue the hip is as low as the knee', low.hip - low.knee > -3 && low.tone === 'blue' && low.sign === 'Go to the blue', JSON.stringify(low));
    // Safari cuts whatever has a layer of its own at the box of the edge that hides it, however far outside that box the edge is drawn. So the box itself has to leave the letters room.
    const room = await t.page.evaluate(() => [...document.querySelectorAll('.mask')].flatMap(m => { const b = m.getBoundingClientRect(), css = getComputedStyle(m), em = parseFloat(css.fontSize); return [...m.querySelectorAll('.line')].map(l => { const r = l.getBoundingClientRect(); return { left: (r.left - b.left) / em, top: (r.top - b.top) / em, right: (b.right - r.right) / em, outside: /-\d/.test(css.clipPath) }; }); }));
    check('home: the edge that “Go to the blue” comes out of has room for its letters, in Safari too', room.length === 2 && room.every(r => r.left > 0.1 && r.top > 0.1 && r.right > 0.1 && !r.outside), JSON.stringify(room.map(r => Object.fromEntries(Object.entries(r).map(([k, v]) => [k, typeof v === 'number' ? Number(v.toFixed(2)) : v])))));
    await scrollTo(t, 0.69); const before = await lines(); await scrollTo(t, await mid(4)); const after = await lines(); check('home: it counts once he stands', before.reps === '0' && after.reps === '1', `${before.reps}, then ${after.reps}`);
    await scrollTo(t, await mid(5)); await t.page.waitForTimeout(300); const end = await lines(); check('home: three white lights at the end', end.lamps.every(Boolean) && end.sign === 'Good lift', JSON.stringify(end.lamps));
    await scrollTo(t, 0); check('home: it all runs backwards', (await beats(t))[0] === 1 && (await lines()).lamps.every(l => !l));
    // Something you can press is never hidden from the keyboard.
    await t.page.focus('[data-beat="5"] [data-go]'); await t.until(() => Number(getComputedStyle(document.querySelector('[data-beat="5"]')).opacity) > 0.98, null, 8000).catch(() => {}); check('home: the keyboard brings its own words along', (await beats(t))[5] > 0.98);
    // The cost: our own code, while the page scrolls from top to bottom. Drawing is left out, because there's no graphics card here.
    await t.page.evaluate(() => scrollTo({ top: 0, behavior: 'instant' })); await t.page.waitForTimeout(1500); await t.page.evaluate(() => { freeze.ours = 0; freeze.on = true; }); const all = await t.page.evaluate(() => document.documentElement.scrollHeight);
    for (let y = 0; y < all; y += 240) { await t.page.mouse.wheel(0, 240); await t.page.waitForTimeout(90); } const froze = await t.page.evaluate(() => { freeze.on = false; return freeze; });
    const caught = await t.page.evaluate(async () => { freeze.ours = 0; freeze.on = true; await new Promise(r => requestAnimationFrame(() => { const end = performance.now() + 80; while (performance.now() < end); r(); })); await new Promise(r => setTimeout(r, 400)); freeze.on = false; return freeze.ours; });
    check('home: nothing blocks for 50 ms while it scrolls', froze.ours < 50 && caught > 70, `at most ${Math.round(froze.ours)} ms${froze.what && ` (${froze.what})`}. A block of 80 ms on purpose shows up as ${Math.round(caught)}`); await clean('home story', t); await t.browser.close();
  },

  /** Words that move are put somewhere else, not painted again. Painting them took half of the time on this machine. */
  async homePaint() {
    const t = await open(); await t.ready(); await t.page.waitForTimeout(1500); await t.browser.startTracing(t.page, { categories: ['cc', 'devtools.timeline', 'toplevel'] });
    const ms = await t.page.evaluate(async () => { const r = document.getElementById('rep'), all = r.offsetTop + r.offsetHeight - innerHeight, t0 = performance.now(), long = 8000; for (let now = t0; now - t0 < long; now = performance.now()) { scrollTo({ top: ((now - t0) / long) * all, behavior: 'instant' }); await new Promise(r => requestAnimationFrame(r)); } return performance.now() - t0; });
    const { traceEvents } = JSON.parse((await t.browser.stopTracing()).toString()), paint = traceEvents.filter(e => e.name === 'RasterTask' && e.dur), took = paint.reduce((a, e) => a + (e.tdur ?? e.dur) / 1000, 0); check('home: hardly anything gets painted while the words move', paint.length > 0 && took < 0.2 * ms, `${Math.round(took)} ms of painting in ${Math.round(ms)} ms`); await t.browser.close();
  },

  /** How long everything takes to follow the scroll. Time only goes by in steps here, so it doesn't matter how fast this machine is. */
  async homeFollow() {
    const browser = await launch(), start = async more => { const a = await app(browser, url.slice(0, -1), { context: big, search: '&still', ...more }); await a.freeze(); await a.page.evaluate(() => { const { stage } = fitform(), { draw } = stage; window.drawn = 0; stage.draw = (...x) => { drawn++; return draw(...x); }; }); return a; }, a = await start();
    const go = (p, of = 'rep', a_ = a) => a_.page.evaluate(([p, of]) => { const r = document.getElementById(of); scrollTo({ top: r.offsetTop + p * (r.offsetHeight - innerHeight), behavior: 'instant' }); }, [p, of]), pass = async (n, ms = 1000 / 60, a_ = a) => { for (let i = 0; i < n; i++) await a_.step(ms); };
    const now = () => a.page.evaluate(() => { const s = fitform(), { levels, stage } = s; return { words: home.at + home.into, body: levels.left, camera: stage.heading }; }), follows = async (name, from, to) => {
      await from(); await pass(150); const begin = await now(), film = []; await to(); for (let i = 0; i < 60; i++) { await pass(1); film.push(await now()); } const end = film.at(-1), moved = Object.keys(end).filter(k => Math.abs(end[k] - begin[k]) > { words: 0.01, body: 0.05, camera: 3 }[k]);
      const late = moved.map(k => [k, Math.round((film.findIndex(f => Math.abs(f[k] - end[k]) <= 0.1 * Math.abs(begin[k] - end[k])) + 1) * 1000 / 60)]); check(`follow: ${name}, everything is there after 0.12 s`, late.length > 1 && late.every(([, ms]) => ms <= 120), late.map(([k, ms]) => `${k} ${ms} ms`).join(', '));
    };
    await follows('when the view swings round and he goes down', () => go(0.24), () => go(0.4)); await follows('down to the bottom', () => go(0.45), () => go(0.6)); await follows('standing up again', () => go(0.63), () => go(0.77)); await follows('over to the squat lab', () => go(1), () => go(0.2, 'whatif'));
    // On a screen with 120 pictures a second, each of them counts while the page moves. The rest of the time every other one will do, and so it does on a tablet.
    const count = async (n, by, a_ = a) => { await a_.page.evaluate(() => { window.drawn = 0; }); for (let i = 0; i < n; i++) { if (by) await a_.page.evaluate(by => scrollBy({ top: by, behavior: 'instant' }), by); await pass(1, 1000 / 120, a_); } return a_.page.evaluate(() => window.drawn); };
    await go(0.3); await pass(120, 1000 / 120); const rest = await count(60, 0), moving = await count(60, 14); await pass(60, 1000 / 120); const after = await count(60, 0); check('follow: on a fast screen it draws every picture while the page moves, and half of them when it rests', rest === 30 && moving >= 59 && after === 30, `${rest}, ${moving}, then ${after} of 60`);
    await a.page.evaluate(() => { const r = document.getElementById('whatif'); scrollTo({ top: r.offsetTop + r.offsetHeight + 200, behavior: 'instant' }); }); await pass(60, 1000 / 120); const below = await a.page.evaluate(async () => { let n = 0; const { frame } = home; home.frame = dt => { n++; return frame.call(home, dt); }; for (let i = 0; i < 60; i++) { scrollBy({ top: 2, behavior: 'instant' }); await step(1000 / 120); } delete home.frame; return [n, home.scene]; }); check('follow: further down, where nothing follows the scroll, it stays at 60 a second', below[0] === 30 && !below[1], JSON.stringify(below));
    const b = await start({ high: false, context: { viewport: { width: 1180, height: 820 }, isMobile: true, hasTouch: true } }); await go(0.3, 'rep', b); await pass(120, 1000 / 120, b); const tablet = await count(60, 14, b); check('follow: a tablet stays at 60 a second', tablet >= 29 && tablet <= 31, `${tablet} of 60`); await browser.close();
  },

  /** A phone has less to do: fewer pixels and a simpler body from the start, and half as many pictures while a finger scrolls. What it can do is remembered for the next visit. */
  async homePhone() {
    const context = { ...small, deviceScaleFactor: 3 }, size = 390 * 844, visit = async (pixels, on = context) => { const t = await open({ context: on, search: '?still&test', init: `(() => { const G = WebGL2RenderingContext.prototype; for (const k of ['drawElements', 'drawArrays', 'drawElementsInstanced', 'drawArraysInstanced', 'clear']) G[k] = () => {}; ${pixels ? `localStorage.setItem('fitform.pixels', '${pixels}');` : ''} })()` }); await t.ready(); return t; };
    const t = await visit(), first = await t.page.evaluate(() => { const { stage, hero } = fitform(); return { pixels: stage.pixels, triangles: hero.mesh.geometry.index.count / 3 }; });
    check('phone: it starts with half of the pixels it can have', first.pixels / size <= 2.27 && first.pixels / size > 2, `${(first.pixels / 1e6).toFixed(2)} million`); check('phone: his body has a quarter of the triangles', first.triangles < 8000, `${first.triangles}`);
    await t.until(() => Number(localStorage.getItem('fitform.pixels')) > 0, null, 20000).catch(() => {}); const learned = await t.page.evaluate(() => Number(localStorage.getItem('fitform.pixels'))); check('phone: when that went well for five seconds, it’s remembered', learned > 0 && learned >= first.pixels * 0.99, `${(learned / 1e6).toFixed(2)} million`); await clean('home on a phone', t); await t.browser.close();
    const next = await visit(1.1e6), again = await next.page.evaluate(() => fitform().stage.pixels); check('phone: the next visit starts with that', Math.abs(again / 1.1e6 - 1) < 0.02, `${(again / 1e6).toFixed(2)} million, and 1.10 were remembered`); await next.browser.close();
    const shape = (t, film) => t.page.evaluate(film => { const s = fitform(); if (film) s.stage.film(film); s.tick(1 / 60); const n = s.hero.mesh.geometry.index.count / 3; if (film) { s.stage.film(null); s.tick(1 / 60); } return [n, s.hero.mesh.geometry.index.count / 3, s.stage.pixels]; }, film), video = await visit(), shared = await shape(video, { x: 1080, y: 1920 }); await video.browser.close(); check('phone: in a video to share he’s as round as on a computer, and back on the page he isn’t', shared[0] === 30080 && shared[1] === 7520, shared.slice(0, 2).join(', then '));
    const tablet = await visit(0, { viewport: { width: 820, height: 1180 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 }), there = await shape(tablet); await tablet.browser.close(); check('phone: a tablet keeps the round body, because he’s bigger there', there[0] === 30080 && Math.abs(there[2] / 2e6 - 1) < 0.02, `${there[0]} triangles, ${(there[2] / 1e6).toFixed(2)} million pixels`);
    const browser = await launch(), a = await app(browser, url.slice(0, -1), { context: small, search: '&still', high: false }); await a.freeze(); await a.page.evaluate(() => { const { stage } = fitform(), { draw } = stage; window.drawn = 0; stage.draw = (...x) => { drawn++; return draw(...x); }; });
    const count = by => a.page.evaluate(async by => { window.drawn = 0; for (let i = 0; i < 60; i++) { if (by) { const scrolled = new Promise(r => { addEventListener('scroll', r, { once: true }); }); scrollBy({ top: by, behavior: 'instant' }); await scrolled; } await step(1000 / 60); } return window.drawn; }, by);
    await count(0); const rest = await count(0), finger = await count(4); await count(0); const after = await count(0); check('phone: half as many pictures while a finger scrolls, and all of them again when it lifts', rest === 60 && finger <= 31 && finger >= 29 && after === 60, `${rest}, ${finger}, then ${after} a second`); await browser.close();
  },

  /** The double keeps up with whoever he copies: measured in the free demo, whose drawn person squats from 6.5 seconds on. */
  async demoFollow() {
    const browser = await launch(), a = await app(browser, url.slice(0, -1), { context: big, search: '&still&demo=free' }); await a.until(() => fitform()?.act.kind === 'mirror'); await a.freeze();
    await a.page.evaluate(() => { const { stage, act: { mirror } } = fitform(), { draw } = stage, { update } = mirror; window.fed = 0; window.age = 0; mirror.update = f => { fed = performance.now(); return update.call(mirror, f); }; stage.draw = (...x) => { age = performance.now() - fed; return draw(...x); }; }); for (let i = 0; i < 210; i++) await a.step(1000 / 30);
    const film = []; for (let i = 0; i < 270; i++) { await a.step(1000 / 60); film.push(await a.page.evaluate(() => { const s = fitform(), p = s.now.at, w = s.act.mirror.frame.world, bend = (a, b, c) => { const u = [a.x - b.x, a.y - b.y, a.z - b.z], v = [c.x - b.x, c.y - b.y, c.z - b.z], d = u.reduce((s, x, i) => s + x * v[i], 0); return Math.acos(d / Math.hypot(...u) / Math.hypot(...v)) * 180 / Math.PI; }; return { t: performance.now(), age, seen: fed, his: bend(p['thigh.R'], p['shin.R'], p['foot.R']), yours: bend(w[23], w[25], w[27]) }; })); } await browser.close();
    const seen = film.filter((f, i) => !i || f.seen !== film[i - 1].seen), yours = t => { const i = seen.findIndex(f => f.seen >= t); if (i < 1) return null; const [a, b] = [seen[i - 1], seen[i]]; return a.yours + (b.yours - a.yours) * (t - a.seen) / (b.seen - a.seen); };
    let best = Infinity, late = 0; for (let ms = 0; ms < 200; ms++) { const off = film.map(f => [f.his, yours(f.t - ms)]).filter(x => x[1] !== null).map(([a, b]) => a - b), mean = off.reduce((a, x) => a + x, 0) / off.length, left = off.reduce((a, x) => a + (x - mean) ** 2, 0) / off.length; if (left < best) { best = left; late = ms; } }
    const sum = l => l.reduce((a, x) => a + Math.abs(x), 0), uneven = l => { const v = l.slice(1).map((x, i) => x - l[i]); return 100 * sum(v.slice(1).map((x, i) => x - v[i])) / sum(v); }, of = uneven(film.map(f => f.his)), own = uneven(film.map(f => yours(f.t - late)).filter(x => x !== null)), range = Math.max(...film.map(f => f.yours)) - Math.min(...film.map(f => f.yours));
    check('demo: the double is at most 0.05 s behind the drawn person', range > 60 && late <= 50, `${late} ms over ${Math.round(range)} degrees`); check('demo: he moves as evenly as the person does', of - own < 1, `${of.toFixed(1)}% against ${own.toFixed(1)}%`); const oldest = Math.max(...film.map(f => f.age)); check('demo: every picture shows where the person is right then', oldest < 1, `up to ${oldest.toFixed(1)} ms old`);
  },

  /** The squat lab: the athlete does what the sliders say, and the lines, numbers and words go along. */
  async homeLab() {
    const t = await open({ search: '?still&test' }), bar = async on => { await t.page.evaluate(on => { freeze.on = on; if (on) freeze.ours = 0; }, on); return t.page.evaluate(() => freeze); }; await t.ready();
    const to = async (k = 0.2) => { await t.page.evaluate(k => { const r = document.getElementById('whatif'); scrollTo({ top: r.offsetTop + k * (r.offsetHeight - innerHeight), behavior: 'instant' }); }, k); await t.page.waitForTimeout(1500); };
    const now = () => t.page.evaluate(() => { const s = fitform(), p = s.now.at, mid = k => p[`${k}.L`].clone().add(p[`${k}.R`]).multiplyScalar(0.5), text = id => document.getElementById(id).textContent, near = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), on = v => { const q = v.clone().project(s.stage.camera); return [(q.x + 1) / 2 * innerWidth, (1 - q.y) / 2 * innerHeight]; }, svg = document.getElementById('whatif-lines').getBoundingClientRect(), dot = [...document.querySelectorAll('#whatif-lines .joint')].map(c => [Number(c.getAttribute('cx')) + svg.left, Number(c.getAttribute('cy')) + svg.top]), fall = document.querySelector('#whatif-lines .fall').getAttribute('d')?.match(/[\d.-]+/g)?.map(Number) ?? [];
      return { scene: home.scene, turn: s.stage.heading, title: text('whatif-title'), says: text('whatif-says'), kg: s.weight.size, up: (mid('thigh').y - mid('shin').y) * 100, knees: (mid('shin').z - mid('foot').z) * 100, feet: Math.abs(p['foot.L'].x - p['foot.R'].x) * 100, off: dot.length === 3 ? Math.max(near(dot[1], on(p['thigh.R'])), near(dot[2], on(p['shin.R']))) : 999, leans: Math.abs(fall[0] - fall[2]),
        load: Object.fromEntries([...document.querySelectorAll('#whatif-loads [data-joint]')].map(r => [r.dataset.joint, Number(r.querySelector('b').textContent)])), by: [...document.querySelectorAll('#whatif-loads .by')].map(e => e.textContent), lamps: s.stage.lamps.filter(l => l.material.emissiveIntensity > 0).length, clear: Number(getComputedStyle(document.querySelector('.drawing')).opacity) }; });
    const press = async name => { await t.page.click(`#whatif-tries button:text-is("${name}")`); await t.page.waitForTimeout(1300); return now(); }, slide = async (name, key, times) => { await t.page.focus(`#whatif-knobs input[aria-label="${name}"]`); for (let i = 0; i < times; i++) await t.page.keyboard.press(key); await t.page.waitForTimeout(1300); return now(); };
    // On the way there the last words make room, so they never slide over the logo, and nobody can press what they can't see.
    await scrollTo(t, 1); await t.page.waitForTimeout(700); const last = () => t.page.evaluate(() => { const b = document.querySelector('.beat[data-beat="5"]'); return [Number(getComputedStyle(b).opacity), getComputedStyle(b.querySelector('.go')).pointerEvents]; }), before = await last(); await t.page.evaluate(() => scrollBy({ top: 0.45 * innerHeight, behavior: 'instant' })); await t.page.waitForTimeout(700); const after = await last();
    check('lab: on the way there, the last words leave before they reach the logo', before[0] === 1 && before[1] === 'auto' && after[0] < 0.02 && after[1] === 'none', JSON.stringify([before, after]));
    await to(); const start = await now(), say = s => JSON.stringify({ ...s, turn: Math.round(s.turn), up: Math.round(s.up), knees: Math.round(s.knees), feet: Math.round(s.feet), off: Number(s.off.toFixed(1)) });
    check('lab: after the rep the athlete squats there, from the side, with the lights off', start.scene === 'lab' && Math.abs(start.turn + 90) < 3 && Math.abs(start.up) < 2 && start.kg === 100 && !start.lamps && start.clear === 1, say(start));
    check('lab: the lines meet the joints, and the weight falls straight down', start.off < 4 && start.leans < 3, `${start.off.toFixed(1)} px off, ${start.leans.toFixed(1)} px out of line`);
    const held = await press('Hold the knees back'); check('lab: holding the knees back takes load off them and puts it on hips and back', held.title === 'What if you held your knees back?' && held.load.knee < start.load.knee && held.load.hip > start.load.hip && held.load.back > start.load.back && held.knees < start.knees - 3 && /^Your knees work \d+% less, your hips \d+% more and your lower back \d+% more\.$/.test(held.says) && held.by.filter(Boolean).length === 3 && held.off < 4, say(held));
    const wide = await press('Stand wider'); check('lab: standing wider moves the feet, and says that studies disagree', wide.title === 'What if you stood wider?' && wide.feet > start.feet + 10 && Math.abs(wide.knees - held.knees) > 2 && /Studies disagree/.test(wide.says) && wide.off < 4, say(wide));
    const more = await press('Add 20 kg'); check('lab: 20 kg more is on the bar, and on every joint', more.title === 'What if you added 20 kg?' && more.kg === 120 && ['knee', 'hip', 'back'].every(k => more.load[k] > start.load[k]), say(more));
    const again = await press('Start again'); check('lab: Start again takes it all back', again.kg === 100 && JSON.stringify(again.load) === JSON.stringify(start.load) && Math.abs(again.up - start.up) < 1 && await t.page.isDisabled('#whatif-tries button:text-is("Start again")'), say(again));
    const deep = await slide('Depth', 'ArrowRight', 10); check('lab: the arrow keys take him 10 cm deeper', deep.title === 'What if you went deeper?' && Math.abs(deep.up - start.up + 10) < 2.5, say(deep)); const both = await slide('Weight', 'ArrowLeft', 4); check('lab: two changes at once', both.title === 'What if you did both?' && both.kg === 80, say(both));
    await slide('Depth', 'End', 1); await slide('Knees forward', 'Home', 1); const falls = await slide('Weight', 'Home', 1); check('lab: it knows when you would fall over backwards', /^You’d fall backwards here/.test(falls.says) && falls.by.every(b => !b), say(falls)); await t.shot('lab-falls');
    await t.page.evaluate(() => document.activeElement.blur()); await press('Start again');
    // The cost of dragging, without the drawing.
    await bar(true); const box = await t.page.locator('#whatif-knobs input').first().boundingBox(); await t.page.mouse.move(box.x + 20, box.y + box.height / 2); await t.page.mouse.down(); for (let i = 0; i <= 40; i++) { await t.page.mouse.move(box.x + 20 + ((box.width - 40) * i) / 40, box.y + box.height / 2); await t.page.waitForTimeout(16); } await t.page.mouse.up(); const cost = await bar(false); check('lab: dragging never blocks for 50 ms', cost.ours < 50, `at most ${Math.round(cost.ours)} ms`); await press('Start again');
    // Every window this version is for.
    const bad = [], poor = []; for (const [width, height] of [[1080, 600], [1280, 680], [1366, 625], [1440, 900], [1920, 1080], [2560, 1300]]) {
      await t.page.setViewportSize({ width, height }); await t.page.waitForTimeout(400); await to(); await press('Hold the knees back'); for (const c of await clash(t, '.whatif')) bad.push(`${width} by ${height}: ${c}`);
      const { left, right, top, bottom } = await reach(t), [words, rows] = await t.page.evaluate(() => [document.querySelector('.ask-it').getBoundingClientRect().left / innerWidth, document.getElementById('whatif-loads').getBoundingClientRect().right / innerWidth]); if (right > words || left < rows || top < 0.02 || bottom > 1) bad.push(`${width} by ${height}: the athlete is from ${left.toFixed(2)} to ${right.toFixed(2)}, the words at ${rows.toFixed(2)} and ${words.toFixed(2)}, ${top.toFixed(2)} to ${bottom.toFixed(2)} down`);
      if (width !== 2560) for (const [text, ratio] of await legible(t, '.bench')) if (ratio < 3.5) poor.push(`${width}: "${text}" ${ratio.toFixed(1)}`); await t.shot(`lab-${width}`);
    }
    check('lab: nothing runs into anything, at six window sizes', !bad.length, bad.join('; ') || 'all clear'); check('lab: words stand out from the worst pixel behind them, 3.5 to 1', !poor.length, poor.join('; ') || 'all of them');
    await t.page.setViewportSize(big.viewport); await t.page.waitForTimeout(300); await to(0.2); await press('Add 20 kg'); await scrollTo(t, 0.4); await t.page.waitForTimeout(900); const back = await now(); check('lab: scrolling back up, the rep is as it was', back.scene === 'rep' && back.kg === 100 && back.up > 10 && back.clear === 0, say(back));
    // The keyboard's Home key and the links jump past everything in between.
    await to(); await t.page.evaluate(() => document.getElementById('lineup').scrollIntoView({ behavior: 'instant' })); await t.page.waitForTimeout(700); const past = await t.page.evaluate(() => home.scene); await scrollTo(t, 0); await t.page.waitForTimeout(900); const top = await now(); check('lab: jumping from further down to the top, the athlete stands there again', past === null && top.scene === 'rep' && top.up > 25, JSON.stringify([past, top.scene, Math.round(top.up)]));
    await clean('lab', t); await t.browser.close();
    // Your own last squat, from the workouts kept on this device.
    const own = await open({ search: '?still&test', init: () => localStorage.setItem('fitform.past', JSON.stringify([{ at: 1750000000000, kind: 'workout', room: 'hall', reps: 5, rows: [{ name: 'Squat, set 1', count: '5 of 5', more: '60 kg' }], sets: [{ ex: 'squat', reps: 5, kg: 60, kit: 'bar', low: [82, 28, 0.52] }] }])) }); await own.ready();
    await own.page.evaluate(() => { const r = document.getElementById('whatif'); scrollTo({ top: r.offsetTop + 0.2 * (r.offsetHeight - innerHeight), behavior: 'instant' }); }); await own.page.waitForTimeout(1800); const mine = () => own.page.evaluate(() => { const p = fitform().now.at, mid = k => p[`${k}.L`].clone().add(p[`${k}.R`]).multiplyScalar(0.5); return { says: document.getElementById('whatif-says').textContent, up: Math.round((mid('thigh').y - mid('shin').y) * 100), feet: Math.round(Math.abs(p['foot.L'].x - p['foot.R'].x) * 100), kg: fitform().weight.size, knobs: [...document.querySelectorAll('#whatif-knobs output')].map(o => o.textContent) }; });
    const yours = await mine(); check('lab: it starts from your last squat', /^This is your last squat: hips \d+ cm above the knees, 60 kg on the bar\.$/.test(yours.says) && yours.kg === 60 && Math.abs(yours.feet - 52) < 3 && Math.abs(yours.up - Number(yours.says.match(/\d+/)[0])) < 3, JSON.stringify(yours));
    await own.page.click('#whatif-tries button:text-is("Use a standard squat")'); await own.page.waitForTimeout(1500); const usual = await mine(); await own.page.click('#whatif-tries button:text-is("Use your last squat")'); await own.page.waitForTimeout(1500); const again2 = await mine(); check('lab: a standard squat instead, and back', usual.kg === 100 && Math.abs(usual.up) < 3 && /^We start with/.test(usual.says) && again2.says === yours.says && again2.kg === 60, JSON.stringify([usual, again2]));
    for (const [width, height] of [[1080, 600], [1366, 625]]) { await own.page.setViewportSize({ width, height }); await own.page.waitForTimeout(500); await own.page.evaluate(() => { const r = document.getElementById('whatif'); scrollTo({ top: r.offsetTop + 0.2 * (r.offsetHeight - innerHeight), behavior: 'instant' }); }); await own.page.waitForTimeout(1200); await own.page.click('#whatif-tries button:text-is("Hold the knees back")'); await own.page.waitForTimeout(900); const all = await clash(own, '.whatif'); check(`lab: with your own squat it all fits in ${width} by ${height}`, !all.length, all.join('; ') || 'all clear'); await own.shot(`lab-own-${width}`); }
    await clean('lab, your squat', own); await own.browser.close();
    // Drawn, where the page keeps still.
    for (const [name, context, args] of [['a phone', small], ['a small phone', { ...small, viewport: { width: 360, height: 640 } }], ['a tablet', { viewport: { width: 768, height: 1024 }, hasTouch: true }], ['less motion', { ...big, reducedMotion: 'reduce' }], ['a computer without 3D', big, ['--disable-3d-apis']], ['a small window', { viewport: { width: 820, height: 600 } }]]) {
      const f = await open({ context, args, search: '?still&test', quiet: /WebGL/ }); await f.ready(); await f.page.evaluate(() => document.getElementById('whatif').scrollIntoView({ behavior: 'instant' })); await f.page.waitForTimeout(500);
      const at = () => f.page.evaluate(() => ({ drawn: document.querySelector('#whatif-lines .figure').getAttribute('d')?.length ?? 0, knee: document.querySelectorAll('#whatif-lines .joint')[2].getAttribute('cx'), load: document.querySelector('[data-joint=knee] b').textContent, title: document.getElementById('whatif-title').textContent, wide: document.documentElement.scrollWidth - document.documentElement.clientWidth, tall: Math.round(document.getElementById('whatif-knobs').getBoundingClientRect().bottom - document.getElementById('whatif-lines').getBoundingClientRect().top + document.querySelector('.top').offsetHeight), small: [...document.querySelectorAll('.whatif :is(button, input)')].filter(e => e.checkVisibility() && e.offsetHeight < 43.5).length }));
      const was = await at(); await f.page.click('#whatif-tries button:text-is("Hold the knees back")'); await f.page.waitForTimeout(900); const is = await at(), room = context.viewport.height;
      check(`lab on ${name}: it's drawn, and moves`, was.drawn > 400 && Math.abs(is.knee - was.knee) > 3 && Number(is.load) < Number(was.load) && /held your knees back/.test(is.title), JSON.stringify(is)); check(`lab on ${name}: fits, and is big enough to press`, !is.wide && !is.small && (context.viewport.width > 700 || is.tall <= room), `${is.wide} px too wide, ${is.small} too small, header, drawing and sliders take ${is.tall} of ${room} px`);
      const said = await clash(f, '.whatif').then(l => l.filter(x => !/out of the window|out of reach|is under|^(FitForm|GitHub|#to-free) runs into/.test(x))); check(`lab on ${name}: nothing runs into anything`, !said.length, said.join('; ') || 'all clear'); await f.page.evaluate(() => { scrollBy({ top: document.getElementById('whatif-lines').getBoundingClientRect().top - document.querySelector('.top').offsetHeight, behavior: 'instant' }); }); await f.shot(`lab-${name.replaceAll(' ', '-')}`); await clean(`lab on ${name}`, f); await f.browser.close();
    }
  },

  /** Every way on from the home page, and back to where you were. */
  async homeWays() {
    const t = await open(); await t.ready(); const view = () => t.page.evaluate(() => document.body.dataset.view), back = async () => { await t.page.goBack(); await t.until(() => document.body.dataset.view === 'hello'); };
    const all = await t.page.$$eval('[data-go]', l => l.map((b, i) => (b.dataset.i = i, [i, b.dataset.go, b.closest('[hidden]') !== null]))), bad = [];
    for (const [i, to, hidden] of all) { if (hidden || to === 'free') continue; await t.page.evaluate(i => document.querySelector(`[data-i="${i}"]`).click(), i); await t.page.waitForTimeout(120); const now = await view(), [room, ex] = to.split(' '), got = await t.page.evaluate(() => [document.body.dataset.room, document.getElementById('build-title').textContent]);
      if (ex ? now !== 'build' || got[0] !== room : now !== { build: 'pick', demo: 'live', see: 'live', past: 'past' }[to]) bad.push(`${to} went to ${now} in the ${got[0]}`); await back(); }
    check('home: every button goes where it says', all.length > 16 && !bad.length, bad.join(', ') || `${all.length} buttons`);
    await t.page.click('#path [data-go=see]'); await t.until(() => document.body.hasAttribute('data-see'), null, 10000).catch(() => {}); check('home: what happens to one picture can be watched in the demo', await t.page.locator('#see').isVisible() && (await view()) === 'live'); await back();
    const dead = await t.page.$$eval('.home a, .foot a, .top a', l => l.filter(a => !/^https:\/\//.test(a.getAttribute('href')) && !a.matches('.brand')).map(a => a.outerHTML)); check('home: every link leads somewhere', !dead.length, dead.join(' ') || 'all links');
    await t.page.evaluate(() => document.getElementById('lineup').scrollIntoView({ behavior: 'instant' })); await t.page.waitForTimeout(200); const was = await t.page.evaluate(() => scrollY); await t.page.evaluate(() => document.querySelector('[data-go="hall deadlift"]').click()); await t.until(() => document.body.dataset.view === 'build'); check('home: picking an exercise opens its settings', /Deadlift/.test(await t.text('build-title')));
    await back(); await t.page.waitForTimeout(150); const now = await t.page.evaluate(() => scrollY); check('home: Back returns to where you were', was > 1000 && Math.abs(now - was) < 4, `${Math.round(was)}, then ${Math.round(now)}`);
    await t.page.evaluate(() => document.querySelector('[data-go="hall deadlift"]').click()); await t.page.click('#home'); await t.until(() => document.body.dataset.view === 'hello'); await t.page.waitForTimeout(150); check('home: Home returns to the top', (await t.page.evaluate(() => scrollY)) === 0);
    await t.page.evaluate(() => document.getElementById('results').scrollIntoView({ behavior: 'instant' })); await t.page.waitForTimeout(200); const left = await t.page.evaluate(() => scrollY); await t.page.reload(); await t.ready(); await t.page.waitForTimeout(150); const there = await t.page.evaluate(() => scrollY); check('home: a reload keeps your place', left > 1000 && Math.abs(there - left) < 4, `${Math.round(left)}, then ${Math.round(there)}`);
    await clean('home ways', t); await t.browser.close();
  },

  /** The still version: small screens, less motion, no 3D. */
  async homeStill() {
    const t = await open(), wide = () => t.page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth), scrolls = () => t.page.evaluate(() => document.documentElement.dataset.scrolls !== undefined), clear = () => t.page.$$eval('.beat', l => l.every(b => getComputedStyle(b).opacity === '1' && b.checkVisibility())); await t.ready();
    check('home: a computer gets the scrolled version', await scrolls()); const over = [];
    const turns = on => t.until(on => (document.documentElement.dataset.scrolls !== undefined) === on, on, 1500).then(() => t.page.waitForTimeout(100)).catch(() => {});
    await t.page.emulateMedia({ reducedMotion: 'reduce' }); await turns(false); check('home: asking for less motion changes it at once', !(await scrolls()) && await clear()); await t.page.emulateMedia({ reducedMotion: 'no-preference' }); await turns(true); check('home: and back', await scrolls());
    for (const [width, height] of [[375, 812], [375, 667], [768, 1024], [1280, 800], [1920, 1080]]) { await t.page.setViewportSize({ width, height }); await t.page.waitForTimeout(250); if (await wide() > 0) over.push(`${width}: ${await wide()} px`); const rows = await t.page.$$eval('.scores .lights', l => l.slice(0, 4).map(x => [...x.querySelectorAll('i')].map(i => i.offsetTop)).filter(y => Math.max(...y) > Math.min(...y) + 2).length); if (rows) over.push(`${width}: ${rows} rows of lights break`); if (width < 1000 && (await scrolls() || !(await clear()))) over.push(`${width}: not the still version`); }
    check('home: nothing sticks out sideways, lights stay in their row, and small screens get the still version', !over.length, over.join(', ') || '375, 768, 1280 and 1920 wide'); await clean('home still', t); await t.browser.close();
    const f = await open({ args: ['--disable-3d-apis'], quiet: /WebGL/ }); await f.ready(); check('home: without 3D you get the pictures', (await f.page.evaluate(() => document.documentElement.dataset.scrolls)) === undefined && await f.page.$$eval('.beat', l => l.every(b => b.checkVisibility({ opacityProperty: true }))) && await f.page.isVisible('#still img')); await f.page.click('#to-build'); check('home: and it still leads on', (await f.page.evaluate(() => document.body.dataset.view)) === 'pick'); await clean('home without 3D', f); await f.browser.close();
  },

  /** No window is too narrow for the home page, with a finger or with a mouse. */
  async homeWide() {
    await Promise.all([true, false].map(async hasTouch => {
      const t = await open({ context: { viewport: { width: 1024, height: 768 }, hasTouch, reducedMotion: 'reduce' }, search: '?still' }), bad = [], widths = [320, 360, 430, 600, 680, 768, 834, 912, 1024, 1080, 1133, 1180, 1366]; await t.page.waitForTimeout(800);
      for (const width of widths) {
        await t.page.setViewportSize({ width, height: 800 }); await t.page.waitForTimeout(250);
        const out = await t.page.evaluate(() => { const said = [], over = document.documentElement.scrollWidth - innerWidth; if (over > 0) said.push(`the page is ${over} px too wide`); for (const e of document.querySelectorAll('.home *, .foot *')) { if (!e.checkVisibility() || e.closest('.unseen, .skip') || ![...e.childNodes].some(n => n.nodeType === 3 && n.data.trim())) continue; const g = document.createRange(); g.selectNodeContents(e); const r = g.getBoundingClientRect(); if (r.width > 1 && (r.left < 0 || r.right > innerWidth)) said.push(`“${e.textContent.trim().slice(0, 20)}” runs out by ${Math.round(Math.max(-r.left, r.right - innerWidth))} px`); } return said; });
        if (out.length) bad.push(`${width}: ${out.slice(0, 3).join(', ')}`);
      }
      check(`home: nothing sticks out at the side, with a ${hasTouch ? 'finger' : 'mouse'}`, !bad.length, bad.join('; ') || `${widths.length} widths`); await t.browser.close();
    }));
  },

  /** Compares the words with the brightest thing behind them, in the middle of every beat and halfway to its edges. */
  async homeRead() {
    const t = await open({ search: '?still&test' }); await t.ready(); const poor = [];
    for (let i = 0; i < 6; i++) for (const at of [0.35, 0.5, 0.8]) { await scrollTo(t, await t.page.evaluate(([i, at]) => home.bands[i][0] + (home.bands[i][1] - home.bands[i][0]) * at, [i, at])); await t.page.waitForTimeout(600); for (const [text, ratio] of await legible(t, `[data-beat="${i}"], #cue`)) if (ratio < 3.5) poor.push(`beat ${i + 1} at ${at}: "${text}" ${ratio.toFixed(1)}`); }
    check('home: words stand out from the worst pixel behind them, 3.5 to 1', !poor.length, poor.join('; ') || 'all six beats'); await clean('home words over the arena', t); await t.browser.close();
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
    const low = await t.page.evaluate(() => [JSON.parse(localStorage.getItem('fitform.past'))[0].sets[0].low, document.getElementById('whatif-says').textContent]); check('ways: how you squatted is kept too, and the squat lab starts from it', low[0]?.length === 3 && Math.abs(low[0][0] - 60) < 5 && Math.abs(low[0][1] - 38) < 5 && Math.abs(low[0][2] - 0.33) < 0.06 && /^This is your last squat: hips (19|2[0-4]) cm above the knees, 100 kg on the bar\.$/.test(low[1]), JSON.stringify(low)); // the demo's lifter leans his thighs 60 degrees and his shins 38
    await t.page.click('#to-past'); const rows = await t.page.$$eval('#day > li', l => l.map(x => x.textContent)); check('ways: past workouts lists it', rows.length === 1 && /Today/.test(rows[0]) && /Squat100 kg, \d reps?/.test(rows[0]) && (await t.page.$$('#days button')).length === 1, rows.join(' | '));
    await t.page.click('#day button:has-text("Delete")'); const gone = await t.page.isVisible('#none'); await t.page.click('#alert button'); check('ways: a deleted workout can come back', gone && (await t.page.$$('#day > li')).length === 1);
    await t.page.reload(); await t.ready(); check('ways: it is still there after a reload', await t.page.isVisible('#repeat') && (await view()) === 'hello');
    await t.page.click('#to-past'); await t.page.click('#wipe'); await t.page.click('#ask-yes'); await t.page.waitForTimeout(200); check('ways: Delete all asks, then empties the list', await t.page.isVisible('#none') && await t.page.evaluate(() => localStorage.getItem('fitform.past') === '[]')); await t.page.click('#home'); await t.until(() => document.body.dataset.view === 'hello'); check('ways: and Home stops offering it', await t.page.isHidden('#repeat'));
    // Rest.
    await t.page.click('#to-demo'); await t.until(() => document.body.dataset.view === 'rest' && Number(document.getElementById('number').textContent) > 10); const left = async () => Number(await t.text('number')), was = await left(); await t.page.click('#more'); await t.page.waitForTimeout(200); const more = await left();
    check('ways: 15 seconds more rest', more - was >= 13 && more - was <= 15, `${was}, then ${more}`);
    await t.page.click('#more-kg'); const kg = await t.text('kg'); await t.page.click('#skip'); await t.until(() => document.body.dataset.view === 'live'); check('ways: more weight for the next set', kg === '102.5 kg' && /102.5 kg/.test(await t.text('what')), kg);
    await t.page.click('#end'); await t.page.click('#ask-yes'); await t.until(() => document.body.dataset.view === 'done'); check('ways: ending shows and saves the results', /Saved/.test(await t.text('kept')), await t.text('done-title'));
    check('ways: Back from the results never starts anything', await at('hello', t.page.goBack())); await clean('ways', t); await t.browser.close();
  },

  /** Past workouts, on a computer and a phone: the calendar, the bests, and a copy that comes back whole. */
  async past() {
    const seeds = () => {
      if (localStorage.getItem('fitform.past') !== null) return; const now = new Date(), at = (back, h) => new Date(now.getFullYear(), now.getMonth(), now.getDate() - back, h, 5).getTime();
      const squat = (kg, n, marks) => ({ ex: 'squat', kg, kit: 'bar', depth: 100, reps: n, marks }), one = (t, sets, names) => ({ at: t, kind: 'workout', room: 'hall', reps: sets.reduce((n, s) => n + (s.timed ? 0 : s.reps), 0), rows: names.map(name => ({ name, count: '', more: '' })), sets, plan: [{ exercise: 'squat', sets: 3, reps: 8, rest: 90, weight: 80, kit: 'bar', depth: 100 }] });
      localStorage.setItem('fitform.past', JSON.stringify([
        one(at(0, 0), [squat(80, 6, 'ggmggg'), squat(80, 5, 'gggggx')], ['Squat, set 1', 'Squat, set 2']), one(at(9, 18), [squat(75, 8, 'gggggggg'), { ex: 'pushup', reps: 14 }], ['Squat, set 1', 'Push-up, set 1']), one(at(9, 7), [{ ex: 'pushup', reps: 12 }], ['Push-up, set 1']), one(at(16, 18), [squat(70, 8, 'gggggggg'), { ex: 'plank', timed: true, reps: 45 }], ['Squat, set 1', 'Plank, set 1']),
        { at: at(75, 18), kind: 'workout', room: 'hall', reps: 16, rows: [{ name: 'Deadlift, set 1', count: '8 of 8', more: '100 kg.' }, { name: 'Deadlift, set 2', count: '8 of 8', more: '100 kg.' }], plan: [{ exercise: 'deadlift', sets: 2, reps: 8, rest: 90 }] }, // saved by an older version
      ])); };
    for (const [name, context] of [['past on a computer', big], ['past on a phone', small]]) {
      const t = await open({ context, search: '?still&test&as-real', init: seeds, quiet: /$^/ }); await t.ready(); await t.page.evaluate(() => document.getElementById('readout')?.remove()); await t.page.click('#to-past');
      const lit = () => t.page.$$eval('#days button', l => l.length), day = () => t.page.$$eval('#day > li', l => l.map(x => x.textContent.replace(/RepeatDelete$|Delete$/, ''))), days = n => { const d = new Date(), months = new Set([0, 9, 9, 16, 75].map(b => new Date(d.getFullYear(), d.getMonth(), d.getDate() - b)).filter(x => x.getMonth() === new Date(d.getFullYear(), d.getMonth() - n, 1).getMonth()).map(x => x.getDate())); return months.size; };
      check(`${name}: a light for every day you trained, and the last one open`, (await lit()) === days(0) && /^Today/.test((await day())[0]) && /Squat80 kg, 6 and 5 reps/.test((await day())[0]), (await day()).join(' | '));
      check(`${name}: adds up the month`, /workouts? in /.test(await t.text('month-sum')) && /reps/.test(await t.text('month-more')), `${await t.text('month-sum')} ${await t.text('month-more')}`);
      let back = 0; while ((await t.page.getAttribute('#month-back', 'aria-disabled')) !== 'true' && back < 9) { await t.page.click('#month-back'); back++; } const old = await day(), first = await t.text('month-name'); await t.page.click('#month-back', { force: true });
      check(`${name}: goes back to the first workout, and reads what an older version saved`, back >= 2 && old.length === 1 && /Deadlift8 of 8 and 8 of 8/.test(old[0]) && (await t.text('month-name')) === first, `${back} months: ${old.join(' | ')}`);
      let on = 0; while ((await t.page.getAttribute('#month-next', 'aria-disabled')) !== 'true' && on < 9) { await t.page.click('#month-next'); on++; } check(`${name}: and forward to this month`, on === back && (await lit()) === days(0));
      const fold = t.page.locator('#bests .fold'), about = () => t.page.textContent('#bests [data-open] .about'), doing = () => t.page.evaluate(() => fitform().act.exercise), chosen = () => t.page.evaluate(() => { const c = [...document.querySelectorAll('#bests [data-open] [role=radio]')]; return { at: c.findIndex(x => x.getAttribute('aria-checked') === 'true'), of: c.length, focus: c.indexOf(document.activeElement) }; });
      check(`${name}: opens your bests with the last exercise`, (await fold.allTextContents()).join() === 'Squat80 kgBest on ' + (await about()).split(':')[0] + ', for 6 reps.,' + (await fold.allTextContents()).slice(1).join() && (await chosen()).of === 3 && (await doing()) === 'squat' && /your best/.test(await about()) && /10 of 12 with nothing to fix/.test(await about()), `${(await fold.allTextContents()).join(' | ')}. ${await about()}`);
      await t.page.locator('#bests [aria-checked=true]').focus(); await t.page.keyboard.press('ArrowLeft'); const left = await chosen(); check(`${name}: arrow keys go from day to day`, left.at === 1 && left.focus === 1 && /75 kg/.test(await about()), await about());
      await fold.nth(1).click(); await t.page.waitForTimeout(300); check(`${name}: the athlete does the exercise you open`, (await doing()) === 'pushup' && (await t.page.$$('#bests > [data-open]')).length === 1 && /14 reps, your best/.test(await about()), await about());
      const dark = () => t.page.evaluate(() => { const right = document.querySelector('.past .roll').getBoundingClientRect().right / innerWidth; return { dark: fitform().stage.places.hall.led.uQuiet.value - 0.08, right }; }), hush = await dark(); check(`${name}: the arena's sign stays dark behind the words`, context === small ? hush.dark < 0 : hush.dark >= hush.right - 0.04, JSON.stringify(hush));
      // Where his joints are on the screen, over a whole rep. His head and feet stick out a little further than that.
      const spread = () => t.page.evaluate(async () => { const s = fitform(), b = { left: 9, right: -9, top: 9, bottom: -9 }, end = performance.now() + 4200; while (performance.now() < end) { await new Promise(r => requestAnimationFrame(r)); for (const v of Object.values(s.now.at)) { const q = v.clone().project(s.stage.camera), x = (q.x + 1) / 2, y = (1 - q.y) / 2; b.left = Math.min(b.left, x); b.right = Math.max(b.right, x); b.top = Math.min(b.top, y); b.bottom = Math.max(b.bottom, y); } } return b; });
      const say = b => Object.entries(b).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(', '), free = await t.page.evaluate(() => { const r = document.querySelector('.past').getBoundingClientRect(); return innerWidth <= 760 ? { left: 0, right: 1, top: 48 / innerHeight, bottom: r.top / innerHeight } : { left: r.right / innerWidth, right: 1, top: 0, bottom: 1 }; });
      const roomy = (b, m) => b.left > free.left + m && b.right < free.right - m && b.top > free.top && b.bottom < free.bottom; await t.page.waitForTimeout(2500); const lies = await spread(); check(`${name}: all of him is in view when he lies down`, roomy(lies, context === small ? 0.1 : 0.04), say(lies));
      const film = await t.page.evaluate(async () => { const s = fitform(), side = s.now.turn.hips.clone().set(0, Math.SQRT1_2, 0, Math.SQRT1_2), copy = p => ({ at: Object.fromEntries(Object.entries(p.at).map(([k, v]) => [k, v.clone().applyQuaternion(side)])), turn: Object.fromEntries(Object.entries(p.turn).map(([k, v]) => [k, v.clone().premultiply(side)])), stretch: { ...p.stretch } }), /* across the picture, the way the camera sees you */ m = [], from = performance.now(); while (performance.now() - from < 2600) { await new Promise(r => requestAnimationFrame(r)); m.push({ t: (performance.now() - from) / 1000, p: copy(s.now) }); }
        s.perform('squat', { how: 'none', kg: 0 }); await new Promise(r => setTimeout(r, 1500)); s.replay(m, 'pushup', { how: 'none', kg: 0 }, null); s.look('side'); return m.length; }); await t.page.waitForTimeout(2500); const again = await spread();
      check(`${name}: a push-up replayed right after a squat is seen from the side, all of it`, film > 5 && again.right - again.left > (context === small ? 0.6 : 0.22) && roomy(again, context === small ? 0.1 : 0.04), say(again)); await t.page.evaluate(() => fitform().look('mirror')); await fold.nth(0).click(); await fold.nth(1).click(); await t.page.waitForTimeout(600);
      const fits = await t.page.evaluate(() => { const box = document.querySelector('.past .roll'); box.scrollTop = 0; const r = document.getElementById('past-new').getBoundingClientRect(), hit = b => { const s = b.getBoundingClientRect(), a = getComputedStyle(b, '::after'), more = a.content === 'none' ? 0 : -parseFloat(a.top) * 2; return Math.round(Math.min(s.width + more, s.height + more)); }; return { below: r.bottom <= innerHeight, wide: document.documentElement.scrollWidth - innerWidth, inside: box.scrollWidth - box.clientWidth, day: Math.min(...[...document.querySelectorAll('#days button')].map(hit)), arrow: hit(document.getElementById('month-back')) }; });
      check(`${name}: fits, with days and arrows big enough to hit`, fits.below && fits.wide <= 0 && fits.inside <= 0 && fits.day >= 40 && fits.arrow >= 44, JSON.stringify(fits)); await t.page.waitForTimeout(500); await t.shot(`${name.replaceAll(' ', '-')}`);
      const poor = await contrast(t, 'arena, top'); await t.page.evaluate(() => { document.querySelector('.past .roll').scrollTop = 1e5; }); await t.page.waitForTimeout(300); poor.push(...await contrast(t, 'arena, end')); await t.shot(`${name.replaceAll(' ', '-')}-end`);
      { const to = async room => { await t.page.click('#home'); await t.until(() => document.body.dataset.view === 'hello'); await t.page.click('#to-build'); await t.page.click(`[data-to=${room}]`); await t.page.click('#home'); await t.until(() => document.body.dataset.view === 'hello'); await t.page.click('#to-past'); }; await to('studio'); await t.pen(true); await t.page.waitForTimeout(5000); poor.push(...await contrast(t, 'gym, top')); await t.page.evaluate(() => { document.querySelector('.past .roll').scrollTop = 1e5; }); await t.page.waitForTimeout(300); poor.push(...await contrast(t, 'gym, end')); await t.shot(`${name.replaceAll(' ', '-')}-in-the-gym`); await to('hall'); } check(`${name}: words stand out`, !poor.length, poor.join('; '));
      // A copy, everything deleted, and the copy loaded again.
      const kept = () => t.page.evaluate(() => JSON.parse(localStorage.getItem('fitform.past'))), before = await kept(), [file] = await Promise.all([t.page.waitForEvent('download'), t.page.click('#copy')]), path = await file.path();
      check(`${name}: saves a copy`, /^fitform-workouts-\d{4}-\d\d-\d\d\.json$/.test(file.suggestedFilename()) && JSON.parse(readFileSync(path)).workouts.length === 5 && /Saved 5 workouts/.test(await t.text('alert')), file.suggestedFilename());
      await t.page.click('#wipe'); await t.page.click('#ask-yes'); await t.page.waitForTimeout(200); check(`${name}: with nothing left, it still offers to load one`, await t.page.isVisible('#none') && await t.page.isVisible('#load') && await t.page.isHidden('#copy') && await t.page.isHidden('#month') && !(await kept()).length);
      const load = async f => { await t.page.setInputFiles('#load-file', f); await t.until(() => document.getElementById('alert').textContent !== ''); const says = await t.text('alert'); return says; }, json = x => ({ name: 'x.json', mimeType: 'application/json', buffer: Buffer.from(x) });
      check(`${name}: says when a file isn't a copy`, /isn’t a copy/.test(await load(json('{"hello": 1}'))) && !(await kept()).length); await t.page.click('#alert button:has-text("Close")');
      check(`${name}: everything comes back from the copy`, /Added 5 workouts/.test(await load(path)) && isDeepStrictEqual(await kept(), before) && (await lit()) === days(0), `${(await kept()).length} workouts`); await t.page.click('#alert button:has-text("Close")');
      check(`${name}: loading it twice adds nothing`, /already have/.test(await load(path)) && (await kept()).length === 5);
      if (context === big) { // a heavier squat than ever
        await t.page.click('#home'); await t.until(() => document.body.dataset.view === 'hello'); await t.page.click('#to-demo'); await t.until(() => heard.filter(e => e.type === 'rep').length > 1); await t.page.click('#end'); await t.page.click('#ask-yes'); await t.until(() => document.body.dataset.view === 'done');
        check(`${name}: a new best says so`, await t.page.isVisible('#news') && /^New best: squat with 100 kg\. It was 80\.$/.test(await t.text('news')), await t.text('news')); await t.page.waitForTimeout(900); await t.shot('new-best');
      }
      await clean(name, t); await t.browser.close();
    }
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
      await clean(`coach ${mode}`, t); await t.browser.close();
    };
    await Promise.all([one('silent'), one('numbers')]);
  },

  /** The site's own athlete stands in for you: an empty room, then somebody who steps in, squats, walks off and comes back. */
  async person() {
    const { empty, comes, leaves, stands, squats } = SCENES, file = await film(chromium, root, `${opt.shots}/person.mjpeg`, [empty(11), comes, stands(3), squats(4), leaves, empty(6), comes, stands(3), squats(4), stands(1), leaves]);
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
      const total = Number(await t.text('number')); check('somebody comes back: it goes on from where they were', meanwhile === 4 && total === 8, `${total} of 8 reps`); await clean('somebody steps in', t); await t.browser.close();
    };
    const free = async () => {
      const t = await one('free mode', t => t.page.click('#to-free')); await t.until(() => heard.some(e => e.type === 'movement'), null, 45000); await t.until(() => Number(document.getElementById('number').textContent) >= 4, null, 15000).catch(() => {});
      check('free mode: finds somebody, then counts', Number(await t.text('number')) >= 4, `${await t.text('number')} reps of ${(await t.text('what')).toLowerCase()}`); await clean('free mode with somebody', t); await t.browser.close();
    };
    await coached(); await free();
  },

  /** The camera check: one thing to do in big letters, a list that never disagrees with it, a ring that fills up, and a picture without hard edges. */
  async ready() {
    const { empty, comes, stands } = SCENES, one = async (name, base, size) => {
      const file = await film(chromium, root, `${opt.shots}/ready-${size.width}.mjpeg`, [empty(9), comes, stands(16, base === small ? -0.1 : 0)], size), f = filmed(file), t = await open({ ...f, context: { ...base, permissions: ['camera'] }, search: '?still&test' }); await t.ready(); await t.page.addStyleTag({ content: '#readout { visibility: hidden; }' });
      await t.page.evaluate(() => { window.rows = []; (function f() { const hint = document.getElementById('hint').textContent, li = [...document.querySelectorAll('#parts li:not([data-light])')], sure = Number(document.getElementById('sure')?.getAttribute('aria-valuenow') ?? -1), phase = document.body.dataset.phase; if (li.length && ['framing', 'ready'].includes(phase)) { const row = { phase, hint, ok: li.filter(x => x.hasAttribute('data-ok')).length, of: li.length, sure }, last = rows.at(-1); if (JSON.stringify(row) !== JSON.stringify(last)) rows.push(row); } requestAnimationFrame(f); })(); });
      await t.page.click('#to-build'); await t.page.click('[data-to=studio]'); await t.page.click('[data-id=squat]'); await t.page.click('#next'); await t.page.click('#start');
      await t.until(() => /can’t see you/.test(document.getElementById('hint').textContent), null, 40000); await t.page.waitForTimeout(1200); await t.shot(`${name.replaceAll(' ', '-')}-empty`);
      const look = await t.page.evaluate(() => { const r = e => { const b = e.getBoundingClientRect(); return { l: Math.round(b.left), t: Math.round(b.top), r: Math.round(b.right), b: Math.round(b.bottom) }; }, px = e => parseFloat(getComputedStyle(e).fontSize), hint = document.querySelector('#hint b') ?? document.getElementById('hint'), words = [...document.querySelectorAll('.live :is(#what, #hint, #parts li, #check button, #hand)')].filter(e => e.checkVisibility()).map(r), small = r(document.getElementById('swap')); return { hint: px(hint), part: px(document.querySelector('#parts li')), words: { l: Math.min(...words.map(w => w.l)), t: Math.min(...words.map(w => w.t)), r: Math.max(...words.map(w => w.r)), b: Math.max(...words.map(w => w.b)) }, small, top: r(document.querySelector('.top')).b, w: innerWidth, h: innerHeight, over: words.some(w => w.l < small.r && w.r > small.l && w.t < small.b && w.b > small.t) }; }), wide = base === big;
      check(`${name}: big enough to read from three steps away`, look.hint >= (wide ? 56 : 38) && look.part >= (wide ? 28 : 21), `${look.hint} and ${look.part} px`); check(`${name}: the words fit, and stay off the small picture`, look.words.t >= look.top - 6 && look.words.b <= look.h && look.words.r <= look.w && !look.over, JSON.stringify(look));
      const here = await ringOf(t); check(`${name}: shows where to stand, clear of the words, the bar and the small picture`, !here.hit.length && here.high > 0.55 && here.high < 0.82, JSON.stringify(here));
      const edge = await t.page.evaluate(() => { document.querySelector('.live').style.visibility = document.querySelector('.top').style.visibility = 'hidden'; const c = document.getElementById('camera'); return c.width / c.height; }); await t.pen(true); await t.page.waitForTimeout(300); const shot = (await t.page.screenshot()).toString('base64'); await t.pen(false); await t.page.evaluate(() => { document.querySelector('.live').style.visibility = document.querySelector('.top').style.visibility = ''; });
      const step = await t.page.evaluate(async ({ shot, wide, edge }) => { const im = new Image(); im.src = `data:image/png;base64,${shot}`; await im.decode(); const c = Object.assign(document.createElement('canvas'), { width: im.width, height: im.height }), g = c.getContext('2d'); g.drawImage(im, 0, 0); const at = wide ? innerWidth - innerHeight * edge : innerWidth / edge, line = k => { const d = wide ? g.getImageData(k, innerHeight * 0.25, 1, innerHeight * 0.6).data : g.getImageData(0, k, innerWidth * 0.55, 1).data; let s = 0; for (let i = 0; i < d.length; i += 4) s += (d[i] + d[i + 1] + d[i + 2]) / 3; return s / (d.length / 4); }; let worst = 0; for (let k = Math.round(at) - 12; k < at + 12; k++) worst = Math.max(worst, Math.abs(line(k + 2) - line(k - 2))); return worst; }, { shot, wide, edge });
      check(`${name}: the camera picture has no hard edge`, step < 8, `${step.toFixed(1)} shades in 4 pixels`);
      await t.until(() => document.body.dataset.phase === 'ready', null, 30000).catch(() => {}); const round = await ringOf(t, true), joints = await t.page.evaluate(() => fitform().act.kind); await t.page.waitForTimeout(150); await t.shot(`${name.replaceAll(' ', '-')}-closed`); check(`${name}: then it's around you`, joints === 'mirror' && round.high > 0.5 && round.high < 1 && round.wide < 0.62 && round.b - round.t > (round.r - round.l) * 1.6, JSON.stringify(round)); check(`${name}: and nothing covers you`, !round.hit.length, round.hit.join(', ') || 'clear'); await t.page.waitForTimeout(900); const rows = await t.page.evaluate(() => rows), odd = rows.filter(({ phase, hint, ok, of }) => phase === 'framing' && (/can’t see you/.test(hint) ? ok > 0 : /Hold/.test(hint) ? ok < of : /Step|Show/.test(hint) && ok === of));
      check(`${name}: the list never disagrees with what it asks for`, rows.length > 3 && !odd.length, odd.length ? odd.slice(0, 4).map(o => `"${o.hint}" with ${o.ok} of ${o.of} ticked`).join('; ') : `${new Set(rows.map(r => r.hint)).size} different lines`);
      check(`${name}: the ring is empty in an empty room, fills, and closes when it starts`, rows.some(r => r.sure === 0) && rows.filter(r => r.sure > 0 && r.sure < 100).length > 2 && rows.at(-1).sure === 100 && rows.at(-1).phase === 'ready', rows.map(r => r.sure).filter((v, i, a) => v !== a[i - 1]).join(' '));
      await clean(name, t); await t.browser.close();
    };
    await one('camera check on a computer', big, { width: 640, height: 480 }); await one('camera check on a phone', small, { width: 480, height: 640 });
  },

  /** On the floor you're long and low, so the words and the small athlete make room for that. */
  async low() {
    for (const [name, base, size] of [['camera check for the floor on a computer', big, { width: 640, height: 480 }], ['camera check for the floor on a phone', small, { width: 480, height: 640 }]]) {
      const f = filmed(await film(chromium, root, `${opt.shots}/low-${size.width}.mjpeg`, [SCENES.empty(3)], size)), t = await open({ ...f, context: { ...base, permissions: ['camera'] }, search: '?still&test' }); await t.ready(); await t.page.addStyleTag({ content: '#readout { visibility: hidden; }' });
      await t.page.click('#to-build'); await t.page.click('[data-to=studio]'); await t.page.click('[data-id=pushup]'); await t.page.click('#next'); await t.page.click('#start');
      await t.until(() => /can’t see you/.test(document.getElementById('hint').textContent), null, 40000); await t.page.waitForTimeout(1500); await t.shot(name.replaceAll(' ', '-')); const r = await ringOf(t);
      check(`${name}: shows where to lie, clear of the words, the bar and the small picture`, !r.hit.length && r.wide > 0.5 && r.r - r.l > (r.b - r.t) * 1.6, JSON.stringify(r)); check(`${name}: and that's low in the picture`, base === big ? r.words < r.t && r.small < r.t : r.t > 200, JSON.stringify(r));
      await clean(name, t); await t.browser.close();
    }
  },

  /** Your last rep next to your best one: both bodies start, turn and end together, and the bar goes where its line says. */
  async best() {
    const t = await open({ context: big, search: '?still&test' }); await t.ready(); await t.page.click('#to-build'); await t.page.waitForTimeout(600);
    const start = how => t.page.evaluate(how => {
      const s = fitform(), ease = k => k * k * (3 - 2 * k), film = (depth, long, turn) => Array.from({ length: 41 }, (_, i) => { const k = i / 40; return { t: 3 + k * long, p: s.act_('squat', ease(k < turn ? k / turn : (1 - k) / (1 - turn)), depth, how) }; });
      s.replay(film(98, 3, 0.6), 'squat', { how, kg: 40 }, null, { moments: film(78, 1.6, 0.4), mine: [0, 0.6, 1], other: [0, 0.4, 1] }); s.look('side');
    }, how);
    const there = () => t.until(() => { const s = fitform(); return s.trail.ends.length && s.ghostAt && s.out > 0.98 && s.weight.grip >= 1; }, null, 30000);
    /** Both bodies at one point of the rep, once they've got there, and how far each weight is from its line. */
    const at = k => t.page.evaluate(async k => {
      const s = fitform(), V = s.now.at.hips, next = () => new Promise(f => requestAnimationFrame(f)); s.scrub(k); for (let i = 0, was = 9; i < 400; i++) { await next(); const now = s.now.at.hips.y + s.ghostAt.at.hips.y; if (i > 20 && Math.abs(now - was) < 2e-5) break; was = now; }
      const { mine, aim } = s.trail.shown, i = Math.round(k * (mine[0].length - 1)), bar = s.trail.ends.length > 1, out = bar ? (s.trail.end ? -1.1 : 1.1) : 0, put = (o, by) => { o.updateWorldMatrix(true, false); return o.localToWorld(V.clone().set(out, 0, 0)).sub(by); }, zero = V.clone().set(0, 0, 0), kids = s.blue.children[0].children;
      const off = [...mine.map((p, n) => put(bar ? s.weight.bar.group : s.weight.pair[n], zero).distanceTo(p[i])), ...aim.map((p, n) => put(kids[n], s.blue.position).distanceTo(p[i]))], foot = q => (q.at['foot.L'].y + q.at['foot.R'].y) / 2;
      return { he: s.now.at.hips.y, best: s.ghostAt.at.hips.y, off: Math.max(...off), feet: Math.abs(foot(s.now) - foot(s.ghostAt)), apart: s.blue.position.length(), lines: s.trail.group.visible, drawn: s.trail.drawn };
    }, k);
    /** Whether a line is really in the picture, all the way: white for this rep, blue for the best one. */
    const painted = async () => {
      await t.page.evaluate(async () => { const eye = fitform().stage.camera.position, next = () => new Promise(f => requestAnimationFrame(f)); for (let i = 0; i < 40; i++) { const was = eye.clone(); for (let n = 0; n < 8; n++) await next(); if (was.distanceTo(eye) < 5e-4) return; } }); // the view has come to rest
      await t.pen(true); const picture = (await t.page.screenshot()).toString('base64'), all = await t.page.evaluate(async picture => {
        const im = new Image(); im.src = `data:image/png;base64,${picture}`; await im.decode(); const g = Object.assign(document.createElement('canvas'), { width: im.width, height: im.height }).getContext('2d'); g.drawImage(im, 0, 0);
        const s = fitform(), cam = s.stage.camera, { mine, aim } = s.trail.shown, on = (path, is) => { const spots = path.filter((_, i) => i % 5 === 2).map(p => { const q = p.clone().project(cam), d = g.getImageData(Math.round((q.x + 1) / 2 * innerWidth) - 3, Math.round((1 - q.y) / 2 * innerHeight) - 3, 7, 7).data; for (let i = 0; i < d.length; i += 4) if (is(d[i], d[i + 1], d[i + 2])) return 1; return 0; }); /* the page's shade behind the words lies over some of it */ return spots.reduce((a, b) => a + b, 0) / spots.length; };
        return { white: Math.min(...mine.map(p => on(p, (r, g, b) => Math.min(r, g, b) > 150 && Math.max(r, g, b) - Math.min(r, g, b) < 24))), blue: Math.min(1, ...aim.map(p => on(p, (r, g, b) => b > 180 && b - r > 50 && g > 110 && r > 50))) };
      }, picture); await t.pen(false); return all;
    }, whole = p => p.white > 0.9 && p.blue > 0.6, told = p => `${Math.round(p.white * 100)}% of the white one and ${Math.round(p.blue * 100)}% of the blue one`; // where they cross, white is on top
    const cm = v => `${Math.round(v * 1000) / 10} cm`;
    await start('back'); await there(); const all = []; for (const k of [0, 0.3, 0.6, 0.8, 1]) all.push(await at(k)); const [up, half, low, , end] = all, gone = (a, who) => (up[who] - a[who]) / (up[who] - low[who]);
    check('best rep: both start and end upright', [up, end].every(a => Math.abs(a.he - a.best) < 0.015), `${cm(up.he - up.best)} and ${cm(end.he - end.best)} apart in height`);
    check('best rep: both are at the bottom together, and the best one goes deeper', low.best < low.he - 0.04 && all.every(a => a.he >= low.he - 1e-3 && a.best >= low.best - 1e-3), `hips ${cm(low.he - low.best)} lower`);
    check('best rep: they’re in step on the way too', all.slice(1, 4).every(a => Math.abs(gone(a, 'he') - gone(a, 'best')) < 0.06), all.map(a => `${Math.round(gone(a, 'he') * 100)} and ${Math.round(gone(a, 'best') * 100)}%`).join(', '));
    check('best rep: it stands beside you on the same floor', all.every(a => a.feet < 0.02 && Math.abs(a.apart - 0.98) < 0.05), `${cm(half.apart)} beside, feet within ${cm(Math.max(...all.map(a => a.feet)))}`);
    check('best rep: the bars go along their lines', all.every(a => a.lines && a.off < 0.025), all.map(a => cm(a.off)).join(', ')); await t.shot('best-side'); const lines = await painted(); check('best rep: both lines are in the picture from end to end', whole(lines), told(lines));
    const seen = async look => { await t.page.evaluate(look => fitform().look(look), look); await t.page.waitForTimeout(1600); return t.page.evaluate(() => fitform().trail.group.visible); }, front = await seen('front'), side = await seen('side'); check('best rep: the bar’s line is there from the side, not from the front', side && !front);
    await start('each'); await there(); const pair = [await at(0.6), await at(1)], ahead = await seen('front'); check('best rep: dumbbells have a line each, from the front too', ahead && pair.every(a => a.off < 0.025), pair.map(a => cm(a.off)).join(', ')); await t.shot('best-pair'); const two = await painted(); check('best rep: the dumbbells’ lines are in the picture too', two.white > 0.9 && two.blue > 0, told(two)); // they lie on top of each other, and the blue ones go further down
    await t.page.evaluate(() => fitform().perform('squat', { how: 'back', kg: 40 })); check('best rep: it leaves with the replay', await t.until(() => { const s = fitform(); return !s.trail.group.visible && !s.beside && !s.blue.visible && s.out < 0.02; }, null, 8000).then(() => true, () => false));
    await clean('best rep', t); await t.browser.close();
  },

  /** A video of a set: the athlete does it once more in front of the count. It's made right here, and closing the window stops it. */
  async clip() {
    for (const [name, options] of [['clip', { context: big }], ['clip on a phone', { context: small, init: () => { const can = VideoEncoder.isConfigSupported; VideoEncoder.isConfigSupported = c => (/^avc/.test(c.codec) ? Promise.resolve({ supported: false, config: c }) : can.call(VideoEncoder, c)); } }]]) { // the phone here can't write MP4
      const t = await open({ search: '?still&test', ...options }), phone = options.context === small, state = () => t.page.evaluate(() => { const box = document.getElementById('clip'); return { open: box.open, state: box.dataset.state, title: document.getElementById('clip-title').textContent, focus: document.activeElement.id || document.activeElement.className, clip: document.body.dataset.clip !== undefined, sign: fitform().stage.places.hall.words, size: { ...fitform().stage.size }, done: document.getElementById('clip-done').value }; });
      await t.ready(); await t.page.click('#to-demo'); await t.until(phone ? () => heard.filter(e => e.type === 'rep').length > 1 : () => document.body.dataset.view === 'rest', null, 90000); await t.page.click('#end'); await t.until(() => document.body.dataset.view === 'done'); await t.page.waitForTimeout(900); // two reps on the phone, so that it's done sooner
      const button = t.page.locator('#sets > [data-open] .film'), before = (await state()).size, wants = await t.page.$$eval('#sets > [data-open] .col', l => l.map(c => (c.querySelector('.bulb[data-call=bad]') ? 'bad' : 'good')));
      await button.scrollIntoViewIfNeeded(); await t.shot(`${name.replaceAll(' ', '-')}-button`); await button.click(); await t.until(() => document.getElementById('clip-done').value > 0.12, null, 60000); const making = await state();
      check(`${name}: a window says it’s being made`, making.open && making.title === 'Making your video' && making.focus === 'clip-close', JSON.stringify(making)); check(`${name}: the sign behind the athlete names the exercise`, making.sign === 'Squat   100 kg', making.sign); const runs = await clash(t); check(`${name}: everything in it has room while it’s made`, !runs.length, runs.join('; ')); await t.shot(`${name.replaceAll(' ', '-')}-making`);
      await t.page.keyboard.press('Escape'); await t.until(() => document.body.dataset.clip === undefined, null, 8000).catch(() => {}); const back = await state(), moved = await t.page.evaluate(async () => { const s = document.getElementById('scrub'), a = Number(s.value); await new Promise(r => setTimeout(r, 900)); return Number(s.value) - a; });
      check(`${name}: Escape stops it, and the results are as they were`, !back.open && !back.clip && /film/.test(back.focus) && back.size.x === before.x && back.size.y === before.y && moved !== 0, `${JSON.stringify(back)}, the replay moved by ${moved}`);
      if (phone) await t.page.emulateMedia({ reducedMotion: 'reduce' });
      await t.page.evaluate(() => { // where the count, the athlete and the last line are in every picture, as shares of its width and height
        const s = fitform(), { stage } = s, draw = stage.draw.bind(stage), x = document.getElementById('clip-canvas').getContext('2d'), write = x.fillText.bind(x); window.placed = { count: [1, 1, 0, 0], body: [1, 1, 0, 0], sum: null, feet: 0, grip: 1 };
        const put = (box, v) => { const q = v.project(stage.camera), at = [(q.x + 1) / 2, (1 - q.y) / 2]; box[0] = Math.min(box[0], at[0]); box[1] = Math.min(box[1], at[1]); box[2] = Math.max(box[2], at[0]); box[3] = Math.max(box[3], at[1]); return at; };
        stage.draw = (...a) => { draw(...a); if (document.body.dataset.clip === undefined) return; const sheet = stage.scene.children.find(o => o.name === 'count'), V = stage.camera.position.constructor; stage.camera.updateMatrixWorld(); sheet?.updateMatrixWorld(); if (sheet) for (const [u, v] of [[-0.5, 0], [0.5, 0], [-0.5, 1], [0.5, 1]]) put(placed.count, sheet.localToWorld(new V(u, v, 0))); for (const v of Object.values(s.now.at)) put(placed.body, v.clone()); placed.grip = Math.min(placed.grip, s.weight.grip); };
        x.fillText = (text, ...a) => { if (x.globalAlpha > 0.02 && /good$|reps?$/.test(text)) { const m = x.measureText(text), { e, f, a: k } = x.getTransform(); placed.sum = { top: (f - m.actualBoundingBoxAscent * k) / x.canvas.height, right: (e + m.width * k) / x.canvas.width }; placed.feet = Math.max(placed.feet, ...['L', 'R'].flatMap(k => s.sk.under(s.now, k)).map(v => put([1, 1, 0, 0], v)[1])); } write(text, ...a); };
      });
      await t.pen(true); await button.click(); if (phone) { await t.until(() => document.getElementById('clip-done').value > 0.05, null, 60000); check(`${name}: nothing moves while it’s made if you’ve asked for less motion`, await t.page.isHidden('#clip-canvas') && await t.page.isVisible('#clip-done')); }
      await t.until(() => document.getElementById('clip').dataset.state !== 'making', null, 240000); await t.pen(false); const ready = await state(), save = t.page.locator('#clip-save');
      check(`${name}: then it’s ready to save`, ready.state === 'ready' && ready.title === 'Your video is ready' && ready.focus === 'clip-save' && await save.isVisible(), JSON.stringify(ready)); const fits = await clash(t); check(`${name}: everything has room when it’s ready`, !fits.length, fits.join('; ')); await t.page.waitForTimeout(400); await t.shot(`${name.replaceAll(' ', '-')}-ready`);
      const placed = await t.page.evaluate(() => window.placed), inside = ([l, u, r, d]) => l > 0 && u > 0 && r < 1 && d < 1, say = b => b.map(v => Math.round(v * 100)).join(' '); check(`${name}: the count and the athlete are whole in every picture`, inside(placed.count) && inside(placed.body), `the count from ${say(placed.count)}, the athlete from ${say(placed.body)}, in % of the picture`); check(`${name}: the bar is in the athlete’s hands from the first picture`, placed.grip === 1, `${placed.grip}`); check(`${name}: what it says at the end stands clear of the shoes`, !!placed.sum && placed.sum.top > placed.feet + 0.015, `the line starts at ${(placed.sum?.top * 100).toFixed(1)}% of the height, the shoes end at ${(placed.feet * 100).toFixed(1)}%`);
      const [file] = await Promise.all([t.page.waitForEvent('download'), save.click()]), path = await file.path(), it = new Input({ source: new BufferSource(readFileSync(path)), formats: ALL_FORMATS }), film = await it.getPrimaryVideoTrack(), sound = await it.getPrimaryAudioTrack(), long = await it.computeDuration(), { packetCount } = await film.computePacketStats(); if (opt.shots) copyFileSync(path, `${opt.shots}/${file.suggestedFilename()}`);
      check(`${name}: it’s a video every app can open`, file.suggestedFilename() === `fitform-squat-100-kg.${phone ? 'webm' : 'mp4'}` && film.codec === (phone ? 'vp9' : 'avc') && film.displayWidth === 720 && film.displayHeight === 900, `${file.suggestedFilename()}, ${film.codec}, ${film.displayWidth} by ${film.displayHeight}, ${(statSync(path).size / 1e6).toFixed(1)} MB`);
      check(`${name}: it has every picture and isn’t too long`, long > (phone ? 5 : 12) && long < 15.3 && Math.abs(packetCount - long * 30) < 1.5, `${packetCount} pictures in ${long.toFixed(1)} s`); if (phone) check(`${name}: the coach counts along`, sound?.codec === 'opus' && Math.abs(await sound.computeDuration() - long) < 0.1, `${sound?.codec}`);
      /** Pictures from the video itself: what color the lamps are, and how much changes from one moment to the next. */
      const seen = await t.page.evaluate(async ({ n, long }) => {
        const v = document.getElementById('clip-video'), W = 720, H = 900, g = Object.assign(document.createElement('canvas'), { width: W, height: H }).getContext('2d', { willReadFrequently: true }), u = W / 1080, gap = Math.min(66, 952 / n), r = Math.min(24, gap * 0.36); v.pause();
        const at = async s => { v.currentTime = s; await new Promise(done => v.addEventListener('seeked', done, { once: true })); g.drawImage(v, 0, 0, W, H); return g.getImageData(0, 0, W, H).data; }, lamps = d => Array.from({ length: n }, (_, i) => { const k = 4 * (Math.round(1202 * u + r * u * 0.72) * W + Math.round((64 + r + i * gap) * u)), [a, b, c] = d.subarray(k, k + 3); return a - Math.max(b, c) > 90 ? 'bad' : Math.min(a, b, c) > 190 ? 'good' : 'off'; });
        const off = (a, b) => { let sum = 0, all = 0; for (let y = 240; y < 700; y += 3) for (let x = 0; x < W; x += 3) { const k = 4 * (y * W + x); sum += Math.abs(a[k] - b[k]) > 24 ? 1 : 0; all++; } return sum / all; }, first = await at(0.1), last = await at(long - 0.2), moves = []; let was = first; for (let s = 0.9; s < long - 3; s += 0.6) { const now = await at(s); moves.push(off(was, now)); was = now; }
        return { first: lamps(first), last: lamps(last), moves };
      }, { n: wants.length, long }); check(`${name}: a light goes on for every rep, red for a mistake`, seen.first.every(l => l === 'off') && seen.last.join() === wants.join(), `${seen.last.join(' ')}, wanted ${wants.join(' ')}`); check(`${name}: the athlete moves all along`, Math.min(...seen.moves) > 0.02, `${Math.round(Math.min(...seen.moves) * 100)} to ${Math.round(Math.max(...seen.moves) * 100)}% of the picture changes in 0.6 s`);
      if (phone) check(`${name}: it waits for you to play it if you’ve asked for less motion`, await t.page.evaluate(() => document.getElementById('clip-video').currentTime >= 0 && document.getElementById('clip-video').paused));
      await t.page.click('#clip-close'); check(`${name}: closing it goes back to the results`, !(await state()).open && /film/.test((await state()).focus)); await clean(name, t); await t.browser.close();
    }
  },

  /** Really switches the server off and uses the site without it. */
  async offline() {
    const quiet = /ERR_CONNECTION|Failed to fetch|net::|the tracker’s files didn’t load/, home = '?still&test', count = () => { window.spoken = 0; const { start } = AudioBufferSourceNode.prototype; AudioBufferSourceNode.prototype.start = function (...a) { window.spoken++; return start.apply(this, a); }; };
    /** What's kept on the device right now. */
    const kept = async t => { const k = await t.page.evaluate(async () => { const out = {}; for (const n of await caches.keys()) { const c = await caches.open(n), all = await c.keys(); let size = 0; for (const f of all) size += (await (await c.match(f)).blob()).size; out[n.replace('fitform-', '')] = { files: all.map(f => f.url.slice(new URL('./', location.href).href.length)), mb: Math.round(size / 1e5) / 10 }; } return out; }); return { ...k, said: Object.entries(k).map(([n, v]) => `${n}: ${v.files.length} files, ${v.mb} MB`).join(', ') || 'nothing' }; };
    /** The window as it is right now. */
    const box = t => t.page.evaluate(() => { const b = document.getElementById('keep'), id = n => document.getElementById(`keep-${n}`), on = e => e.checkVisibility(); return b && { at: b.dataset.at, title: id('title').textContent, text: id('text').textContent, much: on(id('much')) ? id('much').textContent : '', done: id('done').value, buttons: [...b.querySelectorAll('button')].filter(on).map(e => e.textContent), focus: document.activeElement.textContent, phone: on(b.querySelector('.phone')) }; });
    const at = (t, ...states) => t.until(s => s.includes(document.getElementById('keep')?.dataset.at), states, 90000), soon = async (t, f) => { for (const end = Date.now() + 60000; Date.now() < end; await t.page.waitForTimeout(100)) if (await t.page.evaluate(f)) return; throw new Error(`waited a minute for ${f}`); }; // for questions that take a moment to answer: waitForFunction takes the promise itself for a yes
    const itself = t => soon(t, async () => !!navigator.serviceWorker.controller && (await caches.has('fitform-start')) && !!(await (await caches.open('fitform-start')).match(location.pathname)));

    const computer = async () => {
      const { args, context } = filmed(), site = await serve(), t = await open({ at: site.url, args, context: { ...context, serviceWorkers: 'allow' }, search: home, quiet, init: count }), again = async () => { await t.page.goto(site.url + home); await t.ready(); }, start = async () => { await t.page.click('#to-build'); await t.page.click('#next'); await t.page.click('#start'); };
      await t.ready(); await itself(t); let now = await kept(t); check('offline: the page keeps itself after one visit, and leaves the big files alone', now.start?.mb > 4 && now.start.mb < 9 && !now.all, now.said);
      await site.off(); await again(); check('offline: it opens with the server switched off, 3D and all', await t.page.evaluate(() => document.body.dataset.flat === undefined && document.fonts.check('900 40px "Anybody Variable"') && document.querySelector('#still img').naturalWidth > 0));
      await start(); await t.until(() => document.getElementById('alert').textContent, null, 60000); const missing = await t.text('alert'); check('offline: with the camera it says what’s missing and what to do', /tracker isn’t on this device/.test(missing), missing);
      await t.page.click('#alert button'); await t.until(() => heard.some(e => e.type === 'rep') && document.getElementById('words').textContent.length > 2, null, 90000); check('offline: the demo runs, and you can read what the coach says', (await t.page.evaluate(() => spoken)) === 0, await t.text('words')); await t.page.click('#to-see'); await t.until(() => document.getElementById('see')?.checkVisibility(), null, 10000).catch(() => {}); check('offline: what it sees opens too', await t.page.isVisible('#see'));

      await site.on(); await again(); const button = t.page.locator('#worries .offline'); await button.scrollIntoViewIfNeeded(); await button.click(); await at(t, 'none'); const first = await box(t); check('offline: it says how big the download is before it starts', first.text.includes('67 MB') && first.focus === 'Download 67 MB' && !first.much, JSON.stringify(first)); const runs = await clash(t); check('offline: everything in the window has room', !runs.length, runs.join('; ')); await t.shot('offline-window');
      site.wait = 12; site.drops = 25; await t.page.click('#keep-go'); await t.until(() => document.getElementById('keep-done').value > 0.1); await t.shot('offline-going'); await t.page.click('#keep-close'); await t.until(() => /without internet now/.test(document.getElementById('alert').textContent), null, 90000).catch(() => {}); site.wait = site.drops = 0; now = await kept(t);
      check('offline: it carries on with the window closed, also when some files break off on their way, and says when it’s done', now.all?.files.length > 700 && now.all.mb > 60 && site.broke > 20, `${site.broke} broke off; ${now.said}; “${await t.text('alert')}”`); await t.shot('offline-done');
      await site.off(); await again(); await start(); await t.until(() => / ms each/.test(document.querySelector('#readout p + p')?.textContent ?? ''), null, 60000).catch(() => {}); await t.until(() => /^Hands on/.test([...document.querySelectorAll('#readout p')].map(p => p.textContent).find(s => /^Hands/.test(s)) ?? ''), null, 20000).catch(() => {}); const read = await t.page.$$eval('#readout p', l => l.map(p => p.textContent));
      check('offline: now the tracker runs with the server switched off, hands too', /in the background.* ms each/.test(read[1]) && read.some(s => /^Hands on/.test(s)), read.join('; ')); await t.page.goto(`${site.url}${home}&demo`); await t.ready(); await t.until(() => heard.some(e => e.type === 'rep') && spoken > 2, null, 90000).catch(() => {}); check('offline: and the coach talks', (await t.page.evaluate(() => spoken)) > 2, `${await t.page.evaluate(() => spoken)} lines so far`);

      // A new version comes out: another list of files, and another title to know it by. One small and one big file aren't in it any more.
      const old = (await kept(t)).start.files.find(f => /^files\./.test(f)), next = 'files.00000000.json', list = JSON.parse(built(old)), gone = [list.start.find(f => /vietnamese/.test(f)), list.all.find(([f]) => /mp3$/.test(f))[0]];
      const edit = (path, read) => (path === next ? JSON.stringify({ start: list.start.filter(f => f !== gone[0]), all: list.all.filter(([f]) => f !== gone[1]) }) : /^(index\.html|sw\.js)$/.test(path) ? read(path).toString().replaceAll(old, next).replace(/<title>[^<]*/, '<title>The next version') : read(path));
      site.edit = edit; await site.on(); await again(); check('offline: a new version is there at once', (await t.page.title()) === 'The next version', await t.page.title()); await soon(t, async () => !!(await navigator.serviceWorker.getRegistration())?.waiting);
      await t.page.goto('about:blank'); await t.page.waitForTimeout(500); await again(); const tidy = async () => { now = await kept(t); return !gone.some(f => now.start.files.includes(f) || now.all.files.includes(f)) && !now.start.files.includes(old); }; for (let i = 0; i < 40 && !(await tidy()); i++) await t.page.waitForTimeout(250); check('offline: the old version’s files are gone after that, and the rest stays', await tidy() && now.all.files.length === list.all.length - 1, now.said);
      site.edit = (path, read) => (path === 'index.html' ? '<html><title>README</title></html>' : edit(path, read)); await again(); check('offline: if something else answers, you still get FitForm', (await t.page.title()) === 'The next version', await t.page.title());
      await clean('offline', t); await t.browser.close(); await site.off();
    };

    const phone = async () => {
      const site = await serve(), t = await open({ at: site.url, context: { ...small, serviceWorkers: 'allow', userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_6 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.6 Mobile/15E148 Safari/604.1' }, search: home, quiet }); await t.ready();
      await t.page.evaluate(() => { dispatchEvent(Object.assign(new Event('beforeinstallprompt', { cancelable: true }), { prompt: async () => { window.offered = true; } })); }); const button = t.page.locator('.foot .offline'); await button.scrollIntoViewIfNeeded(); await button.focus(); await t.page.keyboard.press('Enter'); await at(t, 'none'); const first = await box(t); check('offline on a phone: an iPhone is told to add it to the Home Screen first', first.phone && first.buttons.join() === 'Download 67 MB,Install it as an app,Close', JSON.stringify(first));
      let runs = await clash(t); check('offline on a phone: everything in the window has room', !runs.length, runs.join('; ')); await t.shot('offline-phone'); await t.page.click('#keep-app'); check('offline on a phone: it can be installed like an app', await t.page.evaluate(() => window.offered) && (await box(t)).buttons.join() === 'Download 67 MB,Close');
      site.asked = []; site.wait = 20; await t.page.dblclick('#keep-go'); /* by then the button says Stop */ await t.until(() => document.getElementById('keep-done').value > 0.25); const going = await box(t); runs = await clash(t); await t.shot('offline-phone-going'); await t.page.click('#keep-go'); await at(t, 'part'); const part = await box(t);
      check('offline on a phone: it shows how far it is, and stops when you ask', going.title === 'Downloading' && / of 67 MB$/.test(going.much) && going.buttons.join() === 'Stop,Close' && part.done > 0.05 && part.done < 0.99 && part.text.startsWith(part.much) && part.buttons.join() === 'Get the rest,Delete it,Close' && !runs.length, `${JSON.stringify(going)} ${JSON.stringify(part)} ${runs.join('; ')}`);
      await t.page.keyboard.press('Escape'); await t.until(() => !document.getElementById('keep'), null, 5000).catch(() => {}); const left = await t.page.evaluate(() => `${document.getElementById('keep') ? 'still open' : 'closed'}, on ${document.activeElement.textContent.trim().slice(0, 40)}${document.activeElement.matches('.foot .offline') ? ' in the foot' : ''}`); check('offline on a phone: closing it puts you back where you were', /^closed.* in the foot$/.test(left), left); await t.page.goto(site.url + home); await t.ready(); await button.scrollIntoViewIfNeeded(); await t.page.waitForTimeout(400); site.wait = 0;
      await button.click(); await at(t, 'part', 'going', 'whole'); if ((await box(t)).at === 'part') await t.page.click('#keep-go'); await at(t, 'whole'); const whole = await box(t), big = site.asked.filter(f => /^(pose|hands|voice)\.|\.wasm$/.test(f) && !/manifest\.json$/.test(f)), twice = big.length - new Set(big).size; check('offline on a phone: after a break it goes on from there', whole.title === 'Ready without internet' && whole.focus === 'Close' && twice <= 8, `${big.length} files asked for, ${twice} of them twice`);
      await t.page.waitForTimeout(300); runs = await clash(t); await t.shot('offline-phone-ready'); await t.page.click('#keep-drop'); await at(t, 'none'); const now = await kept(t); check('offline on a phone: you can delete it again', !now.all && now.start.mb > 4 && !runs.length, `${now.said} ${runs.join('; ')}`);
      await clean('offline on a phone', t); await t.browser.close(); await site.off();
    };
    await Promise.all([computer(), phone()]);
  },

  /** When the blue body steps out, you see all of both, in every window. Time stands still while the window changes, so it's the same moment in each. */
  async both() {
    const browser = await launch();
    const covered = page => page.evaluate(() => {
      const s = fitform(), eye = s.stage.camera, W = innerWidth, H = innerHeight, on = e => e.checkVisibility({ visibilityProperty: true, opacityProperty: true }), box = (e, what) => { const r = e.getBoundingClientRect(); return { l: r.left, t: r.top, r: r.right, b: r.bottom, what }; }, words = [];
      for (const e of document.querySelectorAll('.live *')) if (on(e)) for (const n of e.childNodes) if (n.nodeType === 3 && n.data.trim()) { const g = document.createRange(); g.selectNode(n); words.push(box(g, `“${n.data.trim().slice(0, 14)}”`)); }
      const covers = [...words, ...[...document.querySelectorAll('.top button, .top select')].filter(on).map(e => box(e, `“${e.textContent.trim().slice(0, 12)}”`)), ...(on(document.getElementById('swap')) ? [box(document.getElementById('swap'), 'the small picture')] : [])]; eye.updateMatrixWorld();
      const look = (who, { at }, by) => { const seen = Object.entries({ ...at, crown: at.head.clone().setY(at.head.y + 0.2) }).map(([part, v]) => { const q = v.clone().add(by).project(eye); return { part, x: ((q.x + 1) / 2) * W, y: ((1 - q.y) / 2) * H }; }), ys = seen.map(q => q.y), hid = new Map(); for (const q of seen) { const what = q.x < 0 || q.x > W || q.y < 0 || q.y > H ? 'the edge' : covers.find(c => q.x > c.l && q.x < c.r && q.y > c.t && q.y < c.b)?.what; if (what) hid.set(what, [...(hid.get(what) ?? []), q.part]); } return { tall: (Math.max(...ys) - Math.min(...ys)) / H, hid: [...hid].map(([what, parts]) => `${who}: ${what} hides ${parts.length > 3 ? `${parts.length} joints` : parts.join(' and ')}`) }; };
      const he = look('he', s.now, s.blue.position.clone().set(0, 0, 0)), blue = look('the blue one', s.ghostAt, s.blue.position), hid = [...he.hid, ...blue.hid], { board } = s.stage;
      // The three lights hang over the platform. They're there whole, or not at all.
      if (board.visible) { board.updateMatrixWorld(); const at = [[-0.75, 0.2], [0.75, -0.2]].map(([x, y]) => board.localToWorld(board.position.clone().set(x, y, 0)).project(eye)).map(q => [((q.x + 1) / 2) * W, ((1 - q.y) / 2) * H]), l = { l: at[0][0], t: at[0][1], r: at[1][0], b: at[1][1] }, over = l.l < 0 || l.t < 0 || l.r > W || l.b > H ? 'the edge' : covers.find(c => l.l < c.r && l.r > c.l && l.t < c.b && l.b > c.t)?.what; if (over) hid.push(`${over} hides some of the lights`); }
      return { tall: Math.min(he.tall, blue.tall), hid, lights: board.visible };
    });
    await Promise.all([['a computer', big, COMPUTERS], ['a phone', { ...small, deviceScaleFactor: 1 }, PHONES]].map(async ([name, context, sizes]) => {
      const a = await app(browser, url.slice(0, -1), { context, high: false }); await a.page.click('#to-demo'); await a.freeze();
      const until = async (what, more = 0) => { for (let i = 0, left = null; i < 900; i++) { await a.step(66); if (left === null && await a.page.evaluate(what)) left = more; if (left !== null && left-- <= 0) return; } throw new Error(`${name}: it never came to that`); };
      const look = async (when, least) => { const said = [], share = []; let lit = 0; for (const [width, height] of sizes) { await a.page.setViewportSize({ width, height }); await a.page.waitForTimeout(120); await a.step(20); await a.page.evaluate(() => { for (const x of document.getAnimations()) if (x.timeline === document.timeline) x.finish(); }); const { tall, hid, lights } = await covered(a.page); share.push(tall); lit += lights; if (hid.length || tall < least) said.push(`${width}x${height}: ${[...hid, ...(tall < least ? [`only ${Math.round(tall * 100)}% of the height`] : [])].join(', ')}`); } check(`both bodies, ${when}, on ${name}: nothing hides them`, !said.length, said.join('; ') || `${sizes.length} sizes, from ${Math.round(Math.min(...share) * 100)} to ${Math.round(Math.max(...share) * 100)}% of the height, with the lights in ${lit}`); };
      await until(() => document.getElementById('wrong-what').textContent === 'Too shallow', 20); await look('standing', 0.36); await until(() => fitform().ghostAt?.at.hips.y < 0.72); await look('at the bottom', 0.24);
      // Two rests later there's nothing to fix, so your last rep plays next to your best one.
      const skip = () => a.page.evaluate(() => document.getElementById('skip').click()); await until(() => document.body.dataset.view === 'rest'); await skip(); await until(() => document.body.dataset.view !== 'rest'); await until(() => document.body.dataset.view === 'rest', 60);
      const title = await a.page.evaluate(() => document.getElementById('replay-title').textContent); check(`your last rep plays next to your best one while you rest, on ${name}`, title === 'Rep 6, next to your best in blue: rep\u00a03' && await a.page.evaluate(() => !!fitform().beside && fitform().out > 0.9), title);
      await until(() => fitform().ghostAt.at.hips.y > 0.85); await look('next to your best rep', 0.2); await skip(); await until(() => document.body.dataset.phase === 'set', 20); check(`the best rep is gone when the next set starts, on ${name}`, await a.page.evaluate(() => { const s = fitform(); return !s.beside && !s.trail.group.visible && s.out < 0.02; })); await a.page.close();
    })); await browser.close();
  },

  /** The panel behind "See what it sees": in the demo, on a phone, in free mode, with a camera, in the dark, and what it costs. */
  async see() {
    const { empty, comes, stands, squats } = SCENES, tidy = t => t.page.addStyleTag({ content: '#readout { visibility: hidden; }' }), reps = n => heard.filter(e => e.type === 'rep').length >= n;
    const now = t => t.page.evaluate(() => {
      const el = document.getElementById('see'), on = e => !!e?.checkVisibility({ visibilityProperty: true, opacityProperty: true }), box = q => { const e = document.querySelector(q), r = e?.getBoundingClientRect(); return on(e) && r.width ? { l: Math.round(r.left), t: Math.round(r.top), r: Math.round(r.right), b: Math.round(r.bottom) } : null; }, c = el?.querySelector('canvas'), eye = document.getElementById('camera');
      let line = null; if (on(c) && c.width) { const { width: w } = c, d = c.getContext('2d').getImageData(0, 0, w, c.height).data, mint = x => { for (let i = x * 4; i < d.length; i += w * 4) if (d[i] > 90 && d[i] < 160 && d[i + 1] > 215 && d[i + 2] > 175 && d[i + 3] > 180) return true; return false; }, xs = [...Array(w).keys()].filter(mint); line = [xs[0] / w, xs.at(-1) / w].map(x => (Number.isNaN(x) ? -1 : Math.round(x * 100) / 100)); }
      return { open: on(el), button: [...document.getElementById('to-see').children].filter(on).map(s => s.textContent).join(), focus: document.activeElement.id, panel: box('#see'), bar: box('#to-see'), slot: box('.slot'), camera: box('#camera-box'), stage: box('#stage'), swap: box('#swap'), words: box('.live'), shape: eye.width / eye.height, meters: on(el) ? [...el.querySelectorAll('[role=meter]')].filter(on).map(m => ({ name: m.ariaLabel, now: Number(m.ariaValueNow), says: m.ariaValueText })) : [], chart: on(c) ? c.ariaLabel : '', line, text: on(el) ? el.innerText.replace(/\s+/g, ' ') : '', rolls: on(el) && [...el.querySelectorAll('*')].some(e => on(e) && /auto|scroll/.test(getComputedStyle(e).overflowY) && e.scrollHeight > e.clientHeight + 1), counted: heard.filter(e => e.type === 'rep').at(-1)?.reps };
    });
    const inside = (a, b, by = 1) => !!a && !!b && a.l >= b.l - by && a.t >= b.t - by && a.r <= b.r + by && a.b <= b.b + by, whole = s => inside(s.camera, s.slot) && Math.abs((s.camera.r - s.camera.l) / (s.camera.b - s.camera.t) - s.shape) < 0.03 && (Math.abs(s.camera.r - s.camera.l - s.slot.r + s.slot.l) < 3 || Math.abs(s.camera.b - s.camera.t - s.slot.b + s.slot.t) < 3), short = s => `${s.meters.map(m => `${m.name} ${m.now}%`).join(', ')}. ${s.chart} Line ${s.line?.join(' to ')}`;
    const start = async (t, ex = 'squat', many = 12, room = 'studio') => { await t.page.click('#to-build'); await t.page.click(`[data-to=${room}]`); await t.page.click(`[data-id=${ex}]`); await t.page.click('#next'); await t.page.locator('input[aria-label=Reps]').fill(String(many)); await t.page.click('#start'); };

    /** How many pixels of his head, his feet and the plates go behind the panel while he does a rep or two. */
    const behind = t => t.page.evaluate(async () => {
      const s = fitform(), eye = s.stage.camera, el = document.getElementById('see'), worst = {}, px = v => { const q = v.project(eye); return [((q.x + 1) / 2) * innerWidth, ((1 - q.y) / 2) * innerHeight]; };
      for (let i = 0; i < 40; i++) {
        const p = el.getBoundingClientRect(), look = (what, l) => { const x = Math.max(...l.map(q => q[0])), low = Math.max(...l.map(q => q[1])), over = Math.round(Math.min(x - p.left, low - p.top)); worst[what] = Math.max(worst[what] ?? -Infinity, over); };
        look('joints', Object.values(s.now.at).map(v => px(v.clone())));
        const plates = s.weight.bar.sides.flatMap(x => x.loaded.filter(l => !l.leaving).map(l => l.plate)), rims = []; for (const plate of plates) plate.traverse(o => { if (!o.isMesh) return; const { min, max } = (o.geometry.computeBoundingBox(), o.geometry.boundingBox); for (const x of [min.x, max.x]) for (const y of [min.y, max.y]) for (const z of [min.z, max.z]) rims.push(px(min.clone().set(x, y, z).applyMatrix4(o.matrixWorld))); }); if (rims.length) look('plates', rims);
        await new Promise(r => setTimeout(r, 80));
      }
      return worst;
    });
    /** Writes down every place the panel's rows are in while a set runs. */
    const watch = t => t.page.evaluate(() => { window.rows = new Map(); const look = () => { const el = document.getElementById('see'); if (el?.checkVisibility() && document.body.dataset.phase === 'set' && document.querySelectorAll('.meter:not([hidden])').length === 2) { const at = [...el.querySelectorAll('.meter, figure, .how')].map(e => { const r = e.getBoundingClientRect(); return `${Math.round(r.top)}+${Math.round(r.height)}`; }).join(' '); rows.set(at, (rows.get(at) ?? 0) + 1); } requestAnimationFrame(look); }; look(); }), jumps = t => t.page.evaluate(() => [...rows.keys()]);
    /** Looks at the panel after every painted frame: how high it is, and whether the camera's picture lies in its place. The first second counts from when it's next to the big athlete. */
    const frames = t => t.page.evaluate(() => { window.shown = []; let from = 0; const wire = new MessageChannel(), box = q => document.querySelector(q).getBoundingClientRect(); wire.port1.onmessage = () => { const { big, see } = document.body.dataset; if (see === undefined || big !== 'athlete') return; from ||= performance.now(); if (performance.now() - from > 1500) return; const c = box('#camera-box'), s = box('.slot'); shown.push(`${Math.round(box('#see').height)} px high${c.left < s.left - 1 || c.top < s.top - 1 || c.right > s.right + 1 || c.bottom > s.bottom + 1 ? ', the picture beside its place' : ''}`); }; (function next() { requestAnimationFrame(() => { wire.port2.postMessage(0); next(); }); })(); }), first = t => t.page.evaluate(() => [...new Set(shown)]);
    /** Waits for the middle of a rep. Between two of them the lifter stands there, and the network says so. */
    const busy = (t, least = 90) => t.until(least => Number(document.querySelectorAll('#see [role=meter]')[1]?.ariaValueNow) >= least, least, 20000).catch(() => {});
    const demo = async () => {
      const t = await open({ search: '?still&test' }), asked = []; t.page.on('request', r => asked.push(r.url())); await t.ready(); await tidy(t); check('see: nothing about it before you train', !(await t.page.isVisible('#to-see')));
      await t.page.click('#to-demo'); await t.until(reps, 1); const off = await now(t); check('see: it’s off until you ask for it, and its code isn’t loaded', !off.open && off.button === 'See what it sees' && !asked.some(u => /\/see-/.test(u)), `${off.button}, open: ${off.open}`);
      check('see: the button is the same width as the small picture, right under it', off.bar.t === off.camera.b && off.bar.l === off.camera.l && off.bar.r === off.camera.r && off.bar.b - off.bar.t >= 44, JSON.stringify({ picture: off.camera, button: off.bar }));
      await frames(t); await t.page.focus('#to-see'); await t.page.keyboard.press('Enter'); await t.until(() => document.body.hasAttribute('data-see')); await t.page.waitForTimeout(1700); const opens = await first(t); check('see: it opens at its full size', opens.length === 1, opens.join(' | ')); await watch(t); await busy(t); const on = await now(t); await t.shot('see-demo');
      check('see: the keyboard opens it, and stays on its button', on.open && on.button === 'Hide what it sees' && on.focus === 'to-see', `${on.button}, on ${on.focus}`); check('see: all of the picture is in it, as big as it goes', whole(on), JSON.stringify({ picture: on.camera, place: on.slot, shape: on.shape }));
      check('see: it’s sure of the lifter and the exercise', on.meters.length === 2 && on.meters[0].name === 'It’s a person' && on.meters[0].now >= 70 && on.meters[1].name === 'Doing squats' && on.meters[1].now >= 90, short(on)); check('see: the chart goes back to before it was open, right up to now', on.line[0] < 0.75 && on.line[1] > 0.97, on.line.join(' to '));
      check('see: it owns up to the lifter being drawn', /drawn, so there’s nobody to find/.test(on.text) && /pictures a second/.test(on.text), on.text.slice(-150)); const him = await reach(t), clear = on.panel.l / 1280; check('see: the athlete has moved over, clear of it', him.right < clear && him.right > clear - 0.3, `up to ${him.right.toFixed(2)}, and it starts at ${clear.toFixed(2)}`);
      await t.until(reps, 3); await t.page.waitForTimeout(700); const stood = await jumps(t); check('see: nothing on it jumps while the numbers change', stood.length === 1, stood.join(' | ')); const later = await now(t), last = [...later.chart.matchAll(/\d+(?=[,.])/g)].map(m => Number(m[0])).at(-1); check('see: every rep it counts is on the chart', last === later.counted, `${later.chart} Counted ${later.counted}`); const bad = await clash(t); check('see: nothing runs into it', !bad.length && !later.rolls, bad.join(', ') || (later.rolls ? 'it has to scroll' : 'all clear'));
      const plot = await t.page.locator('#see canvas').boundingBox(); await t.page.mouse.move(plot.x + plot.width * 0.6, plot.y + plot.height / 2); await t.page.waitForTimeout(200); const tip = await t.page.locator('.tip').textContent(); check('see: the mouse finds out when that was, and how far along', /^[45]\.\d s ago, (\d+%|not seen)$/.test(tip), tip); await t.page.mouse.move(400, 400); await t.page.waitForTimeout(100); check('see: that goes when the mouse does', await t.page.isHidden('.tip'));
      await t.page.click('#swap'); await t.page.waitForTimeout(500); const swapped = await now(t), other = await clash(t); check('see: with the views swapped, it stands on the small athlete', swapped.panel.b === swapped.stage.t && swapped.stage.b === swapped.bar.t && !swapped.slot && !other.length, `${JSON.stringify({ panel: swapped.panel, athlete: swapped.stage, button: swapped.bar })} ${other.join(', ')}`); await t.shot('see-swapped'); await t.page.click('#swap'); await t.page.waitForTimeout(300);
      const light = await legible(t, '#see', ', .tell > *, figcaption, .plot > span, .when span'), dim = light.filter(([, k]) => k < 4.5); check('see: every word on it is easy to read', !dim.length && light.length > 10, dim.map(([w, k]) => `${w} ${k.toFixed(1)}`).join(', ') || `${light.length} pieces, the least clear ${Math.min(...light.map(([, k]) => k)).toFixed(1)}`);
      await t.until(() => document.body.dataset.view === 'rest'); check('see: it makes way while you rest', !(await now(t)).open && !(await t.page.isVisible('#to-see'))); await t.page.click('#skip'); await t.until(() => document.body.dataset.view === 'live'); await t.page.waitForTimeout(400); check('see: it’s back for the next set', (await now(t)).open);
      await t.page.focus('#to-see'); await t.page.keyboard.press(' '); await t.page.waitForTimeout(500); const shut = await now(t); check('see: closing it puts everything back', !shut.open && shut.button === 'See what it sees' && isDeepStrictEqual([shut.camera, shut.bar], [off.camera, off.bar]), JSON.stringify([shut.camera, shut.bar])); await clean('see', t); await t.browser.close();
    };
    const phone = async () => {
      const t = await open({ context: small, search: '?still&test&demo&see' }); await tidy(t); await t.ready(); await t.until(() => document.body.hasAttribute('data-see')); await watch(t); await t.until(reps, 2); await t.page.waitForTimeout(600); const on = await now(t), bad = await clash(t), stood = await jumps(t); const moved = Math.max(...stood[0].match(/\d+/g).map((v, i) => Math.max(...stood.map(s => Number(s.match(/\d+/g)[i]))) - Math.min(...stood.map(s => Number(s.match(/\d+/g)[i]))))); check('see on a phone: nothing on it jumps while the numbers and the words change', moved <= 4 && stood.length < 3, stood.join(' | ')); await t.shot('see-phone');
      check('see on a phone: the link opens the demo with it', on.open && on.button === 'Hide', short(on)); check('see on a phone: it takes the athlete’s place, down to the words', !on.stage && !on.swap && on.panel.l > 5 && on.panel.r < 385 && on.bar.b < on.words.t + 56 && on.bar.b - on.bar.t >= 44 && !bad.length && !on.rolls, `${JSON.stringify({ panel: on.panel, button: on.bar, words: on.words })} ${bad.join(', ')}${on.rolls ? ' it has to scroll' : ''}`); check('see on a phone: all of the picture is in it, with both meters and the chart', whole(on) && on.meters.length === 2 && on.line[1] > 0.97, short(on));
      await t.until(() => document.getElementById('wrong').hidden, null, 30000); await t.page.tap('#to-see'); await t.page.waitForTimeout(500); const shut = await now(t), rest = await clash(t); await t.shot('see-phone-closed'); check('see on a phone: closing it brings the athlete back, with the button under the small picture', !shut.open && !!shut.stage && shut.button === 'What it sees' && shut.bar.t === shut.camera.b && !rest.length, `${JSON.stringify({ picture: shut.camera, button: shut.bar })} ${rest.join(', ')}`); await clean('see on a phone', t); await t.browser.close();
    };
    const free = async () => {
      const t = await open({ context: { ...big, reducedMotion: 'reduce' }, search: '?still&test&demo=free&see' }); await tidy(t); await t.ready(); await t.until(() => document.body.hasAttribute('data-see')); await t.page.waitForTimeout(600); const first = await now(t); check('see in free mode: it says what it needs to learn your movement', /Do three reps of anything/.test(first.text) && first.meters.length === 1, first.text.slice(0, 200));
      await t.until(reps, 4); await t.page.waitForTimeout(700); const on = await now(t), bad = await clash(t); await t.shot('see-free'); check('see in free mode: then it draws it', !/Do three reps/.test(on.text) && /learned from you/.test(on.text) && on.line[1] > on.line[0], short(on)); check('see with reduced motion: the chart stays where it is', /12 seconds across/.test(on.text) && !/ now/.test(on.text), on.text.slice(-260)); check('see in free mode: nothing runs into it', !bad.length, bad.join(', ') || 'all clear'); await clean('see in free mode', t); await t.browser.close();
    };
    const eye = async () => {
      const t = await open({ ...filmed(await film(chromium, root, `${opt.shots}/see.mjpeg`, [empty(6), comes, stands(4), squats(7)])), search: '?still&test&see' }); await t.ready(); await tidy(t); await start(t, 'squat', 12, 'hall'); await t.until(() => / ms each/.test(document.querySelector('#readout p + p').textContent), null, 60000);
      await t.until(() => /can’t see anybody/.test(document.getElementById('see')?.innerText), null, 40000); const none = await now(t); check('see the camera check: nobody there, and it says so', none.meters.length === 1 && none.meters[0].now < 30 && !none.chart, none.meters[0].says); await t.until(() => Number(document.querySelector('#see [role=meter]').ariaValueNow) > 70 && document.body.dataset.phase === 'framing', null, 40000); const found = await now(t), bad = await clash(t); await t.shot('see-check'); check('see the camera check: then there’s somebody', found.meters.length === 1 && !bad.length, `${short(found)} ${bad.join(', ')}`); await frames(t); await t.until(() => document.body.dataset.big === 'athlete', null, 40000); await t.page.waitForTimeout(1800); const over = await first(t); check('see with a camera: it has its full size the moment the workout takes over', over.length === 1, over.join(' | '));
      await t.until(reps, 3); await t.page.waitForTimeout(600); await busy(t, 45); const on = await now(t), [, real] = (await t.text('readout')).match(/(\d+) ms each/), [, says] = on.text.match(/Finding you takes (\d+) ms/) ?? []; await t.shot('see-camera'); check('see with a camera: the picture, both meters and the chart', whole(on) && on.meters.length === 2 && on.meters.every(m => m.now >= 45) && on.line[1] > 0.97, short(on)); const hid = await behind(t); check('see with a camera: neither he nor the plates go behind the panel', Object.keys(hid).length === 2 && Object.values(hid).every(v => v < 3), JSON.stringify(hid)); check('see with a camera: it’s as fast as it says', Math.abs(says / real - 1) < 0.5, `it says ${says} ms, and ${real} were measured`);
      const dots = await t.page.evaluate(() => { const c = document.getElementById('camera'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] < 150 && d[i + 1] > 200 && d[i + 2] > 170 && d[i + 1] - d[i] > 80) n++; return n; }); check('see with a camera: the points are on the picture', dots > 60, `${dots} mint pixels`); await clean('see with a camera', t); await t.browser.close();
    };
    const dark = async () => {
      const t = await open({ ...filmed(await film(chromium, root, `${opt.shots}/see-dark.mjpeg`, [stands(4), squats(6)], { light: 0.02 })), search: '?still&test&see' }); await t.ready(); await tidy(t); await start(t); await t.until(reps, 2, 90000); await t.page.waitForTimeout(600); const on = await now(t), bad = await clash(t); await t.shot('see-dark');
      /* how much the still wall on both sides flickers from one picture to the next, for all the light there is */ const grain = await t.page.evaluate(async () => { const c = document.getElementById('camera'), { width: w, height: h } = c, n = Math.round(w * 0.12), by = [0, 0], light = [0, 0], take = () => [0, w - n].map(x => c.getContext('2d').getImageData(x, 0, n, h).data); let old = take(); for (let k = 0; k < 6; k++) { await new Promise(r => setTimeout(r, 250)); const now = take(); now.forEach((d, i) => { for (let j = 1; j < d.length; j += 28) { by[i] += Math.abs(d[j] - old[i][j]); light[i] += d[j]; } }); old = now; } return by.map((v, i) => (v / light[i]) * 100); }), names = await t.page.locator('.halves span').allTextContents();
      check('see in the dark: the camera’s picture next to the cleaned one', await t.page.isVisible('.halves') && names.join() === 'Camera,Cleaned' && grain[1] < grain[0] * 0.75, `grain ${grain.map(v => v.toFixed(1)).join(' and ')}`); check('see in the dark: it says that it cleans the picture', /cleans the picture first/.test(on.text) && !bad.length, bad.join(', ') || on.text.slice(-230)); await clean('see in the dark', t); await t.browser.close();
    };
    /** How many pictures the tracker gets through with the panel open and closed, turn by turn. */
    const cost = async () => {
      const t = await open({ ...filmed(`${opt.shots}/see.mjpeg`), search: '?still&test', init: () => { window.looks = 0; const send = Worker.prototype.postMessage; Worker.prototype.postMessage = function (m, ...rest) { if (m?.shot && 'at' in m) looks++; return send.call(this, m, ...rest); }; } }); await t.ready(); await tidy(t); await start(t, 'squat', 20); await t.until(() => document.body.dataset.phase === 'framing', null, 60000); await t.page.click('#anyway'); await t.until(reps, 1, 60000);
      await t.page.click('#to-see'); await t.page.waitForTimeout(1500); const rate = [[], []]; for (let i = 0; i < 10; i++) { const on = await t.page.evaluate(() => Number(document.body.hasAttribute('data-see'))); rate[on].push(await t.page.evaluate(async () => { const a = looks, from = performance.now(); await new Promise(r => setTimeout(r, 4000)); return ((looks - a) / (performance.now() - from)) * 1000; })); await t.page.click('#to-see'); await t.page.waitForTimeout(500); }
      const [off, on] = rate.map(l => l.reduce((a, b) => a + b, 0) / l.length); check('see: the tracker is no more than 5% slower with it open', on > off * 0.95, `${on.toFixed(1)} pictures a second with it, ${off.toFixed(1)} without`); await t.browser.close();
    };
    await Promise.all([demo(), phone(), free()]); await Promise.all([eye(), dark()]); await cost();
  },

  /** Every screen fits in every window, a phone on its side included, and nothing lies on top of anything else. */
  async fits() {
    const { empty, comes, stands, squats } = SCENES, sizes = [...COMPUTERS, ...PHONES], past = JSON.stringify([1, 3, 8].map(d => ({ at: Date.now() - d * 864e5, kind: 'workout', room: 'hall', reps: 15, rows: [{ name: 'Squat', count: '3 sets', more: '' }], sets: [50, 55, 60].map(kg => ({ ex: 'squat', reps: 5, kg, kit: 'bar' })) })));
    const looks = t => async what => { const said = []; for (const [width, height] of sizes) { await t.page.setViewportSize({ width, height }); await t.page.waitForTimeout(350); const bad = await clash(t); if (bad.length) { said.push(`${width}x${height}, ${await t.page.evaluate(() => `${document.body.dataset.view} ${document.body.dataset.phase}${document.body.dataset.held === undefined ? '' : ' held'}, “${document.getElementById('words').textContent}”`)}: ${bad.slice(0, 5).join(', ')}${bad.length > 5 ? ` and ${bad.length - 5} more` : ''}`); await t.shot(`fits-${what.replace(/\W+/g, '-')}-${width}x${height}`); } } check(`fits: ${what}`, !said.length, said.join('; ') || `${sizes.length} sizes`); };
    /** Holds the count at n, and you all the way down. That's as wide as the big number gets. */
    const widest = (t, n) => t.page.evaluate(n => { const w = workout(); if (w.sets) { if (w.set) w.set.reps.length = Math.min(w.set.reps.length, n); window.filled ??= requestAnimationFrame(function fill() { const l = workout()?.set?.reps; while (l && l.length < window.full) l.push(l.at(-1)); requestAnimationFrame(fill); }); window.full = n; } else Object.defineProperty(w, 'reps', { configurable: true, enumerable: true, ...(n ? { get: () => n, set() {} } : { value: 3, writable: true }) }); const css = document.getElementById('flat') ?? document.head.appendChild(Object.assign(document.createElement('style'), { id: 'flat' })); css.textContent = n ? '#count { --squash: 1 !important; }' : ''; }, n);
    const start = async (name, scenes) => {
      const f = filmed(await film(chromium, root, `${opt.shots}/fits-${name}.mjpeg`, scenes)), t = await open({ ...f, context: { viewport: { width: 1280, height: 680 }, permissions: ['camera'] }, search: '?still&test' }); await t.page.addInitScript(past => { localStorage.setItem('fitform.past', past); }, past); await t.page.reload(); await t.ready(); await t.page.addStyleTag({ content: '#readout { visibility: hidden; }' });
      const tap = id => t.page.evaluate(id => document.querySelector(id).click(), id), set = many => t.page.evaluate(many => { for (const [name, v] of Object.entries(many)) { const e = document.querySelector(`input[aria-label=${name}]`); e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); e.dispatchEvent(new Event('change', { bubbles: true })); } }, many);
      return { t, tap, set, look: looks(t) };
    };
    await Promise.all([(async () => {
      const { t, tap, set, look } = await start('rest', [empty(9), comes, stands(3), squats(9)]);
      await tap('#to-build'); await look('picking an exercise'); await tap('[data-to=studio]'); await look('exercises without weight');
      const nobody = () => t.until(() => /can’t see you/.test(document.getElementById('hint').textContent), null, 40000), wide = () => t.page.setViewportSize({ width: 1280, height: 680 }); // on a phone there's no room for the panel during the camera check
      await wide(); await tap('[data-id=pushup]'); await tap('#next'); await tap('#start'); await nobody(); await tap('#to-see'); await t.until(() => document.body.hasAttribute('data-see')); await look('the camera check for the floor, with nobody there and what it sees'); await wide(); await tap('#to-see'); await tap('#back'); await tap('#back'); await tap('[data-to=hall]'); await tap('[data-id=squat]'); await tap('#next'); await look('setting it up'); await set({ Reps: 1, Sets: 2 });
      await tap('#start'); await nobody(); await look('the camera check'); await t.until(() => document.body.dataset.view === 'rest', null, 45000); await t.page.waitForTimeout(900);
      await t.page.evaluate(() => { window.flattest = 0; const see = () => { if (document.body.dataset.view !== 'rest') return; flattest = Math.max(flattest, Math.abs(Number(document.getElementById('count').style.getPropertyValue('--squash')))); requestAnimationFrame(see); }; see(); }); await look('the rest');
      const flattest = await t.page.evaluate(() => window.flattest); check('fits: the clock keeps its shape while you rest, even if you bend down', flattest < 0.05, `${Math.round(flattest * 100)}% flatter`);
      await tap('#end'); await t.page.waitForTimeout(600); await look('the question before it ends'); await t.page.evaluate(() => [...document.querySelectorAll('dialog[open] button')].at(-1).click()); await t.until(() => document.body.dataset.view === 'done', null, 20000); await t.page.waitForTimeout(700); await look('the results');
      await tap('#home'); await t.page.waitForTimeout(600); await tap('#to-past'); await t.until(() => document.body.dataset.view === 'past'); await look('past workouts'); await clean('fits', t); await t.browser.close();
    })(), (async () => {
      const { t, tap, set, look } = await start('set', [squats(5)]); await tap('#to-build'); await tap('[data-to=studio]'); await tap('[data-id=pushup]'); await tap('#next'); await tap('#start'); await t.until(() => document.body.dataset.phase === 'framing' && document.getElementById('hint').textContent, null, 40000); await t.page.waitForTimeout(900); await look('the camera check for the floor'); await t.page.setViewportSize({ width: 1280, height: 680 }); await tap('#to-see'); await t.until(() => document.body.hasAttribute('data-see')); await look('the camera check for the floor, with what it sees'); await tap('#to-see'); await tap('#back'); await tap('#back');
      await tap('[data-to=hall]'); await tap('[data-id=squat]'); await tap('#next'); await set({ Reps: 30 }); await tap('#start'); await t.until(() => document.body.dataset.phase === 'framing', null, 40000); await t.page.waitForTimeout(500); await tap('#to-see'); await look('the camera check, with what it sees'); await tap('#to-see'); await tap('#anyway'); await t.until(() => heard.filter(e => e.type === 'rep').length > 1, null, 40000); await look('a set'); const see = async what => { await tap('#to-see'); await t.until(() => document.body.hasAttribute('data-see')); await look(`${what}, with what it sees`); await tap('#to-see'); }; await see('a set');
      await widest(t, 28); await look('rep 28, all the way down'); await see('rep 28, all the way down'); await widest(t, 0);
      const ends = on => t.page.evaluate(on => { document.body.dataset.phase = on ? 'done' : 'set'; if (on) document.getElementById('words').textContent = 'That’s your set. Shake it out.'; }, on); await ends(true); await look('the moment after the last set'); await ends(false);
      await t.page.evaluate(() => { document.getElementById('wrong').hidden = false; document.getElementById('wrong-what').textContent = 'Not low enough'; document.getElementById('wrong-fix').textContent = 'Take your hips down until they’re level with your knees.'; }); await look('a set with a mistake'); await see('a set with a mistake'); await tap('#pause'); await t.page.waitForTimeout(400); await look('a set on hold');
      await tap('#resume'); await t.page.addStyleTag({ content: '#readout { visibility: visible !important; }' }); const under = []; for (const [width, height] of sizes) { await t.page.setViewportSize({ width, height }); await t.page.waitForTimeout(250); const bad = (await clash(t)).filter(b => /is under/.test(b)); if (bad.length) under.push(`${width}x${height}: ${bad.join(', ')}`); } check('fits: the box with the numbers (?test) blocks no button', !under.length, under.join('; ') || `${sizes.length} sizes`); await t.browser.close();
    })(), (async () => {
      // Free mode counts as far as you go, and jumping jacks go past a hundred.
      const t = await open({ context: { viewport: { width: 1280, height: 680 } }, search: '?still&test&demo=free' }), look = looks(t); await t.page.addStyleTag({ content: '#readout { visibility: hidden; }' }); await t.ready(); await t.until(() => document.body.dataset.phase === 'set' && Number(document.getElementById('number').textContent) > 2, null, 90000);
      await widest(t, 128); await look('128 in free mode, all the way down'); await t.page.setViewportSize({ width: 1280, height: 680 }); await t.page.click('#to-see'); await t.until(() => document.body.hasAttribute('data-see')); await look('128 in free mode, all the way down, with what it sees'); await t.page.click('#to-see');
      // On a phone on its side the exercise stands beside the number, so the number must not push it around.
      const moved = []; for (const [width, height] of PHONES.filter(([w, h]) => w > h)) { await t.page.setViewportSize({ width, height }); for (const n of [8, 28, 128]) { await widest(t, n); await t.page.waitForTimeout(200); const by = await t.page.evaluate(async () => { const at = async k => { document.getElementById('flat').textContent = `#count { --squash: ${k} !important; }`; await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); return document.querySelector('.what').getBoundingClientRect().left; }, up = await at(0); return Math.round(await at(1) - up); }); if (Math.abs(by) > 1) moved.push(`${width}x${height}, ${n}: ${by} px`); } }
      check('fits: on a phone on its side the words beside the number stay where they are', !moved.length, moved.join('; ') || 'they do'); await clean('fits in free mode', t); await t.browser.close();
    })()]);
  },

  /** While you get into place, the small athlete shows you the whole movement, turned the way you should be. */
  async example() {
    const f = filmed(await film(chromium, root, `${opt.shots}/example.mjpeg`, [SCENES.empty(2)])), one = async (name, base) => {
      const t = await open({ ...f, context: { ...base, permissions: ['camera'] }, search: '?still&test' }), said = []; await t.ready(); await t.page.addStyleTag({ content: '#readout { visibility: hidden; }' }); await t.page.click('#to-build');
      for (const [ex, way] of [['squat', 'angle'], ['press', 'angle'], ['pushup', 'side'], ['jack', 'front'], ['situp', 'side']]) {
        await t.page.click(`[data-to=${ex === 'squat' || ex === 'press' ? 'hall' : 'studio'}]`); await t.page.click(`[data-id=${ex}]`); await t.page.click('#next'); await t.page.click('#start'); await t.until(() => document.body.dataset.phase === 'framing' && document.getElementById('hint').textContent, null, 40000); await t.page.waitForTimeout(1600);
        const b = await t.page.evaluate(async () => { const s = fitform(), b = { left: 9, right: -9, top: 9, bottom: -9, side: 0 }, end = performance.now() + 3200; let n = 0; while (performance.now() < end) { await new Promise(r => requestAnimationFrame(r)); const at = s.now.at, cam = s.stage.camera; for (const v of Object.values(at)) { const q = v.clone().project(cam), x = (q.x + 1) / 2, y = (1 - q.y) / 2; b.left = Math.min(b.left, x); b.right = Math.max(b.right, x); b.top = Math.min(b.top, y); b.bottom = Math.max(b.bottom, y); } const l = at['upperArm.L'].clone().sub(at['upperArm.R']).setY(0).normalize(), to = cam.position.clone().sub(at.hips).setY(0).normalize(); b.side += Math.abs(l.dot(to)); n++; } b.side /= n; return b; });
        const whole = b.left > 0.03 && b.right < 0.97 && b.top > 0.02 && b.bottom < 0.98, big = Math.max(b.right - b.left, b.bottom - b.top) > 0.6, turned = way === 'side' ? b.side > 0.88 : way === 'front' ? b.side < 0.3 : b.side > 0.3 && b.side < 0.85;
        if (!(whole && big && turned)) said.push(`${ex}:${whole ? '' : ' cut off'}${big ? '' : ' too small'}${turned ? '' : ' turned wrong'} ${Object.values(b).map(v => v.toFixed(2)).join(' ')}`); if (ex === 'pushup') await t.shot(`${name.replaceAll(' ', '-')}-pushup`);
        await t.page.click('#back'); await t.until(() => document.body.dataset.view === 'build'); await t.page.click('#back'); await t.until(() => document.body.dataset.view === 'pick');
      }
      // Starting anyway goes straight to the set, and then he's back on the big stage, all of him.
      await t.page.click('[data-to=hall]'); await t.page.click('[data-id=squat]'); await t.page.click('#next'); await t.page.click('#start'); await t.until(() => document.body.dataset.phase === 'framing' && document.getElementById('hint').textContent, null, 40000); await t.page.waitForTimeout(900); await t.page.click('#anyway'); await t.until(() => document.body.dataset.big === 'athlete'); await t.page.waitForTimeout(1800); await t.shot(`${name.replaceAll(' ', '-')}-anyway`);
      const on = await reach(t);
      check(`${name}: starting anyway puts him back on the big stage`, on.left > 0.05 && on.right < 0.95 && on.top > 0.08 && on.bottom < 0.9 && on.bottom - on.top < (base === small ? 0.5 : 0.75), Object.values(on).map(v => v.toFixed(2)).join(' '));
      check(`${name}: shows the whole movement, big enough, turned the way you should be`, !said.length, said.join('; ') || 'five exercises'); await clean(name, t); await t.browser.close();
    };
    await Promise.all([one('small athlete on a computer', big), one('small athlete on a phone', small)]);
  },

  /** Somebody who starts squatting while the ring is still closing around them. */
  async rush() {
    const f = filmed(await film(chromium, root, `${opt.shots}/rush.mjpeg`, [SCENES.empty(1), SCENES.comes, SCENES.squats(6)], { width: 480, height: 640 })), t = await open({ ...f, context: { ...small, permissions: ['camera'] }, search: '?still&test' }); await t.ready(); await t.page.addStyleTag({ content: '#readout { visibility: hidden; }' });
    await t.page.evaluate(() => { const wait = window.setTimeout; window.setTimeout = (f, ms, ...rest) => wait(f, ms === 550 ? 9000 : ms, ...rest); }); // the ring takes nine seconds to close
    await t.page.click('#to-build'); await t.page.click('[data-to=studio]'); await t.page.click('[data-id=squat]'); await t.page.click('#next'); await t.page.click('#start'); await t.until(() => document.body.dataset.phase === 'set', null, 60000).catch(() => {}); await t.page.waitForTimeout(1500); await t.shot('rush');
    const on = await reach(t), now = await t.page.evaluate(() => { const at = p => heard.find(e => e.type === 'phase' && e.phase === p)?.at; return { phase: document.body.dataset.phase, big: document.body.dataset.big, after: at('set') - at('ready') }; });
    check('rush: a set can start while the ring is still closing, with all of the athlete on the big stage', now.phase === 'set' && now.big === 'athlete' && now.after < 9000 && on.left > 0.05 && on.right < 0.95 && on.top > 0.08 && on.bottom < 0.62, `${now.phase} ${now.big}, ${Math.round(now.after)} ms after ready, ${Object.values(on).map(v => v.toFixed(2)).join(' ')}`);
    await clean('rush', t); await t.browser.close();
  },

  /** The same person in a dim room, and in one that's as good as black. */
  async dark() {
    const { stands, squats, empty } = SCENES;
    for (const [name, light, scenes] of [['a dim room', 0.05, [empty(3), stands(3), squats(4), stands(2)]], ['a dark room', 0.0026, [stands(4)]]]) {
      const file = await film(chromium, root, `${opt.shots}/${name.replaceAll(' ', '-')}.mjpeg`, scenes, { light }), t = await open({ ...filmed(file), search: '?still&test' }); await t.ready();
      await t.page.click('#to-build'); await t.page.click('[data-to=studio]'); await t.page.click('[data-id=squat]'); await t.page.click('#next'); await t.page.locator('input[aria-label=Reps]').fill('12'); await t.page.click('#start');
      if (light > 0.01) { await t.until(() => heard.filter(e => e.type === 'rep').length > 2, null, 60000).catch(() => {}); check(`${name}: still finds somebody and counts`, (await t.page.evaluate(() => heard.filter(e => e.type === 'rep').length)) > 2, await t.text('readout').then(x => x.match(/(Sees you|Looking).*?(?=Save|$)/)?.[0])); }
      else { await t.until(() => heard.some(e => e.type === 'said' && e.line === 'frame.dark'), null, 60000).catch(() => {}); check(`${name}: asks for light and starts nothing`, /too dark/.test(await t.text('hint')) && !(await t.page.evaluate(() => heard.some(e => e.type === 'rep'))) && (await t.said()).some(s => s.line === 'frame.dark'), await t.text('hint')); }
      await clean(name, t); await t.browser.close();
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
      await clean(name, t); await t.browser.close();
    }
  },

  /** Nothing leaves this device. The page tries every way out it has, and the tracker runs for longer than the minute between its reports to Google. */
  async private() {
    const start = async (name, before) => { const t = await open({ ...filmed(), search: '?still&test', before, quiet: /Content Security Policy|example\.com|ERR_|stays on this device/ }); await t.ready(); await t.page.click('#to-build'); await t.page.click('#next'); await t.page.click('#start'); await t.until(() => / ms each/.test(document.querySelector('#readout p + p').textContent), null, 40000); return t; };
    let off = false; const [t, bare] = await Promise.all([start('locked'), start('the lock off', p => p.route('**/pose.worker*', async r => { const got = await r.fetch(), was = await got.text(), body = was.replace(/throw (new )?TypeError\(`This stays/, 'void TypeError(`This stays'); off = body !== was; await r.fulfill({ response: got, body }); }))]);
    const out = await t.page.evaluate(async () => {
      const at = n => `https://example.com/${n}`, no = f => Promise.race([Promise.resolve().then(f).then(() => 'open', () => 'shut'), new Promise(r => setTimeout(r, 2500, 'shut'))]), tag = (name, set) => new Promise((ok, bad) => { const e = Object.assign(document.createElement(name), { onload: ok, onerror: bad, ...set }); document.head.append(e); });
      return { fetch: await no(() => fetch(at('fetch'))), request: await no(() => new Promise((ok, bad) => { const x = new XMLHttpRequest(); x.onload = ok; x.onerror = bad; x.open('GET', at('xhr')); x.send(); })), beacon: await no(() => { if (!navigator.sendBeacon(at('beacon'), 'x')) throw 0; }), socket: await no(() => new Promise((ok, bad) => { const w = new WebSocket('wss://example.com/socket'); w.onopen = ok; w.onerror = bad; })), picture: await no(() => tag('img', { src: at('picture') })), script: await no(() => tag('script', { src: at('script') })), style: await no(() => tag('link', { rel: 'stylesheet', href: at('style') })), worker: await no(() => new Promise((ok, bad) => { const w = new Worker(URL.createObjectURL(new Blob([`fetch('${at('worker')}').then(() => postMessage(1), () => postMessage(0))`]))); w.onmessage = e => (e.data ? ok() : bad()); w.onerror = bad; })) };
    });
    check('private: the page has no way out', Object.entries(out).every(([k, v]) => v === 'shut' || k === 'beacon') && !t.asked.length, `${Object.entries(out).map(([k, v]) => `${k} ${v}`).join(', ')}${t.asked.length ? `, but it asked ${t.asked.join(', ')}` : ''}`); // a beacon says it went out even when the browser stopped it
    await t.page.waitForTimeout(66000);
    check('private: the tracker reported nothing in over a minute', !t.asked.length, t.asked.join(', ') || 'no requests'); check('private: with the lock off it does report, so this check would notice', off && bare.asked.some(a => /googleapis/.test(a)), bare.asked.join(', ') || 'no requests');
    await clean('private', t); await t.browser.close(); await bare.browser.close();
  },

  async keys() {
    const t = await open(); await t.ready();
    const at = () => t.page.evaluate(() => { const e = document.activeElement; if (e === document.body) return { n: null }; const s = getComputedStyle(e), n = e.getAttribute('aria-label') ?? e.textContent.trim(); return { n, seen: s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) >= 2 || !!e.closest('.dial, .scrub')?.matches(':has(:focus-visible)') }; });
    const path = async n => { const out = []; for (let i = 0; i < n; i++) { await t.page.keyboard.press('Tab'); const x = await at(); if (x.n !== null) out.push(x); } return out; }; // null once Tab has left the page and starts again
    const hello = await path(7), dark = hello.filter(x => !x.seen).map(x => x.n);
    check('keyboard: reaches everything on the first screen, and shows where you are', !dark.length && ['Skip to the content', 'FitForm', 'Set up a workout', 'Free mode', 'Watch a demo'].every(n => hello.some(x => x.n === n)), dark.join(', ') || hello.map(x => x.n).join(', '));
    await t.page.focus('#to-build'); await t.page.keyboard.press('Enter'); const pick = await path(18);
    check('keyboard: reaches every exercise', !pick.some(x => !x.seen) && ['Home', 'Back', 'With weight', 'Deadlift', 'Next: weight and reps'].every(n => pick.some(x => x.n === n)), pick.map(x => x.n + (x.seen ? '' : ' (no outline)')).join(', '));
    await t.page.focus('#next'); await t.page.keyboard.press('Enter'); const build = await path(30);
    check('keyboard: reaches everything in the builder', !build.some(x => !x.seen) && ['Weight', 'Rest', 'Silent', 'Start squat'].every(n => build.some(x => x.n === n)), build.map(x => x.n + (x.seen ? '' : ' (no outline)')).join(', '));
    const poor = [];
    for (const [room, view] of [['hall', 'pick'], ['studio', 'pick'], ['hall', 'build'], ['studio', 'build']]) {
      await t.page.evaluate(() => document.getElementById('home').click()); await t.until(() => document.body.dataset.view === 'hello'); await t.page.click('#to-build'); await t.page.click(`[data-to=${room}]`);
      if (view === 'build') await t.page.click('#next'); await t.page.waitForTimeout(1600); poor.push(...await contrast(t, `${room} ${view}`));
    }
    check('contrast: at least 4.5 to 1, or 3 to 1 for large text', !poor.length, poor.join('; ') || 'all text');
    await clean('keyboard', t); await t.browser.close();
  },
};

/** The demo workout from start to end. */
async function workout(name, options, short = false, also) {
  const t = await open(options); await t.ready();
  if (options.context?.reducedMotion) check(`${name}: goes straight to the first screen`, await t.page.evaluate(() => heard[0].type === 'open' && heard[0].at < 60000 && !ARENA.dark));
  await t.page.evaluate(() => { window.calls = []; document.addEventListener('coach', e => { if (e.detail.type === 'rep') setTimeout(() => calls.push([...document.querySelectorAll('#calls li')].map(l => (l.dataset.call ?? 'dark')).join(' ')), 40); }); });
  await t.page.click('#to-demo'); await also?.(t);
  await t.until(() => heard.some(e => e.type === 'rep' && e.faults.includes('shallow'))); await t.page.waitForTimeout(250);
  check(`${name}: points out the shallow rep`, await t.page.isVisible('#wrong') && (await t.text('wrong-what')) === 'Too shallow', await t.text('wrong-what'));
  await t.until(() => Number(getComputedStyle(document.getElementById('count')).getPropertyValue('--squash')) > 0.6);
  check(`${name}: the lights still say so on the way into the next rep`, (await t.page.$$eval('#calls li', l => l.map(x => x.dataset.call ?? 'dark'))).join(' ') === 'bad good good');
  await t.until(() => document.body.dataset.view === 'rest'); await t.page.waitForTimeout(400);
  // One rep is too shallow, and in two the knees cave in. The first time that happens it could still be the camera's mistake.
  const calls = await t.page.evaluate(() => calls.slice(0, 7)), all = 'good good good', want = [all, 'bad good good', all, 'good dark good', 'good bad good', all, all];
  check(`${name}: three lights say what was right and wrong about each rep`, calls.join() === want.join(), calls.join(', '));
  const flat = await t.page.evaluate(() => document.body.dataset.flat !== undefined);
  check(`${name}: replays the rep to fix while you rest`, flat ? await t.page.isHidden('#replay') : /knees caving in/.test(await t.text('replay-title')), await t.text('replay-title'));
  if (!flat) {
    await t.page.click('[data-look=top]'); await t.page.locator('#scrub').focus(); await t.page.keyboard.press('ArrowRight');
    check(`${name}: scrubbing pauses the replay`, (await t.text('play')) === 'Play replay');
  }
  if (!short) { await t.page.waitForTimeout(900); await t.shot(`${name.replaceAll(' ', '-')}-rest`); await t.until(() => heard.some(e => e.type === 'said' && e.line.startsWith('talk.next')), null, 20000).catch(() => {}); }
  // Straight to the next set. On a slow machine the rest may be over by now.
  const skip = async () => { if (await t.page.evaluate(() => document.body.dataset.view) === 'rest') await t.page.click('#skip', { timeout: 5000 }).catch(() => {}); }; await skip();
  if (short) { await t.page.click('#end'); }
  else {
    await t.until(() => heard.filter(e => e.type === 'summary').length > 1); await t.page.waitForTimeout(500); if (!flat) check(`${name}: with nothing to fix, your last rep plays next to your best one`, (await t.text('replay-title')) === 'Rep 6, next to your best in blue: rep\u00a03', await t.text('replay-title')); await skip();
    await t.until(() => document.body.dataset.view === 'done');
  }
  const rows = await t.page.$$eval('#sets > li', l => l.map(x => x.textContent)), title = await t.text('done-title');
  check(`${name}: ends with the results`, short ? title === '6 reps' : title === '17 reps' && rows.length === 3, `${title}: ${rows.join(' | ')}`);
  if (!short) {
    await t.page.waitForTimeout(1200); await t.shot(`${name.replaceAll(' ', '-')}-done`);
    const at = () => t.page.evaluate(() => { const li = document.querySelector('#sets > [data-open]'), cols = [...li.querySelectorAll('[role=radio]')]; return { set: [...li.parentElement.children].indexOf(li), rep: cols.findIndex(c => c.getAttribute('aria-checked') === 'true'), about: li.querySelector('.about').textContent, calls: cols.map(c => [...c.querySelectorAll('.bulb')].map(b => b.dataset.call ?? 'dark').join(' ')), focus: cols.indexOf(document.activeElement) }; });
    const first = await at(), todo = await t.text('todo-what');
    check(`${name}: says what to work on, and opens the set that shows it`, todo === 'Your knees caved in on 2 of 13 squats.' && first.set === 0 && first.rep === 3 && /knees caving in/.test(first.about), `${todo} Set ${first.set + 1}, rep ${first.rep + 1}: ${first.about}`);
    check(`${name}: every rep has its own lights`, first.calls.join() === 'good good good,bad good good,good good good,good bad good,good bad good,good good good,good good good', first.calls.join(', '));
    const headline = await t.page.evaluate(() => { const r = document.getElementById('done-title').getBoundingClientRect(), s = document.querySelector('.roll').getBoundingClientRect(), t = document.getElementById('todo').getBoundingClientRect(); return { seen: r.top >= s.top - 1 && t.bottom <= s.bottom + 1, gap: Math.round(t.top - r.bottom) }; });
    check(`${name}: opens on the headline and what to work on`, headline.seen, JSON.stringify(headline));
    const broken = await t.page.$$eval('#sets > [data-open] .names i, #sets > [data-open] .names > span:not(.deep, .pace)', l => l.filter(e => { const r = document.createRange(); r.selectNodeContents(e); return new Set([...r.getClientRects()].map(b => Math.round(b.top))).size > 1; }).map(e => e.textContent)); check(`${name}: every name fits on one line`, !broken.length, broken.join(', '));
    const lined = await t.page.evaluate(() => { const li = document.querySelector('#sets > [data-open]'), y = e => { const r = e.getBoundingClientRect(); return (r.top + r.bottom) / 2; }, names = [...li.querySelectorAll('.names > span')].slice(1, 4), bulbs = [...li.querySelectorAll('.col .bulb')].slice(0, 3); return names.map((n, i) => Math.round(y(n) - y(bulbs[i]))); });
    check(`${name}: every light is next to its name`, lined.length === 3 && lined.every(d => Math.abs(d) < 3), lined.join(', '));
    const moving = await t.page.evaluate(async () => { const s = document.getElementById('scrub'), a = Number(s.value); await new Promise(r => setTimeout(r, 900)); return Number(s.value) - a; });
    check(`${name}: the athlete does that rep again`, await t.page.isVisible('#replay') && moving !== 0, `moved by ${moving}`);
    const named = await t.text('replay-title'); check(`${name}: the replay says what went wrong`, named === 'Squat, set 1, rep 4: knees caving in', named); check(`${name}: Show me stays away while that rep is on`, !(await t.page.isVisible('#todo-show')));
    await t.page.locator('#sets [aria-checked=true]').focus(); await t.page.keyboard.press('ArrowRight'); await t.page.keyboard.press('ArrowRight'); const next = await at();
    check(`${name}: arrow keys go through the reps`, next.rep === 5 && next.focus === 5 && /nothing to fix/.test(next.about), `rep ${next.rep + 1}: ${next.about}`); check(`${name}: a rep with nothing to fix plays next to your best one`, /In blue, your best one: rep 7\.$/.test(next.about) && (await t.text('replay-title')) === 'Squat, set 1, rep 6, next to your best in blue: rep\u00a07', await t.text('replay-title'));
    const view = () => t.page.evaluate(() => document.querySelector('[data-look][aria-pressed=true]')?.dataset.look), sides = [await view()]; await t.page.click('[data-look=top]'); await t.page.locator('#sets [aria-checked=true]').focus(); await t.page.keyboard.press('ArrowRight'); sides.push(await view()); await t.page.keyboard.press('ArrowLeft'); check(`${name}: it’s seen from the side, until you choose a view yourself`, sides.join() === 'side,top', sides.join(', '));
    await t.page.locator('#sets .fold').nth(2).click(); const third = await at(); check(`${name}: opening another set closes this one`, third.set === 2 && /swinging the weight/.test(third.about) && (await t.page.$$('#sets > [data-open]')).length === 1, `set ${third.set + 1}: ${third.about}`);
    await t.page.click('#todo-show'); const back = await at(); check(`${name}: Show me goes back to it`, back.set === 0 && back.rep === 3 && back.focus === 3, `set ${back.set + 1}, rep ${back.rep + 1}, the keys go on from rep ${back.focus + 1}`);
    const more = await t.page.evaluate(async () => { const r = document.querySelector('.roll'), next = () => new Promise(f => requestAnimationFrame(() => requestAnimationFrame(f))), long = r.scrollHeight - r.clientHeight > 8; r.scrollTop = 0; await next(); const top = r.dataset.more !== undefined; r.scrollTop = 1e5; await next(); return { long, top, end: r.dataset.more !== undefined }; }); check(`${name}: shows when there's more below`, more.top === more.long && !more.end, JSON.stringify(more));
    const fits = await t.page.evaluate(() => { const r = document.getElementById('again').getBoundingClientRect(), p = document.getElementById('replay').getBoundingClientRect(); return { below: r.bottom <= innerHeight, wide: document.documentElement.scrollWidth <= innerWidth && p.right <= innerWidth && p.left >= 0, small: [...document.querySelectorAll('#sets [data-open] [role=radio], #sets .fold, #replay button')].filter(b => { const s = b.getBoundingClientRect(); return s.height < 24 || s.width < 24; }).length }; });
    check(`${name}: the buttons stay in view and are big enough to hit`, fits.below && fits.wide && !fits.small, JSON.stringify(fits));
    const said = await t.said(), keys = said.map(s => s.line), d = delays(said), lost = inOrder(keys, ['intro.squat', 'ready', 'count.1', 'cue.shallow', 'count.2', 'praise.fixed', 'count.3', 'cue.knees', 'last', 'count.6', 'set.done', 'talk.all.6', 'next.last', 'count.6', 'intro.curl', 'cue.swing', 'last', 'finish']);
    check(`${name}: says the right things in order`, !lost, lost ? `no ${lost} in ${keys.join(' ')}` : `${keys.length} lines`);
    if (options.init) { const news = await t.page.isVisible('#news') && await t.text('news'); check(`${name}: the coach ends with the new best`, keys.slice(keys.indexOf('finish')).join() === 'finish,finish.best' && news === 'New best: squat with 100 kg. It was 60.', `${keys.slice(keys.indexOf('finish')).join(', ')}, ${news}`); }
    check(`${name}: cues start within 200 ms`, d.length > 10 && d.at(-1) <= 200, `median ${Math.round(d[d.length >> 1])} ms, slowest ${Math.round(d.at(-1))} ms (${said.filter(s => !s.waited).sort((a, b) => b.delay - a.delay)[0]?.line}), ${d.length} cues`);
  }
  await clean(name, t); await t.browser.close();
}

/** The coach pointing out a mistake. It has a set of its own, because taking a picture holds a machine without a graphics card up for so long that the coach misses part of the next reps. */
async function mistake(name, options) {
  const t = await open(options); await t.ready(); await t.page.click('#to-demo'); await t.until(() => heard.some(e => e.type === 'rep' && e.faults.includes('shallow'))); await t.page.waitForTimeout(1500); await t.shot(`${name.replaceAll(' ', '-')}-mistake`); await t.browser.close();
}

/** Compares each piece of text with what is really behind it, from two pictures: one with the words and one without. */
async function contrast(t, where) {
  const spots = await t.page.evaluate(() => [...document.querySelectorAll('button:not(:has(b, span)), p:not(:has(b, span)), h1, h2, h3, output, .dial > span:first-child, th, td > span, .fold > *, .about > *, .month-sum > *, .day ul > li > *, .course .names > span')].filter(e => e.checkVisibility({ opacityProperty: true, visibilityProperty: true }) && e.textContent.trim() && !e.matches('.unseen, .unseen *') && e.getClientRects().length && (r => { const box = e.closest('.roll')?.getBoundingClientRect(); return !box || r.top >= box.top && r.bottom <= box.bottom - 40; })(e.getBoundingClientRect())).map(e => { const all = document.createRange(); all.selectNodeContents(e); const r = all.getBoundingClientRect(), s = getComputedStyle(e); return { text: e.textContent.trim().slice(0, 28), x: r.x, y: r.y, w: r.width, h: r.height, ink: s.color, size: parseFloat(s.fontSize), bold: Number(s.fontWeight) >= 700 }; }));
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
  }, { picture, spots, where });
}

/** For each piece of text inside `where`, its contrast with the most awkward pixel right behind it. */
async function legible(t, where, more = '') {
  const spots = await t.page.evaluate(([where, more]) => [...document.querySelectorAll(where)].flatMap(b => [...b.querySelectorAll(`.say .line, h2:not(.say), p, button, output, .to-go, .dial > span:not(.rail), dt, dd span, .who${more}`), ...(b.matches('p') ? [b] : [])]).filter(e => e.checkVisibility({ opacityProperty: true, visibilityProperty: true }) && Number(getComputedStyle(e.closest('.beat, #cue') ?? e).opacity) > 0.9 && !e.disabled && e.textContent.trim() && !e.matches('.unseen, .go')).map(e => { const r = document.createRange(); r.selectNodeContents(e); const b = r.getBoundingClientRect(), s = getComputedStyle(e), on = e.closest('.ride')?.querySelector('.base').getBoundingClientRect().bottom; return { text: e.textContent.trim().slice(0, 26), x: b.x, y: b.y, w: b.width, h: Math.min(b.bottom, on === undefined ? Infinity : on - 2) - b.y, ink: e.matches('.who') ? s.fill : s.color }; }), [where, more]); // two headlines stand on the hip's line on purpose, so there it looks above the line
  await t.pen(true); await t.page.addStyleTag({ content: '.gone :is(.beat, #cue) * , .gone #cue { color: transparent !important; text-shadow: none !important; text-decoration-color: transparent !important; } .gone .go { visibility: hidden; } .gone :is(.bench, #see) :is(h2, p, a, button, output, small, span, dt, dd, b, figcaption) { color: transparent !important; text-decoration-color: transparent !important; } .gone .who, .gone .who tspan { fill: transparent !important; } .gone .points i { visibility: hidden; }' }); await t.page.evaluate(() => document.body.classList.add('gone')); await t.page.waitForTimeout(500);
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
  await t.ready(); await t.page.waitForTimeout(700); await t.page.evaluate(() => { freeze.on = true; sized = 0; window.roomed = []; new MutationObserver(() => { if (heard.some(e => e.type === 'started')) roomed.push(Math.round(performance.now() - heard.find(e => e.type === 'started').at)); }).observe(document.body, { attributes: true, attributeFilter: ['style'] }); }); await t.page.click('#to-build'); // opening the builder loads the tracker
  await t.page.click('[data-to=studio]');
  await t.page.click('[data-id=squat]'); await t.page.click('#next');
  await t.page.locator('input[aria-label=Reps]').fill(String(reps)); await t.page.locator('input[aria-label=Sets]').fill('2');
  await t.page.click('#start');
  await t.until(() => heard.some(e => e.type === 'summary'), null, 75000).catch(() => {}); const froze = await t.page.evaluate(() => { freeze.on = false; return { ...freeze, sized }; }); await t.page.waitForTimeout(3000); await t.shot('camera-rest');
  const said = await t.said(), d = delays(said), seen = delays(said, 'fromFrame'), set = await t.page.evaluate(() => heard.find(e => e.type === 'summary')?.summary), each = await t.page.evaluate(() => heard.filter(e => e.type === 'rep').map(({ rep: r, faults }) => `${r.extreme.toFixed(0)}° deep, ${r.far.lean.toFixed(0)}° lean${faults.length ? ` (${faults.join()})` : ''}, unseen ${r.missed.toFixed(0)}, gap ${r.gap.toFixed(2)}`));
  console.log(`     heard: ${said.map(s => s.text).join(' ')}`);
  console.log(`     each rep: ${each.join('; ')}`);
  check('real clip: counts every rep', set?.reps === reps && set.notCounted === 0, `${set?.reps} of ${reps}, ${set?.notCounted} not counted`);
  check('real clip: nothing holds up the page, from loading the tracker to the end of the set', froze.ours < 50 || opt.tracker === 'page', `our code never held it longer than ${Math.round(froze.ours)} ms${froze.what && ` (${froze.what})`}. Longest gap from anything on this machine: ${Math.round(froze.worst)} ms, after ${froze.after}`);
  const roomed = await t.page.evaluate(() => window.roomed); check('real clip: the page has made room for the camera’s picture before the workout starts', !roomed.length, roomed.length ? `it did so ${roomed.join(', ')} ms after` : 'it had');
  check('real clip: the canvas keeps its size, because changing it waits for everybody who uses the graphics card, the tracker too', froze.sized === 0, `${froze.sized} changes`);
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
  await clean('real clip', t); await t.browser.close();
}

try {
  const names = opt.clip ? [] : opt.only ? opt.only.split(',').flatMap(n => (tests[n] ? [n] : Object.keys(tests).filter(k => k.startsWith(n)))) : Object.keys(tests), run = async n => { try { await tests[n](); } catch (e) { check(`${n}: finished`, false, e.message.split('\n')[0]); } };
  if (opt.clip) await camera();
  // A few at a time, so timings stay honest on a small machine.
  const queue = [...names]; for (const n of ['homeSpeed', 'homeFirst', 'homeStory']) if (queue.includes(n)) { queue.splice(queue.indexOf(n), 1); await run(n); } // these measure time, so nothing else runs beside them
  await Promise.all(Array.from({ length: 3 }, async () => { for (let n; (n = queue.shift()); ) await run(n); }));
} finally { await server.off(); }
console.log(failures.length ? `\n${failures.length} failed: ${failures.join(', ')}` : '\nAll passed');
process.exit(failures.length ? 1 : 0);
