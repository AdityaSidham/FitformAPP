// The app with a clock that only goes on when it's told to, so films and pictures of it come out the same on any computer, however slow.
// Its camera sees the site's own athlete, so there's no real person in any of them. Everything else is the app at work: its tracker, its counting, its corrections.
import { chromium } from 'playwright';
import { createServer } from 'vite';

export const root = new URL('..', import.meta.url).pathname, out = `${root}../.github/readme`;
export const launch = () => chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--autoplay-policy=no-user-gesture-required'] });
export async function site() { const s = await createServer({ root, logLevel: 'error', server: { port: 0, host: '127.0.0.1', hmr: false, watch: null } }); await s.listen(); return { url: `http://127.0.0.1:${s.httpServer.address().port}`, close: () => s.close() }; }

/** The room with the camera. What comes back takes a picture of somebody that far into a squat, from 0 to 1. */
export async function studio(browser, url, { size = [960, 720], quality = 'high', kg = 60, view = {} } = {}) {
  const page = await browser.newPage({ viewport: { width: size[0], height: size[1] } }), at = `${url}/studio`;
  await page.route(at, r => r.fulfill({ contentType: 'text/html', body: '<!doctype html><canvas></canvas>' })); await page.goto(at);
  await page.evaluate(async ([[w, h], quality, kg, more]) => {
    const { Show } = await import('/src/scene/show.ts'), { LOW } = await import('/src/ui/rep.ts'), show = await Show.make(document.querySelector('canvas'), 'woman', true, quality, true, 'studio'), kit = kg ? { how: 'back', kg } : { how: 'none', kg: 0 };
    show.resize(w, h); show.room('studio', true); show.perform('squat', kit, LOW); show.weight.set(kit, true); show.weight.grip = kg ? 1 : 0; const view = { turn: 33, rise: 5, far: 5.5, look: 0.98, aside: 0, up: 0, ...more };
    show.hold(0); show.view(view, true); for (let i = 0; i < 20; i++) show.tick(0.03);
    window.shoot = async bend => { show.hold(bend); show.view(view, true); show.tick(1 / 30); const b = await new Promise(r => show.stage.renderer.domElement.toBlob(r, 'image/jpeg', 0.92)), a = new Uint8Array(await b.arrayBuffer()); let s = ''; for (let i = 0; i < a.length; i += 8192) s += String.fromCharCode(...a.subarray(i, i + 8192)); return `data:image/jpeg;base64,${btoa(s)}`; };
  }, [size, quality, kg, view]);
  return bend => page.evaluate(b => window.shoot(b), bend);
}

/** The app. `high` shows it the way a computer with a good graphics card does. On a `first` visit the clock stops just before the opening. */
export async function app(browser, url, { context = {}, size = [960, 720], search = '', high = true, saved = {}, first = false } = {}) {
  const page = await browser.newPage(context); page.on('pageerror', e => { console.error(e); process.exitCode = 1; });
  await page.addInitScript(([[w, h], high, saved, first]) => {
    for (const [k, v] of Object.entries(saved)) localStorage.setItem(k, v); if (high) Object.defineProperty(navigator, 'hardwareConcurrency', { get: () => 8 });
    const later = setTimeout.bind(window), again = setInterval.bind(window), onDraw = requestAnimationFrame.bind(window), clock = performance.now.bind(performance), zero = Date.now() - clock(), timers = new Map(), draws = new Map(), looks = [], born = new Map();
    let still = false, now = clock(), id = 0, open = 0; const time = () => (still ? now : (now = clock()));
    performance.now = time; Date.now = () => Math.round(zero + time());
    window.setTimeout = (f, ms = 0, ...a) => { timers.set(++id, { at: time() + Math.max(0, Number(ms) || 0), run: () => f(...a) }); return id; };
    window.setInterval = (f, ms = 0, ...a) => { timers.set(++id, { at: time() + Math.max(4, ms), every: Math.max(4, ms), run: () => f(...a) }); return id; };
    window.clearTimeout = window.clearInterval = i => { timers.delete(i); };
    window.requestAnimationFrame = f => { draws.set(++id, f); return id; }; window.cancelAnimationFrame = i => { draws.delete(i); };
    const ring = () => { for (let next; (next = [...timers].filter(([, t]) => t.at <= now).sort((a, b) => a[1].at - b[1].at)[0]); ) { const [i, t] = next; if (t.every) t.at = Math.max(t.at + t.every, now - 1000); else timers.delete(i); t.run(); } };
    const draw = () => { const list = [...draws.values()]; draws.clear(); for (const f of list) f(now); };
    again(() => { if (!still) { time(); ring(); } }, 4); (function live() { onDraw(() => { still ||= first && document.body?.dataset.opens === ''; if (!still) { time(); draw(); } live(); }); })();

    // The camera. It only sends a picture when something is drawn, so until the clock stops it's drawn over and over.
    const film = Object.assign(document.createElement('canvas'), { width: w, height: h }), g = film.getContext('2d'); let last = null; g.fillRect(0, 0, w, h);
    navigator.mediaDevices.getUserMedia = async () => { again(() => { if (!still && last) g.drawImage(last, 0, 0, w, h); }, 33); return film.captureStream(30); };
    const cut = createImageBitmap.bind(window); window.createImageBitmap = async (from, ...more) => { open++; try { return await cut(from instanceof HTMLVideoElement ? film : from, ...more); } finally { later(() => { open--; }, 0); } };
    HTMLVideoElement.prototype.requestVideoFrameCallback = f => looks.push(f);
    window.Worker = class extends Worker { constructor(...a) { super(...a); super.addEventListener('message', () => { later(() => { open--; }, 0); }); } postMessage(...a) { open++; super.postMessage(...a); } };
    AudioContext.prototype.decodeAudioData = () => Promise.reject(new Error('filming')); // without sound, a line takes as long as it has letters

    const wait = ms => new Promise(r => { later(r, ms); }), quiet = async () => { for (let calm = 0; calm < 3; ) { await wait(2); calm = open > 0 ? 0 : calm + 1; } };
    Object.assign(window, {
      freeze: () => { still = true; },
      show_: async src => { const im = new Image(); im.src = src; await im.decode(); last = im; g.drawImage(im, 0, 0, w, h); for (let i = 0; i < 2; i++) await new Promise(r => { onDraw(r); }); },
      /** Lets `ms` go by, all at once. Then the tracker looks, the app draws, and everything that moves with CSS is put where it would be by then. */
      async step(ms, seen) {
        now += ms; ring(); for (const f of looks.splice(0)) f(now, {}); await quiet(); window.seen = seen; draw(); await quiet();
        for (const a of document.getAnimations()) { if (a.timeline !== document.timeline) continue; if (!born.has(a)) { born.set(a, now); a.pause(); } const at = now - born.get(a), end = Number(a.effect.getComputedTiming().endTime); if (at >= end) a.finish(); else a.currentTime = at; }
      },
    });
  }, [size, high, saved, first]);
  await page.goto(`${url}/?test&sharp${search}`); await page.addStyleTag({ content: '#readout { display: none !important; }' });
  const until = async (f, most = 120_000) => { for (const end = Date.now() + most; !(await page.evaluate(f)); ) { if (Date.now() > end) throw new Error(`waited too long for ${f}`); await new Promise(r => setTimeout(r, 60)); } }; // Playwright's own waiting uses the page's clock
  await until(first ? () => document.body.dataset.opens === '' : () => !!(window.home && window.fitform?.()));
  return {
    page,
    until,
    /** What the camera sees from now on. */
    show: src => page.evaluate(src => window.show_(src), src),
    /** From here on, time only goes by in steps. */
    freeze: () => page.evaluate(() => {
      window.freeze(); const { stage } = window.fitform(), pen = stage.draw.bind(stage), { renderer } = stage;
      stage.draw = dt => { const { render } = renderer; if (!window.seen) renderer.render = () => {}; try { pen(dt); } finally { renderer.render = render; } }; // the camera, the crowd and the lamps keep going when nobody looks. Only the drawing is left out
    }),
    /** Lets `ms` go by, and draws what's there then if somebody's looking. */
    step: (ms, seen = false) => page.evaluate(([ms, seen]) => window.step(ms, seen), [ms, seen]),
  };
}
