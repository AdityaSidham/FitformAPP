// Draws the home page's pictures with the site's own athlete, so they always match the live ones.
//   node tools/pictures.mjs              all of them
//   node tools/pictures.mjs arena moves  just those: arena, beats, moves, steps, empty, first, share, readme
// Makes public/home/*.webp and src/ui/pictures.json, which says how big the cut-outs are and where hip and knee are in each beat.
// `share` makes the pictures other sites show with a link: public/preview.jpg for the app and .github/readme/social-preview.jpg for the repository.
// `readme` makes the README's banner.jpg, and steps.jpg from the pictures `steps` made.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const root = new URL('..', import.meta.url).pathname, wanted = process.argv.slice(2);
mkdirSync(`${root}public/home`, { recursive: true });
const server = await createServer({ root, logLevel: 'error', server: { port: 0, host: '127.0.0.1', hmr: false, watch: null } }); await server.listen();
const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), jobs = [];
/** One group of pictures. Each gets a page of its own, so nothing is left over from the one before. */
const part = (name, draw) => { if (!wanted.length || wanted.includes(name)) jobs.push(async () => { const page = await athlete(); await draw(page); await page.close(); }); };
/** Draws what's waiting, three groups at a time. */
const drawn = () => Promise.all([1, 2, 3].map(async () => { for (let job; (job = jobs.shift()); ) await job(); }));

/** A page with the athlete on it, ready for pictures. */
async function athlete() {
  const page = await browser.newPage(); page.on('pageerror', e => { console.error(e); process.exitCode = 1; });
  await page.route('**/blank', r => r.fulfill({ contentType: 'text/html', body: '<!doctype html><canvas id="c"></canvas>' })); await page.goto(`http://127.0.0.1:${server.httpServer.address().port}/blank`);
  await page.evaluate(ATHLETE); return page;
}
const ATHLETE = async () => {
  Object.defineProperty(window, 'devicePixelRatio', { value: 2 }); // everything is drawn twice as big, which smooths the edges
  await import('/node_modules/@fontsource-variable/anybody/standard.css'); await document.fonts.load('800 40px "Anybody Variable"');
  const [{ Show }, { beat, LOW, SIGNS }, { gear }, { quiet }] = await Promise.all([import('/src/scene/show.ts'), import('/src/ui/rep.ts'), import('/src/engine/exercises.ts'), import('/src/scene/follow.ts')]), show = await Show.make(document.querySelector('#c'), 'man', false, 'high', true, 'hall'), { stage } = show, draw = stage.draw.bind(stage);
  await show.prepare();
  Object.assign(window, { show, beat, LOW, SIGNS, quiet, gear,
    size(w, h) { show.resize(w, h); },
    /** Lets everything come to rest without drawing it. */
    settle(n = 70) { stage.draw = () => {}; for (let i = 0; i < n; i++) show.tick(0.03); stage.draw = draw; },
    /** The picture, at the size it was asked for. */
    async take(quality, from) {
      const c = from ?? stage.renderer.domElement, out = Object.assign(document.createElement('canvas'), { width: Math.round(c.width / 2), height: Math.round(c.height / 2) }), x = out.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(c, 0, 0, out.width, out.height);
      const blob = await new Promise(r => out.toBlob(r, 'image/webp', quality)); return btoa(Array.from(new Uint8Array(await blob.arrayBuffer()), b => String.fromCharCode(b)).join(''));
    },
  });
};
const save = (name, data) => { const b = Buffer.from(data, 'base64'); writeFileSync(`${root}public/home/${name}.webp`, b); console.log(`${name}.webp  ${Math.round(b.length / 1024)} KB`); };
const file = `${root}src/ui/pictures.json`; let facts = {}; try { facts = JSON.parse(readFileSync(file, 'utf8')); } catch { /* the first time */ }

/* The arena, on screen while the 3D loads, so it has to line up with it: dark and empty where the opening is about to play, or with the athlete. */
part('arena', async page => { for (const who of [null, 'man', 'woman']) for (const [name, w, h, more] of [['arena', 2200, 1000, { aside: 0.225, up: 0 }], ['arena-tall', 800, 1067, { aside: 0, up: 0.2, far: 5.7 * 1.45, rise: 8 }]]) {
  save(`${name}-${who ? `${who}-bar` : 'dark'}`, await page.evaluate(async ([who, w, h, more]) => {
    const seat = { ...beat(0).view, ...more }, kit = { how: 'back', kg: 100 }; await show.cast(who ?? 'man'); size(w, h); show.perform('squat', kit, LOW); show.weight.set(kit, true); show.weight.grip = 1;
    if (!who) { const { opening } = await import('/src/scene/opening.ts'), o = opening(show, () => seat); show.tick(0.001); const picture = await take(0.74); o.skip(); return picture; }
    show.hold(0); show.view(seat, true); show.stage.sign(SIGNS[0], more.aside ? quiet(0) : 0); settle(); show.view(seat, true); show.tick(0.001); return take(0.74);
  }, [who, w, h, more]));
} });

/* The rep, one picture a beat, for phones and for people who don't want things to move. */
part('beats', async page => { await page.evaluate(async () => { await show.cast('man'); await show.prepare(); }); for (const [i, p] of [[2, 0.25], [3, 0.42], [4, 0.6], [5, 0.77], [6, 0.95]]) {
  const got = await page.evaluate(async p => {
    size(960, 1080); show.perform('squat', { how: 'back', kg: 100 }, LOW); show.weight.grip = 1; const b = beat(p), view = { ...b.view, far: b.view.far * (b.lights ? 0.92 : 1.02), look: b.view.look + (b.lights ? 0.1 : 0.08), aside: 0, up: 0 };
    show.direct(b); show.view(view, true); stage_(b); settle(); show.view(view, true); show.tick(0.001); const { hip, knee } = show.levels;
    const data = await take(0.72); show.direct(null); show.stage.judge(null); show.stage.react('calm'); show.stage.sign('FitForm'); return { data, hip, knee };
    function stage_(b) { const { stage } = show, hall = stage.places.hall; stage.sign(['Finding you', 'Too high', 'Go to the blue', '1 rep', 'Good lift'][[0.25, 0.42, 0.6, 0.77, 0.95].indexOf(p)]); stage.judge(b.lights ? [true, true, true] : null); stage.react(b.red > 0.5 ? 'bad' : b.lights ? 'good' : 'calm', b.lights ? 1 : 0); for (let i = 0; i < 40; i++) hall.tick(0.03); hall.back = 0; }
  }, p);
  save(`beat-${i}`, got.data); (facts.beats ??= {})[i] = { hip: +got.hip.toFixed(4), knee: +got.knee.toFixed(4) };
} });

/* The line-up: every exercise cut out, at the start and at the end of the movement. All at the same scale. */
const MOVES = [['man', 'squat', 'bar', 80, 42], ['woman', 'deadlift', 'bar', 70, 46], ['man', 'press', 'bar', 40, 40], ['woman', 'curl', 'pair', 10, 40], ['man', 'row', 'bar', 50, 54], ['woman', 'lunge', 'pair', 12, 56], ['man', 'raise', 'pair', 8, 16], ['woman', 'squat', null, 0, 44], ['man', 'lunge', null, 0, 60], ['woman', 'pushup', null, 0, 66], ['man', 'jack', null, 0, 12], ['woman', 'situp', null, 0, 66], ['man', 'bridge', null, 0, 66], ['woman', 'plank', null, 0, 66]];
part('moves', async page => {
  await page.evaluate(async () => {
    const { ShadowMaterial, PlaneGeometry, Mesh } = await import('/node_modules/.vite/deps/three.js'), { stage } = show; size(1400, 1000); show.room('hall', true); settle(2);
    for (const p of Object.values(stage.places)) p.group.visible = false; stage.dust.visible = false; stage.board.visible = false; stage.sky.intensity = 1.5; stage.scene.environmentIntensity = 0.7; stage.key.shadow.radius = 9;
    const floor = new Mesh(new PlaneGeometry(9, 9).rotateX(-Math.PI / 2), new ShadowMaterial({ opacity: 0.3 })); floor.receiveShadow = true; stage.scene.add(floor);
  });
  facts.moves = {};
  for (const [who, ex, kit, kg, turn] of MOVES) {
    const key = kit ? `${ex}-weight` : ex;
    const got = await page.evaluate(async ([who, ex, kit, kg, turn]) => {
      await show.cast(who); const { stage } = show;
      stage.key.position.set(-1.3, 6.2, 2.3).applyAxisAngle(stage.camera.up, (turn * Math.PI) / 180); // over your left shoulder, so shadows stay short
      const how = kit ? gear(ex, kit).hold : 'none', view = { turn, rise: 7, far: 7, look: 0.95, aside: 0, up: 0 }, c = stage.renderer.domElement, W = c.width, H = c.height, gl = stage.renderer.getContext(), px = {}, both = [];
      show.perform(ex, { how, kg }, ex === 'squat' ? LOW : undefined);
      for (const k of [0, 1]) {
        show.weight.grip = how === 'none' ? 0 : 1; show.hold(k); show.view(view, true); settle(); show.view(view, true); show.hero.eyes = 0;
        // Once on black and once on white. What differs is what you can see through.
        for (const [name, colour] of [['black', '#000'], ['white', '#fff']]) { const set = stage.scene.background.set.bind(stage.scene.background); set(colour); stage.camera.updateMatrixWorld(); show.tick(0.0001); set(colour); stage.renderer.render(stage.scene, stage.camera); const a = new Uint8Array(W * H * 4); gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, a); px[name] = a; }
        const out = new ImageData(W, H), d = out.data;
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = ((H - 1 - y) * W + x) * 4, o = (y * W + x) * 4, a = 255 - Math.round((px.white[i] + px.white[i + 1] + px.white[i + 2] - px.black[i] - px.black[i + 1] - px.black[i + 2]) / 3); if (a < 4) continue; for (let j = 0; j < 3; j++) d[o + j] = Math.min(255, (px.black[i + j] * 255) / a); d[o + 3] = a; }
        both.push(out);
      }
      // The same frame for both, so one can take the other's place.
      let x0 = W, x1 = 0, y0 = H, y1 = 0; for (const { data } of both) for (let y = 0; y < H; y += 2) for (let x = 0; x < W; x += 2) if (data[(y * W + x) * 4 + 3] > 24) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
      x0 = Math.max(0, x0 - 8) & ~1; y0 = Math.max(0, y0 - 8) & ~1; const w = ((x1 - x0 + 10) >> 1) << 1, h = ((y1 - y0 + 10) >> 1) << 1, { Vector3 } = await import('/node_modules/.vite/deps/three.js'), floor = (1 - new Vector3(0, 0, 0).project(stage.camera).y) / 2, middle = (new Vector3(0, 0, 0).project(stage.camera).x + 1) / 2, metre = H / 2 / Math.tan((stage.camera.fov * Math.PI) / 360) / view.far;
      const data = []; for (const im of both) { const c = Object.assign(document.createElement('canvas'), { width: W, height: H }); c.getContext('2d').putImageData(im, 0, 0); const cut = Object.assign(document.createElement('canvas'), { width: w, height: h }); cut.getContext('2d').drawImage(c, -x0, -y0); data.push(await take(0.8, cut)); }
      return { data, w: w / metre, h: h / metre, foot: (y0 + h - floor * H) / metre, left: (middle * W - x0) / metre };
    }, [who, ex, kit, kg, turn]);
    got.data.forEach((d, k) => save(`${key}-${k}`, d)); const n = v => +v.toFixed(3); facts.moves[key] = { w: n(got.w), h: n(got.h), foot: n(got.foot), left: n(got.left) };
  }
});
/* One camera picture on its way through the app. The site's own athlete stands in for you, and every step is done by the app's real code. */
part('steps', async page => {
  const data = await page.evaluate(async () => {
    const W = 880, H = 1320, WHO = 'woman', [{ Light }, { loadPose }, { Eyes }, { Mirror }, { RepCounter }, { EXERCISES }, { film, perform, still }, { default: voice }] = await Promise.all([import('/src/light.ts'), import('/src/pose.ts'), import('/src/engine/person.ts'), import('/src/engine/track.ts'), import('/src/engine/reps.ts'), import('/src/engine/exercises.ts'), import('/src/engine/figure.ts'), fetch('/voice/manifest.json').then(async r => ({ default: await r.json() }))]);
    const canvas = (w = W, h = H) => { const c = Object.assign(document.createElement('canvas'), { width: w, height: h }); return [c, c.getContext('2d', { willReadFrequently: true })]; }, { stage } = show, out = [];
    const chalk = '#e9edec', dark = 'rgb(20 25 28 / 0.55)';
    /** A line with a dark edge, so it reads on anything. */
    const stroke = (g, width, draw, colour = chalk) => { g.lineCap = g.lineJoin = 'round'; for (const [w, c] of [[width + 7, dark], [width, colour]]) { g.lineWidth = w; g.strokeStyle = c; g.beginPath(); draw(g); g.stroke(); } };

    // What the camera sees: somebody halfway down in a sunlit gym.
    await show.stage.prepare('studio'); await show.cast(WHO); size(W / 2, H / 2); show.room('studio', true); show.perform('squat', { how: 'none', kg: 0 }, LOW); show.weight.grip = 0; show.hold(0.74); const seat = { turn: 38, rise: 4, far: 5.7, look: 0.86, aside: 0, up: 0 };
    show.view(seat, true); settle(); show.view(seat, true); show.tick(0.001); const [seen, g] = canvas(); g.drawImage(stage.renderer.domElement, 0, 0, W, H);
    const [mirrored, m] = canvas(); m.setTransform(-1, 0, 0, 1, W, 0); m.drawImage(seen, 0, 0); // on screen you see yourself as in a mirror

    // 1. The same picture in a dim room, and what comes out of the cleaning after half a second.
    {
      const w = W / 2, h = H / 2, [small, s] = canvas(w, h); s.drawImage(mirrored, 0, 0, w, h); const from = s.getImageData(0, 0, w, h).data, cleaner = new Light(); let seed = 1; const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647, normal = () => Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random());
      const grainy = () => { const full = 900, light = 0.045, caught = new Float32Array(from.length), to = new ImageData(w, h); let sum = 0; for (let i = 0; i < from.length; i++) if (i % 4 < 3) { const n = (from[i] / 255) ** 2.2 * light * full; caught[i] = (n + Math.sqrt(n) * normal()) / full + 0.0035 * normal(); sum += Math.max(0, caught[i]); } const gain = Math.min(6, 0.18 / (sum / (w * h * 3))); for (let i = 0; i < from.length; i++) to.data[i] = i % 4 === 3 ? 255 : Math.min(1, Math.max(0, caught[i] * gain)) ** (1 / 2.2) * 255; s.putImageData(to, 0, 0); s.filter = 'blur(0.8px)'; s.drawImage(small, 0, 0); s.filter = 'none'; return s.getImageData(0, 0, w, h); };
      let before, after; for (let i = 0; i < 16; i++) { before = grainy(); after = new ImageData(new Uint8ClampedArray(before.data), w, h); cleaner.clean(after); } if (!cleaner.cleaning) throw new Error('the picture was not grainy enough to be cleaned');
      const [c, x] = canvas(), half = Math.round(W * 0.5); s.putImageData(before, 0, 0); x.imageSmoothingEnabled = false; x.drawImage(small, 0, 0, W, H); s.putImageData(after, 0, 0); x.save(); x.beginPath(); x.rect(half, 0, W, H); x.clip(); x.drawImage(small, 0, 0, W, H); x.restore(); x.fillStyle = chalk; x.fillRect(half - 2, 0, 4, H); out.push(await take(0.88, c));
    }

    // The tracker looks at the picture, as it would at your camera's.
    const tracker = await loadPose(), eyes = new Eyes(); let raw = null; for (let i = 0; i < 4 && !raw; i++) { const { body, shot } = await tracker.look(seen, performance.now()); raw = body && { t: 0, ...body, size: [W, H] }; shot.close?.(); } if (!raw) throw new Error('the tracker found nobody');
    const at = i => [W - raw.image[i].x, raw.image[i].y], every = raw.image.map((_, i) => at(i)), xs = every.map(p => p[0]), ys = every.map(p => p[1]);
    const faint = x => { x.drawImage(mirrored, 0, 0); x.fillStyle = 'rgb(20 25 28 / 0.42)'; x.fillRect(0, 0, W, H); };

    // 2. Somebody is there: how sure it is of the shoulders and hips.
    {
      const [c, x] = canvas(); faint(x); const pad = 56, l = Math.min(...xs) - pad, r = Math.max(...xs) + pad, t = Math.min(...ys) - pad * 1.9, b = Math.max(...ys) + pad, n = 84;
      x.save(); x.beginPath(); x.rect(l, t, r - l, b - t); x.clip(); x.drawImage(mirrored, 0, 0); x.restore();
      stroke(x, 9, () => { for (const [cx, cy, sx, sy] of [[l, t, 1, 1], [r, t, -1, 1], [l, b, 1, -1], [r, b, -1, -1]]) { x.moveTo(cx + sx * n, cy); x.lineTo(cx, cy); x.lineTo(cx, cy + sy * n); } });
      for (const i of [11, 12, 23, 24]) stroke(x, 6, () => { const [px, py] = at(i); x.moveTo(px + 26, py); x.arc(px, py, 26, 0, Math.PI * 2 * raw.image[i].visibility); }); out.push(await take(0.72, c));
    }

    // 3. The points.
    const LINKS = [[11, 12], [11, 23], [12, 24], [23, 24], [11, 13], [13, 15], [12, 14], [14, 16], [15, 17], [15, 19], [15, 21], [17, 19], [16, 18], [16, 20], [16, 22], [18, 20], [23, 25], [25, 27], [24, 26], [26, 28], [27, 29], [29, 31], [27, 31], [28, 30], [30, 32], [28, 32]], bones = (x, width) => stroke(x, width, () => { for (const [a, b] of LINKS) { x.moveTo(...at(a)); x.lineTo(...at(b)); } });
    { const [c, x] = canvas(); faint(x); bones(x, 5); every.forEach(([px, py], i) => { x.beginPath(); x.arc(px, py, i < 11 ? 6 : 12, 0, 7); x.fillStyle = chalk; x.fill(); }); out.push(await take(0.72, c)); }

    // 4. How far into the rep: what the network says about three squats, up to this moment.
    {
      const counter = new RepCounter(EXERCISES.squat), reps = [1, 2, 3].map(() => ({ peak: LOW + 24, down: 1.2, up: 1, pause: 0.35 })), track = []; for (let t = 0; t < 1; t += 1 / 30) counter.update(film(t, still('squat'), { yaw: 30, width: 640, height: 480 }));
      for (let t = 1; t < 1 + 2 * 2.55 + 0.98; t += 1 / 30) { counter.update(film(t, perform('squat', reps, t - 1) ?? still('squat'), { yaw: 30, width: 640, height: 480 })); if (Math.round((t - 1) * 30) % 2) track.push(counter.progress); }
      const [c, x] = canvas(); faint(x); bones(x, 4); const x0 = 0, x1 = W * 0.8, y0 = H * 0.735, tall = H * 0.17, n = track.length - 1, pt = i => [x0 + ((x1 - x0) * i) / n, y0 + track[i] * tall];
      x.fillStyle = 'rgb(20 25 28 / 0.62)'; x.fillRect(0, y0 - 60, W, tall + 120); stroke(x, 8, () => { x.moveTo(...pt(0)); for (let i = 1; i <= n; i++) x.lineTo(...pt(i)); }); x.beginPath(); x.arc(...pt(n), 20, 0, 7); x.fillStyle = '#8db8ff'; x.fill(); out.push(await take(0.72, c)); window.track = track.map(v => +v.toFixed(2));
    }

    // 5. The double, in the arena, from the same landmarks. 6. The same moment with the correction, and the coach's own voice as a line.
    const mirror = new Mirror(WHO); show.room('hall', true); show.copy(mirror, 'squat', { how: 'none', kg: 0 }); let sure = null; for (let i = 0; i < 70; i++) { const f = eyes.look(i / 30, { ...raw, t: i / 30 }); if (f) { sure = f; mirror.update(f); } show.stage.draw = () => {}; show.tick(1 / 30); } if (!sure) throw new Error('it was never sure of them');
    const box = { turn: 0, rise: 4, far: 5.7, look: 0.86, aside: 0, up: 0 }; show.view(box, true); settle(40); show.view(box, true); show.tick(0.001); { const [c, x] = canvas(); x.drawImage(stage.renderer.domElement, 0, 0, W, H); out.push(await take(0.72, c)); }
    {
      const clip = voice.clips['cue.shallow'].find(c => /Too high/.test(c.text)), ctx = new OfflineAudioContext(1, 1, 24000), sound = await ctx.decodeAudioData(await (await fetch(`/voice/${clip.file}`)).arrayBuffer()), d = sound.getChannelData(0), first = d.findIndex(v => Math.abs(v) > 0.02), last = d.length - [...d].reverse().findIndex(v => Math.abs(v) > 0.02);
      const fix = { fault: 'shallow', exercise: 'squat', rep: { extreme: 100, home: 175 }, usual: 90 }; const { summon } = show; show.summon = async () => {}; show.correct(fix, false); show.pair = { apart: 0, aside: 0, far: 1, up: 0 }; /* only the red: there's no room for the blue body beside them */ show.view(box, true); settle(80); show.view(box, true); show.tick(0.001); show.summon = summon; const [c, x] = canvas(); x.drawImage(stage.renderer.domElement, 0, 0, W, H);
      const y = H * 0.82, bars = 44, step = W / bars; x.fillStyle = 'rgb(20 25 28 / 0.62)'; x.fillRect(0, y - H * 0.085 - 60 + 40, W, H * 0.17 + 40); x.fillStyle = chalk; const loud = Array.from({ length: bars }, (_, i) => { const a = Math.floor(first + ((last - first) * i) / bars), b = Math.floor(first + ((last - first) * (i + 1)) / bars); let s = 0; for (let j = a; j < b; j++) s += d[j] * d[j]; return Math.sqrt(s / (b - a)); }), most = Math.max(...loud);
      loud.forEach((v, i) => { const h = Math.max(8, (v / most) * H * 0.15); x.beginPath(); x.roundRect(i * step + step * 0.22, y - h / 2, step * 0.56, h, step * 0.28); x.fill(); }); out.push(await take(0.72, c));
    }
    return { out, track: window.track, sure: [11, 12, 23, 24].map(i => +raw.image[i].visibility.toFixed(3)) };
  });
  data.out.forEach((d, i) => save(`step-${i + 1}`, d)); console.log('how far into the rep:', data.track.join(' ')); console.log('sure of shoulders and hips:', data.sure.join(', '));
});

/* The platform with nobody on it, for computers without 3D. */
part('empty', async page => { save('arena-empty', await page.evaluate(async () => { await show.cast('man'); size(2200, 1000); show.room('hall', true); show.perform('squat', { how: 'back', kg: 100 }, LOW); show.weight.set({ how: 'back', kg: 100 }, true); show.empty = true; const v = { turn: 24, rise: 8, far: 5.2, look: 0.5, aside: 0.2, up: 0 }; show.view(v, true); show.stage.sign('Your turn'); settle(); show.view(v, true); show.tick(0.001); const d = await take(0.74); show.empty = false; show.hero.group.visible = true; return d; })); });

/* The first version, from the picture in the README. */
part('first', async page => { save('first', await page.evaluate(async src => { const im = new Image(); im.src = src; await im.decode(); const c = Object.assign(document.createElement('canvas'), { width: im.width * 2, height: im.height * 2 }); c.getContext('2d').drawImage(im, 0, 0, c.width, c.height); return take(0.8, c); }, `data:image/jpeg;base64,${readFileSync(`${root}../.github/readme/gallery.jpg`).toString('base64')}`)); });

/* A rep that's too high, and the right way beside it, with words on top. */
const FONTS = () => Promise.all([import('/node_modules/@fontsource-variable/atkinson-hyperlegible-next/index.css')]).then(() => Promise.all(['900 90px "Anybody Variable"', '400 28px "Atkinson Hyperlegible Next Variable"', '700 28px "Atkinson Hyperlegible Next Variable"'].map(f => document.fonts.load(f))));
async function poster(page, to, w, h, view, html) {
  await page.setViewportSize({ width: w, height: h }); await page.evaluate(`(${FONTS})()`);
  await page.evaluate(async ([w, h, view, html]) => {
    await show.cast('man'); await show.prepare(); size(w, h); show.room('hall', true); show.perform('squat', { how: 'back', kg: 100 }, 128); show.weight.set({ how: 'back', kg: 100 }, true); show.weight.grip = 1; show.hold(1);
    show.correct({ fault: 'shallow', exercise: 'squat', rep: { extreme: 128, home: 175 }, usual: LOW }, false); show.view(view, true); show.stage.sign('', 1); settle(110); show.view(view, true); show.tick(0.001);
    document.body.innerHTML = '<style>body { margin: 0; overflow: hidden; color: #e9edec; font: 400 28px/1.42 "Atkinson Hyperlegible Next Variable"; } #c, i { position: fixed; inset: 0; width: 100vw; height: 100vh; } i { background: radial-gradient(74% 100% at 0 74%, rgb(14 18 20 / 0.88), rgb(14 18 20 / 0.62) 56%, rgb(14 18 20 / 0)); }</style>'; document.body.append(show.stage.renderer.domElement, document.createElement('i')); document.body.insertAdjacentHTML('beforeend', html);
  }, [w, h, view, html]);
  await page.evaluate(() => { show.tick(0.001); }); await page.screenshot({ path: `${root}${to}`, type: 'jpeg', quality: 88 }); console.log(to);
}
/* What other sites show with a link. */
part('share', async page => { for (const [to, w, h] of [['public/preview.jpg', 1200, 630], ['../.github/readme/social-preview.jpg', 1280, 640]]) await poster(page, to, w, h, { turn: 60, rise: 6, far: 5.15, look: 0.82, aside: 0.285, up: 0.02 }, '<style>div { position: fixed; left: 56px; bottom: 58px; } b { position: fixed; left: 56px; top: 44px; font: 800 30px "Anybody Variable"; font-stretch: 132%; } h1 { margin: 0 0 24px; font: 900 86px/0.94 "Anybody Variable"; font-stretch: 104%; letter-spacing: -0.03em; }</style><b>FitForm</b><div><h1>Train with<br>your double.</h1>A free form coach in your browser. It copies you,<br>counts your reps and shows you the right way.</div>'); });
await drawn();

/* The README's banner, and the six steps in a row. */
part('readme', async page => {
  await poster(page, '../.github/readme/banner.jpg', 1600, 600, { turn: 60, rise: 6, far: 4.9, look: 0.86, aside: 0.25, up: 0 }, '<style>div { position: fixed; left: 80px; } .me { top: 60px; display: flex; align-items: center; gap: 16px; font-size: 24px; font-weight: 600; } .me b { display: grid; place-items: center; width: 50px; height: 50px; border: 1.5px solid rgb(233 237 236 / 0.4); border-radius: 10px; background: rgb(32 38 42 / 0.8); font: 800 17px "Anybody Variable"; font-stretch: 125%; } h1 { margin: 0; font: 850 118px/0.94 "Anybody Variable"; font-stretch: 132%; letter-spacing: -0.02em; } .on { bottom: 62px; } p { margin: 26px 0 28px; font-size: 30px; line-height: 1.38; } span { display: inline-block; padding: 9px 16px 10px; border: 1.5px solid rgb(233 237 236 / 0.4); border-radius: 8px; background: rgb(20 25 28 / 0.6); font-size: 21px; line-height: 1.2; }</style><div class="me"><b>AS</b>Aditya Sidham</div><div class="on"><h1>FitForm</h1><p>A voice coach that sees every<br>rep and talks you through it.</p><span>Patent application 202421099595</span></div>');
  const NAMES = ['It’s cleaned up', 'Is anyone there?', 'Where are your joints?', 'How far down are you?', 'Your double moves', 'The coach speaks'], shots = NAMES.map((_, i) => `data:image/webp;base64,${readFileSync(`${root}public/home/step-${i + 1}.webp`).toString('base64')}`);
  await page.setViewportSize({ width: 1600, height: 470 }); await page.evaluate(html => { document.body.innerHTML = html; return Promise.all([...document.images].map(i => i.decode())); }, `<style>body { margin: 0; background: #161b1e; color: #e9edec; font: 600 23px/1.25 "Atkinson Hyperlegible Next Variable"; } ol { list-style: none; margin: 0; padding: 26px 26px 0; display: grid; grid-template-columns: repeat(6, 1fr); gap: 18px; } img { display: block; width: 100%; aspect-ratio: 2 / 3; border-radius: 6px; margin-bottom: 14px; }</style><ol>${NAMES.map((n, i) => `<li><img src="${shots[i]}">${n}</li>`).join('')}</ol>`);
  await page.screenshot({ path: `${root}../.github/readme/steps.jpg`, type: 'jpeg', quality: 86 }); console.log('../.github/readme/steps.jpg');
});
await drawn();

writeFileSync(file, `${JSON.stringify(facts, null, 1)}\n`); await browser.close(); await server.close(); process.exit();
