// Films the site's own athlete the way a webcam would see somebody, so the real body tracker can be tested without a recording of anyone.
import { closeSync, openSync, writeSync } from 'node:fs';
import { createServer } from 'vite';

const PLAYED = 30; // pictures a second when the browser plays a .mjpeg as its camera

/** What the athlete does, `t` seconds into a scene: `bend` is how far into a squat, from 0 to 1, and `away` is how far out of the picture, from 0 to 1. */
export const SCENES = {
  empty: seconds => ({ seconds, at: () => ({ bend: 0, away: 1 }) }),
  comes: { seconds: 0.8, at: t => ({ bend: 0, away: 1 - t / 0.8 }) },
  leaves: { seconds: 0.8, at: t => ({ bend: 0, away: t / 0.8 }) },
  stands: seconds => ({ seconds, at: () => ({ bend: 0, away: 0 }) }),
  squats: reps => ({ seconds: reps * 2.8, at: t => { const s = t % 2.8; return { bend: s < 1.1 ? ease(s / 1.1) : s < 2 ? 1 - ease((s - 1.1) / 0.9) : 0, away: 0 }; } }),
};
const ease = x => (1 - Math.cos(Math.PI * Math.min(1, Math.max(0, x)))) / 2;

/** Writes the scenes, one after another, to a .mjpeg file. `light` is the share of the light that's left, and a webcam sees it the way `eval/dark.py` does. */
export async function film(chromium, root, file, scenes, { light = 1, width = 640, height = 480, rate = 10 } = {}) {
  const site = await createServer({ root, logLevel: 'error', server: { port: 0, host: '127.0.0.1', hmr: false, watch: null } }); await site.listen();
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), out = openSync(file, 'w');
  try {
    const page = await browser.newPage({ viewport: { width, height } }), at = `http://127.0.0.1:${site.httpServer.address().port}/film`;
    await page.route(at, r => r.fulfill({ contentType: 'text/html', body: '<!doctype html><canvas></canvas>' })); await page.goto(at);
    await page.evaluate(async ({ width, height, light }) => {
      const { Show } = await import('/src/scene/show.ts'), show = await Show.make(document.querySelector('canvas'), 'man', true, 'low', true), flat = new OffscreenCanvas(width, height), g = flat.getContext('2d', { willReadFrequently: true }), seen = new Map();
      show.resize(width, height); show.room('studio', true); show.perform('squat', { how: 'none', kg: 0 });
      for (let i = 0; i < 40 && !show.stage.u.uWood.value.image; i++) await new Promise(r => setTimeout(r, 50));
      const draw = ({ bend, away }) => { show.hold(bend); show.view({ turn: 24, rise: 4, far: 5.6, look: 0.92, aside: away * 0.95 }, true); show.tick(0.05); g.drawImage(show.stage.renderer.domElement, 0, 0, width, height); return g.getImageData(0, 0, width, height); };
      let seed = 1; const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647, normal = () => Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random());
      const jpeg = async () => { const b = new Uint8Array(await (await flat.convertToBlob({ type: 'image/jpeg', quality: 0.85 })).arrayBuffer()); let s = ''; for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192)); return btoa(s); };
      window.shoot = async way => {
        const key = `${way.bend.toFixed(2)} ${way.away.toFixed(2)}`; if (!seen.has(key)) seen.set(key, light < 1 ? draw(way) : (draw(way), await jpeg())); if (light === 1) return seen.get(key);
        // Fewer photons, so more grain, and then more gain to make up for it.
        const full = 900, from = seen.get(key).data, caught = new Float32Array(from.length), to = new ImageData(width, height); let sum = 0;
        for (let i = 0; i < from.length; i++) if (i % 4 < 3) { const n = (from[i] / 255) ** 2.2 * light * full; caught[i] = (n + Math.sqrt(n) * normal()) / full + 0.0035 * normal(); sum += Math.max(0, caught[i]); }
        const gain = Math.min(6, 0.18 / (sum / (width * height * 3))); for (let i = 0; i < from.length; i++) to.data[i] = i % 4 === 3 ? 255 : Math.min(1, Math.max(0, caught[i] * gain)) ** (1 / 2.2) * 255;
        g.putImageData(to, 0, 0); g.filter = 'blur(0.8px)'; g.drawImage(flat, 0, 0); g.filter = 'none'; return jpeg();
      };
    }, { width, height, light });
    for (const { seconds, at } of scenes) for (let i = 0; i < seconds * rate; i++) { const picture = Buffer.from(await page.evaluate(way => window.shoot(way), at(i / rate)), 'base64'); for (let k = 0; k < PLAYED / rate; k++) writeSync(out, picture); }
  } finally { closeSync(out); await browser.close(); await site.close(); }
  return file;
}
