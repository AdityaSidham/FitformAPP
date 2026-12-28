// Films the app for the README, one picture at a time, so it's smooth however slow the computer is. Needs ffmpeg.
//   node tools/demo.mjs           makes .github/readme/demo.webp, and demo.jpg for people who don't want things to move. Takes about ten minutes without a graphics card
//   node tools/demo.mjs --draft   the same with few and rough pictures, in a folder it names, to check what happens when
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { app, launch, out, site, studio } from './clock.mjs';

const draft = process.argv.includes('--draft'), keep = process.argv.includes('--keep');
const RATE = 30, SHOWN = draft ? 3 : 15, SCALE = 960; // pictures a second for the tracker and in the film, and how wide the film is

/* What happens in front of the camera. `deep` is how far down the squat goes, from 0 to 1. */
const STANDS = 3.3, REPS = [{ deep: 1, down: 1.25, up: 1, rest: 0.75 }, { deep: 0.5, down: 0.95, up: 0.8, rest: 2.6 }, { deep: 1, down: 1.25, up: 1, rest: 1.5 }];
const LENGTH = STANDS + REPS.reduce((s, r) => s + r.down + r.up + r.rest, 0), ease = x => (1 - Math.cos(Math.PI * Math.min(1, Math.max(0, x)))) / 2;
/** The still: a moment after the coach has called the second rep too high. */
const STILL = STANDS + 3 + 1.75 + 1.4;
function bend(t) {
  for (let at = STANDS, i = 0; i < REPS.length; i++) { const { deep, down, up, rest } = REPS[i], s = t - at; if (s < 0) return 0; if (s < down) return deep * ease(s / down); if (s < down + up) return deep * (1 - ease((s - down) / up)); at += down + up + rest; }
  return 0;
}

const server = await site(), browsers = await Promise.all([launch(), launch()]), folder = mkdtempSync(join(tmpdir(), 'fitform-demo-'));
const shoot = await studio(browsers[0], server.url, { quality: draft ? 'low' : 'high' }), { page, until, show, freeze, step } = await app(browsers[1], server.url, { context: { viewport: { width: 1024, height: 576 }, deviceScaleFactor: 1.25 }, high: !draft, saved: { athlete: 'woman' } });
await page.click('#to-build'); await page.click('[data-to=hall]'); await page.click('[data-id=squat]'); await page.click('#next'); await show(await shoot(0)); await page.waitForTimeout(1500); await page.click('#start');
await until(() => document.body.dataset.phase === 'framing'); await page.waitForTimeout(400); await freeze();

const files = [], began = Date.now(); let was = '', still = '';
for (let i = 0; i < LENGTH * RATE; i++) {
  const seen = i % (RATE / SHOWN) === 0; await show(await shoot(bend(i / RATE))); await step(1000 / RATE, seen);
  const is = await page.evaluate(() => `${document.body.dataset.phase} | ${document.getElementById('number').textContent} | ${document.getElementById('words').textContent}`); if (is !== was) { console.log(`${(i / RATE).toFixed(2)} s  ${is}`); was = is; }
  if (seen) { const f = join(folder, `${String(files.length).padStart(4, '0')}.png`); await page.screenshot({ path: f }); files.push(f); if (!still && i / RATE >= STILL) still = f; }
}
console.log(`${files.length} pictures in ${Math.round((Date.now() - began) / 1000)} s`);
await Promise.all(browsers.map(b => b.close())); await server.close();

const ffmpeg = (...a) => execFileSync('ffmpeg', ['-y', '-v', 'error', ...a]), to = draft ? folder : out; mkdirSync(to, { recursive: true });
ffmpeg('-framerate', String(SHOWN), '-i', join(folder, '%04d.png'), '-vf', `scale=${SCALE}:-2:flags=lanczos`, '-c:v', 'libwebp_anim', '-lossless', '0', '-q:v', '62', '-compression_level', '6', '-loop', '0', join(to, 'demo.webp'));
ffmpeg('-i', still, '-q:v', '3', join(to, 'demo.jpg'));
if (draft || keep) console.log(folder); else rmSync(folder, { recursive: true });
process.exit();
