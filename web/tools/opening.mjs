// Films the opening for the README, one picture at a time, so it's smooth however slow the computer is. Needs ffmpeg.
//   node tools/opening.mjs   makes .github/readme/opening.webp, and opening.jpg for people who don't want things to move. Takes about a minute without a graphics card
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { app, launch, out, site } from './clock.mjs';

const RATE = 30, LENGTH = 2.7, BEFORE = 0.5, AFTER = 1.8, WIDE = 960; // pictures a second, how long the film is, how long its first and last picture stay, all in seconds, and how wide it is
const server = await site(), browser = await launch(), folder = mkdtempSync(join(tmpdir(), 'fitform-opening-')), ffmpeg = (...a) => execFileSync('ffmpeg', ['-y', '-v', 'error', ...a]);
const { page, freeze, step } = await app(browser, server.url, { context: { viewport: { width: 1280, height: 720 } }, first: true }); await freeze();
const count = Math.round(LENGTH * RATE), file = (i, kind) => join(folder, `${String(i).padStart(4, '0')}.${kind}`);
for (let i = 0; i <= count; i++) { if (i) await step(1000 / RATE, true); await page.screenshot({ path: file(i, 'png') }); }
await browser.close(); await server.close();

mkdirSync(out, { recursive: true }); const small = ['-vf', `scale=${WIDE}:-2:flags=lanczos`];
ffmpeg('-i', file(count, 'png'), ...small, '-q:v', '3', join(out, 'opening.jpg'));
ffmpeg('-framerate', String(RATE), '-i', join(folder, '%04d.png'), ...small, '-c:v', 'libwebp', '-q:v', '72', '-compression_level', '6', join(folder, '%04d.webp'));
writeFileSync(join(out, 'opening.webp'), film(readdirSync(folder).filter(f => f.endsWith('.webp')).sort().map((f, i, all) => ({ picture: readFileSync(join(folder, f)), ms: 1000 * (i ? i === all.length - 1 ? AFTER : 1 / RATE : BEFORE) }))));
console.log(`${count + 1} pictures`); rmSync(folder, { recursive: true }); process.exit();

/** Puts WebP pictures together to a film that starts over at its end. ffmpeg can do that too, but it leaves out whatever changes only a little, and while the lights come up that shows as blocks. */
function film(frames) {
  const number = (n, bytes) => { const b = Buffer.alloc(bytes); b.writeUIntLE(n, 0, bytes); return b; }, part = (name, ...data) => { const all = Buffer.concat(data); return Buffer.concat([Buffer.from(name), number(all.length, 4), all, Buffer.alloc(all.length % 2)]); };
  const inside = picture => { for (let at = 12; at < picture.length; ) { const long = 8 + picture.readUInt32LE(at + 4); if (picture.toString('latin1', at, at + 4) === 'VP8 ') return picture.subarray(at, at + long + long % 2); at += long + long % 2; } throw new Error('not the WebP this expects'); };
  const first = inside(frames[0].picture), size = Buffer.concat([number((first.readUInt16LE(14) & 0x3fff) - 1, 3), number((first.readUInt16LE(16) & 0x3fff) - 1, 3)]); let was = 0, now = 0;
  const all = frames.map(({ picture, ms }) => { was = now; now += ms; return part('ANMF', number(0, 6), size, number(Math.round(now) - Math.round(was), 3), number(2, 1), inside(picture)); });
  const body = Buffer.concat([Buffer.from('WEBP'), part('VP8X', number(2, 4), size), part('ANIM', number(0, 6)), ...all]); return Buffer.concat([Buffer.from('RIFF'), number(body.length, 4), body]);
}
