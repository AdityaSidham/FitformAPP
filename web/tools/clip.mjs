// Makes the README's picture of a set's video, with the button in the app. Needs ffmpeg.
//   node tools/clip.mjs     makes .github/readme/clip.webp, and clip.jpg for people who don't want things to move. Takes a few minutes without a graphics card
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { app, launch, out, site } from './clock.mjs';

const WIDE = 480, SHOWN = 15, server = await site(), browser = await launch(), a = await app(browser, server.url, { context: { viewport: { width: 1280, height: 800 }, acceptDownloads: true } });
const until = async (what, ms, seen) => { for (let i = 0; i < 9000; i++) { await a.step(ms, seen); if (await a.page.evaluate(what)) return; } throw new Error(`it never came to that: ${what}`); };
await a.page.click('#to-demo'); await a.freeze(); await until(() => document.body.dataset.view === 'rest', 66); await a.page.evaluate(() => document.getElementById('end').click()); await until(() => document.querySelector('#sets > [data-open] .film'), 66);
await a.page.evaluate(() => document.querySelector('#sets > [data-open] .film').click()); await until(() => document.getElementById('clip').dataset.state !== 'making', 20, true);
const [file] = await Promise.all([a.page.waitForEvent('download'), a.page.evaluate(() => document.getElementById('clip-save').click())]), video = await file.path(); if (process.argv[2]) await file.saveAs(process.argv[2]);
const ffmpeg = (...args) => execFileSync('ffmpeg', ['-y', '-v', 'error', ...args]);
ffmpeg('-i', video, '-vf', `fps=${SHOWN},scale=${WIDE}:-2:flags=lanczos`, '-c:v', 'libwebp_anim', '-lossless', '0', '-q:v', '46', '-compression_level', '6', '-loop', '0', join(out, 'clip.webp'));
ffmpeg('-ss', '11.2', '-i', video, '-frames:v', '1', '-vf', `scale=${WIDE * 1.5}:-2:flags=lanczos`, '-q:v', '3', join(out, 'clip.jpg'));
await browser.close(); await server.close(); process.exit();
