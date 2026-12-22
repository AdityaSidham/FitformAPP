// Runs the real page in a real browser and listens to what the coach says.
//   npm run e2e                                   the demo workout, on a computer and a phone screen
//   npm run e2e -- --clip set.mjpeg --reps 8      a filmed squat set, played as the camera
// A clip has to be .mjpeg or .y4m: ffmpeg -i set.mp4 -r 30 -c:v mjpeg -q:v 4 set.mjpeg
import { mkdirSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const { values: opt } = parseArgs({ options: { clip: { type: 'string' }, reps: { type: 'string', default: '8' }, shots: { type: 'string', default: 'test-results' } } });
const root = new URL('..', import.meta.url).pathname;
mkdirSync(opt.shots, { recursive: true });

const server = await createServer({ root, logLevel: 'error', server: { port: 0 } });
await server.listen();
const url = `http://127.0.0.1:${server.httpServer.address().port}/`;

const failures = [];
const check = (name, ok, got) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${got === undefined ? '' : `: ${got}`}`); if (!ok) failures.push(name); };

async function open(browser, context, { plan, broken } = {}) {
  const page = await browser.newPage(context), errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error' && !/TfLite|INFO/.test(m.text()) && !(broken && /mp3/.test(m.location().url))) errors.push(m.text()); });
  if (broken) await page.route('**/voice/*.mp3', r => r.abort());
  await page.addInitScript(p => {
    window.heard = [];
    document.addEventListener('coach', e => window.heard.push(e.detail));
    if (p) localStorage.setItem('plan', JSON.stringify(p));
  }, plan);
  await page.goto(url);
  const said = () => page.evaluate(() => window.heard.filter(e => e.type === 'said'));
  return { page, errors, said, until: (f, arg, timeout) => page.waitForFunction(f, arg, { timeout, polling: 50 }) };
}
const delays = (said, k = 'delay') => said.filter(s => !s.waited).map(s => s[k]).sort((a, b) => a - b);
const middle = list => Math.round(list[list.length >> 1]);

async function demo(name, context, broken = false) {
  const browser = await chromium.launch();
  try {
    const { page, errors, said, until } = await open(browser, context, { broken });
    await page.click('#demo');
    await until(() => document.body.dataset.view === 'done', null, 110000);
    await page.screenshot({ path: `${opt.shots}/${name}-done.png` });
    const all = await said(), keys = all.map(s => s.line), d = delays(all);
    const order = ['intro.squat', 'ready', 'count.1', 'cue.shallow', 'count.2', 'praise.fixed', 'last', 'count.4', 'set.done', 'talk.all.4', 'talk.saw.shallow.2', 'talk.next.shallow', 'next.last', 'talk.fixed.shallow', 'intro.curl', 'cue.swing', 'finish'];
    let at = -1;
    check(`${name}: says the right things in order`, order.every(k => (at = keys.indexOf(k, at + 1)) >= 0), `${keys.length} lines`);
    check(`${name}: cues start within 200 ms`, d.length > 10 && d.at(-1) <= 200, `median ${Math.round(d[d.length >> 1])} ms, slowest ${Math.round(d.at(-1))} ms, ${d.length} cues`);
    check(`${name}: page errors`, !errors.length, errors.join('; ') || 'none');
  } finally { await browser.close(); }
}

async function camera(name) {
  const browser = await chromium.launch({ args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${opt.clip}`, '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  try {
    const reps = Number(opt.reps), plan = [{ exercise: 'squat', sets: 2, reps, rest: 30 }, { exercise: 'press', sets: 0 }, { exercise: 'curl', sets: 0 }];
    const { page, errors, said, until } = await open(browser, { viewport: { width: 1280, height: 800 }, permissions: ['camera'] }, { plan });
    await page.click('#start');
    await until(n => window.heard.filter(e => e.type === 'rep').length >= n, Math.ceil(reps / 2), 90000).catch(() => {});
    await page.screenshot({ path: `${opt.shots}/${name}-set.png` });
    await until(() => window.heard.filter(e => e.type === 'said' && e.line.startsWith('talk.')).length > 1, null, 60000).catch(() => {});
    await page.waitForTimeout(3000);
    await page.screenshot({ path: `${opt.shots}/${name}-rest.png` });
    const all = await said(), d = delays(all), seen = delays(all, 'fromFrame'), set = await page.evaluate(() => window.heard.find(e => e.type === 'summary')?.summary);
    console.log(`     heard: ${all.map(s => s.text).join(' ')}`);
    check(`${name}: counts every rep in the clip`, set?.reps === reps && set.notCounted === 0, `${set?.reps} of ${reps}, ${set?.notCounted} not counted`);
    check(`${name}: cues start within 200 ms`, d.length > 0 && d.at(-1) <= 200, `median ${middle(d)} ms, slowest ${Math.round(d.at(-1))} ms`);
    check(`${name}: talks about the set while you rest`, all.some(s => s.line === `talk.all.${reps}`));
    console.log(`     from camera frame to sound: median ${middle(seen)} ms, slowest ${Math.round(seen.at(-1))} ms, at ${(await page.textContent('#timing')).match(/(\d+) frames/)?.[1]} frames a second on this machine`);
    check(`${name}: page errors`, !errors.length, errors.join('; ') || 'none');
  } finally { await browser.close(); }
}

const big = { viewport: { width: 1440, height: 900 } }, small = { viewport: { width: 390, height: 844 } };
try {
  if (opt.clip) await camera('camera');
  else await Promise.all([demo('computer', big), demo('phone', small), demo('no sound files', big, true)]);
} finally { await server.close(); }
console.log(failures.length ? `\n${failures.length} failed` : '\nAll passed');
process.exit(failures.length ? 1 : 0);
