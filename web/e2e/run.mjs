// Runs the real page in a real browser and listens to what the coach says.
//   npm run e2e                                   the demo workout, on a computer and a phone screen
//   npm run e2e -- --clip set.mjpeg --reps 8      a filmed squat set played as the camera, with live coaching on and then off
// A clip has to be .mjpeg or .y4m: ffmpeg -i set.mp4 -r 30 -c:v mjpeg -q:v 4 set.mjpeg
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';
import { createServer } from 'vite';
import { fakeGemini, tone, wav } from '../tools/fake-gemini.mjs';

const { values: opt } = parseArgs({ options: { clip: { type: 'string' }, reps: { type: 'string', default: '8' }, shots: { type: 'string', default: 'test-results' } } });
const root = new URL('..', import.meta.url).pathname, lines = JSON.parse(readFileSync(`${root}../voice/lines.json`)).lines;
const LIVE = '<breath> Good set. Same depth next time, and take your time on the way down.';
mkdirSync(opt.shots, { recursive: true });

const gemini = await fakeGemini({ line: LIVE, wait: 900 });
Object.assign(process.env, { GEMINI_API_KEY: 'stand-in', GEMINI_API_URL: gemini.url, NO_PROXY: '127.0.0.1,localhost' });
const server = await createServer({ root, logLevel: 'error', server: { port: 0 } });
await server.listen();
const url = `http://127.0.0.1:${server.httpServer.address().port}/`;

const failures = [];
const check = (name, ok, got) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${got === undefined ? '' : `: ${got}`}`); if (!ok) failures.push(name); };

async function open(browser, context, plan) {
  const page = await browser.newPage(context), errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error' && !/api\/coach|502|TfLite|INFO/.test(m.text() + m.location().url)) errors.push(m.text()); });
  if (!existsSync(`${root}public/voice/manifest.json`)) { // nothing recorded yet, so tones stand in for the clips
    const clips = Object.fromEntries(Object.entries(lines).map(([k, list]) => [k, list.map((text, i) => ({ file: `${k}~${i}.wav`, text: text.replace(/\s*<[^>]+>\s*/g, ' ').trim() }))]));
    await page.route('**/voice/manifest.json', r => r.fulfill({ json: { clips } }));
    await page.route('**/voice/*.wav', r => {
      const [key, i] = decodeURIComponent(r.request().url().split('/').pop()).replace('.wav', '').split('~');
      return r.fulfill({ contentType: 'audio/wav', body: wav(tone(0.3 + clips[key][i].text.length * 0.055)) });
    });
  }
  await page.addInitScript(p => {
    window.heard = [];
    document.addEventListener('coach', e => window.heard.push(e.detail));
    if (p) localStorage.setItem('plan', JSON.stringify(p));
  }, plan);
  await page.goto(url);
  const said = () => page.evaluate(() => window.heard.filter(e => e.type === 'said'));
  return { page, errors, said, until: (f, arg, timeout) => page.waitForFunction(f, arg, { timeout, polling: 50 }) };
}
const delays = (said, k = 'delay') => said.filter(s => s.by === 'clip' && !s.waited).map(s => s[k]).sort((a, b) => a - b);
const middle = list => Math.round(list[list.length >> 1]);

async function demo(name, context) {
  const browser = await chromium.launch();
  try {
    const { page, errors, said, until } = await open(browser, context);
    await page.click('#demo');
    await until(() => document.body.dataset.view === 'done', null, 110000);
    await page.screenshot({ path: `${opt.shots}/${name}-done.png` });
    const all = await said(), keys = all.map(s => s.line), d = delays(all);
    const order = ['intro.squat', 'ready', 'count.1', 'cue.shallow', 'count.2', 'praise.fixed', 'last', 'count.4', 'set.done', 'rest.shallow', 'next.last', 'intro.curl', 'cue.swing', 'finish'];
    let at = -1;
    check(`${name}: says the right things in order`, order.every(k => (at = keys.indexOf(k, at + 1)) >= 0), `${keys.length} lines`);
    check(`${name}: cues start within 200 ms`, d.length > 10 && d.at(-1) <= 200, `median ${Math.round(d[d.length >> 1])} ms, slowest ${Math.round(d.at(-1))} ms, ${d.length} cues`);
    check(`${name}: page errors`, !errors.length, errors.join('; ') || 'none');
  } finally { await browser.close(); }
}

async function camera(name, fail) {
  const browser = await chromium.launch({ args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${opt.clip}`, '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  try {
    const reps = Number(opt.reps), { page, errors, said, until } = await open(browser, { viewport: { width: 1280, height: 800 }, permissions: ['camera'] }, [{ exercise: 'squat', sets: 2, reps, rest: 30 }, { exercise: 'press', sets: 0 }, { exercise: 'curl', sets: 0 }]);
    if (fail) await page.route('**/api/coach', r => r.fulfill({ status: 502, json: { error: 'stand-in failure' } }));
    await page.click('#start');
    await until(() => document.body.dataset.view === 'work' || document.querySelector('#status').textContent.includes('did not'), null, 60000);
    await until(n => window.heard.filter(e => e.type === 'rep').length >= n, Math.ceil(reps / 2), 60000).catch(() => {});
    await page.screenshot({ path: `${opt.shots}/${name}-set.png` });
    await until(() => window.heard.some(e => e.type === 'said' && (e.line === 'live' || e.line.startsWith('rest.'))), null, 60000).catch(() => {});
    await page.waitForTimeout(400);
    await page.screenshot({ path: `${opt.shots}/${name}-rest.png` });
    const all = await said(), d = delays(all), after = all.find(s => s.line === 'live' || s.line.startsWith('rest.')), set = await page.evaluate(() => window.heard.find(e => e.type === 'summary')?.summary);
    console.log(`     ${name} heard: ${all.map(s => s.line).join(', ')}`);
    check(`${name}: counts every rep in the clip`, set?.reps === reps && set.notCounted === 0, `${set?.reps} of ${reps}, ${set?.notCounted} not counted`);
    check(`${name}: cues start within 200 ms`, d.length > 0 && d.at(-1) <= 200, `median ${Math.round(d[d.length >> 1])} ms, slowest ${Math.round(d.at(-1))} ms`);
    if (fail) check(`${name}: a recorded line takes over`, after?.by === 'clip', after?.text);
    else check(`${name}: speaks the live line`, after?.by === 'live', `${after?.text} (${Math.round(after?.delay)} ms)`);
    const seen = delays(all, 'fromFrame'), fps = (await page.textContent('#timing')).match(/(\d+) frames/)?.[1];
    console.log(`     ${name} from camera frame to sound: median ${middle(seen)} ms, slowest ${Math.round(seen.at(-1))} ms, at ${fps} frames a second on this machine`);
    check(`${name}: page errors`, !errors.length, errors.join('; ') || 'none');
  } finally { await browser.close(); }
}

try {
  if (opt.clip) { await camera('camera', false); await camera('server down', true); }
  else await Promise.all([demo('computer', { viewport: { width: 1440, height: 900 } }), demo('phone', { viewport: { width: 390, height: 844 } })]);
} finally { await server.close(); gemini.close(); }
console.log(failures.length ? `\n${failures.length} failed` : '\nAll passed');
process.exit(failures.length ? 1 : 0);
