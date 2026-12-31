// Takes the README's pictures of the running app, on a computer and on a phone, with the site's own athlete in front of the camera.
//   node tools/screens.mjs              all of them, about ten minutes without a graphics card
//   node tools/screens.mjs check past   just those: home, lab, check, see, results, best, past, phones
// The workouts in the past ones are made up.
import { mkdirSync } from 'node:fs';
import { app, launch, out, site, studio } from './clock.mjs';

const wanted = process.argv.slice(2), does = name => !wanted.length || wanted.includes(name); mkdirSync(out, { recursive: true });
const COMPUTER = { viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1.5 }, PHONE = { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true };
const server = await site(), [browser, camera] = await Promise.all([launch(), launch()]);

/** Lets time go by until something is true, and then `more` seconds longer. `see` is what the camera sees: a picture, or one for every second. */
async function until(a, what, { more = 0, rate = 15, see, most = 240 } = {}) {
  let left = null; for (let i = 0; i < most * rate; i++) { if (see) await a.show(typeof see === 'function' ? await see(i / rate) : see); await a.step(1000 / rate); if (left === null && await a.page.evaluate(what)) left = Math.round(more * rate); if (left !== null && left-- <= 0) return; }
  throw new Error(`it never came to that: ${what}`);
}
/** Draws what's there now, twice, because the first drawing decides how sharp the second one is. The app draws at most 60 times a second, so a shorter step wouldn't draw anything. */
const look = async a => { await a.step(20, true); await a.step(20, true); };
const save = async (a, name) => { await look(a); await a.page.screenshot({ path: `${out}/${name}.jpg`, type: 'jpeg', quality: 82 }); console.log(`${name}.jpg`); };

/** Up to the camera check, when it's nearly sure. */
async function check(context, room, { kg = 0, search = '' } = {}) {
  const a = await app(browser, server.url, { context, search, size: [960, 720], saved: { athlete: 'woman' } }), film = await studio(camera, server.url, { kg, view: { turn: 18, far: 5.3 } }), see = await film(0);
  await a.page.click('#to-build'); await a.page.click(`[data-to=${room}]`); await a.page.click('[data-id=squat]'); await a.page.click('#next'); await a.show(see); await a.page.waitForTimeout(1500); await a.page.click('#start');
  await a.until(() => document.body.dataset.phase === 'framing'); await a.page.waitForTimeout(300); await a.freeze(); await until(a, () => Number(document.getElementById('sure').getAttribute('aria-valuenow')) >= 60, { rate: 30, see }); return { ...a, film, see };
}
/** The replay is at the bottom of the rep, where the mistake shows. */
const low = () => Math.abs(document.getElementById('scrub').value - 480) < 30;
/** A lighter workout last week, so the demo sets a new best. */
const LIGHTER = JSON.stringify([{ at: Date.now() - 6e8, kind: 'workout', room: 'hall', reps: 5, rows: [{ name: 'Squat, set 1', count: '5 of 5', more: '60 kg.' }], sets: [{ ex: 'squat', reps: 5, kg: 60, kit: 'bar', marks: 'ggggg' }] }]);
/** Seven weeks of training, a bit more weight every time. */
function weeks() {
  const now = new Date(), at = (back, hour) => new Date(now.getFullYear(), now.getMonth(), now.getDate() - back, hour, 5).getTime(), all = [], marks = (n, slips = [], short = []) => Array.from({ length: n }, (_, i) => (short.includes(i) ? 'x' : slips.includes(i) ? 'm' : 'g')).join('');
  const add = (t, sets) => all.unshift({ at: t, kind: 'workout', room: 'hall', reps: sets.reduce((n, s) => n + (s.timed ? 0 : s.reps), 0), rows: sets.map((s, i) => ({ name: `${s.name}, set ${1 + sets.slice(0, i).filter(o => o.name === s.name).length}`, count: s.timed ? `${s.reps} of 60 s` : `${s.reps} of 8`, more: '' })), sets: sets.map(({ name: _, ...s }) => s), plan: [{ exercise: 'squat', sets: 3, reps: 8, rest: 90, weight: 85, kit: 'bar', depth: 100 }] });
  const squat = (kg, reps, slips, short = []) => ({ name: 'Squat', ex: 'squat', kg, kit: 'bar', depth: 100, reps, marks: marks(reps + short.length, slips, short) }), curl = (kg, reps) => ({ name: 'Curl', ex: 'curl', kg, kit: 'pair', reps, marks: marks(reps) }), pushup = reps => ({ name: 'Push-up', ex: 'pushup', reps }), plank = reps => ({ name: 'Plank', ex: 'plank', timed: true, reps });
  [60, 62.5, 65, 65, 70, 72.5, 70, 75, 77.5, 80, 80, 85].forEach((kg, i) => { add(at(47 - i * 4, 18), [squat(kg, 8, i % 3 ? [2] : [1, 5]), squat(kg, 8 - (i % 3)), squat(kg, 6, [], i % 4 ? [] : [6]), ...(i % 2 ? [curl(8 + Math.floor(i / 4) * 2, 10), curl(8, 10)] : [pushup(10 + i), pushup(9 + i), plank(30 + i * 5)])]); });
  add(at(0, 9), [squat(87.5, 5), squat(87.5, 5, [1])]); return JSON.stringify(all);
}

/** Several pictures in one, side by side on the page's own dark ground. */
async function sheet(name, shots, { width, height, style }) {
  const page = await browser.newPage({ viewport: { width, height } }); await page.setContent(`<style>body { margin: 0; height: ${height}px; background: #161b1e; ${style}</style>${shots.map(s => `<img src="${s}">`).join('')}`);
  await page.waitForFunction(() => [...document.images].every(i => i.complete)); await page.screenshot({ path: `${out}/${name}.jpg`, type: 'jpeg', quality: 84 }); await page.close(); console.log(`${name}.jpg`);
}
const shoot = async a => { await look(a); return `data:image/png;base64,${(await a.page.screenshot()).toString('base64')}`; };

if (does('home')) {
  const a = await app(browser, server.url, { context: COMPUTER }), shots = []; await a.freeze();
  for (const beat of [0, 2, 3, 4]) { await a.page.evaluate(i => window.home.show(i), beat); for (let i = 0; i < 70; i++) await a.step(66); if (!beat) await a.page.evaluate(() => window.fitform().stage.sign('Your double', undefined, 0)); /* a moment after the opening, when all of it can be read */ shots.push(await shoot(a)); } await a.page.close();
  await sheet('home', shots, { width: 1600, height: 1005, style: 'display: grid; grid-template-columns: 1fr 1fr; gap: 10px; } img { width: 795px; display: block; }' });
}
if (does('lab')) {
  const a = await app(browser, server.url, { context: { ...COMPUTER, viewport: { width: 1440, height: 810 } } }), still = async n => { for (let i = 0; i < n; i++) await a.step(50); }; await a.freeze();
  await a.page.evaluate(() => { const r = document.getElementById('whatif'); scrollTo({ top: r.offsetTop + 0.2 * (r.offsetHeight - innerHeight), behavior: 'instant' }); }); await still(80);
  await a.page.evaluate(() => [...document.querySelectorAll('#whatif-tries button')].find(b => b.textContent === 'Hold the knees back').click()); await still(80); await save(a, 'lab'); await a.page.close();
}
if (does('check')) { const a = await check(COMPUTER, 'studio'); await save(a, 'check'); await a.page.close(); }
if (does('see')) { // on the way down into the fourth squat
  const a = await check(COMPUTER, 'hall', { kg: 60, search: '&see' }), ease = x => (1 - Math.cos(Math.PI * x)) / 2, squats = t => { const s = t % 2.8; return a.film(s < 1.1 ? ease(s / 1.1) : s < 2 ? 1 - ease((s - 1.1) / 0.9) : 0); };
  await until(a, () => document.body.dataset.phase !== 'framing', { rate: 30, see: a.see, more: 1 }); await until(a, () => document.getElementById('number').textContent === '3', { rate: 30, see: squats, more: 1.5 });
  await a.page.addStyleTag({ content: '#see .how p:last-child { display: none; }' }); await save(a, 'see'); await a.page.close(); // time stands still between two pictures here, so its speed would mean nothing
}
if (does('results')) {
  const a = await app(browser, server.url, { context: COMPUTER, saved: { 'fitform.past': LIGHTER } }); await a.page.click('#to-demo'); await a.freeze();
  await until(a, () => document.body.dataset.view === 'rest', { more: 5 }); await until(a, low); await save(a, 'rest'); await until(a, () => document.body.dataset.view === 'done', { more: 3 }); await until(a, low); await save(a, 'results'); await a.page.close();
}
if (does('best')) {
  const a = await app(browser, server.url, { context: COMPUTER, saved: { 'fitform.past': LIGHTER } }), resting = () => document.body.dataset.view === 'rest'; await a.page.click('#to-demo'); await a.freeze();
  await until(a, resting); await a.page.evaluate(() => document.getElementById('skip').click()); await until(a, () => document.body.dataset.view !== 'rest'); await until(a, resting, { more: 4 }); await until(a, () => document.getElementById('scrub').value > 990); await until(a, low); await save(a, 'best'); await a.page.close();
}
if (does('past')) { const a = await app(browser, server.url, { context: COMPUTER, saved: { 'fitform.past': weeks() } }); await a.page.click('[data-go=past]'); await a.freeze(); await until(a, () => document.body.dataset.view === 'past', { more: 4 }); await save(a, 'past'); await a.page.close(); }
if (does('phones')) {
  const shots = [], c = await check(PHONE, 'studio'); shots.push(await shoot(c)); await c.page.close();
  const a = await app(browser, server.url, { context: PHONE, saved: { 'fitform.past': LIGHTER } }); await a.page.click('#to-demo'); await a.freeze();
  await until(a, () => document.getElementById('wrong-what').textContent === 'Too shallow', { more: 1.6, rate: 30 }); shots.push(await shoot(a)); await until(a, () => document.body.dataset.view === 'done', { more: 3 }); shots.push(await shoot(a)); await a.page.close();
  const p = await app(browser, server.url, { context: PHONE, saved: { 'fitform.past': weeks() } }); await p.page.click('[data-go=past]'); await p.freeze(); await until(p, () => document.body.dataset.view === 'past', { more: 4 }); shots.push(await shoot(p)); await p.page.close();
  await sheet('phones', shots, { width: 1600, height: 930, style: 'display: flex; justify-content: center; align-items: center; gap: 28px; } img { width: 360px; border-radius: 34px; outline: 3px solid #3d474d; outline-offset: 2px; }' });
}
await Promise.all([browser.close(), camera.close()]); await server.close(); process.exit();
