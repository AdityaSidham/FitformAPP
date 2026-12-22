// Draws sets for the rep model to learn from, next to the real ones: the app's own lifter from every side, and people who aren't exercising.
//   node eval/model/drawn.mjs folder
import { mkdirSync, writeFileSync } from 'node:fs';
import { runnerImport } from 'vite';

const root = new URL('../..', import.meta.url).pathname, load = async f => (await runnerImport(root + f, { root, logLevel: 'error' })).module;
const { film, perform, still, shoot, PEAK } = await load('src/engine/figure.ts'), { EXERCISES } = await load('src/engine/exercises.ts'), { stray } = await load('eval/stray.ts');
const [folder] = process.argv.slice(2), FPS = 15; mkdirSync(folder, { recursive: true });
let seed = 3; const r = () => (seed = (seed * 48271) % 2147483647) / 2147483647, between = (a, b) => a + (b - a) * r();
function write(id, action, frames, marks) {
  const size = 1 + 33 * 7, n = new Float32Array(frames.length * size);
  frames.forEach((f, i) => { n[i * size] = f.t; f.world.forEach((p, k) => n.set([p.x, p.y, p.z, p.visibility], i * size + 1 + k * 4)); f.image.forEach((p, k) => n.set([p.x, p.y, p.z], i * size + 133 + k * 3)); });
  writeFileSync(`${folder}/${id}.bin`, new Uint8Array(n.buffer)); writeFileSync(`${folder}/${id}.json`, JSON.stringify({ action, count: marks.length / 2, marks }));
}
const TAUGHT = { squat: 'squat', pushup: 'push_up', jack: 'jump_jack', situp: 'situp' };
for (const ex of Object.keys(EXERCISES).filter(e => !EXERCISES[e].timed)) for (let k = 0; k < (TAUGHT[ex] ? 20 : 14); k++) {
  const from = still(ex).angle, pace = between(0.6, 1.5), wait = between(0.5, 2.5), marks = [], shake = between(0.004, 0.02), c = { yaw: between(-90, 90), width: 640, height: 720, noise: () => (r() - 0.5) * 2 * shake };
  const reps = Array.from({ length: Math.round(between(4, 9)) }, () => ({ peak: from + (PEAK[ex] - from) * between(0.68, 1.02), down: pace * between(0.6, 1.1), up: pace * between(0.6, 1.1), pause: between(0.05, 0.7) }));
  // Now and then a small dip on the spot, which isn't a rep.
  for (let i = reps.length; i >= 0; i--) if (r() < 0.3) reps.splice(i, 0, { peak: from + (PEAK[ex] - from) * between(0.08, 0.32), down: pace * between(0.4, 1), up: pace * between(0.4, 1), pause: between(0.05, 0.7), dip: true });
  let at = wait; for (const x of reps) { if (!x.dip) marks.push(at, at + x.down + x.up); at += x.down + x.up + x.pause; }
  const frames = []; for (let t = 0; t < at + 1.5; t += 1 / FPS) frames.push(film(t, (t > wait ? perform(ex, reps, t - wait) : null) ?? still(ex), c));
  write(`drawn-${ex}-${k}`, TAUGHT[ex] ?? `drawn ${ex}`, frames, marks);
}
for (let k = 0; k < 16; k++) { const c = { yaw: between(-60, 60), width: 640, height: 720, noise: () => (r() - 0.5) * 0.024 }; write(`stray-${k}`, 'nothing', [...stray(30, FPS, 900 + k)].map(x => shoot(x.t, x.pts, c)), []); }
