// Measures how well free mode counts.
//   npm run eval                       people who aren't exercising: how often does it count something?
//   npm run eval -- folder [folder]    recorded sets with known counts. eval/README.md says how to make a folder
import { writeFileSync } from 'node:fs';
import { basename } from 'node:path';
import { runnerImport } from 'vite';

const root = new URL('..', import.meta.url).pathname, load = async f => (await runnerImport(root + f, { root, logLevel: 'error' })).module;
const { clips, score } = await load('eval/count.ts'), { stray } = await load('eval/stray.ts'), { shoot } = await load('src/engine/figure.ts'), { FreeCounter } = await load('src/engine/free.ts'), { Clean } = await load('src/engine/clean.ts');
const pct = v => `${Math.round(v * 100)}%`, results = {};

for (const folder of process.argv.slice(2)) {
  const r = score(clips(folder)), name = basename(folder), line = (n, x) => console.log(`  ${n.padEnd(20)} ${String(x.clips).padStart(4)} ${pct(x.exact).padStart(7)} ${pct(x.offByOne).padStart(12)} ${x.error.toFixed(2).padStart(7)}`);
  console.log(`${name}\n  ${''.padEnd(20)} clips   exact   within one   error`); line('all', r.all);
  for (const [action, x] of Object.entries(r.by)) line(action, x);
  results[name] = { all: r.all, by: r.by };
}

const SECONDS = 90, seeds = Array.from({ length: 16 }, (_, i) => 200 + i); let reps = 0, times = 0;
for (const seed of seeds) {
  let s = seed; const noise = () => { s = (s * 48271) % 2147483647; return (s / 2147483647 - 0.5) * 0.024; }, clean = new Clean(), c = new FreeCounter();
  for (const x of stray(SECONDS, 25, seed)) for (const e of c.update(clean.apply(shoot(x.t, x.pts, { yaw: 0, width: 640, height: 720, noise })))) if (e.type === 'learned') times++;
  reps += c.count;
}
results.notExercising = { minutes: (seeds.length * SECONDS) / 60, times, reps };
console.log(`People who aren't exercising: counted something ${times} times in ${results.notExercising.minutes} minutes, ${reps} reps in all`);
if (process.argv.length > 2) writeFileSync(new URL('results.json', import.meta.url), JSON.stringify(results, (k, v) => (typeof v === 'number' ? Math.round(v * 1000) / 1000 : v), 1) + '\n');
