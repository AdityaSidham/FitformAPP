// Measures how well the app counts, with a coach and in free mode, and how calmly the athlete copies people.
//   npm run eval                       people who aren't exercising: how often does it count something?
//   npm run eval -- folder [folder]    recorded sets with known counts. eval/README.md says how to make a folder
import { readFileSync, writeFileSync } from 'node:fs';
import { basename } from 'node:path';
import { runnerImport } from 'vite';

const root = new URL('..', import.meta.url).pathname, load = async f => (await runnerImport(root + f, { root, logLevel: 'error' })).module;
const { clips, score, scoreNames } = await load('eval/count.ts'), { scoreCoached } = await load('eval/coached.ts'), { scoreCalm } = await load('eval/steady.ts'), { Session } = await load('src/engine/session.ts'), { EXERCISES } = await load('src/engine/exercises.ts'), { stray } = await load('eval/stray.ts'), { shoot } = await load('src/engine/figure.ts'), { FreeCounter } = await load('src/engine/free.ts'), { Eyes } = await load('src/engine/person.ts');
const pct = v => `${Math.round(v * 100)}%`, results = {};

for (const folder of process.argv.slice(2)) {
  const list = clips(folder), r = score(list), c = scoreCoached(list), name = basename(folder), line = (n, x) => console.log(`  ${n.padEnd(20)} ${String(x.clips).padStart(4)} ${pct(x.exact).padStart(7)} ${pct(x.offByOne).padStart(12)} ${x.error.toFixed(2).padStart(7)}`);
  console.log(`${name}, free mode\n  ${''.padEnd(20)} clips   exact   within one   error`); line('all', r.all);
  for (const [action, x] of Object.entries(r.by)) line(action, x);
  console.log(`${name}, coached\n  ${''.padEnd(20)} clips   exact   within one   seen within one   error   reps corrected   lights that could judge`);
  for (const [action, x] of Object.entries(c.by)) console.log(`  ${action.padEnd(20)} ${String(x.clips).padStart(4)} ${pct(x.exact).padStart(7)} ${pct(x.offByOne).padStart(12)} ${pct(x.noticed).padStart(17)} ${x.error.toFixed(2).padStart(7)} ${`${x.corrected} of ${x.reps}`.padStart(16)}   ${Object.entries(x.lit).map(([l, v]) => `${l} ${pct(v)}`).join(', ')}`);
  const calm = scoreCalm(list), said = (n, x) => console.log(`  ${n.padEnd(20)} ${x.jumpsPerMinute.toFixed(0).padStart(5)} ${x.spinsPerMinute.toFixed(1).padStart(8)} ${`${x.degreesBehind.toFixed(1)}°`.padStart(9)} ${`${(x.impossible * 100).toFixed(1)}%`.padStart(12)}`);
  console.log(`${name}, how the athlete moves\n  ${''.padEnd(20)} jumps    spins    behind   impossible   (jumps and spins a minute)`); said('all', calm.all);
  for (const [action, x] of Object.entries(calm.by)) said(action, x);
  const names = scoreNames(list), tell = (n, x) => console.log(`  ${n.padEnd(20)} ${String(x.clips).padStart(4)} ${pct(x.right).padStart(7)} ${pct(x.unsure).padStart(9)} ${pct(1 - x.right - x.unsure).padStart(7)}`);
  console.log(`${name}, what free mode calls it\n  ${''.padEnd(20)} clips   right   not sure   wrong`); tell('all', names.all); for (const [action, x] of Object.entries(names.by)) tell(action, x);
  results[name] = { free: { all: r.all, by: r.by }, names, coached: c.by, calm };
}

const SECONDS = 90, seeds = Array.from({ length: 16 }, (_, i) => 200 + i), coached = Object.keys(EXERCISES).filter(e => !EXERCISES[e].timed), wrong = Object.fromEntries(coached.map(e => [e, 0])); let reps = 0, times = 0;
for (const seed of seeds) {
  let s = seed; const noise = () => { s = (s * 48271) % 2147483647; return (s / 2147483647 - 0.5) * 0.024; }, eyes = new Eyes(), c = new FreeCounter(), sets = coached.map(exercise => new Session([{ exercise, sets: 1, reps: 50, rest: 5 }]));
  for (const x of stray(SECONDS, 25, seed)) {
    const f = eyes.look(x.t, { ...shoot(x.t, x.pts, { yaw: 0, width: 640, height: 720, noise }), size: [640, 720] });
    if (f) for (const e of c.update(f)) if (e.type === 'learned') times++;
    for (const set of sets) if (set.phase !== 'done') set.tick(x.t, f);
  }
  reps += c.count; sets.forEach((set, i) => { wrong[coached[i]] += set.reps; });
}
results.notExercising = { minutes: (seeds.length * SECONDS) / 60, times, reps, coached: wrong };
console.log(`People who aren't exercising: counted something ${times} times in ${results.notExercising.minutes} minutes, ${reps} reps in all`);
console.log(`With a coach waiting for each exercise, over the same minutes: ${Object.entries(wrong).map(([e, n]) => `${EXERCISES[e].name.toLowerCase()} ${n}`).join(', ')}`);
if (process.argv.length > 2) {
  const at = new URL('results.json', import.meta.url), kept = JSON.parse(readFileSync(at, 'utf8')); // the light test and earlier versions keep their results
  writeFileSync(at, JSON.stringify({ ...kept, ...results }, (k, v) => (typeof v === 'number' ? Math.round(v * 1000) / 1000 : v), 1) + '\n');
}
