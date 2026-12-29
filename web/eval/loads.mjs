// Puts the squat lab's numbers next to what laboratories measured.
//   npm run eval:loads
import { runnerImport } from 'vite';

const root = new URL('..', import.meta.url).pathname, { APART, apart, DEEP, deep, FRY, fry, HELD, held, PUSHED, pushed, STOOD, stood } = (await runnerImport(`${root}eval/studies.ts`, { root, logLevel: 'error' })).module;
const row = (what, measured, model) => console.log(`  ${what.padEnd(66)} ${measured.padStart(22)} ${model.padStart(12)}`), signed = v => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(1)}%`, share = v => `${(v * 100).toFixed(1)}%`;
const mean = l => l.reduce((n, v) => n + v, 0) / l.length, alike = (a, b) => { const [x, y] = [mean(a), mean(b)]; return a.reduce((n, v, i) => n + (v - x) * (b[i] - y), 0) / Math.sqrt(a.reduce((n, v) => n + (v - x) ** 2, 0) * b.reduce((n, v) => n + (v - y) ** 2, 0)); };

row('', 'measured', 'this model');
const back = held(); for (const [i, bar] of HELD.bars.entries()) { const with_ = bar ? `${bar * 100}% of the body’s weight on the bar` : 'nothing on the bar'; row(`Knees held back, ${with_}: knee load`, signed(HELD.knee[i]), signed(back[i].knee)); row(`Knees held back, ${with_}: hip load`, signed(HELD.hip[i]), signed(back[i].hip)); }
const f = fry(); row('The body’s weight on the bar, knees free: knee load, N·m', FRY.free.join(' ± '), f.free.toFixed(1)); row('The same with the knees held back', FRY.held.join(' ± '), f.held.toFixed(1));
const p = pushed(); for (const [i, s] of PUSHED.stance.entries()) row(`Feet ${s} hip widths apart: how hard they push outwards`, share(PUSHED.push[i]), share(p[i]));
const w = apart(); row(`Feet ${APART.wide} instead of ${APART.narrow} shoulder widths apart: knee load`, 'more', signed(w.knee)); row('The same: hip load', 'more', signed(w.hip));
const down = deep(); for (const [i, d] of DEEP.entries()) row(`Well below the knees instead of level, ${d.bar} on the bar: knee load`, signed(d.change), signed(down[i]));
const mine = stood(); for (const k of ['knee', 'hip', 'back']) row(`Nine ways to stand, with and without weight: ${k} load`, `alike: r ${alike(STOOD.map(s => s[k]), mine.map(m => m[k])).toFixed(2)}`, `${Math.round(100 * mean(STOOD.map((s, i) => mine[i][k] / s[k])))}% of it`);
process.exit();
