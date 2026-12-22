import { Vector3 } from 'three';
import { Athlete, type Mark } from './scene/athlete';
import { Barbell, makeDumbbell } from './scene/bar';
import { hold, type Hold } from './scene/hold';
import { Stage, type Room } from './scene/stage';
import { Skeleton } from './engine/skeleton';
import { pose } from './engine/figure';
import '@fontsource-variable/anybody/standard.css';
await document.fonts.load('800 40px "Anybody Variable"');
const q = new URLSearchParams(location.search), num = (k: string, d: number) => Number(q.get(k) ?? d), c = document.createElement('canvas'); document.body.append(c);
const stage = new Stage(c), sk = new Skeleton(q.get('build') === 'woman' ? 'woman' : 'man'); Object.assign(window, { stage });
c.id = 'stage'; stage.resize(innerWidth, innerHeight);
const a = await Athlete.make({ build: sk.build }); stage.floor.add(a.group);
const shape = (cave: number) => { const pts = pose({ exercise: ex, angle: num('angle', 80), lean: num('lean', 38), cave }).map(v => new Vector3(...v));
  if (q.get('rest')) [1, -1].forEach((s, i) => { const at = pts[11 + i]; pts[13 + i] = at.clone().add(new Vector3(s * .075, -.28, -.035)); pts[15 + i] = pts[13 + i].clone().add(new Vector3(s * .01, -.24, .07)); for (const h of [17, 19, 21]) pts[h + i] = pts[15 + i].clone(); });
  const p = sk.solve(pts); p.at.hips.y -= sk.lowest(p); const feet = p.at['foot.L'].clone().add(p.at['foot.R']).multiplyScalar(.5); p.at.hips.z -= feet.z - 0.02; sk.place(p.at, p.turn, p.stretch, sk.shape, p.at.hips); return p; };
const ex = (q.get('ex') ?? 'squat') as 'squat', p = shape(num('cave', 0));
const how = (q.get('hold') ?? 'back') as Hold, held = hold(sk, p, how);
if (how === 'each') held.forEach(h => { const d = makeDumbbell(num('kg', 14)); d.position.copy(h.at); d.quaternion.copy(h.turn); stage.floor.add(d); });
else if (how !== 'none') { const b = new Barbell(); b.load(num('kg', 140), true); b.group.position.copy(held[0].at); b.group.quaternion.copy(held[0].turn); stage.floor.add(b.group); }
a.pose(p);
const marks: Mark[] = q.get('red') ? [{ at: sk.rest['shin.L'], size: .17 }, { at: sk.rest['shin.R'], size: .17 }] : []; a.marks = marks;
if (q.get('ghost')) { const g = await Athlete.make({ build: sk.build, ghost: true }), right = shape(0); hold(sk, right, how); g.pose(right); g.group.position.x = num('ghost', 0); g.pose(right); stage.floor.add(g.group); }
stage.ground([[p.at['foot.L'].clone().setY(.03), .09], [p.at['toes.L'].clone().setY(.03), .07], [p.at['foot.R'].clone().setY(.03), .09], [p.at['toes.R'].clone().setY(.03), .07], [p.at.hips, .2]]);
stage.enter((q.get('room') ?? 'hall') as Room, true); stage.see({ turn: num('turn', 28), rise: num('rise', 5), far: num('far', 5.4), look: num('look', .95), aside: num('aside', .17) }, true);
if (q.get('judge')) stage.judge(q.get('judge') === 'no' ? [false, false, true] : [true, true, true]);
await new Promise(r => setTimeout(r, 900)); stage.draw(1); stage.draw(.001); if (!q.get('ui')) document.title = 'ready';
if (q.get('ring')) { stage.enter(q.get('room') === 'hall' ? 'studio' : 'hall'); const n = num('ring', .5) * .95 / .02; for (let i = 0; i < n; i++) stage.draw(.02); }
import '@fontsource-variable/atkinson-hyperlegible-next'; import './ui/ui.css';
const room = q.get('room') ?? 'hall', ui = q.get('ui'); document.body.dataset.room = room; document.body.style.setProperty('--squash', q.get('squash') ?? '0');
const dial = (n: string, v: string, unit: string, at: number, inner = '<i></i>') => `<div class="dial"><span>${n}</span><div class="rail" style="--at:${at}">${inner}<b></b></div><output>${v} <small>${unit}</small></output></div>`;
const top = `<header class="top"><span class="brand">FitForm</span><div class="rooms"><button aria-checked="${room === 'hall'}">With weight</button><button aria-checked="${room !== 'hall'}">Without weight</button></div></header>`;
const names = innerWidth < 760 ? ['Squat', 'Deadlift', 'Press'] : ['Squat', 'Deadlift', 'Shoulder press', 'Curl', 'Row', 'Lunge', 'Lateral raise'];
if (ui === 'build') document.body.insertAdjacentHTML('beforeend', `${top}<main class="build"><ul class="moves">${names.map((n, i) => `<li><button aria-checked="${!i}">${n}</button></li>`).join('')}</ul>${dial('Weight', '140', 'kg', .56, `<i></i><div class="plates">${['green', 'red', 'red'].map(p => `<span style="--c:var(--${p})"></span>`).join('')}</div>`)}${dial('Depth', '95', '°', .7)}${dial('Reps', '8', '', .38)}${dial('Sets', '3', '', .4)}<button class="go">Start training</button></main>`);
if (ui === 'hello') document.body.insertAdjacentHTML('beforeend', `${top}<main class="hello"><h1>Train with your double</h1><p>It copies you through your camera, counts your reps, and shows you the right way when you slip.</p><button class="go">Set up a workout</button></main>`);
await document.fonts.ready; await Promise.all(['900 40px "Anybody Variable"', '400 17px "Atkinson Hyperlegible Next Variable"'].map(f => document.fonts.load(f))); document.title = 'ready';
