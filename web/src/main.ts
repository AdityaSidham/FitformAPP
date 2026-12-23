// Connects the camera, the coach, the stage and the screens.
import '@fontsource-variable/anybody/standard.css';
import '@fontsource-variable/atkinson-hyperlegible-next/wght.css';
import './ui/ui.css';
import { Clean } from './engine/clean';
import { SHOW } from './engine/correct';
import { DEMO, DrawnLifter, wander } from './engine/demo';
import { EXERCISES, confidence, gear, measure, withDepth, type ExerciseId, type FaultId, type Rep } from './engine/exercises';
import type { Camera } from './engine/figure';
import { FreePlay, type Compared, type PlayEvent } from './engine/freeplay';
import type { Frame } from './engine/geometry';
import { MIN_CONFIDENCE } from './engine/reps';
import { Session, type Block, type SessionEvent, type SetSummary } from './engine/session';
import type { Build } from './engine/skeleton';
import { talk } from './engine/talk';
import { Mirror } from './engine/track';
import { Hands } from './hands';
import { CameraError, closeCamera, loadPose, openCamera, watch, type Shot, type Tracker } from './pose';
import { opening } from './scene/opening';
import { paired } from './scene/hold';
import { lying, Show, type Angle, type Fix, type Moment } from './scene/show';
import type { Room, View } from './scene/stage';
import { Builder } from './ui/builder';
import { picture } from './ui/picture';
import type { Readout } from './ui/readout';
import { clock, FAULTS, NEEDS, PLACE, plural } from './ui/words';
import { Player, type Said } from './voice/player';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T, all = (q: string) => [...document.querySelectorAll<HTMLElement>(q)], body = document.body;
const video = $<HTMLVideoElement>('video'), canvas = $<HTMLCanvasElement>('camera'), ctx = canvas.getContext('2d')!, stageEl = $<HTMLCanvasElement>('stage');
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const params = new URLSearchParams(location.search);
const tell = (detail: object) => document.dispatchEvent(new CustomEvent('coach', { detail })); // lets tests follow along
let readout: Readout | null = null; // ?test shows how fast everything runs
if (params.has('test')) void import('./ui/readout').then(m => { readout = new m.Readout(() => show?.stage ?? null); });
type Screen = 'hello' | 'build' | 'live' | 'rest' | 'done';
type Kind = 'workout' | 'free';

/* The stage */

let show: Show | null = null, cast: Build = 'man';
try { if (localStorage.getItem('athlete') === 'woman') cast = 'woman'; } catch { /* private window */ }
const builder = new Builder();
const load = (b: Pick<Block, 'exercise' | 'weight' | 'kit'>) => ({ how: b.weight === undefined ? 'none' as const : gear(b.exercise, b.kit)?.hold ?? 'none' as const, kg: b.weight ?? 0 });

/** The small picture takes the camera's own shape, so your head and feet are never cut off. */
function inset() {
  const shape = Math.min(1.8, Math.max(0.55, canvas.width / canvas.height)), area = innerWidth <= 760 ? 14400 : 43800;
  body.style.setProperty('--in-w', `${Math.round(Math.sqrt(area * shape))}px`); body.style.setProperty('--in-h', `${Math.round(Math.sqrt(area / shape))}px`);
  if (body.dataset.view === 'live') fit();
}

/** Where the camera stands for each screen. */
function view(screen: Screen, ex: ExerciseId | null): Partial<View> {
  const small = innerWidth <= 760, flat = !!ex && lying(ex), high = ex === 'press' || ex === 'jack', live = screen === 'live' || screen === 'rest';
  const v: View = flat ? { turn: live ? 0 : 64, rise: live ? 9 : 11, far: 5.3, look: 0.42, aside: 0.17, up: 0.02 } : { turn: live ? 0 : screen === 'hello' ? 24 : 32, rise: 6, far: high ? 6.6 : 5.7, look: high ? 1.12 : 0.95, aside: screen === 'hello' ? 0.225 : 0.18, up: 0 };
  if (small) { v.aside = screen === 'live' && !flat ? -0.1 : 0; v.up = screen === 'hello' ? 0.2 : flat ? 0.17 : 0.19; v.far *= flat ? 1.65 : screen === 'hello' ? 1.45 : 1.6; v.rise += 2; }
  else v.far *= Math.min(1.5, Math.max(1, 1.45 / (innerWidth / innerHeight)));
  return v;
}
function aim(quick = false) {
  if (show) show.pair = innerWidth <= 760 ? { apart: 0.72, aside: -0.05, far: 1.22 } : { apart: 0.98, aside: -0.1, far: 1.16 };
  const s = body.dataset.view as Screen; show?.view(view(s, s === 'build' ? builder.chosen : s === 'live' || s === 'rest' ? exercise() : null), quick);
}
function go(screen: Screen) { body.dataset.view = screen; aim(); fit(); }
function fit() { const r = stageEl.getBoundingClientRect(); if (r.width && r.height) show?.resize(r.width, r.height); }

function room(to: Room, quick = calm) {
  body.dataset.room = to; show?.room(to, quick);
  document.querySelector('meta[name=theme-color]')?.setAttribute('content', to === 'hall' ? '#20262a' : '#dfe3e2');
  for (const b of all('[data-to]')) b.setAttribute('aria-pressed', String(b.dataset.to === to));
}
/** The athlete does whatever the builder is set to. */
function pose() { const b = builder.block; show?.perform(b.exercise, load(b), b.depth); }
builder.onChange = what => { pose(); if (what === 'depth') show?.linger(); if (what === 'move' || what === 'room') aim(); };

/* The workout */

let player: Player | null = null, session: Session | null = null, free: FreePlay | null = null, mirror: Mirror | null = null, clean = new Clean();
const hands = new Hands();
let tracking: Tracker | null = null; // once it has loaded
let stop: (() => void) | null = null, isDemo = false, kind: Kind = 'workout', lastFrame = 0, fps = 0, wake: WakeLockSentinel | null = null, attempt = 0;
let fix: Fix | null = null, squash = 0, speed = 0, bent = 0, judged = 0, lastSaid = '';
/** Kept through the set, for the replay. */
let moments: Moment[] = [], log: { rep: Rep; faults: FaultId[]; usual: number }[] = [], shownSet: SetSummary | null = null, replayed = false;
const exercise = (): ExerciseId | null => (session ? session.current.exercise : free?.set?.exercise ?? null);

function onSaid(s: Said) {
  // The talk between sets comes in pieces, so let it build up on screen.
  $('words').textContent = [lastSaid, s.line].every(l => l.startsWith('talk.')) ? `${$('words').textContent} ${s.text}` : s.text;
  lastSaid = s.line; tell({ type: 'said', ...s });
}
const say = (line: string, urgent = false, since = performance.now()) => player?.say(line, urgent, since);

const CAMERA: Camera = { yaw: 12, width: 640, height: 480 };
async function begin(what: Kind, demo: boolean) {
  const mine = ++attempt;
  stopAll(); note(''); kind = what; isDemo = demo;
  player ??= Object.assign(new Player(), { onSaid }); player.muted = $('mute').getAttribute('aria-pressed') === 'true';
  const ready = player.unlock(), plan = demo ? DEMO.plan.map(b => ({ ...b })) : builder.workout;
  if (demo) room(what === 'workout' ? 'hall' : 'studio');
  body.dataset.kind = what; body.dataset.phase = 'loading'; body.dataset.big = 'athlete';
  $('end').textContent = what === 'free' ? 'Finish' : 'End workout';
  $('what').textContent = what === 'free' ? 'Free mode' : EXERCISES[plan[0].exercise].name;
  $('hint').textContent = demo ? 'Getting the athlete ready' : 'Starting the camera. Allow it if your browser asks.';
  $('words').textContent = ''; $('sight').hidden = true; $('best').hidden = true; $('number').textContent = '0'; wrong(null);
  if (what === 'free') show?.perform('squat', { how: 'none', kg: 0 }); else show?.perform(plan[0].exercise, load(plan[0]), plan[0].depth);
  go('live');
  try {
    let tracker: Tracker | null = null;
    if (!demo) {
      await openCamera(video);
      if (mine !== attempt) return closeCamera(video);
      $('hint').textContent = 'Loading the body tracker. It only takes this long the first time.';
      tracker = tracking = await loadPose(); hands.reset(); if (show) hands.start(); if (readout) { readout.tracker = tracker; readout.hands = hands; } // the hands can join late
    }
    await Promise.all([ready, player.load(), show?.prepare()]);
    if (mine !== attempt) return;
    clean = new Clean(); mirror = show ? new Mirror(cast) : null; moments = []; log = []; $('hint').textContent = ''; $('words').textContent = '';
    const start = performance.now() / 1000;
    if (what === 'workout') { session = new Session(plan, null); live(); }
    else { free = new FreePlay(); body.dataset.phase = 'ready'; $('hint').textContent = 'Do any exercise. It learns your movement, then counts.'; if (mirror) show?.copy(mirror, null, { how: 'none', kg: 0 }); aim(); lamps(); }
    if (tracker) stop = watch(video, tracker, onFrame, e => { console.error(e); stopAll(); home(what === 'free' ? 'hello' : 'build'); note('The body tracker stopped. Reload the page and start again.'); });
    else {
      canvas.width = CAMERA.width; canvas.height = CAMERA.height; inset();
      const lifter = session && new DrawnLifter(session, DEMO.sets, CAMERA);
      let last = 0;
      stop = eachFrame(now => { if (now - last < 30) return; last = now; onFrame(lifter ? lifter.frame(now / 1000, player!.talking) : wander(now / 1000 - start, CAMERA), now); });
    }
    wake = (await navigator.wakeLock?.request('screen').catch(() => null)) ?? null;
    tell({ type: 'started', kind: what, demo, plan: what === 'workout' ? plan : null });
  } catch (e) {
    if (mine !== attempt) return;
    if (!(e instanceof CameraError)) console.error(e);
    stopAll(); home(what === 'free' ? 'hello' : 'build');
    note(e instanceof CameraError ? e.message : 'The coach did not load. Check your connection and start again.', ['Watch a demo', () => begin(what, true)]);
  }
}
function eachFrame(f: (now: number) => void): () => void { let id = requestAnimationFrame(function next(now) { id = requestAnimationFrame(next); f(now); }); return () => cancelAnimationFrame(id); }

function stopAll() {
  stop?.(); stop = null; player?.hush(); closeCamera(video);
  void wake?.release().catch(() => {}); wake = null; session = null; free = null; mirror = null; fix = null; show?.correct(null); show?.stage.judge(null);
}
/** Back to a screen where nothing is running. */
function home(screen: 'hello' | 'build') { delete body.dataset.phase; body.dataset.big = 'athlete'; if (screen === 'build') { builder.draw(); void loadPose().catch(() => {}); } pose(); go(screen); }

/** Shows the set that's about to start. */
function live() {
  const s = session!, b = s.current, set = `Set ${s.set} of ${b.sets}`;
  body.dataset.phase = s.phase; wrong(null);
  $('what').replaceChildren(EXERCISES[b.exercise].name, Object.assign(document.createElement('small'), { textContent: b.weight ? `${set}, ${b.weight} kg${paired(load(b).how) ? ' in each hand' : ''}` : set }));
  $('hint').textContent = s.phase === 'framing' ? `${PLACE[EXERCISES[b.exercise].stand]} and step back until I can see all of you.` : s.phase === 'ready' ? 'Ready. Start when you like.' : '';
  if (mirror) show?.copy(mirror, b.exercise, load(b));
  if (body.dataset.view !== 'live') go('live'); else aim();
  if (s.phase !== 'set') { moments = []; log = []; }
  lamps(); lights([null, null, null]);
}

function onFrame(raw: Frame | null, now: number, shot?: Shot, took = 0) {
  if (raw && shot) raw = hands.apply(raw, shot, took);
  readout?.tracked(raw, now, took, shot ? [shot.width, shot.height] : [CAMERA.width, CAMERA.height]);
  if (shot && (canvas.width !== shot.width || canvas.height !== shot.height)) { canvas.width = shot.width; canvas.height = shot.height; inset(); } // the phone was turned
  if (!session && !free) return;
  if (lastFrame) fps += (1000 / Math.max(1, now - lastFrame) - fps) * 0.05;
  lastFrame = now;
  if (raw && shot) raw.size = [shot.width, shot.height];
  const f = raw && clean.apply(raw), t = clockAt(now), ex = session ? withDepth(EXERCISES[session.current.exercise], session.current.depth) : null, clear = !!f && (!ex || confidence(ex, f.world) >= MIN_CONFIDENCE);
  if (f) missed = now; else if (mirror && now - missed > 1500 && mirror.frame) mirror.idle();
  if (f && mirror) { mirror.update(f); const m = Show.moment(mirror, t); if (m && session?.phase === 'set') { moments.push(m); if (moments.length > 5400) moments.shift(); } }
  if (session) handle(session.tick(t, f), now); else if (free) played(free.tick(f), now);
  if (body.dataset.view === 'live') picture(ctx, f, shot, fix?.fault ?? null, clear);
  // How far into the rep you are squashes the number.
  if (session && ex && f && clear && !ex.timed) bent = Math.min(1, Math.max(0, (measure(f.world)[ex.drive] - ex.rest) / (ex.full - ex.rest))); else bent = free ? Math.min(1, Math.max(0, free.progress)) : 0;
  if (fix && session && fix.exercise === session.current.exercise && session.counter?.moving && (session.counter.extreme - fix.rep.extreme) * EXERCISES[fix.exercise].dir > 0) fix.rep.extreme = session.counter.extreme;
}
/** Pictures reach the coach a moment after they were taken, so other clocks can be ahead. Time never runs backwards for the coach. */
let latest = 0, missed = 0;
function clockAt(now: number) { return (latest = Math.max(latest, now / 1000)); }
// The rest timer keeps going when this tab is hidden and frames stop.
setInterval(() => { const now = performance.now(); if (stop && session?.phase === 'rest' && now - lastFrame > 400) handle(session.tick(clockAt(now), null), now); }, 250);

function handle(events: SessionEvent[], since: number) {
  for (const e of events) if (e.type === 'summary') shownSet = e.summary; // the rest screen needs it before anything else
  for (const e of events) {
    const s = session; if (!s) return;
    tell(e);
    if (e.type === 'say') { say(e.line, e.urgent, since); if (e.urgent) spring(); }
    if (e.type === 'rep') {
      log.push({ rep: e.rep, faults: e.sure, usual: s.usual }); call(e.rep.full);
      amiss(e.sure[0] ? { fault: e.sure[0], exercise: s.current.exercise, rep: { ...e.rep }, usual: s.usual } : null);
    }
    if (e.type === 'tip') { $('hint').textContent = 'Good reps. Take a little longer on the way down.'; setTimeout(() => { if (session === s && s.phase === 'set') $('hint').textContent = ''; }, 4500); }
    if (e.type === 'view' && s.phase === 'framing') $('hint').textContent = e.needs === 'still' || e.needs === 'nobody' ? `${PLACE[EXERCISES[s.current.exercise].stand]}. ${NEEDS[e.needs]}` : e.needs ? NEEDS[e.needs] : '';
    if (e.type === 'form') amiss(e.faults[0] ? { fault: e.faults[0], exercise: s.current.exercise, rep: {} as Rep, usual: Infinity } : null);
    if (e.type === 'summary' && s.phase === 'rest') { for (const line of talk(e.summary, e.previous)) say(line); if (replayed) say('replay'); }
    if (e.type === 'phase') {
      if (e.phase === 'rest') rest();
      else if (e.phase === 'done') { body.dataset.phase = 'done'; setTimeout(() => { if (session === s) finish(); }, 3200); } // let the last line land
      else if (e.phase === 'set') { body.dataset.phase = 'set'; $('hint').textContent = ''; }
      else live();
    }
  }
}

/** Shows a mistake on the athlete, or clears it once you've put it right. */
function amiss(next: Fix | null) {
  if (next?.fault === fix?.fault && next) { fix = next; show?.correct(next, false); return; }
  if (next || fix) show?.correct(next);
  fix = next; wrong(next?.fault ?? null);
}
function wrong(fault: FaultId | null) { $('wrong').hidden = !fault; if (fault) { $('wrong-what').textContent = FAULTS[fault][0]; $('wrong-fix').textContent = FAULTS[fault][1]; } }

/* The numbers */

const spring = () => { speed -= 9; };
/** One lamp for each rep, like the referees' lights: lit when it counted, red when it didn't. */
function lamps() {
  const n = session && !EXERCISES[session.current.exercise].timed ? session.current.reps : 0;
  $('lamps').replaceChildren(...Array.from({ length: n }, () => document.createElement('li')));
}
/** The referees' lights in the hall. A phone's screen is too narrow for them. */
function lights(calls: (boolean | null)[]) { show?.stage.judge(body.dataset.room === 'hall' && innerWidth > 760 ? calls : null); }
function call(good: boolean) {
  const list = $('lamps'), next = [...list.children].find(l => !(l as HTMLElement).dataset.call) as HTMLElement | undefined, open = [...list.children].filter(l => (l as HTMLElement).dataset.call !== 'good').length;
  if (next) next.dataset.call = good ? 'good' : 'bad';
  if (!good && open) list.append(document.createElement('li')); // it didn't count, so there's still one to do
  lights([good, good, good]);
  judged = performance.now();
}
function numbers(dt: number) {
  for (let i = 0; i < 3; i++) { speed += ((bent - squash) * 300 - speed * 22) * (dt / 3); squash += speed * (dt / 3); }
  $('count').style.setProperty('--squash', squash.toFixed(3));
  if (judged && performance.now() - judged > 2200) { judged = 0; if (session && session.phase !== 'rest') lights([null, null, null]); }
  const s = session, el = $('number'), put = (t: string) => { if (el.textContent !== t) el.textContent = t; };
  if (s?.phase === 'rest') put(clock(s.restEnds - performance.now() / 1000)); else if (s) put(String(s.reps)); else if (free) { put(String(free.reps || (free.counter.maybe ? free.counter.maybe : 0))); $('count').classList.toggle('unsure', !free.reps && free.counter.maybe > 0); }
  if (!free) $('count').classList.remove('unsure');
}

/* Free mode */

function played(events: PlayEvent[], since: number) {
  for (const e of events) {
    tell(e);
    if (e.type === 'say') say(e.line, e.urgent, since);
    if (e.type === 'legs') $('sight').hidden = e.seen;
    if (e.type === 'maybe') $('hint').textContent = 'That looks like two. One more and I have it.';
    if (e.type === 'movement') { body.dataset.phase = 'set'; $('what').textContent = e.set.name; if (mirror) show?.copy(mirror, e.set.exercise, { how: 'none', kg: 0 }); aim(); }
    if (e.type === 'rep') { spring(); best(e.compared); }
    if (e.type === 'rest') { body.dataset.phase = 'ready'; $('hint').textContent = 'Carry on, or start something new.'; }
  }
}
/** This rep against your best one. */
function best(c: Compared) {
  $('best').hidden = false;
  const put = (id: string, text: string, low: boolean) => { const el = $(id); el.textContent = text; el.classList.toggle('low', low); }, s = c.sides;
  put('best-range', c.range === null ? 'Not clear' : c.range > 0.97 ? 'Full' : `${Math.round(c.range * 100)}%`, c.range !== null && c.range < 0.8);
  put('best-speed', `${c.seconds.toFixed(1)} s`, false);
  const gap = s ? Math.round((1 - Math.min(s.left, s.right)) * 100) : 0;
  put('best-sides', !s ? 'Not clear' : gap < 9 ? 'Even' : `${s.left < s.right ? 'Left' : 'Right'} ${gap}% less`, gap >= 22);
}

/* Rest */

function rest() {
  tracking?.pause();
  const s = session!, set = shownSet!, next = s.set < s.current.sets ? `Set ${s.set + 1} of ${s.current.sets} is next` : `${EXERCISES[s.plan[s.block + 1]?.exercise ?? s.current.exercise].name} is next`;
  body.dataset.phase = 'rest'; body.dataset.big = 'athlete'; wrong(null); fix = null; $('hint').textContent = '';
  $('what').replaceChildren('Rest', Object.assign(document.createElement('small'), { textContent: `${set.timed ? `Held for ${set.reps} seconds` : `${plural(set.reps, 'rep')} counted${set.notCounted ? `, ${set.notCounted} didn’t` : ''}`}. ${next}.` }));
  show?.stage.judge(null);
  // The rep to look at: the first with the main mistake, else the last with any, else your fullest one.
  const main = set.mainFault ? log.findIndex(l => l.faults.includes(set.mainFault!)) : -1, bad = main >= 0 ? main : log.map(l => l.faults.length > 0).lastIndexOf(true), fault = main >= 0 ? set.mainFault! : log[bad]?.faults[0], dir = EXERCISES[set.exercise].dir;
  const at = bad >= 0 ? bad : log.reduce((top, l, i) => ((l.rep.extreme - (log[top]?.rep.extreme ?? -Infinity * dir)) * dir > 0 ? i : top), 0), l = log[at], clip = l ? moments.filter(m => m.t > l.rep.start - 0.25 && m.t < l.rep.end + 0.2) : [];
  const has = !!show && clip.length > 5; $('replay').hidden = !has; replayed = has && !!fault;
  if (has) {
    $('replay-title').replaceChildren(`Rep ${at + 1} in slow motion: `, fault ? Object.assign(document.createElement('em'), { textContent: FAULTS[fault][0].toLowerCase() }) : 'your fullest one');
    show!.replay(clip, set.exercise, load(s.current), fault ? { fault, exercise: set.exercise, rep: l.rep, usual: l.usual } : null);
  } else show?.perform(set.exercise, load(s.current), s.current.depth);
  go('rest');
  // Start from the side that shows the mistake.
  if (has) look(fault ? sideFor(fault) : 'side'); playing(!calm);
}
const sideFor = (f: FaultId): Angle => SHOW[f].view;
function look(angle: Angle) { show?.look(angle); for (const b of all('[data-look]')) b.setAttribute('aria-pressed', String(b.dataset.look === angle)); }
const scrub = $<HTMLInputElement>('scrub'), track = (k: number) => scrub.parentElement!.style.setProperty('--at', k.toFixed(3));
scrub.oninput = () => { const k = Number(scrub.value) / 1000; show?.scrub(k); track(k); playing(false); };
function playing(on: boolean) { show?.play(on); $('play').textContent = on ? 'Pause' : 'Play'; $('play').setAttribute('aria-pressed', String(on)); }

/* The end */

function finish() {
  tracking?.pause();
  const sets = session?.summaries ?? [], moved = free?.sets ?? [], wasFree = !!free, carried = session ? load(session.current) : { how: 'none' as const, kg: 0 };
  for (const e of free?.finish() ?? []) if (e.type === 'say') { player?.hush(); say(e.line); }
  const speaking = player; if (wasFree) player = null; // let the last word play while everything else stops
  stopAll(); player = speaking;
  if (!sets.length && !moved.length) return home(wasFree ? 'hello' : 'build');
  const reps = wasFree ? moved.reduce((n, m) => n + m.reps.length, 0) : sets.reduce((n, s) => n + (s.timed ? 0 : s.reps), 0), row = (name: string, count: string, more: string) => { const li = document.createElement('li'), b = document.createElement('b'), n = document.createElement('span'), p = document.createElement('p'); b.textContent = name; n.textContent = count; p.textContent = more; li.append(b, n, p); return li; };
  $('done-title').textContent = reps ? plural(reps, 'rep') : 'Held it';
  $('sets').replaceChildren(...(wasFree
    ? moved.map(m => row(m.name, plural(m.reps.length, 'rep'), `${m.reps.filter(r => (r.range ?? 1) > 0.9).length} of ${m.reps.length} went as far as your best. ${(m.reps.reduce((n, r) => n + r.seconds, 0) / m.reps.length).toFixed(1)} seconds a rep.`))
    : sets.map(s => { const bad = (Object.entries(s.faults) as [FaultId, number][]).sort((a, b) => b[1] - a[1]); return row(`${s.name}, set ${s.set}`, s.timed ? `${s.reps} of ${s.target} s` : `${s.reps} of ${s.target}`, bad.length ? bad.slice(0, 2).map(([f, n]) => `${FAULTS[f][0]} ${n === 1 ? 'once' : n === 2 ? 'twice' : `${n} times`}.`).join(' ') : EXERCISES[s.exercise].trust === 'counts' ? 'Counted only.' : 'Nothing to fix.'); })));
  $('change').textContent = wasFree ? 'Set up a workout' : 'Change the workout';
  delete body.dataset.phase; go('done'); $('done-title').focus(); tell({ type: 'finished' });
  const last = wasFree ? moved[moved.length - 1]?.exercise ?? 'squat' : sets[sets.length - 1].exercise; show?.perform(last, carried);
}

/* Buttons */

function note(text: string, action?: [string, () => void]) {
  const box = $('alert'); box.replaceChildren(text);
  if (action) { const b = document.createElement('button'); b.type = 'button'; b.textContent = action[0]; b.onclick = () => { note(''); action[1](); }; box.append(b); }
}
$('to-build').onclick = () => { note(''); home('build'); $('build-title').focus(); };
$('to-free').onclick = () => begin('free', false); $('to-demo').onclick = () => begin('workout', true);
$('start').onclick = () => begin('workout', false); $('add').onclick = () => builder.add();
$('again').onclick = () => begin(kind, isDemo); $('change').onclick = () => { home('build'); $('build-title').focus(); };
$('end').onclick = () => { if (session || free) finish(); else { attempt++; stopAll(); home(kind === 'free' ? 'hello' : 'build'); } };
$('home').onclick = () => { attempt++; stopAll(); note(''); home('hello'); };
$('skip').onclick = () => { if (session && stop) { const now = performance.now(); player?.hush(); handle(session.skip(clockAt(now)), now); } };
$('play').onclick = () => playing(!show?.playing);
$('swap').onclick = () => { body.dataset.big = body.dataset.big === 'camera' ? 'athlete' : 'camera'; fit(); };
$('mute').onclick = e => { const b = e.currentTarget as HTMLButtonElement, on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', String(on)); b.textContent = on ? 'Unmute' : 'Mute'; if (player) player.muted = on; };
for (const b of all('[data-look]')) b.onclick = () => look(b.dataset.look as Angle);
for (const b of all('[data-to]')) b.onclick = () => { endOpening?.(); room(b.dataset.to as Room); builder.enter(b.dataset.to as Room); if (body.dataset.view === 'done') go('build'); };
for (const b of all('[data-build]')) { b.setAttribute('aria-pressed', String(b.dataset.build === cast)); b.onclick = async () => { cast = b.dataset.build as Build; try { localStorage.setItem('athlete', cast); } catch { /* private window */ } for (const x of all('[data-build]')) x.setAttribute('aria-pressed', String(x === b)); await show?.cast(cast); }; }
// Drag the stage to look around.
let from: { x: number; y: number } | null = null;
stageEl.onpointerdown = e => { from = { x: e.clientX, y: e.clientY }; stageEl.setPointerCapture(e.pointerId); };
stageEl.onpointermove = e => { if (from) { show?.orbit(e.clientX - from.x, e.clientY - from.y); from = { x: e.clientX, y: e.clientY }; } };
stageEl.onpointerup = stageEl.onpointercancel = () => { from = null; };
addEventListener('resize', () => { inset(); fit(); aim(true); });
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && stop) navigator.wakeLock?.request('screen').then(w => { wake = w; }, () => {}); });

/* Setting the stage */

let endOpening: (() => void) | null = null;
async function raise() {
  room('hall', true); builder.enter('hall');
  const first = !calm && !params.has('still') && !sessionStorage.getItem('opened');
  if (first) { room('studio', true); body.dataset.opening = ''; }
  try {
    await Promise.race([Promise.all([document.fonts.load('900 40px "Anybody Variable"'), document.fonts.load('400 17px "Atkinson Hyperlegible Next Variable"')]), new Promise(r => setTimeout(r, 2500))]);
    show = await Show.make(stageEl, cast, calm, undefined, params.has('sharp'));
  } catch (e) { console.warn('stage:', e); body.dataset.flat = ''; body.dataset.big = 'camera'; delete body.dataset.opening; room('hall', true); return; }
  show.onReplay = k => { scrub.value = String(Math.round(k * 1000)); track(k); };
  show.room(body.dataset.room as Room, true); fit(); aim(true);
  let before = performance.now();
  eachFrame(now => { if (now - before < 10.5) return; /* fast screens ask for 120 a second, and 60 is plenty */ readout?.drawn(now); const dt = Math.min(0.1, (now - before) / 1000); before = now; show!.tick(dt); if (session || free) numbers(Math.min(dt, 0.04)); });
  if (!first) { show.perform('squat', { how: 'back', kg: 100 }); tell({ type: 'open' }); return; }
  try { sessionStorage.setItem('opened', '1'); } catch { /* private window */ }
  show.perform('squat', { how: 'back', kg: 140 }); show.wait = 2.9; show.weight.set({ how: 'back', kg: 140 }, true);
  const o = opening(show, $('title'), $('line'), () => { delete body.dataset.opening; room('hall'); });
  const skip = $('skip-intro'), key = (e: KeyboardEvent) => { if (e.key === 'Escape') o.skip(); };
  skip.hidden = false; skip.onclick = o.skip; endOpening = o.skip; addEventListener('keydown', key);
  await o.done; skip.hidden = true; endOpening = null; removeEventListener('keydown', key); show.wait = 0; tell({ type: 'open' });
}
void raise().then(() => { const demo = params.get('demo'); if (demo) void begin(demo === 'free' ? 'free' : 'workout', true); });
