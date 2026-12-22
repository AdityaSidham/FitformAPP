// Connects the camera, the coach and the screen.
import '@fontsource-variable/archivo/wdth.css';
import '@fontsource-variable/atkinson-hyperlegible-next/wght.css';
import './style.css';
import { draw } from './draw';
import { DEMO, DrawnLifter } from './engine/demo';
import { EXERCISES, confidence, type FaultId } from './engine/exercises';
import { film, perform, type Camera } from './engine/figure';
import type { Frame } from './engine/geometry';
import { MIN_CONFIDENCE } from './engine/reps';
import { Session, type Block, type SessionEvent, type SetSummary } from './engine/session';
import { CameraError, closeCamera, loadPose, openCamera, watch } from './pose';
import { Player, type Said } from './voice/player';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const video = $<HTMLVideoElement>('video'), canvas = $<HTMLCanvasElement>('canvas'), ctx = canvas.getContext('2d')!;
const view = (v: 'setup' | 'work' | 'rest' | 'done') => { document.body.dataset.view = v; };
const FAULT: Record<FaultId, string> = {
  shallow: 'too shallow', knees: 'knees drifted in', lean: 'tipped forward', dive: 'dropped too fast', lockout: 'arms not straight', arch: 'leaned away from upright', short: 'stopped short', swing: 'swung the weight', elbows: 'elbows drifted forward',
};
const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;

/* The plan */

const START: Block[] = [{ exercise: 'squat', sets: 2, reps: 8, rest: 60 }, { exercise: 'press', sets: 2, reps: 8, rest: 60 }, { exercise: 'curl', sets: 2, reps: 10, rest: 45 }];
const LIMITS = { sets: [0, 6, 1], reps: [1, 20, 1], rest: [15, 180, 15] } as const;
const saved = (() => { try { return JSON.parse(localStorage.getItem('plan') ?? 'null') as Block[] | null; } catch { return null; } })();
const plan = START.map(b => {
  const old = Array.isArray(saved) ? saved.find(s => s?.exercise === b.exercise) : undefined, out = { ...b };
  for (const k of ['sets', 'reps', 'rest'] as const) if (typeof old?.[k] === 'number') out[k] = Math.min(LIMITS[k][1], Math.max(LIMITS[k][0], old[k]));
  return out;
});

function planForm() {
  $('plan').replaceChildren(...plan.map(b => {
    const set = document.createElement('fieldset'), legend = document.createElement('legend');
    legend.textContent = EXERCISES[b.exercise].name;
    set.append(legend, ...(['sets', 'reps', 'rest'] as const).map(k => {
      const [min, max, step] = LIMITS[k], row = document.createElement('div'), label = document.createElement('span'), out = document.createElement('output');
      row.className = 'step';
      label.textContent = { sets: 'Sets', reps: 'Reps', rest: 'Rest' }[k];
      const show = () => {
        out.textContent = k === 'rest' ? `${b.rest} s` : String(b[k]);
        set.dataset.off = String(b.sets === 0);
        $<HTMLButtonElement>('start').disabled = plan.every(p => p.sets === 0);
      };
      const button = (sign: 1 | -1) => {
        const el = document.createElement('button');
        el.type = 'button'; el.textContent = sign === 1 ? '+' : '−';
        el.setAttribute('aria-label', `${sign === 1 ? 'More' : 'Less'} ${k === 'rest' ? 'rest' : k}, ${EXERCISES[b.exercise].name}`);
        el.onclick = () => { b[k] = Math.min(max, Math.max(min, b[k] + sign * step)); localStorage.setItem('plan', JSON.stringify(plan)); show(); };
        return el;
      };
      row.append(label, button(-1), out, button(1));
      show();
      return row;
    }));
    return set;
  }));
}

/* The workout */

let player: Player | null = null, session: Session | null = null, stop: (() => void) | null = null, isDemo = false;
let liveOff = false, fault: FaultId | null = null, wake: WakeLockSentinel | null = null, lastFrame = 0, fps = 0;
const tell = (detail: object) => document.dispatchEvent(new CustomEvent('coach', { detail })); // lets tests follow along

function onSaid(s: Said) {
  $('words').textContent = s.text;
  if (s.by === 'clip' && !s.waited) $('timing').textContent = `Voice started ${Math.round(s.fromFrame)} ms after the camera saw it. ${Math.round(fps)} frames a second.`;
  tell({ type: 'said', ...s });
}

async function begin(demo: boolean) {
  stopAll();
  isDemo = demo;
  $('status').textContent = '';
  player ??= Object.assign(new Player(), { onSaid });
  const ready = player.unlock();
  const buttons = [$<HTMLButtonElement>('start'), $<HTMLButtonElement>('demo'), $<HTMLButtonElement>('again')];
  buttons.forEach(b => { b.disabled = true; });
  try {
    let pose;
    if (!demo) {
      $('status').textContent = 'Starting the camera and loading the tracker.';
      [, pose] = await Promise.all([openCamera(video), loadPose()]);
    }
    await Promise.all([ready, player.recorded ? null : player.load()]);
    $('status').textContent = '';
    session = new Session(demo ? DEMO.plan : plan.filter(b => b.sets > 0).map(b => ({ ...b })));
    document.body.dataset.source = demo ? 'drawn' : 'camera';
    view('work');
    progress();
    if (pose) {
      canvas.width = video.videoWidth; canvas.height = video.videoHeight;
      stop = watch(video, pose, onFrame);
    } else stop = drawn(new DrawnLifter(session, DEMO.sets, CAMERA));
    wake = (await navigator.wakeLock?.request('screen').catch(() => null)) ?? null;
  } catch (e) {
    closeCamera(video);
    if (!(e instanceof CameraError)) console.error(e);
    $('status').textContent = e instanceof CameraError ? e.message : 'The body tracker did not load. Check your connection and start again.';
    view('setup');
    idle();
  } finally {
    buttons.forEach(b => { b.disabled = false; });
  }
}

function stopAll() {
  stop?.(); stop = null;
  player?.hush();
  closeCamera(video);
  void wake?.release().catch(() => {}); wake = null;
  fault = null;
}

const CAMERA: Camera = { yaw: 38, width: 900, height: 1000 };
function eachFrame(f: (now: number) => void): () => void {
  let id = requestAnimationFrame(function go(now) { id = requestAnimationFrame(go); f(now); });
  return () => cancelAnimationFrame(id);
}
function drawn(lifter: DrawnLifter) {
  canvas.width = CAMERA.width; canvas.height = CAMERA.height;
  return eachFrame(() => { const now = performance.now(); onFrame(lifter.frame(now / 1000, player!.talking), now); });
}
/** Before you start, the lifter squats on its own. */
function idle() {
  canvas.width = CAMERA.width; canvas.height = CAMERA.height;
  document.body.dataset.source = 'drawn';
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches, show = (t: number) => {
    const rep = { peak: 84, down: 1.6, up: 1.3, pause: 1.2 };
    draw(ctx, film(0, perform('squat', [rep], still ? 1.4 : t % 4.1)!, CAMERA), { exercise: 'squat', drawn: true, fault: null, tracking: true });
  };
  if (still) show(0); else stop = eachFrame(now => show(now / 1000));
}

function onFrame(f: Frame | null, now: number, shot?: HTMLCanvasElement) {
  if (shot && (canvas.width !== shot.width || canvas.height !== shot.height)) { canvas.width = shot.width; canvas.height = shot.height; } // the phone was turned
  if (!session) return;
  if (lastFrame) fps += (1000 / Math.max(1, now - lastFrame) - fps) * 0.05;
  lastFrame = now;
  handle(session.tick(now / 1000, f), now);
  if (!session || session.phase === 'done') return;
  const tracking = !!f && confidence(session.exercise, f.world) >= MIN_CONFIDENCE;
  draw(ctx, f, { shot, exercise: session.current.exercise, drawn: isDemo, fault, tracking });
  number(now / 1000);
}
// The rest timer keeps going when this tab is hidden and frames stop.
setInterval(() => { const now = performance.now(); if (stop && session?.phase === 'rest' && now - lastFrame > 400) handle(session.tick(now / 1000, null), now); }, 250);

function handle(events: SessionEvent[], since: number) {
  const s = session!;
  for (const e of events) {
    tell(e);
    if (e.type === 'say') player!.say(e.line, e.urgent, since);
    if (e.type === 'rep') fault = e.faults[0] ?? null;
    if (e.type === 'summary') { rested(e.summary); if (s.phase === 'rest') talkAbout(e.summary, e.previous); }
    if (e.type === 'phase') {
      if (e.phase === 'rest') { view('rest'); fault = null; }
      else if (e.phase === 'done') setTimeout(() => { if (session === s) finish(); }, 3200); // let the last line land
      else view('work');
      progress();
    }
  }
}

/** Between sets: a line made for this set if the server can, or a recorded one about the same fault. */
function talkAbout(summary: SetSummary, previous?: SetSummary) {
  const instead = `rest.${summary.mainFault ?? 'clean'}`, s = session!, set = s.summaries.length;
  if (isDemo || liveOff) return player!.say(instead);
  const reply = fetch('/api/coach', { method: 'POST', headers: { 'content-type': 'application/json', 'x-coach-passcode': $<HTMLInputElement>('passcode').value }, body: JSON.stringify({ summary, previous }) })
    .then(r => { if ([401, 404, 405, 503].includes(r.status)) liveOff = true; return r; });
  player!.live(reply, instead, () => session === s && s.phase === 'rest' && s.summaries.length === set);
}

/* The screen */

/** The big number. It fills up as you near full range, and turns solid when the rep counts. */
function number(t: number) {
  const s = session!, el = $('number'), { counter: c, exercise: ex } = s;
  if (s.phase === 'rest') {
    el.dataset.state = 'done';
    el.textContent = String(Math.max(0, Math.ceil(s.restEnds - t)));
    $('what').textContent = s.set < s.current.sets ? `Rest. Set ${s.set + 1} of ${s.current.sets} is next` : `Rest. ${EXERCISES[s.plan[s.block + 1].exercise].name} is next`;
    return;
  }
  $('what').textContent = `${ex.name}, set ${s.set} of ${s.current.sets}. Aim for ${s.current.reps}`;
  const counted = ex.countAt === 'peak' && c.moving && c.counted;
  el.dataset.state = c.moving && !counted ? 'filling' : 'done';
  el.textContent = String(s.reps + (c.moving && !counted ? 1 : 0));
  const far = c.moving ? Math.min(1, Math.max(0, (c.extreme - ex.rest) / (ex.full - ex.rest))) : 0;
  el.style.setProperty('--fill', `${Math.round(far * 100)}%`);
}

function progress() {
  const s = session!, sets = s.plan.flatMap((b, i) => Array.from({ length: b.sets }, (_, k) => ({ b, i, k: k + 1 })));
  $('progress').replaceChildren(...sets.map(({ b, i, k }) => {
    const li = document.createElement('li'), now = i === s.block && k === s.set, over = i < s.block || (i === s.block && k < s.set) || (now && (s.phase === 'rest' || s.phase === 'done'));
    li.dataset.state = over ? 'done' : now ? 'now' : 'next';
    li.title = `${EXERCISES[b.exercise].name}, set ${k}`;
    const text = document.createElement('span');
    text.textContent = `${li.title}, ${over ? 'done' : now ? 'now' : 'to do'}`;
    li.append(text);
    return li;
  }));
}

const found = (s: SetSummary) => (Object.entries(s.faults) as [FaultId, number][]).sort((a, b) => b[1] - a[1]).map(([id, n]) => `${plural(n, 'rep')} ${FAULT[id]}`);
function rested(s: SetSummary) {
  const lines = [`${plural(s.reps, 'rep')} counted${s.notCounted ? `, ${s.notCounted} not` : ''}`, ...found(s).slice(0, 2)];
  $('facts').replaceChildren(...lines.map(l => Object.assign(document.createElement('li'), { textContent: l })));
}

function finish() {
  const sets = session?.summaries ?? [];
  stopAll();
  session = null;
  if (!sets.length) { view('setup'); return idle(); }
  const table = document.createElement('table'), head = table.createTHead().insertRow();
  for (const h of ['Set', 'Counted', 'Not counted', 'Lift time', 'What to fix']) { const th = document.createElement('th'); th.scope = 'col'; th.textContent = h; head.append(th); }
  const body = table.createTBody();
  for (const s of sets) {
    const row = body.insertRow(), th = document.createElement('th');
    th.scope = 'row'; th.textContent = `${s.name} ${s.set}`;
    row.append(th);
    for (const [label, text] of [['Counted', `${s.reps} of ${s.target}`], ['Not counted', String(s.notCounted)], ['Lift time', `${s.liftSeconds} s`], ['What to fix', found(s).join(', ') || 'Nothing']]) { const td = row.insertCell(); td.dataset.label = label; td.textContent = text; }
  }
  $('table').replaceChildren(table);
  $('results-title').textContent = isDemo ? 'The demo workout' : 'Your workout';
  view('done');
  $('results-title').focus();
}

$('start').onclick = () => begin(false);
$('demo').onclick = () => begin(true);
$('again').onclick = () => begin(isDemo);
$('back').onclick = () => { view('setup'); idle(); };
$('end').onclick = finish;
const skip = () => { if (session && stop) { const now = performance.now(); player!.hush(); handle(session.skip(now / 1000), now); } };
$('skip').onclick = skip;
$('mute').onclick = e => { const b = e.currentTarget as HTMLButtonElement, on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', String(on)); b.textContent = on ? 'Unmute' : 'Mute'; if (player) player.muted = on; };
$<HTMLInputElement>('passcode').value = localStorage.getItem('passcode') ?? '';
$('passcode').onchange = e => { localStorage.setItem('passcode', (e.target as HTMLInputElement).value); liveOff = false; };
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && stop && session) navigator.wakeLock?.request('screen').then(w => { wake = w; }, () => {}); });
planForm();
idle();

