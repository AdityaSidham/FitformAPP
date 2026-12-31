// Connects the camera, the coach, the stage and the screens. It loads after the home page's words and picture (main.ts).
import { help, lamp, PARTS, Settled, ticks, type Need, type Part } from './engine/advice';
import { SHOW } from './engine/correct';
import { DEMO, DrawnLifter, wander } from './engine/demo';
import { EXERCISES, confidence, gear, measure, withDepth, type ExerciseId, type FaultId, type Rep } from './engine/exercises';
import type { Camera } from './engine/figure';
import { FreePlay, type Compared, type PlayEvent } from './engine/freeplay';
import { J, type Frame } from './engine/geometry';
import { Eyes } from './engine/person';
import { RaisedHand } from './engine/raise';
import { MIN_CONFIDENCE } from './engine/reps';
import { beats, ideal, next, worth } from './engine/review';
import { Session, type Block, type SessionEvent, type SetSummary, type Why } from './engine/session';
import { Shelf } from './engine/shelf';
import { seen } from './engine/sight';
import type { Build } from './engine/skeleton';
import { Strip } from './engine/strip';
import { talk } from './engine/talk';
import { LIGHTS, isFault, lightsFor, type LightName, type Lights, type Reason } from './engine/verdict';
import { Mirror } from './engine/track';
import { Hands } from './hands';
import type { Reading } from './light';
import { canKeep, keepPage, reached, wish } from './offline';
import { CameraError, closeCamera, loadPose, openCamera, watch, type Shot, type Tracker } from './pose';
import { Follow, quiet } from './scene/follow';
import { alongFoot, lowest, type Joints, type Squat } from './engine/loads';
import { lastSquat } from './ui/ifs';
import { WhatIf } from './ui/whatif';
import { paired } from './scene/hold';
import { opening } from './scene/opening';
import { furthest, lying, Show, type Angle, type Beside, type Fix, type Moment } from './scene/show';
import { due, lightsAt, type Room, type View } from './scene/stage';
import type { FreeSet } from './engine/freeplay';
import { ask, asking } from './ui/ask';
import { Builder } from './ui/builder';
import { home } from './ui/home';
import { History } from './ui/history';
import { copyOf, Past, readCopy, type Row, type Workout } from './ui/past';
import { picture } from './ui/picture';
import { around, contain, covered, filled, fitting, Halo, place, points, sideways, union, type Box, type Spot } from './ui/spot';
import type { Readout } from './ui/readout';
import { make, softEnd } from './ui/pieces';
import { canFilm, offer } from './ui/share';
import type { News, See } from './ui/see';
import { story } from './ui/story';
import { keepFree, keepSet, newBests, type Lift } from './ui/progress';
import { Results, cards, freeCards, lifted, type Card } from './ui/results';
import { beat, LOW, SIGNS } from './ui/rep';
import { bestText, clock, COACH, HELD, LIGHT, lightName, NEEDS, PART, PLACE, plural, REASONS, toDo } from './ui/words';
import { Player, type Mode, type Said } from './voice/player';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T, all = (q: string) => [...document.querySelectorAll<HTMLElement>(q)], body = document.body;
const video = $<HTMLVideoElement>('video'), canvas = $<HTMLCanvasElement>('camera'), ctx = canvas.getContext('2d')!, stageEl = $('stage');
const less = matchMedia('(prefers-reduced-motion: reduce)'); let calm = less.matches;
const params = new URLSearchParams(location.search);
const tell = (detail: object) => document.dispatchEvent(new CustomEvent('coach', { detail })); // lets tests follow along
let readout: Readout | null = null; // ?test shows how fast everything runs
if (params.has('test')) { Object.assign(window, { fitform: () => show, home, workout: () => session ?? free }); void import('./ui/readout').then(m => { readout = new m.Readout(() => show?.stage ?? null); }); }
type Screen = 'hello' | 'pick' | 'build' | 'live' | 'rest' | 'done' | 'past';
type Kind = 'workout' | 'free';

/* The stage */

let show: Show | null = null, cast: Build = 'man';
try { if (localStorage.getItem('athlete') === 'woman') cast = 'woman'; } catch { /* private window */ }
const builder = new Builder(), store = (() => { try { return localStorage; } catch { return null; } })(), past = new Past(store);
/** Phones and small computers get fewer people in the stands and a coarser shadow. */
const quality = innerWidth <= 760 || matchMedia('(pointer: coarse)').matches || (navigator.hardwareConcurrency ?? 8) <= 4 ? 'low' : 'high';
const load = (b: Pick<Block, 'exercise' | 'weight' | 'kit'>) => ({ how: b.weight === undefined ? 'none' as const : gear(b.exercise, b.kit)?.hold ?? 'none' as const, kg: b.weight ?? 0 });

/** An upright phone, and one on its side, like in ui.css. */
const media = (q: string) => { const m = matchMedia(q); return () => m.matches; }, slim = media('(max-width: 760px) and (max-aspect-ratio: 4/3)'), onSide = media('(max-height: 520px) and (min-aspect-ratio: 1334/1000)');
/** The small picture takes the camera's own shape, so your head and feet are never cut off. In a low window it's smaller. */
function inset() {
  const shape = Math.min(1.8, Math.max(0.55, canvas.width / canvas.height)), area = slim() ? 14400 : onSide() ? 17000 : 43800 * Math.min(1, (innerHeight / 760) ** 2);
  body.toggleAttribute('data-wide', canvas.width > canvas.height); body.style.setProperty('--ar', (canvas.width / canvas.height).toFixed(4)); body.style.setProperty('--in-w', `${Math.round(Math.sqrt(area * shape))}px`); body.style.setProperty('--in-h', `${Math.round(Math.sqrt(area / shape))}px`);
  if (body.dataset.view === 'live') fit();
}

/** How far the athlete is turned to show you the way to stand, in degrees. */
const TURNED = { side: 90, angle: 40, front: 0 };
/** Where the camera stands for each screen. */
function view(screen: Screen, ex: ExerciseId | null): Omit<View, 'x' | 'z'> {
  const small = slim(), flat = !!ex && lying(ex), high = ex === 'press' || ex === 'jack', live = screen === 'live' || screen === 'rest';
  const v: Omit<View, 'x' | 'z'> = flat ? { turn: live ? 0 : 64, rise: live ? 9 : 11, far: 5.3, look: 0.42, aside: 0.17, up: 0.02 } : { turn: live ? 0 : 32, rise: 6, far: high ? 6.6 : 5.7, look: high ? 1.12 : 0.95, aside: 0.18, up: 0 };
  if (small) { v.aside = screen === 'live' && !flat ? -0.1 : 0; v.up = flat ? 0.17 : 0.19; v.far *= flat ? 1.8 : 1.6; v.rise += 2; }
  else v.far *= Math.min(1.5, Math.max(1, 1.45 / (innerWidth / innerHeight)));
  if (live && ex && body.dataset.phase === 'framing' && !isDemo) v.turn = TURNED[EXERCISES[ex].stand]; // while you get into place he shows you how
  if (screen === 'live' && body.dataset.big === 'camera') { // the small picture is for him alone
    const r = stageEl.getBoundingClientRect(), [wide, tall, look] = flat ? [ex === 'situp' || ex === 'bridge' ? 1.8 : 2.3, 0.95, 0.32] : [ex === 'jack' || ex === 'raise' ? 2.1 : 1.45, ...(high ? [2.65, 1.13] : [2.2, 0.9])]; // metres
    Object.assign(v, { aside: 0, up: 0, rise: flat ? 12 : 6, look, far: Math.max(tall, (wide * r.height) / (r.width || 1)) / 0.48 });
  }
  if (screen === 'rest' || (screen === 'done' && onSide())) { // whole, in what the words, the top bar and the replay's controls leave free
    const words = document.querySelector(`[data-in~=${screen}]:is(.live, .sheet)`)!.getBoundingClientRect(), film = $('replay').getBoundingClientRect(), [l, r, t, b] = [small ? 0 : words.right, innerWidth, small || onSide() ? 58 : 84, (film.height ? film.top : small ? words.top + 56 : innerHeight) - 14], [wide, tall] = flat ? [2.3, 0.95] : [ex === 'jack' || ex === 'raise' ? 2.1 : 1.5, high ? 2.6 : 2.15];
    Object.assign(v, { aside: (l + r) / 2 / innerWidth - 0.5, up: 0.5 - (t + b) / 2 / innerHeight, look: flat ? 0.3 : tall / 2 - 0.08, far: (Math.max(tall / Math.max(b - t, 60), wide / (r - l)) * innerHeight) / 0.48 });
  } else if (screen === 'done' || screen === 'past') {
    if (!small) { v.aside = 0.24; v.far *= 1.08; }
    else { const top = 56, low = innerHeight * 0.44 - 64, tall = flat ? 1.1 : high ? 2.35 : 2; v.up = 0.5 - (top + low) / 2 / innerHeight; if (!flat) { v.far = (tall * innerHeight) / (low - top) / 0.48; v.look = tall / 2 - 0.05; } } // from head to feet above the cards
  }
  return v;
}
/** Where you see the home page's athlete from. Its words are on the left, or below on a narrow screen. */
function seat(b = beat(home.at)): Omit<View, 'x' | 'z'> {
  const shape = innerWidth / innerHeight, last = home.scene === 'last', v = last ? { turn: 24, rise: 8, far: 5.2, look: 0.5 } : b.view;
  return shape < 1 ? { ...v, rise: v.rise + 2, far: v.far * 1.45, aside: 0, up: 0.2 } : { ...v, far: v.far * Math.min(1.5, Math.max(1, 1.45 / shape)), aside: last ? 0.2 : 0.225, up: 0 };
}
/** An upright phone, or one on its side. There the panel takes the athlete's place. */
const phone = () => slim() || onSide();
/** The words you can read right now, all in one box, with some room around them. */
function ink(root: Element, gap: number): Box | null {
  const g = document.createRange(), walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT), l: Box[] = [];
  for (let n; (n = walk.nextNode()); ) { if (!n.nodeValue!.trim() || !n.parentElement!.checkVisibility()) continue; g.selectNode(n); const r = g.getBoundingClientRect(); if (r.width) l.push({ l: r.left - gap, t: r.top - gap, r: r.right + gap, b: r.bottom + gap }); }
  return union(l);
}
/** The boxes of whatever is laid out right now. */
const boxes = (q: string): Box[] => all(q).filter(e => e.checkVisibility()).map(e => e.getBoundingClientRect()).filter(r => r.width && r.height).map(({ left: l, top: t, right: r, bottom: b }) => ({ l, t, r, b }));
/** The small picture, its button and the panel. */
const CORNER = '#swap, #to-see, #see';
/** What's on top of the stage during a set. While the blue body is out, the small picture makes way on an upright phone. */
function covers(): Box[] {
  const c = fix && slim() && !panel() ? null : union(boxes(CORNER)); return [ink(document.querySelector('.live')!, 14), ...all('.top > *').map(e => ink(e, 14)), c && { ...c, l: c.l - 12, t: c.t - 12 }].filter(b => b !== null);
}
type Seen = Omit<View, 'x' | 'z'>;
/** Where the athlete's feet are for a view, and how big a metre is there. */
const stands = ({ far, look, aside, up }: Seen) => { const size = innerHeight / (far * 0.48); return { x: innerWidth * (0.5 + aside), y: innerHeight * (0.5 - up) + look * size, size }; };
/** The nearest place where nothing covers the athlete, and as big as it goes there. He needs it next to the panel, and on a phone for a jumping jack, or the small picture would hide a hand. The plates are on that side of the bar. */
function freed(v: Seen, ex: ExerciseId | null, on: Box[]): Seen {
  const wide = ex === 'jack' ? 0.62 : 0.45, parts = ex && lying(ex) ? [{ l: -1.08, r: 1.08, t: 0.95, b: -0.12 }] : [{ l: -wide, r: wide, t: 1.15, b: -0.08 }, { l: -0.62, r: body.dataset.room === 'hall' ? 0.95 : 0.62, t: ex === 'press' || ex === 'jack' ? 2.5 : 1.94, b: 1.15 }], to = fitting({ l: 0, t: 0, r: innerWidth, b: innerHeight }, on, parts, stands(v));
  return to ? { ...v, far: innerHeight / to.size / 0.48, aside: to.x / innerWidth - 0.5, up: 0.5 - (to.y - v.look * to.size) / innerHeight } : v;
}
/** Whether the three lights hang over the platform. On an upright phone they're only next to the count. */
const overhead = () => body.dataset.room === 'hall' && !slim();
/** When the blue body steps out, the two of them get the biggest place where nothing covers either. The three lights come along unless that would make them much smaller. */
function both(v: Seen, ex: ExerciseId, on: Box[]): Show['pair'] | null {
  const at = stands(v), win = { l: 0, t: 0, r: innerWidth, b: innerHeight }, apart = slim() ? 0.72 : 0.98, wide = ex === 'jack' ? 0.62 : 0.45;
  const parts = lying(ex) ? [{ l: -1.08, r: 1.08, t: 0.95, b: -0.12 }] : [{ l: -wide, r: apart + wide, t: 1.15, b: -0.08 }, { l: -0.62, r: apart + 0.62, t: ex === 'press' || ex === 'jack' ? 2.5 : 1.94, b: 1.15 }]; // legs, and arms with a bar
  const alone = fitting(win, on, parts, at); if (!alone) return null;
  const [lit, higher] = [1, 1.4].map(k => lightsAt({ ...v, far: ((v.far * at.size) / alone.size) * k })), under = overhead() ? fitting(win, on, [...parts, { ...lit, t: higher.t }], at) : null, to = under && under.size > alone.size * 0.8 ? under : alone;
  return { apart, far: at.size / to.size, aside: to.x / innerWidth - 0.5 - v.aside, up: 0.5 - (to.y - v.look * to.size) / innerHeight - v.up };
}
/** Whether all three lights would show. */
function litUp(v: Seen, on: Box[]) { const { x, y, size } = stands(v), at = lightsAt(v), [l, t, r, b] = [x + at.l * size, y - at.t * size, x + at.r * size, y - at.b * size]; return l > 0 && t > 4 && r < innerWidth && !on.some(c => l < c.r && r > c.l && t < c.b && b > c.t); }
function aim(quick = false) {
  if (!show) return; const s = body.dataset.view as Screen, ex = s === 'build' || s === 'pick' ? builder.chosen : s === 'live' || s === 'rest' ? exercise() : s === 'past' ? watched?.ex ?? null : s === 'done' && finished && picked ? ('sets' in finished ? finished.sets : finished.frees)[picked.set]?.exercise ?? null : null, on = s === 'live' && body.dataset.big === 'athlete' ? covers() : null; let v = s === 'hello' ? seat() : view(s, ex); if (on && (panel() || (slim() && ex === 'jack'))) v = freed(v, ex, on);
  const two = on && fix && ex ? both(v, ex, on) : null; show.pair = two ?? (slim() ? { apart: 0.72, aside: -0.05, far: 1.22, up: 0 } : { apart: 0.98, aside: -0.1, far: 1.16, up: 0 });
  show.stage.hang(!on || litUp(two ? { ...v, far: v.far * two.far, aside: v.aside + two.aside, up: v.up + two.up } : v, on), quick); show.view(v, quick);
}
function go(screen: Screen) { body.dataset.view = screen; lay(); aim(); fit(); }
function fit() {
  lay(); spots = null; const r = stageEl.getBoundingClientRect(), v = body.dataset.view!, words = v === 'hello' ? null : document.querySelector(`:is(.build, .sheet)[data-in="${v}"]`); if (r.width && r.height) show?.resize(r.width, r.height);
  if (show && v !== 'hello') show.stage.quiet = slim() ? 0 : words ? words.getBoundingClientRect().right / innerWidth + (onSide() ? 0.1 : 0.06) : onSide() ? 0.6 : 0.34; // nothing lights up behind the words
}

/* What it sees */

const strip = new Strip(); let see: See | null = null, seeing = false, fine = 1, spare = { at: '', top: 0 }; // how many of the camera's pixels go into one of the window's, and on a phone the least room the words left it in this set
/** The panel with what the tracker finds and what the coach makes of it, while it's open. */
const panel = () => (body.hasAttribute('data-see') ? see!.el : null);
/** What came with the last picture. */
const NOTHING: Pick<News, 'light' | 'body' | 'reps' | 'halves'> = { light: null, body: null, reps: 0, halves: false }; let glance = NOTHING;
/** Whether you're still getting into place. The ring closing around you belongs to that. */
const placing = () => !!session && !isDemo && (session.phase === 'framing' || (closing && session.phase === 'ready'));
/** Everything the panel shows, as it is right now. */
const report = (): News => ({ ...glance, person: eyes.person, ex: placing() ? undefined : session?.current.exercise ?? null, on: session?.counter.said?.on ?? null, needs: session?.counter.needs ?? 0, chip: tracking?.chip });
/** Opens or closes it. Its code only loads once somebody wants it. */
async function sees(on: boolean) {
  seeing = on;
  if (on && !see) {
    try { const { See } = await import('./ui/see'); if (!see) { see = new See(strip, $('camera-box')); $('to-see').after(see.el); new ResizeObserver(() => { spots = null; lay(); aim(); }).observe(see.el); } } catch (e) { console.error(e); seeing = false; note('That didn’t load. Check your connection and try again.'); }
    if (!seeing) return; // or somebody changed their mind
  }
  const [long, short] = $('to-see').children; long.textContent = on ? 'Hide what it sees' : 'See what it sees'; short.textContent = on ? 'Hide' : 'What it sees';
  if (on && phone() && body.dataset.big === 'camera' && !body.hasAttribute('data-steps')) { swapped = false; body.dataset.big = 'athlete'; } // there's only room for one of them
  inset(); aim();
}
/** Opens the panel where there's a place for it, and puts the camera's picture into it, all of the picture and as big as it goes. */
function lay() {
  const { view: at, phase, big } = body.dataset, camera = big === 'camera'; body.toggleAttribute('data-see', seeing && !!see && at === 'live' && phase !== 'loading' && !(phone() && camera)); if (!panel()) { spare.at = ''; return; } see!.turn(performance.now(), report());
  const words = document.querySelector('.live')!.getBoundingClientRect(), win = `${innerWidth} ${innerHeight}`; spare = { at: win, top: win === spare.at ? Math.min(spare.top, words.top) : words.top }; // it doesn't grow again when the words get fewer, or it would go up and down all the time
  body.style.setProperty('--see-b', `${Math.round(spare.top + 46)}px`); body.style.setProperty('--see-l', `${Math.round(words.right + 18)}px`); // on phones, down to the words or next to them
  const r = (camera ? $('camera-box') : see!.slot).getBoundingClientRect(), p = contain(r.width, r.height, canvas.width / canvas.height, 50, 50); fine = canvas.width / (p.r - p.l || 1);
  if (camera) body.style.setProperty('--pos', sideways(r.width, r.height, canvas.width / canvas.height, see!.el.getBoundingClientRect().left).toFixed(3)); else for (const [k, v] of Object.entries({ x: r.left + p.l, y: r.top + p.t, w: p.r - p.l, h: p.b - p.t })) body.style.setProperty(`--at-${k}`, `${v.toFixed(1)}px`);
}

function room(to: Room, quick = calm) {
  body.dataset.room = to; show?.room(to, quick);
  document.querySelector('meta[name=theme-color]')?.setAttribute('content', to === 'hall' ? '#20262a' : '#dfe3e2');
  for (const b of all('[data-to]')) b.setAttribute('aria-pressed', String(b.dataset.to === to));
}
/* The home page's stage */

let follow: Follow | null = null, set: { scene: typeof home.scene; scrolls: boolean } | null = null, endOpening: (() => void) | null = null;
const SQUAT = { how: 'back' as const, kg: 100 };
/** Every frame of the home page. The rep follows the scroll, and further down there may be nothing to draw. */
function onHome(dt: number, took: number, quick: boolean) {
  const s = show!, b = home.frame(dt), { scene, scrolls } = home;
  if (!set || scene !== set.scene || scrolls !== set.scrolls) {
    const was = set?.scene, near = was === 'lab' && scene === 'rep' || was === 'rep' && scene === 'lab'; set = { scene, scrolls }; lab.who(cast); lab.stage(home.live);
    if (scene && scene !== 'lab' && s.posed) s.perform('squat', SQUAT, LOW);
    if (scene) { follow!.stop(); if (!near) s.letGo(); s.empty = scene === 'last'; s.hold(calm ? 0 : null); if (!near) s.view(scene === 'lab' ? beside() : seat(b), true); if (scene !== 'rep') s.stage.sign(scene === 'lab' ? '' : 'Your turn', innerWidth < innerHeight ? 0 : 0.72); else if (!s.script) s.stage.sign(SIGNS[0], innerWidth < innerHeight ? 0 : quiet(0)); }
  }
  if (!scene) return;
  if (scene === 'rep' && scrolls && !s.script) follow!.tick(home.at, b, seat(b), dt);
  if (scene === 'lab') onLab(s, dt);
  s.tick(dt, took, quick); if (scene === 'rep') home.after(s.levels); else if (scene === 'lab' && home.lines) overLab(s);
  if (body.dataset.drawn === undefined) body.dataset.drawn = ''; // the live stage takes the picture's place
}
/* The squat lab, further down the same page. The athlete does what its sliders say. */

const lab = new WhatIf(), ease = (x: number) => { const k = Math.min(1, Math.max(0, x)); return k * k * (3 - 2 * k); };
/** Seen from their right, between the numbers and the sliders. */
function beside(): Omit<View, 'x' | 'z'> {
  const from = $('whatif-loads').getBoundingClientRect().right, to = $('whatif-title').getBoundingClientRect().left, far = Math.max(4.7, (innerHeight * 1.45) / (0.48 * (to - from)));
  return { turn: -90, rise: 3, far, look: 0.153 * far, aside: (from + to) / 2 / innerWidth - 0.5, up: 0 };
}
/** They come over from the end of the rep as you scroll, and sink into the squat on the way. */
function onLab(s: Show, dt: number) {
  const k = ease(home.into / 0.7), a = seat(beat(1)), b = beside(), mix = (n: keyof typeof a) => a[n] + (b[n] - a[n]) * k, to = lab.at(ease((home.into - 0.25) / 0.6));
  s.keepUp(dt, home.moves ? 70 : 26); /* a click on a slider shouldn't make him jump */ s.follow({ turn: mix('turn'), rise: mix('rise'), far: mix('far'), look: mix('look'), aside: mix('aside'), up: mix('up') }, 1); s.stand(to.points, lab.is.bar);
}
let start: { of: Squat; at: Joints } | null = null;
/** The lines between the joints and the weight, on top of them. */
function overLab(s: Show) {
  const now = s.joints(alongFoot(lab.now)); if (!now) return; if (start?.of !== lab.was) start = { of: lab.was, at: s.joints(0.5, lab.was.points)! };
  lab.lay(now, v => { const q = v.clone().project(s.stage.camera); return [((q.x + 1) / 2) * innerWidth, ((1 - q.y) / 2) * innerHeight]; }, start.at);
}
/** Hands the stage to the other screens. */
function offHome() { if (body.dataset.view !== 'hello') return; endOpening?.(); follow?.stop(); set = null; if (show) { show.letGo(); show.empty = false; } }
less.addEventListener('change', () => { calm = less.matches; if (show) show.calm = calm; if (calm) endOpening?.(); set = null; });

/** The athlete does whatever the builder is set to. */
function pose() { const b = builder.block; show?.perform(b.exercise, load(b), b.depth); sign(b); }
/** What the sign round the arena says. */
function sign(b: Pick<Block, 'exercise' | 'weight' | 'kit'> | null) { show?.stage.sign(b?.weight !== undefined ? `${EXERCISES[b.exercise].name}   ${b.weight} kg${b.kit === 'pair' ? ' each' : ''}` : 'FitForm'); }
builder.onChange = what => { pose(); if (what === 'depth') show?.linger(); if (what === 'move' || what === 'room') aim(); };

/* The workout */

let player: Player | null = null, session: Session | null = null, free: FreePlay | null = null, /** Your double, and a calmer one nobody sees. Replays are slow, so they'd show every twitch, and it can take its time. */ mirror: Mirror | null = null, filmed: Mirror | null = null, eyes = new Eyes();
/** Makes the demo's next picture. It runs just before the stage is drawn, so what you see there is never one picture old. */
let feed: ((now: number) => void) | null = null;
const hands = new Hands();
let tracking: Tracker | null = null; // once it has loaded
let stop: (() => void) | null = null, isDemo = false, kind: Kind = 'workout', lastFrame = 0, fps = 0, wake: WakeLockSentinel | null = null, attempt = 0;
let fix: Fix | null = null, squash = 0, speed = 0, bent = 0, judged = 0, lastSaid = '';
/** The film of the last few minutes, and every rep cut out of it. */
let moments: Moment[] = [], shownSet: SetSummary | null = null, replayed = false;
const shelf = new Shelf<Moment>(), keep = (set: SetSummary | FreeSet) => { if ('list' in set) for (const r of set.list) shelf.put(r, moments, r.rep.start, r.rep.end); else for (const r of set.reps) shelf.put(r, moments, r.start, r.end); };
/** What the results are about, and which rep of it the athlete is showing. */
let finished: { sets: SetSummary[] } | { frees: FreeSet[] } | null = null, picked: { set: number; rep: number } | null = null;
const exercise = (): ExerciseId | null => (session ? session.current.exercise : free?.set?.exercise ?? null);

function onSaid(s: Said) {
  // The talk between sets comes in pieces, so let it build up on screen.
  const text = s.text.replaceAll("'", '’'); $('words').textContent = [lastSaid, s.line].every(l => l.startsWith('talk.')) ? `${$('words').textContent} ${text}` : text;
  lastSaid = s.line; tell({ type: 'said', ...s });
}
const speaker = () => (player ??= Object.assign(new Player(), { onSaid }));
/** Makes the coach's voice while you choose, so the click that starts doesn't wait for it. The browser has to know the sound hardware first, and only asking for the list lets it find out in the background. */
const tuneIn = async () => { if (!player) await navigator.mediaDevices?.enumerateDevices().catch(() => null); speaker(); };
/** Some lines talk about the bar, and have a version for dumbbells. */
const say = (line: string, urgent = false, since = performance.now()) => player?.say(session?.current.kit === 'pair' && player.has(`${line}.pair`) ? `${line}.pair` : line, urgent, since);
let mode: Mode = 'full';
{ const m = store?.getItem('coach'); if (m === 'numbers' || m === 'silent') mode = m; }
/** How much the coach says, kept for next time. */
function coach(to: Mode) {
  mode = to; try { store?.setItem('coach', to); } catch { /* private window */ }
  if (player) { player.mode = to; if (to !== 'full') player.hush(); }
  $<HTMLSelectElement>('coach').value = to; $('coach-is').textContent = COACH[to]; $('sound').hidden = to === 'silent'; $('words').textContent = '';
  for (const b of all('[data-coach]')) b.setAttribute('aria-pressed', String(b.dataset.coach === to));
}

/** A demo with ?as-real asks and saves like a real workout, so tests can check it without a person. */
const counts = () => !isDemo || params.has('as-real');
const running = () => body.dataset.view === 'live' || body.dataset.view === 'rest';
/** Whether leaving now would interrupt something you've done. */
const begun = () => running() && counts() && (session ? session.phase !== 'done' && (session.summaries.length > 0 || session.reps > 0 || session.phase === 'set') : !!free?.sets.length);
const raised = new RaisedHand(); let swapped = false, freeHeld = false;

const CAMERA: Camera = { yaw: 12, width: 640, height: 480 };
async function begin(what: Kind, demo: boolean) {
  const from = at.s === 'live' ? 'build' : at.s;
  const mine = ++attempt;
  stopAll(); strip.clear(); glance = NOTHING; note(''); kind = what; isDemo = demo;
  player = speaker(); player.mode = mode; swapped = freeHeld = false; raised.reset();
  const ready = player.unlock(), plan = demo ? DEMO.plan.map(b => ({ ...b })) : builder.workout, cut = body.dataset.view === 'hello' && home.scene !== 'rep', late = !show;
  offHome(); room(demo ? (what === 'workout' ? 'hall' : 'studio') : builder.room, cut || calm);
  body.dataset.kind = what; body.dataset.phase = 'loading'; body.dataset.big = 'athlete';
  $('end').innerHTML = what === 'free' ? 'Finish' : 'End<span> workout</span>'; $('end').setAttribute('aria-label', what === 'free' ? 'Finish' : 'End workout'); body.toggleAttribute('data-cam', !demo); held(null); $('check').hidden = true; if (what === 'workout') steps('check');
  $('what').textContent = what === 'free' ? 'Free mode' : EXERCISES[plan[0].exercise].name;
  bid(...(demo ? ['Getting the athlete ready'] : ['Starting the camera.', 'Allow it if your browser asks.']));
  $('words').textContent = ''; $('sight').hidden = true; $('best').hidden = true; write('0'); wrong(null);
  const act = () => (what === 'free' ? show?.perform('squat', { how: 'none', kg: 0 }) : show?.perform(plan[0].exercise, load(plan[0]), plan[0].depth)); act();
  if (at.s !== 'live') push('live'); go('live'); document.title = `${$('what').textContent} | FitForm`; $('what').focus({ preventScroll: true });
  const back = () => { stopAll(); visit(what === 'free' || from === 'hello' ? 'hello' : 'build'); };
  try {
    let tracker: Tracker | null = null;
    if (!demo) {
      await openCamera(video);
      if (mine !== attempt) return closeCamera(video);
      sized(video.videoWidth, video.videoHeight);
      bid('Loading the body tracker.', 'It only takes this long the first time.');
      tracker = tracking = await loadPose(); hands.reset(); if (show) hands.start(); if (readout) { readout.tracker = tracker; readout.hands = hands; } // the hands can join late
    }
    await Promise.all([ready, player.load(what === 'free' ? 'free.intro' : `intro.${plan[0].exercise}`, plan.slice(1).map(b => `intro.${b.exercise}`)), up.then(() => show?.prepare())]);
    if (mine !== attempt) return; if (late) act();
    eyes = new Eyes(); mirror = show ? new Mirror(cast, demo) : null; filmed = show ? new Mirror(cast) : null; moments = []; shelf.clear(); finished = picked = null; bid(); $('words').textContent = '';
    const start = performance.now() / 1000;
    if (what === 'workout') { session = new Session(plan, null); live(); }
    else { free = new FreePlay(); body.dataset.phase = 'ready'; if (mirror) show?.copy(mirror, null, { how: 'none', kg: 0 }); fit(); aim(); lamps(); board(); }
    if (tracker) stop = watch(video, tracker, onFrame, e => { console.error(e); stash(); back(); note('The body tracker stopped. Reload the page and start again.'); }, () => !!panel() && body.dataset.big === 'athlete');
    else {
      sized(CAMERA.width, CAMERA.height);
      const lifter = session && new DrawnLifter(session, DEMO.sets, CAMERA);
      let last = 0;
      feed = now => { const f = lifter ? lifter.frame(now / 1000, player!.talking) : wander(now / 1000 - start, CAMERA); if (now - last >= 30) { last = now; onFrame(f, now); } else if (mirror?.frame) mirror.update(f); }; // the coach gets as many pictures as from a camera, and the double all of them
      stop = () => { feed = null; };
    }
    wake = (await navigator.wakeLock?.request('screen').catch(() => null)) ?? null;
    tell({ type: 'started', kind: what, demo, plan: what === 'workout' ? plan : null });
  } catch (e) {
    if (mine !== attempt) return;
    if (!(e instanceof CameraError)) console.error(e);
    back(); const camera = e instanceof CameraError ? e.message : '', off = !camera && !demo && canKeep() && !(await reached()); if (mine !== attempt) return;
    note(camera || (off ? 'There’s no internet, and the body tracker isn’t on this device yet. Once you’re online, get it on the home page with “Use it without internet”.' : 'The coach did not load. Check your connection and start again.'), demo ? undefined : ['Watch a demo', () => begin(what, true)]);
  }
}
function eachFrame(f: (now: number) => void): () => void { let id = requestAnimationFrame(function next(now) { id = requestAnimationFrame(next); f(now); }); return () => cancelAnimationFrame(id); }

function stopAll() {
  stop?.(); stop = null; player?.hush(); closeCamera(video);
  void wake?.release().catch(() => {}); wake = null; session = null; free = null; mirror = filmed = null; fix = null; show?.correct(null); show?.stage.judge(null);
}

/* Moving between screens. Each one is a step in the browser's history, so its Back button works like ours. */

interface Place { s: Screen; from: Screen | null; /** How far down the home page you were, and which of its buttons took you away. */ y?: number; by?: number }
const TITLES: Partial<Record<Screen, [title: string, focus: string]>> = { hello: ['Train with your double', 'title'], pick: ['Choose an exercise', 'pick-title'], build: ['Set up', 'build-title'], done: ['Results', 'done-title'], past: ['Past workouts', 'past-title'] };
const PARENT: Partial<Record<Screen, Screen>> = { pick: 'hello', build: 'pick', past: 'hello', live: 'build', done: 'hello' };
const old = history.state as Place | null;
let at: Place = { s: 'hello', from: null, y: old?.s === 'hello' ? old.y : 0 }, own: (() => void) | null = null, by: number | undefined;
history.replaceState(at, '');
function push(s: Screen) { if (body.dataset.view === 'hello') history.replaceState({ ...at, y: scrollY, by }, ''); by = undefined; at = { s, from: at.s }; history.pushState(at, ''); }
/** Goes to a screen: back if that's where you came from, otherwise forward. The home page is where you left it, unless you ask for its `top`. */
function visit(to: Screen, top = false) {
  note(''); const there = () => { if (top) history.replaceState(at = { s: at.s, from: at.from }, ''); arrive(to); };
  if (at.s === to) return there();
  if (at.from === to) { own = there; history.back(); } else { push(to); there(); }
}
/** Shows a screen where nothing is running. */
function arrive(to: Screen) {
  const cut = body.dataset.view === 'hello' && home.scene !== 'rep'; if (to !== 'hello') offHome();
  delete body.dataset.phase; body.removeAttribute('data-cam'); held(null); body.dataset.big = 'athlete'; steps(to === 'pick' || to === 'build' ? to : null);
  if (to === 'pick' || to === 'build') { builder.draw(); void tuneIn().then(loadPose).catch(() => {}); } // the voice first: loading the tracker keeps the whole machine busy
  if (to === 'past') { watched = null; records.draw(); }
  if (to === 'hello') { set = null; room('hall', true); show?.perform('squat', SQUAT, LOW); }
  else if (to !== 'done') { if (body.dataset.room !== builder.room) room(builder.room, cut || calm); if (watched) perform(watched); else pose(); }
  go(to); if (to === 'hello') { home.arrive(at.y ?? 0); been(); } if (to === 'done' && results.set >= 0) results.open(results.set, results.rep); // coming back to it
  const [title, focus] = TITLES[to]!; document.title = `${title} | FitForm`; ((to === 'hello' && (all('[data-go]')[at.by ?? -1] ?? (at.y && $('main')))) || $(focus)).focus({ preventScroll: true });
}
/** What only somebody who has trained here before gets to see. */
function been() { $('repeat').hidden = !past.last; $('to-past').hidden = !past.list.length; lab.who(cast); lab.yours(lastSquat(past.list, cast)); }
function steps(now: string | null) {
  body.toggleAttribute('data-steps', !!now); let before = true;
  for (const li of all('#steps li')) { const here = li.dataset.step === now; if (here) { before = false; li.setAttribute('aria-current', 'step'); } else li.removeAttribute('aria-current'); li.toggleAttribute('data-over', before); }
}
/** Leaves for another screen. In the middle of something it asks first, and keeps what you did. */
async function leave(to: Screen, top = false) {
  if (running()) {
    if (begun() && !(await sure())) return;
    const kept = stash(); attempt++; stopAll(); visit(to, top); if (kept) note(`Saved ${kept} to past workouts.`, undefined, 6000);
  } else visit(to, top);
}
async function sure() {
  const s = session, f = free, was = s?.paused, now = () => clockAt(performance.now());
  if (s) { if (!was) handle(s.pause(now()), performance.now()); } else freeHeld = true;
  const yes = await ask(kind === 'free' ? 'Finish here?' : 'End this workout?', past.works ? 'What you’ve done so far will be saved on this device.' : 'This browser can’t save it, so you’ll lose what you’ve done so far.', 'Keep going', kind === 'free' ? 'Finish' : 'End workout');
  if (!yes && s && s === session && !was) handle(s.resume(now()), performance.now()); if (!yes && f && $('held').hidden) freeHeld = false;
  return yes && (s === session && f === free);
}
addEventListener('popstate', e => {
  const to = (e.state as Place | null) ?? { s: 'hello', from: null }, mine = own; own = null;
  if (mine) { at = to; mine(); return; }
  if (asking()) { history.pushState(at, ''); return; }
  note('');
  if (running()) { if (begun()) { at = to; push('live'); void leave(to.s); return; } attempt++; stopAll(); }
  // Going forward again can't bring back a workout that's over.
  at = to.s === 'live' || (to.s === 'done' && !$('sets').childElementCount) ? { s: 'build', from: to.from === 'build' ? 'pick' : to.from } : to;
  if (at !== to) history.replaceState(at, ''); arrive(at.s);
});
addEventListener('beforeunload', e => { if (begun()) e.preventDefault(); });
addEventListener('pagehide', () => { stash(); });
addEventListener('pageshow', e => { if (e.persisted && running()) { attempt++; stopAll(); arrive('hello'); } });

/* On hold */

function held(why: Why | null) {
  if (why) body.dataset.held = why; else delete body.dataset.held;
  $('held').hidden = !why; $('pause').hidden = !!why; if (!why) { ring(0, false); return; }
  bid(...HELD[why], $('held-why')); $('resume').textContent = why === 'you' ? 'Resume' : 'Resume anyway'; raised.reset(); hint('Or hold one hand up for two seconds to resume.');
}
const hint = (text: string) => { $('hand').textContent = text; };
/** What to do now, big enough to read from three steps away, and why under it. */
function bid(what = '', why = '', where = $('hint')) { where.replaceChildren(...(what ? [make('b', {}, what)] : []), ...(why ? [' ', make('span', {}, why)] : [])); }
function pause(on: boolean) {
  const now = performance.now(); if (!on && session && session.paused !== 'you') eyes.person.believe(now / 1000, true);
  if (session) handle(on ? session.pause(clockAt(now)) : session.resume(clockAt(now), session.paused !== 'you'), now);
  else if (free) { freeHeld = on; held(on ? 'you' : null); player?.hush(); say(on ? 'pause.you' : 'pause.off'); }
  $(on ? 'resume' : 'pause').focus({ preventScroll: true });
}
/** The circle that fills while your hand is up. */
function ring(k: number, full: boolean) { const el = $('ring'); el.hidden = k < 0.08; el.style.setProperty('--at', k.toFixed(3)); const t = full ? 'Now lower it' : 'Keep it up'; if (el.firstElementChild!.textContent !== t) el.firstElementChild!.textContent = t; }
/** Between sets, a raised hand does what the yellow button does. */
function hand(f: Frame | null) {
  const s = session, on = s ? s.phase !== 'done' && (!!s.paused || s.phase === 'framing' || s.phase === 'rest') : freeHeld;
  if (!on || asking()) { if (raised.progress) { raised.reset(); ring(0, false); } return; }
  const go = raised.update(f); ring(raised.progress, raised.full); if (!go) return;
  ring(0, false); if (s?.paused || freeHeld) pause(false); else if (s?.phase === 'rest') $('skip').click(); else $('anyway').click();
}

/* The camera check */

const halo = new Halo(), haloEl = document.querySelector<SVGSVGElement>('#halo')!; /** Where the ring is going. */ let goal: { at: Spot; fill: number; empty: boolean } | null = null; /** While it's closing around you. */ let closing = false;
/** Where the camera picture is in the window, what's on top of it, and where that leaves you to stand. Measured again when something moves. */
let spots: { pic: Box; small: Box | null; stand: Spot } | null = null;
function stand(floor: boolean) {
  if (spots) return spots;
  const words = union(boxes('.live > *')), small = union(boxes(CORNER)), box = $('camera-box').getBoundingClientRect(), [px, py] = getComputedStyle(canvas).objectPosition.split(' ').map(parseFloat);
  const pic = contain(box.width, box.height, canvas.width / canvas.height, px, py), covers = [...boxes('.top > *'), small, words].filter(b => b !== null);
  return (spots = { pic, small, stand: place(pic, covers, floor) });
}
new ResizeObserver(() => { spots = null; if (panel() && phone()) fit(); }).observe(document.querySelector('.live')!); // its words change
let asks: Need | null | undefined, sights = new Map<Part, Settled<boolean>>(), lit = new Settled<ReturnType<typeof lamp>>(undefined, 0.6);
/** Ticks off what the camera sees, and moves the ring. */
function checking(f: Frame | null, light: Reading | null, t: number) {
  const s = session!, ex = EXERCISES[s.current.exercise], parts = PARTS.filter(p => ex.needs.includes(J[p] as readonly number[])), list = $('parts');
  if (list.dataset.for !== ex.id) {
    list.dataset.for = ex.id; sights = new Map(parts.map(p => [p, new Settled(false, 0.15)])); lit = new Settled<ReturnType<typeof lamp>>(undefined, 0.6);
    list.replaceChildren(...parts.map(p => { const li = make('li', {}, PART[p], make('span', { className: 'unseen' }, ', not seen yet')); li.dataset.part = p; return li; }), make('li', { hidden: true })); (list.lastElementChild as HTMLElement).dataset.light = '';
  }
  // A part has to be in view for a moment, so an odd picture doesn't make the list flicker.
  for (const p of parts) sights.get(p)!.see(!!f && J[p].some(i => seen(f, i) >= 0.5), t);
  const ok = ticks(asks, parts, p => sights.get(p)!.now), items = [...list.children] as HTMLElement[], sun = lit.see(lamp(asks, light), t), last = items[parts.length];
  parts.forEach((p, i) => { if (items[i].hasAttribute('data-ok') !== ok[p]) { items[i].toggleAttribute('data-ok', ok[p]); items[i].lastElementChild!.textContent = ok[p] ? ', seen' : ', not seen yet'; } });
  last.hidden = sun === undefined; last.toggleAttribute('data-ok', sun === null); const says = LIGHT[sun ?? 'good']; if (last.textContent !== says) last.textContent = says;
  // It shows where to stand, until everything it needs is in view. Then it closes around you.
  const found = s.phase !== 'framing' || asks === null || asks === 'still', { pic, small, stand: here } = stand(lying(ex.id)), full = filled(eyes.person.sure, parts.filter(p => ok[p]).length, parts.length, s.phase !== 'framing');
  const you = found && f && around(points(f).map(p => ({ x: pic.r - (p.x / canvas.width) * (pic.r - pic.l), y: pic.t + (p.y / canvas.height) * (pic.b - pic.t) })), pic); // the picture is a mirror
  goal = { at: you || (found && goal?.at) || here, fill: full, empty: !eyes.person.sure }; body.toggleAttribute('data-clear', found && !!small && covered(small, goal.at, body.hasAttribute('data-clear'))); const v = String(Math.round(full * 100)); if ($('sure').getAttribute('aria-valuenow') !== v) $('sure').setAttribute('aria-valuenow', v);
}

/** Puts your camera picture or the athlete on the big screen. The view goes along, because the two places have different shapes. */
function enlarge(who: 'camera' | 'athlete') { body.dataset.big = who; fit(); aim(true); }
/** Shows the set that's about to start. */
function live() {
  const s = session!, b = s.current, set = `Set ${s.set} of ${b.sets}`;
  body.dataset.phase = s.phase; body.toggleAttribute('data-low', lying(b.exercise)); wrong(null); const check = s.phase === 'framing' && !isDemo; $('check').hidden = !check; steps(check ? 'check' : null);
  // The ring closes around you, and then the athlete takes over.
  const big = body.dataset.big; closing = s.phase === 'ready' && !isDemo && !swapped && !calm && big === 'camera'; if (closing) setTimeout(() => { closing = false; if (session === s && s.phase === 'ready' && !swapped) enlarge('athlete'); }, 550);
  if (!isDemo && !swapped && !closing) body.dataset.big = check ? 'camera' : 'athlete'; if (check) { raised.reset(); hint('Or hold one hand up for two seconds to start.'); }
  $('what').replaceChildren(EXERCISES[b.exercise].name, Object.assign(document.createElement('small'), { textContent: b.weight ? `${set}, ${b.weight} kg${paired(load(b).how) ? ' in each hand' : ''}` : set }));
  if (s.phase === 'framing') { asks = undefined; goal = null; halo.clear(haloEl); bid(`${PLACE[EXERCISES[b.exercise].stand]}.`, `Then step back until I can see ${EXERCISES[b.exercise].needs.includes(J.knee) ? 'all of you' : 'your arms and hips'}.`); } else if (s.phase === 'ready') bid('Ready.', 'Start when you like.'); else bid();
  if (check) show?.perform(b.exercise, load(b), b.depth); else if (mirror) show?.copy(mirror, b.exercise, load(b)); // while you get into place, the athlete shows you the movement
  if (body.dataset.view !== 'live') go('live'); else { fit(); aim(body.dataset.big !== big); }
  if (s.phase !== 'set') moments = []; sign(b);
  lamps(); board();
}

/** How big the camera's pictures are. The page has to make room again when their shape changes. That takes a moment, so it's done before the first one arrives. */
function sized(w: number, h: number) { if (!w || !h || (canvas.width === w && canvas.height === h)) return; const same = canvas.width * h === canvas.height * w; canvas.width = w; canvas.height = h; if (!same) inset(); }
function onFrame(raw: Frame | null, now: number, shot?: Shot, took = 0, light: Reading | null = null, clean?: Shot) {
  const { person } = eyes; if (raw && shot && person.state === 'sure') raw = hands.apply(raw, shot, took);
  readout?.tracked(raw, now, took, shot ? [shot.width, shot.height] : [CAMERA.width, CAMERA.height], person, light);
  if (shot) sized(shot.width, shot.height); // it changes when a phone is turned
  if (!session && !free) return;
  if (lastFrame) fps += (1000 / Math.max(1, now - lastFrame) - fps) * 0.05;
  lastFrame = now;
  if (raw && shot) raw.size = [shot.width, shot.height];
  // Nothing moves and nothing counts until it's sure of you.
  const was = person.state, f = eyes.look(now / 1000, raw), t = clockAt(now), ex = session ? withDepth(EXERCISES[session.current.exercise], session.current.depth) : null, why = help(person, raw, light, !!ex && lying(ex.id), ex), copy = !!f && eyes.clear, clear = copy && (!ex || confidence(ex, f!.world) >= MIN_CONFIDENCE);
  if (person.state !== was) tell({ type: 'person', state: person.state });
  if (copy) missed = now; else if (mirror && now - missed > 1500 && mirror.frame) { mirror.idle(); filmed!.idle(); }
  if (copy && mirror) { mirror.update(eyes.fresh!); filmed!.update(f!); const m = Show.moment(filmed!, f!.t); /* reps are timed by their pictures, so the film is too */ if (m && (free || session?.phase === 'set')) { moments.push(m); if (moments.length > 5400) moments.shift(); } }
  const began = performance.now(), set = session?.tick(t, f, why), loose = !session && free && !freeHeld ? free.tick(t, f, why) : null, reps = performance.now() - began; if (set) handle(set, now); else if (loose) played(loose, now);
  if (shot) hand(f); if (placing()) checking(raw, light, now / 1000); else if (goal) { goal = null; halo.clear(haloEl); }
  const said = session?.counter?.said, all = panel() ? { fine, clean } : undefined; if (said) strip.add(said.t, said.far); else if (free?.set && f) strip.add(f.t, free.progress);
  glance = { light, body: shot ? took : null, reps, halves: !!clean }; if (all) see!.tell(now, report());
  if (body.dataset.view === 'live') picture(ctx, f ?? (all || person.sure > 0.15 ? raw : null), shot, fix?.fault ?? null, clear, all);
  // How far into the rep you are squashes the number. While you rest it's a clock, and that keeps its shape.
  if (session && session.phase !== 'rest' && ex && f && clear && !ex.timed) bent = Math.min(1, Math.max(0, (measure(f.world)[ex.drive] - ex.rest) / (ex.full - ex.rest))); else bent = free ? Math.min(1, Math.max(0, free.progress)) : 0;
  if (fix && session && fix.exercise === session.current.exercise && session.counter?.moving && (session.counter.extreme - fix.rep.extreme) * EXERCISES[fix.exercise].dir > 0) fix.rep.extreme = session.counter.extreme;
}
/** Pictures reach the coach a moment after they were taken, so other clocks can be ahead. Time never runs backwards for the coach. */
let latest = 0, missed = 0;
function clockAt(now: number) { return (latest = Math.max(latest, now / 1000)); }
// The rest timer keeps going when this tab is hidden and frames stop.
setInterval(() => { const now = performance.now(); if (stop && session?.phase === 'rest' && now - lastFrame > 400) handle(session.tick(clockAt(now), null), now); }, 250);

function handle(events: SessionEvent[], since: number) {
  if (events.some(e => e.type === 'phase' && (e.phase === 'rest' || e.phase === 'done'))) shownSet = null; // a set that ends before its first rep has no summary
  for (const e of events) if (e.type === 'summary') { shownSet = e.summary; keep(e.summary); } // the rest screen needs it before anything else
  for (const e of events) {
    const s = session; if (!s) return;
    tell(e);
    if (e.type === 'say') { say(e.line, e.urgent, since); if (e.urgent && e.line.startsWith('count')) spring(); }
    if (e.type === 'pause') held(e.why);
    if (e.type === 'rep') {
      call(e.rep.full, e.lights); strip.mark(e.rep.start, e.rep.end, e.rep.full ? e.reps : null); if (panel() && e.rep.full && e.reps === 10) aim(); // two digits need more room
      amiss(e.sure[0] ? { fault: e.sure[0], exercise: s.current.exercise, rep: { ...e.rep }, usual: s.usual } : null); if (!e.sure[0] && e.why[0]) wrong(e.why[0]);
    }
    if (e.type === 'tip') { bid('Good reps.', 'Take a little longer on the way down.'); setTimeout(() => { if (session === s && s.phase === 'set') bid(); }, 4500); }
    if (e.type === 'view' && s.phase === 'framing') { asks = e.needs; if (e.needs === 'still') bid(NEEDS.still[0], `I can see you. ${PLACE[EXERCISES[s.current.exercise].stand]} and stay in your start position for a moment.`); else if (e.needs) bid(...NEEDS[e.needs]); else bid(); }
    if (e.type === 'form') amiss(e.faults[0] ? { fault: e.faults[0], exercise: s.current.exercise, rep: {} as Rep, usual: Infinity } : null);
    if (e.type === 'summary' && s.phase === 'rest') { for (const line of talk(e.summary, e.previous)) say(line); if (replayed) say('replay'); }
    if (e.type === 'phase') {
      if (e.phase === 'framing' || e.phase === 'rest') eyes.person.trusting = false; // starting anyway is for one set
      if (e.phase === 'rest') { rest(); cheer(0.6); }
      else if (e.phase === 'done') { body.dataset.phase = 'done'; cheer(1); if (counts() && newBests(past.list, numbered()).length) say('finish.best'); setTimeout(() => { if (session === s) finish(); }, 3200); } // let the last line land
      else if (e.phase === 'set') { body.dataset.phase = 'set'; bid(); $('check').hidden = true; steps(null); if (!isDemo && mirror) show?.copy(mirror, s.current.exercise, load(s.current)); if (!isDemo && !swapped && body.dataset.big === 'camera') enlarge('athlete'); }
      else live();
    }
  }
}

/** The arena's people get up when you've done every rep of a set. */
function cheer(how: number) { const set = shownSet; if (set && set.reps >= set.target) show?.stage.react('good', how); }
/** Shows a mistake on the athlete, or clears it once you've put it right. */
function amiss(next: Fix | null) {
  if (next?.fault === fix?.fault && next) { fix = next; show?.correct(next, false); return; }
  const was = fix; fix = next; wrong(next?.fault ?? null); if (next) aim(); // now that you can see the words, there's room for two in what's left
  if (next || was) show?.correct(next);
}
function wrong(why: Reason | null) { $('wrong').hidden = !why; $('wrong').toggleAttribute('data-blue', !!fix && !!show); if (why) [$('wrong-what').textContent, $('wrong-fix').textContent] = REASONS[why]; }

/* The numbers */

const spring = () => { speed -= 9; };
/** One mark for each rep: a tall one when it counted, a short red one when it didn't. */
function lamps() {
  const n = session && !EXERCISES[session.current.exercise].timed ? session.current.reps : 0;
  $('lamps').replaceChildren(...Array.from({ length: n }, () => document.createElement('li')));
}
/** Puts up the lights this exercise has, all dark. */
function board() {
  const ex = session && EXERCISES[session.current.exercise], has = ex ? lightsFor(ex) : [], list = $('calls'); list.hidden = !has.length;
  list.replaceChildren(...has.map(l => { const li = document.createElement('li'); li.dataset.light = l; li.append(lightName(l, ex!), Object.assign(document.createElement('span'), { className: 'unseen' })); return li; })); lights(null);
}
/** Lights them on the screen, where they stay for the next rep, and over the arena if there's room. Null puts them all out. */
function lights(l: Lights | null) {
  const list = [...$('calls').children] as HTMLElement[]; judged = l ? performance.now() : 0;
  for (const li of list) {
    const c = l?.[li.dataset.light as LightName] ?? null; if (c === null) delete li.dataset.call; else li.dataset.call = c ? 'good' : 'bad';
    li.lastElementChild!.textContent = !l ? '' : c === null ? ', can’t tell' : c ? ', good' : ', not good';
    if (c !== null && !calm) li.animate([{ '--on': 0.35 }, { '--on': 1 }], { duration: 380, easing: 'cubic-bezier(0.3, 2, 0.5, 1)' });
  }
  referees(l);
}
function referees(l: Lights | null) { show?.stage.judge($('calls').childElementCount && overhead() ? LIGHTS.map(k => l?.[k] ?? null) : null); }
function call(good: boolean, l: Lights) {
  const list = $('lamps'), next = [...list.children].find(l => !(l as HTMLElement).dataset.call) as HTMLElement | undefined, open = [...list.children].filter(l => (l as HTMLElement).dataset.call !== 'good').length;
  if (next) next.dataset.call = good ? 'good' : 'bad';
  // Reps counted before it was sure of you have no light of their own yet.
  for (const l of [...list.children] as HTMLElement[]) if (session && !l.dataset.call && [...list.children].filter(x => (x as HTMLElement).dataset.call === 'good').length < session.reps) l.dataset.call = 'good';
  if (!good && open) list.append(document.createElement('li')); // it didn't count, so there's still one to do
  lights(l); show?.stage.react(good ? 'good' : 'bad');
}
/** The big number. The more digits a count has, the narrower they are, so it keeps its height and still fits. */
function write(t: string, digits = t.length) { const el = $('number'); if (el.textContent !== t) { el.textContent = t; $('count').dataset.digits = String(digits); } }
function numbers(dt: number, real: number) {
  if (goal) { halo.move(goal.at, goal.fill, real, calm); halo.draw(haloEl, goal.empty); }
  for (let i = 0; i < 3; i++) { speed += ((bent - squash) * 300 - speed * 22) * (dt / 3); squash += speed * (dt / 3); }
  $('count').style.setProperty('--squash', squash.toFixed(3));
  if (judged && bent > 0.35 && performance.now() - judged > 1200) { judged = 0; referees(null); } // the next rep is under way, so the referees are watching again
  const s = session;
  if (s?.phase === 'rest') write(clock(s.restLeft(performance.now() / 1000)), 0); else if (s) write(String(s.reps)); else if (free) { write(String(free.reps || (free.counter.maybe ? free.counter.maybe : 0))); $('count').classList.toggle('unsure', !free.reps && free.counter.maybe > 0); }
  if (!free) $('count').classList.remove('unsure');
}

/* Free mode */

const START = ['Do any exercise.', 'It learns your movement, then counts.'] as const, MORE = ['Carry on.', 'Or start something new.'] as const;
function played(events: PlayEvent[], since: number) {
  for (const e of events) {
    tell(e);
    if (e.type === 'say') say(e.line, e.urgent, since);
    if (e.type === 'view') { if (e.needs === 'still') bid(NEEDS.still[0], 'I can see you. One moment.'); else if (e.needs) bid(...NEEDS[e.needs]); else if (free!.set) bid(); else bid(...START); }
    if (e.type === 'legs') $('sight').hidden = e.seen;
    if (e.type === 'maybe') bid('That looks like two.', 'One more and I have it.'); if (e.type === 'mistaken') bid(...(free!.set ? MORE : START));
    if (e.type === 'movement') { body.dataset.phase = 'set'; $('what').textContent = e.set.name; if (mirror) show?.copy(mirror, e.set.exercise, { how: 'none', kg: 0 }); aim(); }
    if (e.type === 'rep') { body.dataset.phase = 'set'; bid(); spring(); best(e.compared); keep(free!.set!); const r = free!.set!.reps[e.reps - 1]; strip.mark(r.start, r.end, e.reps); }
    if (e.type === 'rest') { body.dataset.phase = 'ready'; bid(...MORE); }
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
  const s = session!, set = shownSet, { exercise, sets } = s.current, next = s.set < sets ? `Set ${s.set + 1} of ${sets} is next` : `${EXERCISES[s.plan[s.block + 1]?.exercise ?? exercise].name} is next`, did = EXERCISES[exercise].timed ? `Held for ${set?.reps ?? 0} seconds` : set ? `${plural(set.reps, 'rep')} counted${set.notCounted ? `, ${set.notCounted} didn’t` : ''}` : 'No reps counted';
  body.dataset.phase = 'rest'; body.dataset.big = 'athlete'; wrong(null); fix = null; bid();
  $('what').replaceChildren('Rest', Object.assign(document.createElement('small'), { textContent: `${did}. ${next}.` }));
  show?.stage.judge(null); $('check').hidden = true; raised.reset(); hint('Or hold one hand up for two seconds.'); heavier();
  const top = set && worth(set), has = set && top && again(set, top.rep); $('replay').hidden = !has; replayed = !!has && !!top!.why && isFault(top!.why); $('live-replay').append($('replay'));
  if (has) $('replay-title').replaceChildren(...(top!.why ? [`Rep ${top!.rep + 1} in slow motion: `, Object.assign(document.createElement('em'), { textContent: REASONS[top!.why][0].toLowerCase() })] : has.next !== null ? [`Rep ${top!.rep + 1}, next to your best in blue: rep\u00a0${has.next + 1}`] : [`Rep ${top!.rep + 1} in slow motion${top!.next === null ? ': your fullest one' : ''}`]));
  else show?.perform(exercise, load(s.current), s.current.depth);
  go('rest'); if (has) face(set!, top!.rep, true); playing(!calm);
}
/** The film of a rep, if there is one. */
const filmOf = (set: SetSummary | FreeSet, i: number) => shelf.get('list' in set ? set.list[i] : set.reps[i]);
/** Has the athlete do a rep again. The blue body beside it shows what to aim for: the same rep with its mistake fixed, or your best one of the set, which is `next`. Null when there's no film of it. */
function again(set: SetSummary | FreeSet, i: number): { next: number | null } | null {
  const r = 'list' in set ? set.list[i] : null, clip = filmOf(set, i), fault = r?.why.find(isFault); $('replay').hidden = !show || !clip; if (!show || !clip) return null;
  const top = r?.why.length ? null : ideal(set), other = top === null || top === i ? null : filmOf(set, top), when = (n: number, film: Moment[]) => beats(film, 'list' in set ? set.list[n].rep : { ...set.reps[n], peak: furthest(film) }), beside: Beside | null = other && { moments: other, mine: when(i, clip), other: when(top!, other) };
  show.replay(clip, set.exercise ?? 'squat', 'list' in set ? load(set) : { how: 'none', kg: 0 }, r && fault ? { fault, exercise: (set as SetSummary).exercise, rep: r.rep, usual: r.usual } : null, beside); return { next: beside && top };
}
/** The angle you chose yourself. It counts for reps with nothing to fix, until another set comes on. */
let chosen: Angle | null = null;
/** Looks from where the mistake shows best. Without one that's your own choice, or the side, where the bar's path shows. */
function face(set: SetSummary | FreeSet, i: number, fresh: boolean) { const fault = 'list' in set ? set.list[i].why.find(isFault) : undefined; if (fresh) chosen = null; look(fault ? sideFor(fault) : chosen ?? 'side'); }
const sideFor = (f: FaultId): Angle => SHOW[f].view;
function look(angle: Angle) { show?.look(angle); for (const b of all('[data-look]')) b.setAttribute('aria-pressed', String(b.dataset.look === angle)); }
const scrub = $<HTMLInputElement>('scrub'), track = (k: number) => scrub.parentElement!.style.setProperty('--at', k.toFixed(3));
scrub.oninput = () => { const k = Number(scrub.value) / 1000; show?.scrub(k); track(k); playing(false); };
function playing(on: boolean) { show?.play(on); $('play').textContent = on ? 'Pause replay' : 'Play replay'; }

/* The end */

/** Everything done so far. */
const done = () => (free ? { reps: free.sets.reduce((n, m) => n + m.reps.length, 0), list: freeCards(free.sets) } : { reps: (session?.summaries ?? []).reduce((n, s) => n + (s.timed ? 0 : s.reps), 0), list: cards(session?.summaries ?? []) });
const rowOf = (c: Card): Row => ({ name: c.name, count: c.count, more: c.note });
/** The rep that shows what to work on. */
let work: { set: number; rep: number } | null = null; $('todo-show').onclick = () => { if (work) results.open(work.set, work.rep, 'button'); };
for (const r of all('.roll, .fields')) softEnd(r);
/** The results, with the set to work on open. */
const results = new Results($('sets'), (set, rep, about) => {
  const f = finished, s = f && ('sets' in f ? f.sets : f.frees)[set]; if (!s) return;
  const fresh = !picked; picked = { set, rep }; if (body.dataset.view !== 'done') return;
  $('todo-show').hidden = !work || work.set === set && work.rep === rep; sign('list' in s ? s : null);
  const shown = again(s, rep); if (shown) { const off = about.why.length ? about.title.slice(about.title.indexOf(': ')) : ''; $('replay-title').replaceChildren(`${s.name}${'list' in s ? `, set ${s.set}` : ''}, rep ${rep + 1}`, ...(off ? [Object.assign(document.createElement('em'), { textContent: off })] : shown.next !== null ? [`, next to your best in blue: rep\u00a0${shown.next + 1}`] : [])); aim(); face(s, rep, fresh); playing(!calm); return shown.next === null ? '' : `In blue, your best one: rep ${shown.next + 1}.`; }
  else { look('mirror'); show?.perform(s.exercise ?? 'squat', 'list' in s ? load(s) : { how: 'none', kg: 0 }); aim(); } // nobody filmed it
}, { able: i => { const s = setAt(i); return !!show && !!s && canFilm() && story(s).reps.some((_, n) => filmOf(s, n)); }, make: record });
/** One of the sets on the results screen. */
function setAt(i: number): SetSummary | FreeSet | undefined { const f = finished; return f ? ('sets' in f ? f.sets : f.frees)[i] : undefined; }
/** While a video is being made, the stage belongs to it. */
let filming = false;
/** Has a video of a set made, and offers it. */
function record(i: number) {
  const s = setAt(i), stage = show; if (!s || !stage) return; const css = getComputedStyle(body), of = (name: string) => css.getPropertyValue(name).trim(), told = story(s), site = document.querySelector<HTMLMetaElement>('meta[property="og:url"]')!.content.replace(/^https:\/\/|\/$/g, '');
  offer(async (to, on, signal) => {
    const { makeClip } = await import('./clip'); signal.throwIfAborted(); filming = true; body.dataset.clip = '';
    try { return await makeClip(stage, { ...told, site, exercise: s.exercise ?? 'squat', load: 'list' in s ? load(s) : { how: 'none', kg: 0 }, reps: told.reps.map((r, n) => ({ ...r, film: filmOf(s, n) ?? [] })), voice: async (line, take) => (await player?.sound(line, take)) ?? null }, { ink: of('--ink'), soft: of('--soft'), veil: of('--veil'), lamp: of('--lamp'), bad: of('--red'), show: of('--show'), read: of('--read') }, to, quality === 'high' ? 1080 : 720, on, signal); }
    finally { filming = false; delete body.dataset.clip; if (body.dataset.view === 'done') { fit(); aim(true); results.open(results.set, results.rep); } }
  }, calm);
}
/** The same in numbers, as it's kept. */
const numbered = () => (free ? free.sets.map(keepFree) : (session?.summaries ?? []).map(s => keepSet(s, s.exercise === 'squat' ? low(s) : null)));
/** How you stood at the bottom of a set's squats. */
function low(set: SetSummary) { keep(set); return lowest(set.list.map(r => (shelf.get(r) ?? []).map(m => m.p))); }
let stashed: object | null = null; // what was saved last, so it's never saved twice
/** Saves what was done, and says what that was. */
function stash(): string | null {
  const it = session ?? free; if (!it || !counts() || stashed === it) return null;
  session?.stop(); const { reps, list } = done(), rows = list.map(rowOf); if (!rows.length) return null;
  stashed = it; const plan = session?.plan.map(b => ({ ...b })), here = body.dataset.room as Room;
  past.add({ at: Date.now(), kind, room: here, reps, rows, sets: numbered(), ...(plan && { plan }) }); if (plan && !isDemo) builder.use(here, plan); // with any weight you changed on the way
  return past.works ? plural(rows.length, free ? 'exercise' : 'set') : null;
}

function finish() {
  tracking?.pause();
  const wasFree = !!free, carried = session ? load(session.current) : { how: 'none' as const, kg: 0 }, last = session?.current.exercise ?? free?.sets.at(-1)?.exercise ?? 'squat';
  session?.stop(); const { reps, list } = done(), news = newBests(past.list, numbered()), kept = stash(), sets = session?.summaries ?? []; sets.forEach(keep); finished = free ? { frees: free.sets } : { sets }; picked = null;
  if (free) { const speaking = player; for (const e of free.finish()) if (e.type === 'say') { player?.hush(); say(e.line); } player = null; stopAll(); player = speaking; } // let the last word play while everything else stops
  else if (session?.phase === 'done' && player?.talking) { const speaking = player; player = null; stopAll(); player = speaking; } else stopAll();
  if (!list.length) return visit(at.from === 'hello' || wasFree ? 'hello' : 'build');
  $('done-title').textContent = reps ? plural(reps, 'rep') : 'Held it'; results.draw(list);
  const n = wasFree ? null : next(sets), kg = lifted(sets); $('todo').hidden = !n; if (n) { [$('todo-what').textContent, $('todo-how').textContent] = toDo(n); }
  work = n?.kind === 'fix' && n.rep >= 0 ? n : null; $('todo-show').hidden = true;
  $('lifted').hidden = !kg; $('lifted').textContent = `${kg.toLocaleString('en')} kg lifted in all.`; const start = work ?? { set: Math.max(0, list.findIndex(c => c.reps.length)), rep: undefined };
  $('news').hidden = !news.length || !counts(); $('news').replaceChildren(...news.map(b => Object.assign(document.createElement('li'), { textContent: bestText(b) })));
  $('kept').textContent = !counts() ? '' : kept ? 'Saved on this device. Find it under Past workouts.' : 'This browser won’t let me save it. A private window usually doesn’t.';
  $('change').textContent = wasFree || isDemo ? 'Set up a workout' : 'Change the workout';
  at = { s: 'done', from: at.from }; history.replaceState(at, ''); show?.perform(last, carried); $('done-replay').append($('replay')); $('replay').hidden = true; arrive('done'); sign(sets.at(-1) ?? null); results.open(start.set, start.rep); tell({ type: 'finished' });
}

/* The rest's controls */

/** The weight for the next set, if it has one. */
function heavier(by = 0) {
  const n = session?.next, g = n?.weight !== undefined ? gear(n.exercise, n.kit) : undefined; $('heavier').hidden = !g; if (!n || !g) return;
  n.weight = Math.min(g.most, Math.max(g.least, n.weight! + by * g.step)); $('kg').textContent = `${n.weight} kg${n.kit === 'pair' ? ' each' : ''}`;
  $('heavier-name').textContent = n === session!.current ? 'Next set' : EXERCISES[n.exercise].name; $<HTMLButtonElement>('lighter').disabled = n.weight <= g.least; $<HTMLButtonElement>('more-kg').disabled = n.weight >= g.most;
}

/* Past workouts */

function repeat(w: Workout) { note(''); room(w.room); builder.use(w.room, w.plan!); void begin('workout', false); }
/** The exercise that's open, which the athlete does. */
let watched: Lift | null = null;
function perform({ ex, kit, best }: Lift) { const b = { exercise: ex, ...(kit && { kit, weight: best.value }) }; show?.perform(ex, load(b)); sign(b); }
const records = new History(past, {
  repeat,
  remove(w) { const undo = past.remove(w); records.draw(true); $('past-title').focus({ preventScroll: true }); note('Workout deleted.', ['Undo', () => { undo(); records.draw(true); }], 8000); },
  look(l) { watched = l; if (body.dataset.view === 'past') { perform(l); aim(); } },
});
$('copy').onclick = () => {
  const a = document.createElement('a'), url = URL.createObjectURL(new Blob([copyOf(past.list)], { type: 'application/json' })), d = new Date(); a.href = url;
  a.download = `fitform-workouts-${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}.json`; a.click(); setTimeout(() => URL.revokeObjectURL(url), 60000);
  note(`Saved ${plural(past.list.length, 'workout')} to your downloads.`, undefined, 6000);
};
$('load').onclick = () => $('load-file').click();
$<HTMLInputElement>('load-file').onchange = async e => {
  const input = e.target as HTMLInputElement, file = input.files?.[0]; if (!file) return;
  const list = file.size > 2e7 ? null : readCopy(await file.text().catch(() => '')); input.value = ''; if (!list) return note('That file isn’t a copy of your workouts. It’s called fitform-workouts, with the date.');
  const [n, undo] = past.join(list); records.draw(); if (!n) return note('You already have every workout in that copy.', undefined, 6000);
  note(past.works ? `Added ${plural(n, 'workout')}.` : `Added ${plural(n, 'workout')}, but this browser won’t keep them. A private window usually doesn’t.`, ['Undo', () => { undo(); records.draw(); }], past.works ? 10000 : 0);
};

/* Buttons */

let fades = 0;
/** A message at the top. Problems stay until you close them, and `ms` is for good news that goes by itself. */
function note(text: string, action?: [string, () => void], ms = 0) {
  const box = $('alert'), button = (t: string, f: () => void) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = t; b.onclick = f; box.append(b); }; clearTimeout(fades);
  box.replaceChildren(text); if (!text) return;
  if (action) button(action[0], () => { note(''); action[1](); }); button('Close', () => note(''));
  if (ms) fades = window.setTimeout(() => note(''), ms);
}
const click = (id: string, f: () => unknown) => { $(id).onclick = () => { void f(); }; };
click('next', () => visit('build')); click('past-new', () => visit('pick'));
if (canKeep()) for (const b of document.querySelectorAll<HTMLElement>('.offline')) { b.closest<HTMLElement>('[hidden]')!.hidden = false; b.onclick = () => { void import('./ui/keep').then(k => k.open(t => note(t, undefined, 9000)), () => note('That didn’t load. Check your connection.')); }; }
/** Where the home page's buttons lead. */
home.attach((to, from) => {
  if (to === 'top') return void leave('hello', true);
  by = all('[data-go]').indexOf(from);
  if (to === 'build') visit('pick'); else if (to === 'past') visit('past'); else if (to === 'demo' || to === 'see') { if (to === 'see') void sees(true); void begin('workout', true); } else if (to === 'free') void begin('free', false);
  else if (to === 'repeat') { if (past.last) repeat(past.last); }
  else { const [r, ex] = to.split(' ') as [Room, ExerciseId], undo = switching(r); builder.choose(r, ex); visit('build'); undo(); }
});
click('wipe', async () => { if (await ask('Delete all past workouts?', `${plural(past.list.length, 'workout')} will be deleted from this device. This can’t be undone.`, 'Keep them', 'Delete all')) { past.clear(); records.draw(); $('past-title').focus(); } });
click('start', () => begin('workout', false)); click('add', () => { builder.add(); visit('pick'); });
click('again', () => begin(kind, isDemo)); click('change', () => visit(kind === 'free' || isDemo ? 'pick' : 'build'));
click('home', () => leave('hello', true)); click('back', () => leave(at.from === 'hello' || at.from === 'past' ? at.from : PARENT[at.s] ?? 'hello'));
click('end', async () => { if (session || free) { if (kind === 'free' || !begun() || (await sure())) finish(); } else { attempt++; stopAll(); visit(at.from === 'hello' ? 'hello' : 'build'); } });
click('pause', () => pause(true)); click('resume', () => pause(false));
click('anyway', () => { if (session && stop) { const now = performance.now(); eyes.person.believe(now / 1000, true); handle(session.begin(clockAt(now)), now); } }); click('sound', () => player?.test());
click('skip', () => { if (session && stop) { const now = performance.now(); player?.hush(); handle(session.skip(clockAt(now)), now); $('what').focus({ preventScroll: true }); } });
click('more', () => { if (session?.phase === 'rest') { session.moreRest(15); say('rest.more'); } }); click('lighter', () => heavier(-1)); click('more-kg', () => heavier(1));
click('play', () => playing(!show?.playing));
click('swap', () => { swapped = true; enlarge(body.dataset.big === 'camera' ? 'athlete' : 'camera'); }); click('to-see', () => void sees(!seeing));
$<HTMLSelectElement>('coach').onchange = e => coach((e.target as HTMLSelectElement).value as Mode);
for (const b of all('[data-coach]')) b.onclick = () => coach(b.dataset.coach as Mode);
for (const b of all('[data-look]')) b.onclick = () => look((chosen = b.dataset.look as Angle));
/** The other room has other exercises, so going there starts a new list. Call what this gives you afterwards: it offers the old one back. */
function switching(to: Room): () => void {
  const was = builder.room, plan = builder.plan.map(x => ({ ...x })), chosen = builder.block;
  return () => { if (to !== was && plan.length) note('That started a new list.', ['Undo', () => { room(was); builder.use(was, [...plan.filter(x => x.exercise !== chosen.exercise), chosen]); pose(); }], 8000); };
}
for (const b of all('[data-to]')) b.onclick = () => { const to = b.dataset.to as Room, undo = switching(to); if (to === builder.room) return; room(to); builder.enter(to); note(''); undo(); };
for (const b of all('[data-build]')) { b.setAttribute('aria-pressed', String(b.dataset.build === cast)); b.onclick = async () => { cast = b.dataset.build as Build; try { localStorage.setItem('athlete', cast); } catch { /* private window */ } for (const x of all('[data-build]')) x.setAttribute('aria-pressed', String(x === b)); await show?.cast(cast); }; }
// Drag the stage to look around.
let from: { x: number; y: number } | null = null;
stageEl.onpointerdown = e => { from = { x: e.clientX, y: e.clientY }; stageEl.setPointerCapture(e.pointerId); };
stageEl.onpointermove = e => { if (from) { show?.orbit(e.clientX - from.x, e.clientY - from.y); from = { x: e.clientX, y: e.clientY }; } };
stageEl.onpointerup = stageEl.onpointercancel = () => { from = null; };
inset(); addEventListener('resize', () => { inset(); fit(); aim(true); });
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && stop) navigator.wakeLock?.request('screen').then(w => { wake = w; }, () => {}); });

coach(mode); been();

/* Setting the stage */

/** Runs all that moves, once a picture. */
const play = (f: (dt: number, took: number, quick: boolean) => void, most = 0.1) => { let was = performance.now(); eachFrame(now => { const quick = body.dataset.view === 'hello' && home.moves && !!show?.stage.quick, finger = quality === 'low' && !home.scrolls && scrolling(); if (!due(now - was, quick, finger)) return; const took = (now - was) / 1000, dt = Math.min(most, took); was = now; feed?.(now); f(dt, finger ? took / 2 : took, quick); if ((session || free) && !body.dataset.held) numbers(Math.min(dt, 0.04), dt); if (panel()) see!.draw(now / 1000, calm); }); };
/** Whether somebody is scrolling the home page, or was just now. */
const scrolling = () => body.dataset.view === 'hello' && performance.now() - scrolled < 300; let scrolled = -Infinity; addEventListener('scroll', () => { scrolled = performance.now(); }, { passive: true });
/** Puts the athlete on the platform. Without 3D, everything else still works. */
async function raise() {
  room('hall', true); builder.enter('hall');
  try { show = await Show.make(stageEl.querySelector('canvas')!, cast, calm, quality, params.has('sharp'), 'hall'); }
  catch (e) { console.warn('stage:', e); window.ARENA.light(); body.dataset.flat = ''; body.dataset.big = 'camera'; home.flat(); play(() => {}); return; }
  show.stage.busy = scrolling; show.onReplay = k => { scrub.value = String(Math.round(k * 1000)); track(k); }; follow = new Follow(show);
  show.room(body.dataset.room as Room, true); fit(); aim(true);
  if (body.dataset.view === 'hello') { show.perform('squat', SQUAT, LOW); show.weight.set(SQUAT, true); show.weight.grip = 1; /* it's on his back in the picture, too */ } else if (!running()) pose(); // somebody was quicker than the athlete
  home.drive(); play((dt, took, quick) => { readout?.drawn(performance.now()); if (filming) return; if (body.dataset.view === 'hello') onHome(dt, took, quick); else if (!(panel() && phone())) /* the panel is in front of him there */ show!.tick(dt, took); });
}
/** The first visit's opening: the tracker's points squat in the dark, and the athlete fills in around them. Scrolling hurries it along, and Escape ends it. */
async function open() {
  const due = window.ARENA.dark && !calm && scrollY <= 8 && body.dataset.view === 'hello'; window.ARENA.dark = false; try { sessionStorage.setItem('opened', '1'); } catch { /* private window */ }
  if (!due || !show) return;
  const o = opening(show, seat), key = (e: KeyboardEvent) => { if (e.key === 'Escape') o.skip(); };
  body.dataset.opens = ''; endOpening = o.skip; addEventListener('keydown', key); addEventListener('scroll', o.hurry, { once: true, passive: true });
  await o.done; endOpening = null; delete body.dataset.opens; removeEventListener('keydown', key); removeEventListener('scroll', o.hurry);
}
/** Keeps what the page opens with, for the next time without internet. Somebody who asked for the big files once also gets the ones that changed, but not on a phone's own connection. */
async function keepIt() {
  const net = (navigator as { connection?: { saveData?: boolean; type?: string } }).connection; if (!canKeep() || net?.saveData) return;
  try { await keepPage(); if (wish.on && net?.type !== 'cellular') await (await import('./ui/keep')).catchUp(); } catch (e) { console.warn('for next time:', e); }
}
const idle = (f: () => void) => { if ('requestIdleCallback' in window) requestIdleCallback(f, { timeout: 5000 }); else setTimeout(f, 1500); };
const up = raise(); if (params.has('see')) void sees(true);
void up.then(open).then(() => {
  tell({ type: 'open' });
  idle(async () => { await show?.prepare(); for (const r of ['hall', 'studio'] as Room[]) await show?.stage.prepare(r); await keepIt(); }); // the blue body, who's in the middle of the page's story, and then the other room once nobody scrolls, so nothing has to wait for them
  if (params.has('demo')) void begin(params.get('demo') === 'free' ? 'free' : 'workout', true);
});
