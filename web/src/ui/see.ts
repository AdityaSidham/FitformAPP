// The panel behind "See what it sees": what the tracker finds in the picture, how sure it is of it, and what the coach makes of that.
import { EXERCISES, type ExerciseId, type Measures } from '../engine/exercises';
import { PERSON, type Person } from '../engine/person';
import type { Strip } from '../engine/strip';
import type { Reading } from '../light';
import type { Chip } from '../tracker';
import { make } from './pieces';
import './see.css';

/* Words */

const percent = (v: number) => `${Math.round(v * 100)}%`, ms = (v: number) => (v < 1 ? 'under 1\u00a0ms' : `${Math.round(v)}\u00a0ms`);

/** Why it is or isn't sure that there's a person, in a few words. */
export function aboutPerson({ state, doubt }: Pick<Person, 'state' | 'doubt'>): string {
  if (state === 'sure') return { nobody: 'I lost you for a moment.', unsure: 'Too unclear right now, so I wait.', odd: 'That’s not the shape of a person.', moved: 'That jumped too far to be you.', none: `Sure of you. Has to stay over ${percent(PERSON.keep)}.` }[doubt ?? 'none'];
  return { nobody: 'I can’t see anybody.', unsure: `Too unclear. It has to be over ${percent(PERSON.find)}.`, odd: 'Not the shape of a person.', moved: 'It’s jumping about too much.', none: 'That looks like you. Making sure.' }[doubt ?? 'none'];
}
/** What the rep network sees you do, if it has learned the exercise. Between two reps you're just standing there, and it says so. */
export const doing = (ex: ExerciseId): string => (EXERCISES[ex].net ? `Doing ${EXERCISES[ex].name.toLowerCase()}s` : '');
const FROM: Partial<Record<keyof Measures, string>> = { knee: 'your knees', lead: 'your front knee', hip: 'your hips', elbow: 'your elbows', arm: 'your arms', lean: 'your back' };
/** What the chart shows, and where that comes from. In free mode there's no exercise, and one that's timed has no reps to draw. */
export function title(ex: ExerciseId | null): string {
  if (!ex) return 'How far into the rep you are, learned from you'; const { lowersFirst, net, drive, timed } = EXERCISES[ex];
  return timed ? '' : `${lowersFirst ? 'How far down you are' : 'How far into the rep you are'}, from ${net ? 'the rep network' : FROM[drive]}`;
}
/** The chart for people who can't see it. */
export const inWords = (drawn: string, span: number, reps: (number | null)[]): string => `${drawn}, over the last ${span} seconds.${reps.length ? ` Reps in it: ${reps.map(n => n ?? 'one that didn’t count').join(', ')}.` : ''}`;
/** A place on the chart: how long ago that was, and how far along you were. */
export const moment = (ago: number, v: number | null): string => `${ago < 0.1 ? 'Now' : `${ago.toFixed(1)} s ago`}, ${v === null ? 'not seen' : percent(v)}`;
/** What the light is like, and what it does about it. */
export function aboutLight(l: Reading | null): string {
  if (!l) return ''; if (l.cleaning) return 'Dark, so it cleans the picture first.';
  return { dark: 'It’s very dark.', behind: 'There’s a bright light behind you.', covered: 'Something covers the camera.', none: 'Good light.' }[l.wrong ?? 'none'];
}
/** Pictures a second, and the milliseconds that finding your body and counting take in each. The demo has no camera, so nothing looks for a body there. */
export interface Speed { rate: number; body: number | null; reps: number; chip?: Chip }
export function aboutSpeed({ rate, body, reps, chip }: Speed): string {
  if (!rate) return 'Measuring the speed.'; const often = `${Math.round(rate)} pictures a second.`;
  return body === null ? `${often} This lifter is drawn, so there’s nobody to find. Counting takes ${ms(reps)} and is the real thing.` : `${often} Finding you takes ${ms(body)} and counting ${ms(reps)}, all on this device’s ${chip === 'GPU' ? 'graphics chip' : 'processor'}.`;
}

/* The panel */

/** What's new since the last picture. */
export interface News {
  person: Person; light: Reading | null;
  /** The exercise you're doing. Null in free mode, and left out during the camera check, when nothing is counted yet. */
  ex?: ExerciseId | null;
  /** How sure the network is that it's this exercise, and how sure it has to be. */
  on: number | null; needs: number;
  /** Milliseconds that finding your body took, or null when there's no camera, and that counting took. */
  body: number | null; reps: number; chip?: Chip;
  /** Whether the right half of the picture is the cleaned one. */
  halves: boolean;
}

/** How sure it is of something, against how sure it has to be. */
class Meter {
  readonly name = make('span'); readonly much = make('b'); readonly why = make('p'); private bar = make('div', { className: 'bar' }); readonly el = make('div', { className: 'meter' }, make('div', { className: 'tell' }, this.name, this.much), this.bar, this.why);
  constructor() { this.bar.setAttribute('role', 'meter'); this.bar.ariaValueMin = '0'; this.bar.ariaValueMax = '100'; }
  tell(name: string, sure: number, needs: number, why: string) {
    const v = String(Math.round(sure * 100)); put(this.name, name); put(this.much, `${v}%`); put(this.why, why); this.el.toggleAttribute('data-low', sure < needs);
    if (this.bar.ariaValueNow !== v) { this.bar.ariaValueNow = v; this.bar.style.setProperty('--at', sure.toFixed(3)); } this.bar.style.setProperty('--needs', String(needs)); this.bar.ariaLabel = name; this.bar.ariaValueText = `${v}%. ${why}`;
  }
}
const put = (el: Element, text: string) => { if (el.textContent !== text) el.textContent = text; };

const LINE = '#7ff2cc', GRID = 'rgb(233 237 236 / 0.2)', INK = '#e9edec', PANEL = '#171c1f', BAD = '#ff6a70';
const EVERY = 250; // milliseconds between new words and numbers, so you can read them
const LATE = 0.3; // seconds the chart is behind. The network needs a moment for each reading, and this way the line comes in smoothly
const EDGE = 5, ROOM = 21, MOST = 1.1; // page pixels next to the start of a rep, and for its number past the far end. And how much further than full the line can go

/** How high the line and the number of a rep are on the chart, in page pixels from its top. In an exercise that goes down, so does the line. */
export function heights(high: number, dips: boolean) {
  const full = (high - EDGE - ROOM) / MOST, off = (v: number) => EDGE + full * Math.min(MOST, Math.max(-0.03, v)), line = (v: number) => (dips ? off(v) : high - off(v));
  return { line, number: (v: number) => line(v) + (dips ? 15 : -14) };
}

export class See {
  /** Where the camera's picture goes. */
  readonly slot = make('div', { className: 'slot' });
  private person = new Meter(); private rep = new Meter(); private light = make('p'); private pace = make('p'); private name = make('figcaption'); private plot = make('canvas'); private tip = make('output', { className: 'tip', hidden: true }); private span = make('span'); private ctx = this.plot.getContext('2d', { willReadFrequently: true })!; // so it stays off the graphics card, which the tracker may be reading from
  private far = make('span'); private near = make('span'); private empty = make('p', { className: 'empty', textContent: 'Do three reps of anything. Then it knows your movement and draws it here.' });
  private chart = make('figure', {}, this.name, make('div', { className: 'plot' }, this.plot, this.near, this.far, this.empty, this.tip), make('div', { className: 'when' }, this.span, make('span', { textContent: 'now' })));
  private halves = make('div', { className: 'halves', hidden: true }, make('span', { textContent: 'Camera' }), make('span', { textContent: 'Cleaned' }));
  readonly el = make('section', { id: 'see' }, this.slot, make('div', { className: 'facts' }, make('p', { className: 'points' }, '33 points, from ', make('span', {}, 'unsure ', make('i'), ' to sure')), this.person.el, this.rep.el), this.chart, make('div', { className: 'how' }, this.light, this.pace));
  private told = -Infinity; private pictures: { at: number; body: number | null; reps: number }[] = []; private dips = false; private hover: number | null = null; private ex: ExerciseId | null | undefined = undefined;

  constructor(private strip: Strip, camera: HTMLElement) {
    this.el.ariaLabel = 'What it sees'; this.plot.setAttribute('role', 'img'); camera.append(this.halves);
    const { plot } = this; plot.onpointermove = e => { if (e.pointerType === 'mouse') this.hover = e.offsetX / plot.clientWidth; }; plot.onpointerleave = () => { this.hover = null; };
    new ResizeObserver(() => { const k = Math.min(2, devicePixelRatio), w = Math.round(plot.clientWidth * k), h = Math.round(plot.clientHeight * k); if (w && h && (plot.width !== w || plot.height !== h)) { plot.width = w; plot.height = h; plot.parentElement!.style.setProperty('--full', `${heights(h / k, true).line(1).toFixed(1)}px`); } }).observe(plot);
  }

  /** Call for every picture. */
  tell(now: number, n: News) {
    this.pictures.push({ at: now, body: n.body, reps: n.reps });
    if (n.ex === this.ex && now - this.told < EVERY) return; this.told = now; this.write(now, n);
  }
  /** Call when it opens or the exercise changes, so it has its full size at once and doesn't wait for the next picture to grow. */
  turn(now: number, n: News) { if (n.ex !== this.ex || this.told === -Infinity) this.write(now, n); }
  private write(now: number, n: News) {
    const { pictures } = this; while (pictures.length && pictures[0].at < now - 1500) pictures.shift(); this.ex = n.ex; const { ex, person: p, light } = n, drawn = ex === undefined ? '' : title(ex), known = !!ex && !!doing(ex);
    this.person.tell('It’s a person', p.certain, p.needs, aboutPerson(p));
    this.rep.el.hidden = !known; if (known) this.rep.tell(doing(ex), n.on ?? 0, n.needs, `A rep needs ${percent(n.needs)} on average to count.`);
    this.chart.hidden = !drawn; put(this.name, drawn); this.plot.ariaLabel = inWords(drawn, this.strip.span, this.strip.marks(now / 1000).map(m => m.n)); this.dips = !!ex && EXERCISES[ex].lowersFirst; this.chart.toggleAttribute('data-dips', this.dips); put(this.near, 'Start'); put(this.far, 'Full');
    put(this.light, aboutLight(light)); this.light.hidden = !light; this.halves.hidden = !n.halves;
    const mean = (k: 'body' | 'reps') => pictures.reduce((s, x) => s + (x[k] ?? 0), 0) / pictures.length, for_ = pictures.length ? now - pictures[0].at : 0; put(this.pace, aboutSpeed({ rate: for_ > 900 ? ((pictures.length - 1) / for_) * 1000 : 0, body: n.body === null ? null : mean('body'), reps: mean('reps'), chip: n.chip }));
  }

  /** Draws the chart. With `still`, for people who asked for less movement, the line stays where it is and the newest part writes over the oldest. */
  draw(at: number, still: boolean) {
    const { ctx, strip, plot, dips } = this, { width: w, height: h } = plot; if (this.chart.hidden || !w) return; const k = w / (plot.clientWidth || w), now = at - LATE;
    const { line, number } = heights(h / k, dips), y = (v: number) => line(v) * k, lines = strip.lines(now, still), marks = strip.marks(now, still);
    ctx.clearRect(0, 0, w, h); ctx.lineWidth = Math.max(1, Math.round(k)); ctx.strokeStyle = GRID; ctx.beginPath(); for (const v of [0, 1]) { const at = Math.round(y(v)) + 0.5; ctx.moveTo(0, at); ctx.lineTo(w, at); } ctx.stroke();
    ctx.strokeStyle = LINE; ctx.lineWidth = 2 * k; ctx.lineJoin = ctx.lineCap = 'round'; ctx.beginPath(); for (const l of lines) l.forEach((p, i) => (i ? ctx.lineTo(p.x * w, y(p.v)) : ctx.moveTo(p.x * w, y(p.v)))); ctx.stroke();
    ctx.font = `700 ${15 * k}px "Atkinson Hyperlegible Next Variable", sans-serif`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    for (const m of marks) {
      const x = m.x * w, to = y(m.v); if (x < 6 * k) continue;
      if (m.n === null) { const r = 4.5 * k; ctx.lineWidth = 2.5 * k; for (const [c, more] of [[PANEL, 3 * k], [BAD, 0]] as const) { ctx.strokeStyle = c; ctx.lineWidth = 2.5 * k + more; ctx.beginPath(); ctx.moveTo(x - r, to - r); ctx.lineTo(x + r, to + r); ctx.moveTo(x + r, to - r); ctx.lineTo(x - r, to + r); ctx.stroke(); } continue; }
      ctx.fillStyle = PANEL; ctx.beginPath(); ctx.arc(x, to, 6.5 * k, 0, 7); ctx.fill(); ctx.fillStyle = LINE; ctx.beginPath(); ctx.arc(x, to, 4.5 * k, 0, 7); ctx.fill();
      ctx.fillStyle = INK; ctx.fillText(String(m.n), x, number(m.v) * k);
    }
    this.point(now, still, k, y); this.empty.hidden = this.ex !== null || lines.some(l => l.some(p => p.v > 0.05)) || marks.length > 0; put(this.span, `${strip.span} ${still ? 'seconds across' : 's ago'}`); this.chart.toggleAttribute('data-still', still);
  }
  /** Under the mouse: when that was, and how far along you were. */
  private point(now: number, still: boolean, k: number, y: (v: number) => number) {
    const { ctx, hover, tip, plot, strip } = this; tip.hidden = hover === null; if (hover === null) return;
    const t = strip.when(hover, now, still), v = strip.at(t), x = Math.round(hover * plot.width) + 0.5; ctx.strokeStyle = 'rgb(233 237 236 / 0.5)'; ctx.lineWidth = k; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, plot.height); ctx.stroke();
    if (v !== null) { ctx.fillStyle = INK; ctx.beginPath(); ctx.arc(x, y(v), 4 * k, 0, 7); ctx.fill(); } put(tip, moment(now - t, v)); tip.style.setProperty('--x', hover.toFixed(3));
  }
}
