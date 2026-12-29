// The squat lab on the home page. Change one thing about a squat, and see what that does to the knees, the hips and the lower back.
import type { Vector3 } from 'three';
import { jointsOf, past, rise, shinAt, squat, START, thighAt, type Joints, type Squat, type Stand } from '../engine/loads';
import type { Build } from '../engine/skeleton';
import { PLATES, platesFor } from '../scene/bar';
import { dial, type Dial } from './dial';
import { answer, changed, percent, question, RANGE, reads, TRY, type Mine } from './ifs';

type XY = readonly [x: number, y: number];
/** From metres to a place in the drawing. */
export type Place = (v: Vector3) => XY;
type Knob = keyof typeof RANGE; type Joint = keyof Squat['loads'];

const $ = <T extends Element = HTMLElement>(id: string) => document.getElementById(id) as unknown as T, calm = matchMedia('(prefers-reduced-motion: reduce)');
const JOINTS: Joint[] = ['back', 'hip', 'knee'], NAMES: Record<Joint, string> = { back: 'Lower back', hip: 'Hip', knee: 'Knee' };
const n = (x: number) => x.toFixed(1), line = (...p: XY[]) => p.map(([x, y], i) => `${i ? 'L' : 'M'}${n(x)} ${n(y)}`).join(''), ring = ([x, y]: XY, r: number) => `M${n(x - r)} ${n(y)}a${n(r)} ${n(r)} 0 1 1 ${n(2 * r)} 0a${n(r)} ${n(r)} 0 1 1 ${n(-2 * r)} 0Z`;
/** The outline round two circles, for an arm or a leg. */
function limb([ax, ay]: XY, a: number, [bx, by]: XY, b: number): string {
  const long = Math.hypot(bx - ax, by - ay); if (long <= Math.abs(a - b)) return a > b ? ring([ax, ay], a) : ring([bx, by], b);
  const way = Math.atan2(by - ay, bx - ax), t = Math.acos((a - b) / long), at = (x: number, y: number, r: number, w: number) => `${n(x + r * Math.cos(w))} ${n(y + r * Math.sin(w))}`;
  return `M${at(ax, ay, a, way + t)}A${n(a)} ${n(a)} 0 ${a > b ? 1 : 0} 1 ${at(ax, ay, a, way - t)}L${at(bx, by, b, way - t)}A${n(b)} ${n(b)} 0 ${b > a ? 1 : 0} 1 ${at(bx, by, b, way + t)}Z`;
}
function part<K extends keyof SVGElementTagNameMap>(kind: K, name: string, into: Element): SVGElementTagNameMap[K] { const e = document.createElementNS('http://www.w3.org/2000/svg', kind); e.setAttribute('class', name); into.append(e); return e; }

export class WhatIf {
  /** Where the squat starts from, and how it is now. */
  from: Stand = START; is: Stand = START;
  /** What balance says about both. */
  was: Squat; now: Squat;
  private build: Build = 'man'; private before: Joints; private halfway: { of: Squat; share: number; squat: Squat } | null = null;
  private knobs: Record<Knob, Dial>; private again: HTMLButtonElement; private swap: HTMLButtonElement; private later = 0;
  /** Your last squat, and whether the lab starts from it. */
  private mine: Mine | null = null; private own = false;
  private rows = Object.fromEntries(JOINTS.map(k => { const dd = document.querySelector(`#whatif-loads [data-joint="${k}"] dd`)!; dd.innerHTML = '<span class="much"><b></b> N·m</span><span class="long"><i></i><u></u></span><span class="by"></span>'; const get = (q: string) => dd.querySelector<HTMLElement>(q)!; return [k, { row: dd.parentElement!, much: get('b'), now: get('i'), was: get('u'), by: get('.by') }]; })) as Record<Joint, Record<'row' | 'much' | 'now' | 'was' | 'by', HTMLElement>>;
  /** On the stage the athlete does it. Without one it's drawn, and glides from one squat to the next. */
  private live = false; private shown: Stand = START; private id = 0; private laid = '';
  private svg = $<SVGSVGElement>('whatif-lines'); private body = part('g', 'body', this.svg); private lines = part('g', 'lines', this.svg);
  private shape = { floor: part('path', 'floor', this.body), plates: part('g', 'disks', this.body), figure: part('path', 'figure', this.body), arm: part('path', 'arm', this.body) };
  /** How far each joint is from the line, behind its name, and how wide the two are together. */
  private wide: Record<Joint, number> = { back: 0, hip: 0, knee: 0 };
  private away = Object.fromEntries(JOINTS.map(k => [k, document.createElementNS('http://www.w3.org/2000/svg', 'tspan')])) as Record<Joint, SVGTSpanElement>;
  private mark = { was: part('path', 'was', this.lines), fallUnder: part('path', 'edge fall-edge', this.lines), fall: part('path', 'fall', this.lines), pivot: part('path', 'pivot', this.lines), far: Object.fromEntries(JOINTS.map(k => [k, { edge: part('path', 'edge', this.lines), arm: part('path', 'far', this.lines), dot: part('circle', 'joint', this.lines), plate: part('rect', 'plate', this.lines), name: part('text', 'who', this.lines) }])) as Record<Joint, { edge: SVGPathElement; arm: SVGPathElement; dot: SVGCircleElement; plate: SVGRectElement; name: SVGTextElement }> };

  constructor() {
    this.was = this.now = squat({ build: this.build }, this.from); this.before = jointsOf(this.was);
    const knob = (name: string, k: Knob, step: number, to: (v: number) => Partial<Stand>, more = {}) => dial({ name, min: RANGE[k][0], max: RANGE[k][1], step, value: this.reading(this.is)[k], read: reads[k], on: v => this.set({ ...this.is, ...to(v) }), ...more });
    this.knobs = { depth: knob('Depth', 'depth', 1, cm => ({ thigh: thighAt(this.build, cm / 100) }), { flip: true }), knees: knob('Knees forward', 'knees', 1, cm => ({ shin: shinAt(this.build, cm / 100) })), stance: knob('Stance', 'stance', 2, cm => ({ stance: cm / 100 })), weight: knob('Weight', 'weight', 5, kg => ({ bar: kg }), { plates: true }) };
    $('whatif-knobs').append(...Object.values(this.knobs).map(k => k.el));
    const button = (text: string, press: () => void) => Object.assign(document.createElement('button'), { type: 'button', className: 'plain', textContent: text, onclick: press });
    this.again = button('Start again', () => this.move(this.from)); this.swap = button('Use your last squat', () => this.use(!this.own)); this.swap.hidden = true;
    $('whatif-tries').append(...TRY.map(t => button(t.name, () => this.move({ ...this.from, ...t.change(this.from, this.build) }))), this.again, this.swap);
    for (const k of JOINTS) this.mark.far[k].name.append(NAMES[k], this.away[k]);
    new ResizeObserver(() => { this.measure(); this.draw(); }).observe(this.svg); void document.fonts.ready.then(() => { this.measure(); this.draw(); }); this.tell(true);
  }

  /** Somebody else's body, with the same angles. */
  who(build: Build) { if (build === this.build) return; this.build = build; this.start(this.from, this.is, true); }
  /** If you've squatted here before, the lab starts from that. */
  yours(mine: Mine | null) { if (JSON.stringify(mine) === JSON.stringify(this.mine)) return; this.mine = mine; this.swap.hidden = !mine; this.use(!!mine, true); }
  private use(own: boolean, quiet = false) { this.own = own && !!this.mine; this.swap.textContent = this.own ? 'Use a standard squat' : 'Use your last squat'; this.start(this.own ? this.mine!.stand : START, undefined, quiet); }
  /** `quiet` when nobody pressed anything: then the words change without being read out. */
  private start(from: Stand, is = from, quiet = false) { this.from = from; this.was = squat({ build: this.build }, from); this.before = jointsOf(this.was); this.move(is, quiet); }
  /** The stage takes over the drawing of the body, or gives it back. */
  stage(on: boolean) { if (on === this.live) return; this.live = on; this.shown = this.is; this.laid = ''; if (!on) this.draw(); }
  /** The squat on the way down to it, from 0, standing up, to 1. */
  at(share: number): Squat {
    if (share >= 1) return this.now; const h = this.halfway; if (h && h.of === this.now && h.share === share) return h.squat;
    const { is } = this, s = squat({ build: this.build }, { ...is, thigh: is.thigh * share, shin: is.shin * share }); this.halfway = { of: this.now, share, squat: s }; return s;
  }

  /** What the sliders say for a squat. */
  private reading(s: Stand): Record<Knob, number> { return { depth: Math.round(rise(this.build, s.thigh) * 100), knees: Math.round(past(this.build, s.shin) * 100), stance: Math.round(s.stance * 100), weight: s.bar }; }
  /** Moves the sliders too. */
  private move(to: Stand, quiet = false) { const r = this.reading(to); for (const k of Object.keys(r) as Knob[]) this.knobs[k].set(r[k]); this.set(to, quiet); }
  private set(to: Stand, quiet = false) { this.is = to; this.now = squat({ build: this.build }, to); this.tell(quiet); this.glide(); }

  private tell(quiet = false) {
    const { was, now } = this, most = Math.max(...JOINTS.flatMap(k => [was.loads[k], now.loads[k]])), top = [300, 400, 600, 800].find(t => t >= most) ?? Math.ceil(most / 200) * 200;
    $('whatif-title').textContent = question(this.from, this.is); this.svg.classList.toggle('falling', now.falls); $('whatif-loads').toggleAttribute('data-falls', now.falls);
    for (const k of JOINTS) { const r = this.rows[k], p = percent(was.loads[k], now.loads[k]); r.much.textContent = String(Math.round(now.loads[k])); r.now.style.width = `${(now.loads[k] / top) * 100}%`; r.was.style.left = `${(was.loads[k] / top) * 100}%`; r.by.textContent = now.falls || !p ? '' : `${Math.abs(p)}% ${p > 0 ? 'more' : 'less'}`; }
    const at = jointsOf(now); for (const k of JOINTS) this.away[k].textContent = ` ${Math.round(Math.abs((k === 'back' ? at.low : at[k]).z - at.under.z) * 100)} cm`; this.measure();
    this.again.disabled = !changed(this.from, this.is).length;
    // Read out once you stop moving, not at every step.
    clearTimeout(this.later); const says = $('whatif-says'), say = () => { const t = answer(was, now, this.from, this.is, this.own ? this.mine : null); if (says.textContent !== t) { says.ariaLive = quiet ? 'off' : 'polite'; says.textContent = t; } }; if (quiet) say(); else this.later = window.setTimeout(say, 350);
  }

  /** The plate behind a name is as wide as the name. */
  private measure() { for (const k of JOINTS) this.wide[k] = this.mark.far[k].name.getComputedTextLength(); this.laid = ''; }

  /** Draws the squat from the side, on its way to where the sliders are. */
  private glide() {
    if (this.live || this.id) return; let before = performance.now();
    const next = (t: number) => {
      const k = calm.matches ? 1 : 1 - Math.exp(-(t - before) / 90), a = this.shown, b = this.is, mix = (key: keyof Stand) => (Math.abs(b[key]! - a[key]!) < 0.002 ? b[key]! : a[key]! + (b[key]! - a[key]!) * k); before = t; this.id = 0; if (this.live) return;
      this.shown = { thigh: mix('thigh'), shin: mix('shin'), stance: mix('stance'), bar: b.bar }; this.draw(); if (changedAtAll(this.shown, b)) this.id = requestAnimationFrame(next);
    }; this.id = requestAnimationFrame(next);
  }
  private draw() {
    if (this.live) return; const { width, height } = this.svg.getBoundingClientRect(); if (!width) return;
    const m = Math.min(width / 1.6, height / 1.62), floor = height - 0.13 * m, to: Place = v => [width * 0.52 + v.z * m, floor - v.y * m], s = squat({ build: this.build }, this.shown), p = s.points.map(to), j = jointsOf(s), at = (a: XY, b: XY, k: number): XY => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
    const [hip, knee, ankle, heel, toe, neck, bar] = [to(j.hip), to(j.knee), to(j.ankle), to(s.points[30]), to(s.points[32]), to(j.neck), to(j.bar)], head = at(p[8], p[0], 0.3), up = (q: XY, by: number): XY => [q[0], q[1] - by * m];
    this.shape.floor.setAttribute('d', line([0, floor], [width, floor]));
    this.shape.figure.setAttribute('d', [limb(up(heel, 0.032), 0.032 * m, up(toe, 0.018), 0.018 * m), limb(ankle, 0.042 * m, up(at(heel, toe, 0.62), 0.03), 0.03 * m), limb(ankle, 0.04 * m, knee, 0.06 * m), limb(at(ankle, knee, 0.68), 0.062 * m, knee, 0.058 * m), limb(knee, 0.062 * m, hip, 0.1 * m), limb(hip, 0.1 * m, at(hip, neck, 0.62), 0.118 * m), limb(at(hip, neck, 0.62), 0.118 * m, neck, 0.062 * m), limb(neck, 0.055 * m, head, 0.052 * m), ring(head, 0.102 * m)].join(''));
    this.shape.arm.setAttribute('d', limb(p[12], 0.052 * m, p[14], 0.042 * m) + limb(p[14], 0.042 * m, p[16], 0.03 * m) + ring(p[18], 0.036 * m));
    const disks = platesFor(this.shown.bar); while (this.shape.plates.childElementCount > disks.length + 1) this.shape.plates.lastElementChild!.remove(); while (this.shape.plates.childElementCount < disks.length + 1) part('circle', 'disk', this.shape.plates);
    [...disks.map(i => [PLATES[i].r, PLATES[i].colour] as const), [0.025, '#c9d1d3'] as const].forEach(([r, colour], i) => { const c = this.shape.plates.children[i]; c.setAttribute('cx', n(bar[0])); c.setAttribute('cy', n(bar[1])); c.setAttribute('r', n(r * m)); c.setAttribute('fill', colour); });
    this.lay(j, to, this.before);
  }

  /** The line the weight falls along, and how far each joint is from it. */
  lay(j: Joints, to: Place, before: Joints | null) {
    const foot = to(j.under), top = to(j.under.clone().setY(j.bar.y)), high: XY = [foot[0] + (top[0] - foot[0]) * 1.3, foot[1] + (top[1] - foot[1]) * 1.3], fall = line(foot, high), { mark } = this;
    const outline = before && changed(this.from, this.is).length ? line(to(before.ankle), to(before.knee), to(before.hip), to(before.neck)) : '', key = fall + outline + line(to(j.knee), to(j.hip), to(j.low)); if (key === this.laid) return; this.laid = key;
    mark.fall.setAttribute('d', fall); mark.fallUnder.setAttribute('d', fall); mark.pivot.setAttribute('d', `M${n(foot[0])} ${n(foot[1] + 3)}l11 18h-22Z`);
    mark.was.setAttribute('d', outline);
    for (const k of JOINTS) {
      const v = k === 'back' ? j.low : j[k], a = to(v), y = a[1], b: XY = [foot[0] + ((top[0] - foot[0]) * (y - foot[1])) / (top[1] - foot[1] || 1), y], d = line(a, b), { edge, arm, dot, plate, name } = mark.far[k], right = k === 'knee', x = a[0] + (right ? 18 : -18), base = y + (k === 'back' ? -8 : k === 'hip' ? 21 : 6), wide = this.wide[k];
      edge.setAttribute('d', d); arm.setAttribute('d', d); dot.setAttribute('cx', n(a[0])); dot.setAttribute('cy', n(y)); dot.setAttribute('r', '6');
      plate.setAttribute('x', n((right ? x : x - wide) - 6)); plate.setAttribute('y', n(base - 17)); plate.setAttribute('width', n(wide ? wide + 12 : 0)); plate.setAttribute('height', '24'); plate.setAttribute('rx', '4'); name.setAttribute('x', n(x)); name.setAttribute('y', n(base)); name.setAttribute('text-anchor', right ? 'start' : 'end');
    }
  }
}
const changedAtAll = (a: Stand, b: Stand) => a.thigh !== b.thigh || a.shin !== b.shin || a.stance !== b.stance;
