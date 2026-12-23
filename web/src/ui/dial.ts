// A slider with some weight to it. Underneath it's an ordinary range input, so touch, keys and screen readers all work.
import { PLATES, platesFor } from '../scene/bar';

export interface Dial { el: HTMLElement; set(value: number): void; readonly value: number }
export interface DialSpec {
  name: string; min: number; max: number; step: number; value: number;
  /** The number, and the small word after it. */
  read(v: number): [string, string?];
  /** Runs the slider the other way, for angles where smaller is deeper. */
  flip?: boolean;
  /** Draws the bar's plates along the rail. */
  plates?: boolean;
  on(v: number): void;
}
const calm = matchMedia('(prefers-reduced-motion: reduce)');

export function dial(s: DialSpec): Dial {
  const el = document.createElement('div'), name = document.createElement('span'), rail = document.createElement('span'), fill = document.createElement('i'), knob = document.createElement('b'), input = document.createElement('input'), out = document.createElement('output');
  el.className = 'dial'; rail.className = 'rail'; name.textContent = s.name;
  Object.assign(input, { type: 'range', min: String(s.min), max: String(s.max), step: String(s.step) }); input.setAttribute('aria-label', s.name);
  const stack = document.createElement('span'); stack.className = 'plates';
  rail.append(fill, ...(s.plates ? [stack] : []), knob, input); el.append(name, rail, out); out.setAttribute('aria-hidden', 'true');
  let value = s.value, at = NaN, speed = 0, going = false, before = 0;
  const real = (raw: number) => (s.flip ? s.min + s.max - raw : raw), goal = () => (real(value) - s.min) / (s.max - s.min);
  const place = (k: number) => { rail.style.setProperty('--at', k.toFixed(4)); knob.style.transform = `skewX(${Math.max(-16, Math.min(16, -speed * 5)).toFixed(1)}deg)`; };
  // The knob is pulled by a spring, so it leans into a drag and settles on the notch.
  const run = (now: number) => {
    const dt = Math.min(0.033, (now - before) / 1000 || 0.016); before = now;
    for (let i = 0; i < 3; i++) { speed += ((goal() - at) * 620 - speed * 38) * (dt / 3); at += speed * (dt / 3); }
    if (Math.abs(goal() - at) + Math.abs(speed) * 0.02 < 0.0006) { at = goal(); speed = 0; going = false; } else requestAnimationFrame(run);
    place(at);
  };
  const show = () => {
    const [big, small] = s.read(value); out.textContent = big; out.className = /\d/.test(big) ? '' : 'word'; if (small) { const x = document.createElement('small'); x.textContent = ` ${small}`; out.append(x); }
    input.value = String(real(value)); input.setAttribute('aria-valuetext', small ? `${big} ${small}` : big);
    if (s.plates) stack.replaceChildren(...platesFor(value).reverse().map(i => { const p = document.createElement('span'); p.style.setProperty('--c', PLATES[i].colour); p.style.height = `${Math.round(14 + PLATES[i].r * 124)}px`; return p; }));
    if (Number.isNaN(at) || calm.matches) { at = goal(); speed = 0; place(at); } else if (!going) { going = true; before = performance.now(); requestAnimationFrame(run); }
  };
  // Exact numbers are hard to hit by dragging, so there's a button for one step each way.
  const nudge = (by: number, sign: string, word: string) => { const b = document.createElement('button'); b.type = 'button'; b.className = 'nudge'; b.tabIndex = -1; // the arrow keys on the slider do the same
    b.textContent = sign; b.setAttribute('aria-label', `${word} ${s.name.toLowerCase()}`); b.onclick = () => { const next = real(Math.min(s.max, Math.max(s.min, Number((real(value) + by).toFixed(3))))); if (next === value) return; value = next; show(); s.on(value); }; return b; };
  rail.before(nudge(-s.step, '\u2212', s.flip ? 'Shallower' : 'Less')); rail.after(nudge(s.step, '+', s.flip ? 'Deeper' : 'More'));
  input.addEventListener('input', () => { value = real(Number(input.value)); show(); s.on(value); });
  show();
  return { el, set(v) { value = Math.min(s.max, Math.max(s.min, v)); show(); }, get value() { return value; } };
}
