// The home page. Its words follow the scroll through one rep, and its buttons work from the first moment. The 3D stage joins in once it has loaded,
// and the page does without it where there's no 3D.
import type { Levels } from '../scene/show';
import { drop, gatherIn, plates, punch, type Put } from './enter';
import { BANDS, bandAt, beat, clear, gather, type Beat } from './rep';

declare global { interface Window { /** When the page keeps still: small screens and less motion. Set in index.html, before the first paint. */ GATES: string[]; /** Whether the arena in the picture is still dark, because the opening is about to play, and what puts the lights on without it. Set in index.html too. */ ARENA: { dark: boolean; light(): void } } }

const root = document.documentElement, body = document.body;
const $ = <T extends Element = HTMLElement>(id: string) => document.getElementById(id) as unknown as T, all = (q: string, from: ParentNode = document) => [...from.querySelectorAll<HTMLElement>(q)];
const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x)), calm = matchMedia('(prefers-reduced-motion: reduce)');
/** A note this tab keeps until it's closed. Some private windows keep none, and then there's just no note. */
function tab(name: string, value?: string): string | null { try { if (value === undefined) return sessionStorage.getItem(name); sessionStorage.setItem(name, value); } catch { /* private window */ } return null; }
/** Where hip and knee are while there's no athlete to measure, as shares of the screen's height. */
const USUAL: Levels = { hip: 0.54, knee: 0.66, left: 0.26 };
/** Room for the athlete and the squat lab's sliders side by side. */
const ROOMY = matchMedia('(min-width: 1080px) and (min-height: 600px)');
/** The curve of the rep under the words, in its own units. */
const WAY = { wide: 132, tall: 34 };

type Way = (i: number, n: number, k: number) => Put;
interface Part { el: HTMLElement; letters: HTMLElement[]; way: Way | null }

/** Splits each line into letters that can move on their own, and leaves the whole sentence for screen readers. The letters keep the gaps the font gives each pair. */
function split(h: HTMLElement): HTMLElement[] {
  const lines = all('.line', h), size = parseFloat(getComputedStyle(h).fontSize), range = document.createRange(), full = lines.map(l => l.textContent).join(' '), out: HTMLElement[] = [];
  for (const line of lines) {
    const text = line.firstChild as Text, words = text.data, was = [...words].map((_, i) => { range.setStart(text, i); range.setEnd(text, i + 1); return range.getBoundingClientRect().left; });
    const letters = [...words].map(c => { if (c === ' ') return document.createTextNode(' '); const s = document.createElement('span'); s.textContent = c; out.push(s); return s; }); line.replaceChildren(...letters);
    let off = 0; const is = letters.map(l => (l instanceof HTMLElement ? l.getBoundingClientRect().left : NaN));
    letters.forEach((l, i) => { if (!(l instanceof HTMLElement)) return; const want = was[i] - is[i]; if (Math.abs(want - off) > 0.05) l.style.marginLeft = `${((want - off) / size).toFixed(4)}em`; off = want; });
    line.ariaHidden = 'true';
  }
  h.prepend(Object.assign(document.createElement('span'), { className: 'unseen', textContent: full })); return out;
}

class Home {
  /** How far the rep has gone, from 0 to 1. It follows the scroll a moment later, so a flick of the wheel never makes it jump. That's the only delay there is: the athlete and the view go right along. */
  at = 0;
  readonly bands = BANDS;
  /** Whether the words follow the scroll. If not, they stand still beside pictures. */
  scrolls = root.dataset.scrolls !== undefined;
  /** What the stage has to show: the rep, the squat lab below it, the empty platform at the end of the page, or nothing at all. */
  scene: 'rep' | 'lab' | 'last' | null = 'rep';
  /** Whether the athlete on the stage does the lab's squat, or a drawing does. How far the page has moved on from the rep to the lab, from 0 to 1, and how clear the lines on top of the athlete are. */
  live = false; into = 0; lines = 0;
  private rep = $('rep'); private pin = this.rep.querySelector<HTMLElement>('.pin')!; private last = $('last'); private lab = $('whatif'); private labTop = 0; private labEnd = 0;
  private top = 0; private long = 1; private tall = 1; private end = 0; private lastTop = 0; private baseline = [0, 0]; private under = [0, 0]; private between = 0;
  private parts: Part[] = all('.beat').map(el => ({ el, letters: [], way: null })); private ready = false;
  private grounds: { from: number; to: number; name: string }[] = [];
  private was = new Map<string, number>(); private drawn = ''; private fresh = true; private id = 0; private driven = false; private still = true; private y = 0;
  private go: ((to: string, from: HTMLElement) => void) | null = null; private waiting: HTMLElement | null = null;

  start() {
    history.scrollRestoration = 'manual';
    for (const q of window.GATES) matchMedia(q).addEventListener('change', () => this.choose());
    this.curve(); this.measure(); this.settle(); this.lights(); this.lineup();
    addEventListener('resize', () => { this.measure(); this.wake(); }); addEventListener('scroll', () => { this.over(); this.wake(); }, { passive: true }); new ResizeObserver(() => this.measure()).observe(this.rep.parentElement!);
    void document.fonts.ready.then(() => { this.letters(); this.measure(); this.fresh = true; this.wake(); });
    document.addEventListener('click', e => this.press(e)); document.addEventListener('focusin', e => this.bring(e.target as HTMLElement));
    // Reloading, or coming back from another site, leaves you where you were. The tab remembers the place itself, because by the time a page closes it's too late to add it to the history.
    const kept = Number(tab('place')), way = (performance.getEntriesByType('navigation')[0] as PerformanceNavigationTiming | undefined)?.type, was = history.state as { s?: string } | null; tab('place', '');
    if (kept && way !== 'navigate' && (was?.s ?? 'hello') === 'hello') { history.replaceState({ s: 'hello', from: null, y: kept }, ''); scrollTo({ top: kept, behavior: 'instant' }); }
    addEventListener('pagehide', () => { if (body.dataset.view === 'hello') tab('place', String(scrollY)); });
    this.wake();
  }

  /* The rep */

  /** Moves the page on by one frame. The stage calls this once it's there; until then the page does it by itself. */
  frame(dt: number): Beat {
    const goal = this.scrolls ? clamp((scrollY - this.top) / this.long) : 0, y = scrollY;
    const on = this.scrolls ? clamp((y - this.end + this.tall) / this.tall) : 0, near = (is: number, to: number) => { const v = is + (to - is) * (1 - Math.exp(-dt / 0.045)); return this.fresh || Math.abs(to - v) < 2e-4 ? to : v; };
    this.at = near(this.at, goal); this.into = near(this.into, on); this.fresh = false; this.y = y; this.still = this.at === goal && this.into === on;
    this.scene = y < this.end - (this.live ? this.tall : 0) ? 'rep' : this.live && y < this.labEnd ? 'lab' : y + this.tall > this.lastTop ? 'last' : null;
    // The lab's lines are drawn once the athlete is nearly there, and go when the page moves on.
    this.lines = this.live ? clamp((this.into - 0.8) / 0.19) * (1 - clamp((y - this.labEnd + this.tall) / (0.3 * this.tall))) : 0; if (this.changed('lines', this.lines)) this.lab.style.setProperty('--lines', this.lines.toFixed(3));
    const b = beat(this.at), key = `${this.at} ${this.into}`; if (key !== this.drawn) { this.drawn = key; if (this.scrolls) this.words(b); } return b;
  }
  /** Whether the page moves the athlete right now. */
  get moves() { return this.scrolls && (this.scene === 'rep' || this.scene === 'lab') && (!this.still || scrollY !== this.y); }
  /** Puts the two lines and the words that ride on them where the athlete's hip and knee are. */
  after(levels: Levels | null, b = beat(this.at)) {
    if (!this.scrolls || (this.at < 0.3 || this.at > 0.67) && this.was.get('levels') === 0) return; // nothing rides on them anywhere else
    const l = levels ?? USUAL, hip = l.hip * this.tall, knee = l.knee * this.tall, box = this.pin.querySelector<HTMLElement>('.levels')!, low = this.at > 0.57 || l.left < 0.02;
    if (this.changed('levels', b.levels)) { box.style.opacity = b.levels.toFixed(3); box.style.setProperty('--out', b.levels.toFixed(3)); }
    if (this.changed('tone', low ? 1 : 0)) box.dataset.tone = low ? 'blue' : 'red';
    if (this.changed('hip', hip, 0.2)) $('hip').style.transform = `translateY(${hip.toFixed(1)}px)`; if (this.changed('knee', knee, 0.2)) $('knee').style.transform = `translateY(${knee.toFixed(1)}px)`;
    if (this.changed('left', Math.max(0, Math.round(l.left * 100)), 0.5)) $('left').textContent = `${Math.max(0, Math.round(l.left * 100))} cm`;
    [2, 3].forEach((n, i) => {
      const el = this.parts[n].el, on = Math.min(hip, knee) - this.baseline[i]; if (this.changed(`ride${n}`, on, 0.2)) el.querySelector<HTMLElement>('.ride')!.style.transform = `translateY(${on.toFixed(1)}px)`; // on the higher line, so the other never cuts through the letters
      if (this.changed(`under${n}`, Math.max(hip, knee) - this.under[i], 0.2)) el.querySelector<HTMLElement>('.under')!.style.transform = `translateY(${(Math.max(hip, knee) - this.under[i]).toFixed(1)}px)`;
    });
    if (this.changed('gap', (hip + knee) / 2 - this.between, 0.2)) this.parts[2].el.querySelector<HTMLElement>('.to-go')!.style.transform = `translateY(${((hip + knee) / 2 - this.between).toFixed(1)}px)`;
  }
  /** Touches the page only when something moved enough to see. */
  private changed(key: string, v: number, by = 0.008): boolean { const w = this.was.get(key); if (w !== undefined && (w === v || Math.abs(w - v) < by && v !== 0 && v !== 1)) return false; this.was.set(key, v); return true; }
  private words(b: Beat) {
    const p = this.at, stay = 1 - clamp(this.into / 0.35); if (this.changed('stay', stay)) this.pin.style.setProperty('--stay', stay.toFixed(3)); // when the page moves on, everything makes room before it reaches the logo
    this.parts.forEach(({ el, letters, way }, i) => {
      const c = clear(p, i) * (i === 5 ? stay : 1); if (this.changed(`beat${i}`, c)) { el.style.opacity = c.toFixed(3); el.toggleAttribute('data-on', c > 0.5); }
      if (!c && this.was.get(`in${i}`) !== undefined) return;
      const k = i ? gather(p, i) : 1; if (!this.changed(`in${i}`, k)) return;
      if (way) letters.forEach((l, j) => { const { x, y, size, clear } = way(j, letters.length, k); l.style.transform = x || y || size !== 1 ? `translate(${x.toFixed(3)}em, ${y.toFixed(3)}em) scale(${size.toFixed(3)})` : ''; l.style.opacity = clear < 1 ? clear.toFixed(3) : ''; });
      else el.style.setProperty('--k', k.toFixed(3));
    });
    if (this.changed('count', b.count)) $('reps').textContent = String(b.count);
    const hit = b.count ? punch((p - 0.72) / 0.035) : 1; if (this.changed('hit', hit, 0.004)) $('reps').style.transform = `scale(${hit.toFixed(3)})`;
    if (this.changed('lit', b.lights)) this.parts[5].el.dataset.lit = String(b.lights);
    // Where you are in the rep.
    const now = $<SVGCircleElement>('now'), tone = b.red > 0.5 ? 'red' : b.blue > 0.5 ? 'blue' : '';
    now.style.transform = `translate(${(p * WAY.wide).toFixed(1)}px, ${(b.k * WAY.tall).toFixed(1)}px)`; if (now.dataset.tone !== tone) now.dataset.tone = tone; $('gone').style.clipPath = `inset(-6px ${((1 - p) * WAY.wide).toFixed(1)}px -6px -6px)`;
    if (this.changed('cue', clear(p, 0))) $('cue').style.opacity = clear(p, 0).toFixed(3);
    if (!this.driven) this.after(null, b);
  }
  private curve() { const d = Array.from({ length: 133 }, (_, i) => `${i ? 'L' : 'M'}${i} ${(beat(i / 132).k * WAY.tall).toFixed(2)}`).join(''); $('way').setAttribute('d', d); $('gone').setAttribute('d', d); }

  /** Remembers where everything is, so scrolling never has to ask. */
  private measure() {
    if (body.dataset.view !== 'hello') return;
    const live = this.scrolls && this.driven && ROOMY.matches; if (live !== this.live) { this.live = live; root.toggleAttribute('data-lab', live); if (live) delete this.lab.dataset.ground; else this.lab.dataset.ground = 'dark'; }
    const y = scrollY; this.grounds = all('[data-ground]').map(e => { const r = e.getBoundingClientRect(); return { from: r.top + y, to: r.bottom + y, name: e.dataset.ground! }; });
    for (const h of [...(this.scrolls ? [] : [$('title')]), $('last-title')]) this.grounds.push({ from: h.getBoundingClientRect().top + y - 34, to: h.closest('section')!.getBoundingClientRect().bottom + y, name: 'dark' }); // words that pass under the header
    this.over(); this.tall = innerHeight; this.top = this.rep.offsetTop; this.long = Math.max(1, this.rep.offsetHeight - innerHeight);
    this.end = this.scrolls ? this.top + this.rep.offsetHeight : this.parts[0].el.getBoundingClientRect().bottom + y; this.lastTop = this.last.offsetTop; this.labTop = this.lab.offsetTop; this.labEnd = this.labTop + this.lab.offsetHeight;
    if (!this.scrolls) return;
    // Where the words of the third and fourth beat would stand without being moved.
    const from = this.pin.getBoundingClientRect().top, still = (el: HTMLElement) => { const was = el.style.transform; el.style.transform = 'none'; const r = el.getBoundingClientRect(); el.style.transform = was; return { top: r.top - from, bottom: r.bottom - from, mid: (r.top + r.bottom) / 2 - from }; };
    [2, 3].forEach((n, i) => { const { el } = this.parts[n], ride = el.querySelector<HTMLElement>('.ride')!, was = ride.style.transform; ride.style.transform = 'none'; this.baseline[i] = ride.querySelector('.base')!.getBoundingClientRect().bottom - from; ride.style.transform = was; this.under[i] = still(el.querySelector('.under')!).top - 22; });
    this.between = still(this.parts[2].el.querySelector('.to-go')!).mid; for (const k of [...this.was.keys()]) if (/^(ride|under|hip|knee|gap)/.test(k)) this.was.delete(k);
    this.drawn = ''; this.after(null);
  }
  /** Splits the headlines, once the letters are there and only where they'll move. */
  private letters() {
    if (this.ready || !this.scrolls || !document.fonts.check('900 40px "Anybody Variable"')) return; this.ready = true;
    const ways: Record<string, Way> = { gather: gatherIn, drop, plates };
    for (const p of this.parts) { const h = p.el.querySelector<HTMLElement>('[data-enter]'), way = h && ways[h.dataset.enter!]; if (h && way) { p.letters = split(h); p.way = way; } } this.was.clear(); this.drawn = '';
  }

  /* Still or moving */

  /** Picks the version that fits this screen, and stays at the same beat. */
  private choose(flat = body.dataset.flat !== undefined) {
    const to = !flat && !window.GATES.some(q => matchMedia(q).matches); if (to === this.scrolls) { this.measure(); return; }
    const i = this.scrolls ? bandAt(this.at) : Math.max(0, this.parts.findIndex(p => p.el.getBoundingClientRect().bottom > innerHeight / 2)), inside = scrollY < this.end;
    this.scrolls = to; if (to) root.dataset.scrolls = ''; else delete root.dataset.scrolls;
    if (!to) this.pin.style.removeProperty('--stay'); if (!to) for (const { el, letters } of this.parts) { el.style.opacity = ''; el.style.removeProperty('--k'); for (const l of letters) l.style.transform = l.style.opacity = ''; for (const x of all('.ride, .under, .to-go', el)) x.style.transform = ''; }
    this.was.clear(); this.letters(); this.measure(); this.fresh = true; if (inside && body.dataset.view === 'hello') this.show(i); this.wake();
  }
  /** Scrolls to the middle of a beat. */
  private show(i: number) { const [a, b] = BANDS[i]; scrollTo({ top: this.scrolls ? this.top + (i ? (a + b) / 2 : 0) * this.long : i ? this.parts[i].el.getBoundingClientRect().top + scrollY : 0, behavior: 'instant' }); }
  /** Without 3D there's nothing that could follow the scroll. */
  flat() { this.driven = false; this.choose(true); this.measure(); this.wake(); }
  /** Whatever has the keyboard's attention has to be on screen. */
  private bring(el: HTMLElement) { if (!this.scrolls) return; const i = this.parts.findIndex(p => p.el.contains(el)); if (i >= 0 && clear(this.at, i) < 0.5) this.show(i); else if (this.live && this.lab.contains(el) && (scrollY < this.labTop || scrollY > this.labEnd - this.tall)) scrollTo({ top: this.labTop + 0.2 * (this.labEnd - this.labTop - this.tall), behavior: 'instant' }); }

  /* Buttons */

  private press(e: MouseEvent) {
    const from = (e.target as Element).closest?.<HTMLElement>('[data-go], .skip, .brand'); if (!from || e.metaKey || e.ctrlKey) return;
    if (from.matches('.skip')) { e.preventDefault(); $('main').focus(); return; }
    if (from.matches('.brand')) { e.preventDefault(); if (body.dataset.view !== 'hello') this.go?.('top', from); else { scrollTo({ top: 0, behavior: calm.matches ? 'instant' : 'smooth' }); $('title').focus({ preventScroll: true }); } return; }
    if (this.go) return this.go(from.dataset.go!, from);
    this.waiting?.removeAttribute('aria-busy'); this.waiting = from; from.setAttribute('aria-busy', 'true'); // the app is on its way
  }
  /** The app has loaded, and says where the buttons lead. */
  attach(go: (to: string, from: HTMLElement) => void) { this.go = go; const b = this.waiting; this.waiting = null; if (b) { b.removeAttribute('aria-busy'); queueMicrotask(() => go(b.dataset.go!, b)); } }
  /** The stage is up. From now on it calls `frame` itself. */
  drive() { this.driven = true; this.was.delete('levels'); this.measure(); }
  /** The page is back on screen, `y` pixels down. */
  arrive(y: number) { this.settle(); this.measure(); scrollTo({ top: y, behavior: 'instant' }); this.fresh = true; this.wake(); }
  /** What only somebody who has been here before gets to see. */
  private settle() {
    try { const past = JSON.parse(localStorage.getItem('fitform.past') ?? '[]') as { plan?: unknown[] }[]; $('to-past').hidden = !past.length; $('repeat').hidden = !past.some(w => w.plan?.length); $('who').textContent = localStorage.getItem('athlete') === 'woman' ? 'she' : 'he'; } catch { /* a private window, or something that isn't ours */ }
  }

  /* On its own, before the stage is there */

  private wake() { if (this.driven || this.id) return; let was = performance.now(); const next = (now: number) => { this.id = 0; if (this.driven || body.dataset.view !== 'hello') return; this.frame(Math.min(0.1, (now - was) / 1000)); was = now; if (!this.still) this.id = requestAnimationFrame(next); }; this.id = requestAnimationFrame(next); }

  /* Further down */

  /** The header takes the colours of whatever is under it. */
  private over() { const y = scrollY + 40, to = this.grounds.find(g => g.from <= y && g.to > y)?.name ?? 'stage'; if (body.dataset.over !== to) body.dataset.over = to; }
  /** One light for each test video. */
  private lights() {
    for (const tr of all('.scores [data-of]')) { const n = (k: string) => Number(tr.dataset[k]), cell = tr.querySelector('.lights')!; cell.append(...Array.from({ length: n('of') }, (_, i) => { const l = document.createElement('i'); l.dataset.is = i < n('exact') ? 'exact' : i < n('exact') + n('near') ? 'near' : 'wrong'; l.style.setProperty('--i', String(i)); return l; })); }
    const seen = new IntersectionObserver(l => { for (const e of l) if (e.isIntersecting) { e.target.classList.add('in'); seen.unobserve(e.target); } }, { threshold: 0.3 }); for (const el of all('.board')) seen.observe(el);
  }
  /** The exercises. The one you point at does a rep; otherwise they take turns. */
  private lineup() {
    const box = $('lineup'), says = $('watches'), usual = says.textContent!, moves = all('.move', box); let near = false, held: HTMLElement | null = null, i = 0;
    const hold = (b: HTMLElement | null) => { if (held === b) return; held?.removeAttribute('data-end'); held = b; for (const m of moves) if (m !== b) m.removeAttribute('data-end'); b?.setAttribute('data-end', ''); says.textContent = b ? b.querySelector('.sees')!.textContent : usual; };
    for (const b of moves) { b.addEventListener('pointerenter', e => { if (e.pointerType === 'mouse') hold(b); }); b.addEventListener('pointerleave', () => hold(null)); b.addEventListener('focus', () => { if (b.matches(':focus-visible')) hold(b); }); b.addEventListener('blur', () => hold(null)); }
    new IntersectionObserver(([e]) => { near = e.isIntersecting; }, { threshold: 0.2 }).observe(box);
    setInterval(() => { if (!near || held || calm.matches || document.hidden || body.dataset.view !== 'hello') return; const b = moves[(i = (i + 5) % moves.length)]; b.setAttribute('data-end', ''); setTimeout(() => { if (held !== b) b.removeAttribute('data-end'); }, 1300); }, 4000);
  }
}
export const home = new Home();
