// The results: a card for every set, and in it a column for every rep, from its lights down to its seconds.
import { EXERCISES } from '../engine/exercises';
import type { FreeSet } from '../engine/freeplay';
import { best, ideal, travel } from '../engine/review';
import type { SetSummary } from '../engine/session';
import { lightsFor, reasons, type LightName, type Lights, type Reason } from '../engine/verdict';
import { Choice, make, type By, type Call } from './pieces';
import { lightName, plural, REASONS } from './words';

/** One rep, ready to be drawn and read. */
export interface Column {
  full: boolean; lights: Partial<Lights>; why: Reason[];
  /** How far it went, where 1 reaches the line. Null when that couldn't be seen. */
  far: number | null;
  down: number | null; up: number | null; /** For movements where nobody knows which half is which. */ both: number | null;
  title: string; text: string; numbers: string; /** All of it in one go, for people who can't see the lights. */ label: string;
}
export interface Card {
  name: string; count: string; note: string; reps: Column[];
  lights: { light: LightName; name: string }[];
  /** What the chart of how far each rep went is called, or null when there's nothing to draw. `downward` when the movement starts by going down. */
  far: string | null; downward: boolean; timed: boolean;
  /** The rep worth looking at, or -1. */
  first: number;
}

const times = (n: number) => (n === 1 ? 'once' : n === 2 ? 'twice' : `${n} times`), low = (t: string) => t[0].toLowerCase() + t.slice(1), sentence = (...parts: string[]) => parts.filter(Boolean).join(' ');

export function cards(sets: SetSummary[]): Card[] {
  return sets.map(s => {
    const ex = EXERCISES[s.exercise], lights = lightsFor(ex).map(light => ({ light, name: lightName(light, ex) })), counted = ex.trust === 'counts', top = ideal(s);
    const made = reasons(ex).map(w => [w, w !== 'drop' && ex.timed ? s.faults[w] ?? 0 : s.list.filter(r => r.why.includes(w)).length] as const).filter(([, n]) => n).sort((a, b) => b[1] - a[1]);
    /** What the camera didn't show, in words. Without the depth nobody can tell the speed either, so that isn't said twice. */
    const unseen = (l: Lights) => lights.filter(x => x.light !== 'control' && l[x.light] === null).map(x => low(x.name)), blind = [...new Set(s.list.flatMap(r => unseen(r.lights)))].filter(n => s.list.filter(r => unseen(r.lights).includes(n)).length > s.list.length / 2);
    const reps = s.list.map((r, i): Column => {
      const far = r.far === null ? null : travel(s, r.far), why = r.why[0], dark = unseen(r.lights);
      const title = `Rep ${i + 1}${why ? `: ${low(REASONS[why][0])}` : counted ? '' : i === top ? ': your best one' : dark.length ? ': nothing wrong that I could see' : ': nothing to fix'}`, text = why ? REASONS[why][1] : dark.length ? `I couldn’t judge your ${dark.join(' and ')} on this one.` : '';
      const pace = [r.down !== null && `${r.down.toFixed(1)} s down`, r.up !== null && `${r.up.toFixed(1)} s up`].filter(Boolean).join(', '), numbers = sentence(pace && `${pace}.`, !r.full && far !== null ? `It got ${Math.round(far * 100)}% of the way.` : '');
      return {
        full: r.full, lights: Object.fromEntries(lights.map(l => [l.light, r.lights[l.light]])), why: r.why, far, down: r.down, up: r.up, both: null, title, text, numbers,
        label: counted ? title : sentence(`${title}${r.full ? '' : ', so it didn’t count'}.`, ...lights.map(l => `${l.name}: ${r.lights[l.light] === null ? 'can’t tell' : r.lights[l.light] ? 'good' : 'not good'}.`), numbers),
      };
    });
    return {
      name: `${s.name}, set ${s.set}`, count: s.timed ? `${s.reps} of ${s.target} s` : `${s.reps} of ${s.target}`, reps, lights,
      note: sentence(s.weight === undefined ? '' : `${s.weight} kg${s.kit === 'pair' ? ' in each hand' : ''}.`, ...(made.length ? made.slice(0, 2).map(([w, n]) => `${REASONS[w][0]} ${times(n)}.`) : [counted ? 'Counted only.' : blind.length ? `I couldn’t judge your ${blind.join(' and ')}.` : 'Nothing to fix.'])),
      far: reps.some(r => r.far !== null) ? (ex.depth ? 'How deep' : 'How far') : null, downward: ex.lowersFirst, timed: reps.some(r => r.down !== null || r.up !== null), first: best(s)?.rep ?? -1,
    };
  });
}

export function freeCards(sets: FreeSet[]): Card[] {
  return sets.map(s => {
    const top = ideal(s) ?? 0, near = (r: number | null) => (r ?? 0) > 0.9, seen = s.reps.filter(r => r.range !== null);
    const reps = s.reps.map((r, i): Column => {
      const title = `Rep ${i + 1}${r.range === null ? '' : i === top ? ': your fullest one' : near(r.range) ? ': as far as your best' : `: ${Math.round(r.range * 100)}% as far as your best`}`, numbers = `${r.seconds.toFixed(1)} s.`;
      return { full: true, lights: {}, why: [], far: r.range, down: null, up: null, both: r.seconds, title, text: '', numbers, label: `${title}. ${numbers}` };
    });
    return {
      name: s.name, count: plural(s.reps.length, 'rep'), reps, lights: [], far: reps.some(r => r.far !== null) ? 'How far' : null, downward: false, timed: true, first: top,
      note: `${seen.length ? `${seen.filter(r => near(r.range)).length} of ${seen.length} went as far as your best. ` : ''}${(s.reps.reduce((n, r) => n + r.seconds, 0) / s.reps.length).toFixed(1)} seconds a rep.`,
    };
  });
}

/** Kilograms moved in every counted rep together. A dumbbell in each hand counts twice. */
export const lifted = (sets: SetSummary[]) => Math.round(sets.reduce((sum, s) => sum + (s.timed || s.weight === undefined ? 0 : s.reps * s.weight * (s.kit === 'pair' ? 2 : 1)), 0));

/* Drawing them */

const lamp = (on: boolean | null | undefined): Call => (on === undefined || on === null ? undefined : on ? 'good' : 'bad');

/** The list of cards. One is open at a time, and in it one rep is chosen. */
export class Results {
  set = -1; rep = -1;
  private list: Card[] = []; private choices: Choice[] = [];
  constructor(private box: HTMLElement, /** Somebody chose a rep. What it gives back is said about that rep as well. */ private onPick: (set: number, rep: number, about: Column) => string | void, /** Makes a video of a set, for those there's a film of. */ private film: { able: (set: number) => boolean; make: (set: number) => void }) {}

  draw(list: Card[]) {
    this.list = list; this.set = this.rep = -1; this.choices = [];
    this.box.replaceChildren(...list.map((c, i) => {
      const marks = make('span', { className: 'marks', ariaHidden: 'true' }, ...c.reps.map(r => { const m = make('i', { call: r.full ? 'good' : 'bad' }); m.toggleAttribute('data-off', r.full && r.why.length > 0); return m; }));
      const head = [make('b', {}, c.name), marks, make('span', { className: 'many' }, c.count), make('small', {}, c.note)], li = make('li', { className: 'card' });
      if (!c.reps.length) { li.append(make('div', { className: 'fold' }, ...head)); return li; }
      const fold = make('button', { type: 'button', className: 'fold', ariaExpanded: 'false' }, ...head); fold.setAttribute('aria-controls', `reps-${i}`); fold.onclick = () => { if (this.set === i) this.close(); else this.open(i, c.first); };
      li.append(make('h3', {}, fold), this.reps(c, i)); return li;
    }));
  }

  /** Opens a card and chooses a rep in it. Its lights come on one after the other. `by` is how somebody asked for it: with the keys, or with a button that's somewhere else. */
  open(set: number, rep = this.list[set]?.first ?? -1, by: By = '') {
    const c = this.list[set], li = this.box.children[set] as HTMLElement | undefined; if (!c || !li || !c.reps.length) return;
    if (set !== this.set) { this.close(); this.set = set; li.querySelector<HTMLElement>('.film')!.hidden = !this.film.able(set); li.dataset.open = ''; li.querySelector('.fold')!.setAttribute('aria-expanded', 'true'); li.querySelector<HTMLElement>('.tally')!.hidden = false; }
    this.rep = Math.min(c.reps.length - 1, Math.max(0, rep));
    this.choices[set].show(this.rep, by); if (by === 'button') li.scrollIntoView({ block: 'nearest' });
    this.more = ''; this.more = this.onPick(set, this.rep, c.reps[this.rep]) ?? ''; this.about(li, c.reps[this.rep], this.more);
  }
  close() {
    const li = this.box.children[this.set] as HTMLElement | undefined; this.set = this.rep = -1; if (!li) return;
    delete li.dataset.open; li.querySelector('.fold')!.setAttribute('aria-expanded', 'false'); li.querySelector<HTMLElement>('.tally')!.hidden = true;
  }

  private more = '';
  private about(li: HTMLElement, r: Column, more = '') {
    li.querySelector('.about')!.replaceChildren(make('b', { className: r.why.length ? 'off' : '' }, r.title), ...(r.text ? [make('span', {}, r.text)] : []), ...(r.numbers ? [make('span', { className: 'nums' }, r.numbers)] : []), ...(more ? [make('span', {}, more)] : []));
  }

  private reps(c: Card, i: number): HTMLElement {
    const top = Math.max(1.25, ...c.reps.map(r => r.far ?? 0)), long = Math.max(1.5, ...c.reps.flatMap(r => [r.down ?? 0, r.up ?? 0, r.both ?? 0])), split = c.reps.some(r => r.both === null);
    const box = make('div', { className: 'tally', id: `reps-${i}`, hidden: true, css: { '--aim': 1 / top, '--wait': `${Math.min(55, 600 / c.reps.length)}ms` } }); box.toggleAttribute('data-down', c.downward);
    const names = make('div', { className: 'names', ariaHidden: 'true' }, make('span'), ...c.lights.map(l => make('span', {}, l.name)), ...(c.far ? [make('span', { className: 'deep' }, make('i', {}, c.far), make('em', {}, c.lights.length ? 'Target' : 'Your best'))] : []), ...(c.timed ? [make('span', { className: 'pace' }, ...(split ? [make('i', {}, 'Seconds up'), make('i', {}, 'Seconds down')] : [make('i', {}, 'Seconds')]))] : []));
    const cols = c.reps.map((r, n) => {
      const b = make('button', { type: 'button', className: 'col', ariaLabel: r.label, css: { '--i': String(n) } }, make('span', {}, String(n + 1)), ...c.lights.map(l => make('i', { className: 'bulb', call: lamp(r.lights[l.light]) })));
      if (c.far) b.append(make('span', { className: 'deep' }, ...(r.far === null ? [] : [make('i', { call: r.full ? 'good' : 'bad', css: { '--far': r.far / top } })])));
      if (c.timed) b.append(make('span', { className: 'pace' }, ...(split ? [make('i', { css: { '--s': (r.up ?? 0) / long } }), make('i', { call: r.why.includes('drop') ? 'bad' : undefined, css: { '--s': (r.down ?? 0) / long } })] : [make('i', { css: { '--s': (r.both ?? 0) / long } })])));
      return b;
    }), choice = this.choices[i] = new Choice(make('div', { className: 'cols' }, ...cols), cols, `Reps of ${c.name}`, (n, by) => this.open(i, n, by), n => this.about(this.box.children[i] as HTMLElement, c.reps[n]));
    const dark = c.reps.some(r => c.lights.some(l => r.lights[l.light] === null)); box.append(names, choice.box, make('p', { className: 'about' }), make('button', { type: 'button', className: 'plain film', onclick: () => this.film.make(i) }, 'Make a video of this set')); if (dark) box.append(make('p', { className: 'dark' }, 'A dark light means the camera couldn’t tell.'));
    return box;
  }
}
