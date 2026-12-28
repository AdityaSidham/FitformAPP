// Past workouts: a calendar, what you did on each day, and how every exercise is going.
import { when, type Past, type Workout } from './past';
import { Choice, make } from './pieces';
import { lifts, month, streak, totals, type Day, type Lift } from './progress';
import { and, held, LANG, plural } from './words';

const dayOf = (at: number) => { const d = new Date(at); return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime(); }, monthOf = (at: number) => { const d = new Date(at); return new Date(d.getFullYear(), d.getMonth(), 1); };
const date = (at: number, now = at, month: 'long' | 'short' = 'long') => new Date(at).toLocaleDateString(LANG, { day: 'numeric', month, ...(new Date(at).getFullYear() !== new Date(now).getFullYear() && { year: 'numeric' }) });
const amount = (l: Lift, value: number, hands: string) => (l.measure === 'kg' ? `${value} kg${l.kit === 'pair' ? hands : ''}` : l.measure === 'seconds' ? held(value) : plural(value, 'rep'));

/** The reps of a few sets: 8, 7 and 6, or 3 sets of 8. */
const alike = (n: number[]) => n.length > 1 && n.every(x => x === n[0]), reps = (n: number[]) => (alike(n) ? `${n.length} sets of ${n[0]}` : `${and(n)} rep${n.length === 1 && n[0] === 1 ? '' : 's'}`), holds = (n: number[]) => (alike(n) ? `${n.length} times ${held(n[0])}` : and(n.map(held)));

/** One day of an exercise, ready to be drawn and read. */
export interface Point { /** Between the lowest at 0 and the best at 1. */ y: number; /** Share of reps with nothing to fix, or null when nobody judged them. */ clean: number | null; head: string; title: string; text: string; numbers: string; label: string }
export interface LiftCard { lift: Lift; name: string; count: string; note: string; /** What the top and the bottom of the chart are. */ high: string; low: string | null; points: Point[] }
export function liftCards(list: Workout[], now = Date.now()): LiftCard[] {
  return lifts(list).map(l => {
    const { best } = l, least = Math.min(...l.days.map(d => d.value)), sets = (d: Day) => d.sets.filter(s => s.reps);
    const text = (d: Day) => { const s = sets(d), n = s.map(x => x.reps); return l.measure === 'seconds' ? (alike(n) ? `${holds(n)}.` : `Held for ${holds(n)}.`) : l.measure === 'reps' ? (n.length === 1 ? 'One set.' : alike(n) ? `${reps(n)}.` : `Sets of ${and(n)}.`) : s.every(x => x.kg === s[0].kg) ? `${reps(n)}.` : `${and(s.map(x => `${x.kg} kg for ${x.reps}`))}.`; };
    return {
      lift: l, name: l.name, count: amount(l, best.value, ' each'), note: `Best on ${date(best.at, now)}${l.measure === 'kg' ? `, for ${plural(best.reps, 'rep')}` : ''}.`, high: amount(l, best.value, ''), low: least === best.value ? null : amount(l, least, ''),
      points: l.days.map((d, i) => {
        const title = `${date(d.at, now)}: ${amount(l, d.value, ' in each hand')}${d === best ? ', your best' : ''}`, what = text(d), numbers = d.clean ? `${d.clean[0]} of ${d.clean[1]} with nothing to fix.` : '';
        return { y: least === best.value ? 1 : (d.value - least) / (best.value - least), clean: d.clean && d.clean[0] / d.clean[1], head: i && +monthOf(l.days[i - 1].at) === +monthOf(d.at) ? String(new Date(d.at).getDate()) : date(d.at, d.at, 'short'), title, text: what, numbers, label: [`${title}.`, what, numbers].filter(Boolean).join(' ') };
      }),
    };
  });
}

/** A month in two sentences. `weeks` is how many in a row had a workout. */
export function sumUp(list: Workout[], month: Date, weeks: number): [title: string, text: string] {
  const { workouts, reps, kg } = totals(list), did = [reps && plural(reps, 'rep'), kg && `${kg.toLocaleString('en')} kg lifted`].filter(Boolean) as string[];
  return [`${workouts ? plural(workouts, 'workout') : 'No workouts'} in ${month.toLocaleDateString(LANG, { month: 'long' })}.`, [did.length && `${and(did)}.`, weeks > 1 && `That’s ${weeks} weeks in a row.`].filter(Boolean).join(' ')];
}

/** What was done of one exercise in one workout. */
export interface Line { name: string; weight: string; count: string; /** A letter for every rep, as they're kept. */ marks: string }
export function entry(w: Workout): Line[] {
  const groups: { name: string; at: number[] }[] = [], weight = (i: number) => { const s = w.sets?.[i]; return s?.kg === undefined ? '' : `${s.kg} kg${s.kit === 'pair' ? ' each' : ''}`; };
  w.rows.forEach((r, i) => { const name = r.name.replace(/, set \d+$/, ''), g = groups.at(-1); if (g && g.name === name && weight(g.at[0]) === weight(i)) g.at.push(i); else groups.push({ name, at: [i] }); });
  return groups.map(({ name, at }) => {
    const sets = w.sets && at.map(i => w.sets![i]), n = sets?.map(s => s.reps) ?? [];
    return { name, weight: weight(at[0]), count: !sets ? and(at.map(i => w.rows[i].count)) : sets[0].timed ? holds(n) : reps(n), marks: sets?.map(s => s.marks ?? '').join('') ?? '' };
  });
}

/** The names of the days, from the one a week starts on. */
export const weekdays = (first: number, lang = LANG) => Array.from({ length: 7 }, (_, i) => { const d = new Date(2024, 0, ((first + i - 1) % 7) + 1); /* January 2024 began on a Monday */ return { long: d.toLocaleDateString(lang, { weekday: 'long' }), short: d.toLocaleDateString(lang, { weekday: 'narrow' }) }; });
/** The day a week starts on where you live, from 1 for Monday to 7 for Sunday. */
const firstDay = (): number => { try { const l = new Intl.Locale(LANG) as Intl.Locale & { getWeekInfo?: () => { firstDay: number }; weekInfo?: { firstDay: number } }; return l.getWeekInfo?.().firstDay ?? l.weekInfo?.firstDay ?? 1; } catch { return 1; } };

/* Drawing it */

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T, line = (points: [number, number][], box: string, className: string) => {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'), p = document.createElementNS(svg.namespaceURI, 'polyline') as SVGPolylineElement; svg.setAttribute('viewBox', box); svg.setAttribute('preserveAspectRatio', 'none'); svg.setAttribute('class', className); svg.setAttribute('aria-hidden', 'true');
  p.setAttribute('points', points.map(([x, y]) => `${x.toFixed(3)},${y.toFixed(3)}`).join(' ')); svg.append(p); return svg;
};

export class History {
  private month = monthOf(Date.now()); private day: number | null = null; private lift = -1; private cards: LiftCard[] = []; private choices: Choice[] = [];
  constructor(private past: Past, private on: { repeat(w: Workout): void; remove(w: Workout): void; /** Somebody opened an exercise. */ look(l: Lift): void }) {
    $('month-back').onclick = () => this.turn(-1); $('month-next').onclick = () => this.turn(1);
  }

  /** Starts with the newest workout. With `keep` it stays on the day you were looking at, as long as there's something left on it. */
  draw(keep = false) {
    const { list } = this.past, none = !list.length, was = keep ? this.cards[this.lift]?.name : undefined;
    for (const id of ['month', 'bests-title', 'bests', 'only-here', 'copy', 'wipe']) $(id).hidden = none; $('none').hidden = !none; if (none) { $('day').replaceChildren(); return; }
    if (!keep) { this.month = monthOf(list[0].at); this.day = dayOf(list[0].at); }
    this.calendar(); this.cards = liftCards(list); $('bests-title').hidden = !this.cards.length; this.bests(); const at = this.cards.findIndex(c => c.name === was); this.open(at < 0 ? 0 : at);
  }

  private turn(by: number) { if ($(by < 0 ? 'month-back' : 'month-next').ariaDisabled === 'true') return; this.month = new Date(this.month.getFullYear(), this.month.getMonth() + by, 1); this.day = null; this.calendar(); }

  private calendar() {
    const { list } = this.past, y = this.month.getFullYear(), m = this.month.getMonth(), here = list.filter(w => +monthOf(w.at) === +this.month), today = dayOf(Date.now()), first = firstDay();
    if (this.day === null || !here.some(w => dayOf(w.at) === this.day)) this.day = here.length ? dayOf(here[0].at) : null;
    $('month-name').textContent = this.month.toLocaleDateString(LANG, { month: 'long', year: 'numeric' });
    $('month-back').ariaDisabled = String(+this.month <= +monthOf(list.at(-1)!.at)); $('month-next').ariaDisabled = String(+this.month >= +monthOf(Math.max(Date.now(), list[0].at)));
    [$('month-sum').textContent, $('month-more').textContent] = sumUp(here, this.month, +this.month === +monthOf(list[0].at) ? streak(list, Date.now(), first) : 0);
    $('days').replaceChildren(
      make('thead', {}, make('tr', {}, ...weekdays(first).map(d => make('th', { scope: 'col' }, make('abbr', { title: d.long }, d.short))))),
      make('tbody', {}, ...month(y, m, first).map(week => make('tr', {}, ...week.map(d => {
        if (!d) return make('td'); const at = +d, n = here.filter(w => dayOf(w.at) === at).length, text = String(d.getDate()), cell = make('td'); if (at === today) cell.setAttribute('aria-current', 'date'); if (!n) { cell.append(make('span', {}, text)); return cell; }
        const b = make('button', { type: 'button', ariaPressed: String(at === this.day), ariaLabel: `${d.toLocaleDateString(LANG, { weekday: 'long', day: 'numeric', month: 'long' })}, ${plural(n, 'workout')}` }, text);
        b.onclick = () => { this.day = at; for (const x of $('days').querySelectorAll('button')) x.ariaPressed = String(x === b); this.show(here); }; cell.append(b); return cell;
      })))),
    );
    this.show(here);
  }

  /** What you did on the chosen day. */
  private show(here: Workout[]) {
    $('day').replaceChildren(...here.filter(w => dayOf(w.at) === this.day).map(w => {
      const day = when(w.at), act = (text: string, f: () => void) => { const b = make('button', { type: 'button', className: 'plain', ariaLabel: `${text} workout from ${day}` }, text); b.onclick = f; return b; };
      return make('li', {}, make('h3', {}, day), make('ul', {}, ...entry(w).map(l => make('li', {}, make('b', {}, l.name), make('span', {}, [l.weight, l.count].filter(Boolean).join(', ')), make('span', { className: 'marks', ariaHidden: 'true' }, ...[...l.marks].map(c => { const i = make('i', { call: c === 'x' ? 'bad' : 'good' }); i.toggleAttribute('data-off', c === 'm'); return i; }))))),
        make('div', {}, ...(w.plan ? [act('Repeat', () => this.on.repeat(w))] : []), act('Delete', () => this.on.remove(w))));
    }));
  }

  private bests() {
    this.lift = -1; this.choices = [];
    $('bests').replaceChildren(...this.cards.map((c, i) => {
      const fold = make('button', { type: 'button', className: 'fold', ariaExpanded: 'false' }, make('b', {}, c.name), make('span', { className: 'trend' }, ...(c.points.length > 1 ? [line(c.points.slice(-20).map((p, x, all) => [x / (all.length - 1), 1 - p.y]), '0 0 1 1', 'spark')] : [])), make('span', { className: 'many' }, c.count), make('small', {}, c.note));
      fold.setAttribute('aria-controls', `lift-${i}`); fold.onclick = () => this.open(this.lift === i ? -1 : i); return make('li', { className: 'card' }, make('h4', {}, fold), this.course(c, i));
    }));
  }

  /** How one exercise went, a column for every day you did it. */
  private course(c: LiftCard, i: number): HTMLElement {
    const judged = c.points.some(p => p.clean !== null), names = make('div', { className: 'names', ariaHidden: 'true' }, make('span'), make('span', { className: 'path' }, make('i', {}, c.high), ...(c.low ? [make('i', {}, c.low)] : [])), ...(judged ? [make('span', { className: 'share' }, 'Nothing to fix')] : [])), about = make('p', { className: 'about' });
    const cols = c.points.map((p, n) => {
      const before = c.points[n - 1], b = make('button', { type: 'button', className: 'col', ariaLabel: p.label, css: { '--y': p.y } }, make('span', {}, p.head), make('span', { className: 'path' }, ...(before ? [line([[0, 1 - before.y], [1, 1 - p.y]], '0 0 1 1', 'leg')] : []), make('i')), ...(judged ? [make('span', { className: 'share' }, ...(p.clean === null ? [] : [make('i', { css: { '--s': p.clean } })]))] : []));
      b.toggleAttribute('data-best', c.lift.days[n] === c.lift.best); return b;
    });
    const say = (n: number) => { const p = c.points[n]; about.replaceChildren(make('b', {}, p.title), make('span', {}, p.text), ...(p.numbers ? [make('span', { className: 'nums' }, p.numbers)] : [])); }, choice = this.choices[i] = new Choice(make('div', { className: 'cols' }, ...cols), cols, `${c.name}, day by day`, (n, by) => { choice.show(n, by); say(n); }, say);
    say(cols.length - 1); const box = make('div', { className: 'course', id: `lift-${i}`, hidden: true }, ...(cols.length > 1 ? [names, choice.box] : []), about); box.toggleAttribute('data-level', !c.low); return box; // one day isn't a chart yet
  }

  /** Opens one exercise and closes the one before. */
  private open(to: number) {
    for (const [i, li] of [...$('bests').children].entries()) { const on = i === to; li.toggleAttribute('data-open', on); li.querySelector('.fold')!.setAttribute('aria-expanded', String(on)); li.querySelector<HTMLElement>('.course')!.hidden = !on; }
    this.lift = to; if (to < 0) return; const c = this.cards[to]; this.choices[to]?.show(c.points.length - 1); if (c) this.on.look(c.lift);
  }
}
