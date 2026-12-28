// Setting up a workout. The sliders move the athlete and the bar, so you see what you're choosing.
import { ALL, EXERCISES, gear, kits, type ExerciseId, type Kit } from '../engine/exercises';
import type { Block } from '../engine/session';
import type { Room } from '../scene/stage';
import { dial } from './dial';
import { depthWord, PLACE, plural, TRUST } from './words';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
export interface Setting { sets: number; reps: number; rest: number; weight?: number; depth?: number; kit?: Kit; /** What was last set for each kit. */ kg?: Partial<Record<Kit, number>> }
type Saved = Record<string, Setting>;
export const MOVES: Record<Room, ExerciseId[]> = { hall: ALL.filter(e => e.weight).map(e => e.id), studio: ALL.filter(e => e.free).map(e => e.id) };
const read = <T>(key: string, other: T): T => { try { return (JSON.parse(localStorage.getItem(key) ?? 'null') as T) ?? other; } catch { return other; } };
const keep = (key: string, value: unknown) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private window */ } };
const clamp = (x: unknown, a: number, b: number, or: number) => (typeof x === 'number' && Number.isFinite(x) ? Math.min(b, Math.max(a, x)) : or);

export function normal(room: Room, id: ExerciseId): Setting {
  const e = EXERCISES[id], heavy = room === 'hall' && !!e.weight;
  return { sets: 3, reps: e.timed ? 30 : heavy ? 8 : id === 'jack' ? 20 : 12, rest: heavy ? 90 : 45, ...(heavy ? { kit: kits(id)[0], weight: gear(id)!.start } : {}), ...(e.depth ? { depth: e.full } : {}) };
}

export class Builder {
  room: Room = 'studio'; chosen: ExerciseId = 'squat';
  readonly plan: Block[] = [];
  private saved = read<Saved>('fitform', {});
  /** The scene listens here. `held` is true while the depth slider moves. */
  onChange: (held: 'depth' | 'weight' | 'move' | 'room') => void = () => {};

  enter(room: Room) { this.room = room; this.plan.length = 0; if (!MOVES[room].includes(this.chosen)) this.chosen = 'squat'; this.draw(); this.onChange('room'); }
  /** Goes straight to one exercise. The other room has other exercises, so going there empties the list. */
  choose(room: Room, id: ExerciseId) { if (room !== this.room) this.plan.length = 0; this.room = room; this.chosen = id; this.draw(); }
  get setting(): Setting {
    const key = `${this.room}.${this.chosen}`, base = normal(this.room, this.chosen), old = (this.saved[key] ?? {}) as Partial<Setting>, e = EXERCISES[this.chosen], kit: Kit = old.kit && e.weight?.[old.kit] ? old.kit : base.kit ?? 'bar', g = gear(this.chosen, kit);
    return { sets: clamp(old.sets, 1, 8, base.sets), reps: clamp(old.reps, e.timed ? 15 : 1, e.timed ? 120 : 30, base.reps), rest: clamp(old.rest, 15, 240, base.rest), ...(base.weight !== undefined ? { kit, kg: old.kg ?? {}, weight: clamp(old.kg?.[kit] ?? (kit === base.kit ? old.weight : undefined), g!.least, g!.most, g!.start) } : {}), ...(e.depth ? { depth: clamp(old.depth, e.depth[1], e.depth[0], base.depth!) } : {}) };
  }
  get block(): Block { const { kg: _, ...s } = this.setting; return { exercise: this.chosen, ...s }; }
  /** What Start will run: the exercises added so far, then the one on screen. */
  get workout(): Block[] { return (this.plan.some(b => b.exercise === this.chosen) ? this.plan.map(b => (b.exercise === this.chosen ? this.block : b)) : [...this.plan, this.block]).map(b => ({ ...b })); }
  /** Takes over a workout that was done before. */
  use(room: Room, plan: Block[]) {
    this.room = room; this.plan.splice(0, this.plan.length, ...(plan.length > 1 ? plan.map(b => ({ ...b })) : [])); this.chosen = plan[plan.length - 1].exercise;
    for (const b of plan) { const key = `${room}.${b.exercise}`, { exercise: _, ...s } = b; this.saved[key] = { ...s, ...(b.weight !== undefined && b.kit && { kg: { ...this.saved[key]?.kg, [b.kit]: b.weight } }) }; }
    keep('fitform', this.saved); this.draw();
  }

  private change(part: Partial<Setting>) { this.saved[`${this.room}.${this.chosen}`] = { ...this.setting, ...part }; keep('fitform', this.saved); this.label(); }

  draw() { this.moves(); this.dials(); this.label(); }

  private moves() {
    const list = $('moves');
    list.replaceChildren(...MOVES[this.room].map(id => {
      const li = document.createElement('li'), b = document.createElement('button');
      b.type = 'button'; b.textContent = EXERCISES[id].name; b.dataset.id = id; b.style.setProperty('--fit', Math.min(1, 8.6 / EXERCISES[id].name.length).toFixed(3));
      b.setAttribute('aria-pressed', String(id === this.chosen));
      b.onclick = () => {
        if (id === this.chosen) return;
        this.chosen = id; for (const x of list.querySelectorAll('button')) x.setAttribute('aria-pressed', String(x === b));
        this.reveal(b);
        this.dials(); this.label(); this.onChange('move');
      };
      li.append(b); return li;
    }));
    list.scrollLeft = 0; this.reveal(list.querySelector<HTMLElement>('[aria-pressed=true]'));
  }
  /** On a phone the list scrolls sideways. The name grows as it's picked, so line it up once it has. */
  private reveal(b: HTMLElement | null) { setTimeout(() => { const list = $('moves'); if (b?.isConnected && list.scrollWidth > list.clientWidth) list.scrollTo({ left: b.offsetLeft - list.offsetLeft, behavior: 'smooth' }); }, 380); }

  private dials() {
    const s = this.setting, e = EXERCISES[this.chosen], w = e.weight, out: HTMLElement[] = [];
if (s.weight !== undefined && w) {
      const both = kits(this.chosen), kit = s.kit!, g = gear(this.chosen, kit)!;
      if (both.length > 1) {
        const row = document.createElement('div'); row.className = 'kit'; row.setAttribute('role', 'group'); row.setAttribute('aria-label', 'Lift with');
        row.append(...both.map(k => { const b = document.createElement('button'); b.type = 'button'; b.textContent = k === 'bar' ? 'Barbell' : 'Dumbbells'; b.dataset.kit = k; b.setAttribute('aria-pressed', String(k === kit)); b.onclick = () => { if (k === this.setting.kit) return; this.change({ kit: k }); this.dials(); this.onChange('move'); $('dials').querySelector<HTMLElement>(`[data-kit=${k}]`)?.focus(); }; return b; }));
        out.push(row);
      }
      out.push(dial({ name: 'Weight', min: g.least, max: g.most, step: g.step, value: s.weight, plates: kit === 'bar', read: v => [String(v), kit === 'pair' ? 'kg each' : 'kg'], on: v => { this.change({ weight: v, kg: { ...this.setting.kg, [kit]: v } }); this.onChange('weight'); } }).el);
    }
    if (s.depth !== undefined && e.depth && e.trust !== 'counts') out.push(dial({ name: 'Depth', min: e.depth[1], max: e.depth[0], step: 1, value: s.depth, flip: true, read: v => [depthWord(this.chosen, v)], on: v => { this.change({ depth: v }); this.onChange('depth'); } }).el);
    out.push(dial({ name: 'Sets', min: 1, max: 8, step: 1, value: s.sets, read: v => [String(v)], on: v => this.change({ sets: v }) }).el);
    out.push(e.timed ? dial({ name: 'Hold', min: 15, max: 120, step: 5, value: s.reps, read: v => [String(v), 'seconds'], on: v => this.change({ reps: v }) }).el : dial({ name: 'Reps', min: 1, max: 30, step: 1, value: s.reps, read: v => [String(v)], on: v => this.change({ reps: v }) }).el);
    out.push(dial({ name: 'Rest', min: 15, max: 240, step: 15, value: s.rest, read: v => [String(v), 'seconds'], on: v => this.change({ rest: v }) }).el);
    $('dials').replaceChildren(...out);
  }

  /** Everything in the workout, with the exercise on screen last if it isn't in there yet. */
  private label() {
    $('build-title').textContent = EXERCISES[this.chosen].name; $('build-title').style.setProperty('--fit', Math.min(1, 8.6 / EXERCISES[this.chosen].name.length).toFixed(3));
    const others = this.plan.filter(b => b.exercise !== this.chosen);
    $('start').textContent = others.length ? 'Start workout' : `Start ${EXERCISES[this.chosen].name.toLowerCase()}`; $('next').textContent = `Next: ${EXERCISES[this.chosen].weight && this.room === 'hall' ? 'weight and reps' : 'sets and reps'}`;
    $('stand').textContent = `${PLACE[EXERCISES[this.chosen].stand]}, about three steps back.${TRUST[this.setting.kit === 'pair' && EXERCISES[this.chosen].trust === 'checked' ? 'new' : EXERCISES[this.chosen].trust]}`;
    for (const box of document.querySelectorAll<HTMLElement>('[data-plan]')) {
      const list = document.createElement('ul'); list.setAttribute('aria-label', 'Also in this workout'); box.hidden = !others.length;
      list.append(...others.map(b => {
        const li = document.createElement('li'), x = document.createElement('button'), e = EXERCISES[b.exercise];
        li.append(`${e.name}, ${plural(b.sets, 'set')} of ${b.reps}${e.timed ? ' s' : ''}`); x.type = 'button'; x.textContent = 'Remove'; x.setAttribute('aria-label', `Remove ${e.name}`);
        x.onclick = () => { this.plan.splice(this.plan.indexOf(b), 1); this.label(); box.closest('section')!.querySelector<HTMLElement>('.go')!.focus(); }; li.append(x); return li;
      }));
      box.replaceChildren(Object.assign(document.createElement('p'), { textContent: 'Also in this workout' }), list);
    }
  }
  /** Keeps this exercise, so another can be chosen. */
  add() { const at = this.plan.findIndex(b => b.exercise === this.chosen); if (at < 0) this.plan.push(this.block); else this.plan[at] = this.block; this.label(); }
}
