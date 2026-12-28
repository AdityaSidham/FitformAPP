// The three lights. The referees at a meet only say whether a lift is good. These say what was good about it: how far you went,
// your form, and your control. A light the camera can't judge stays dark.
import { BLUR, RANGE, dropped, type Check, type Exercise, type FaultId, type Rep } from './exercises';

export const LIGHTS = ['depth', 'form', 'control'] as const;
export type LightName = (typeof LIGHTS)[number];
/** True is white, false is red, and null is dark. */
export type Lights = Record<LightName, boolean | null>;
/** What turns a light red: one of the mistakes, or letting yourself or the weight drop. */
export type Reason = FaultId | 'drop';
/** Everything that was checked in a rep. */
export type Checked = Partial<Record<Reason, Check>>;

const LONG = 6; // seconds: longer than this and you stopped on the way, which says nothing about speed

export const lightOf = (w: Reason): LightName => (w === 'swing' || w === 'drop' ? 'control' : RANGE.includes(w) ? 'depth' : 'form');
export const isFault = (w: Reason): w is FaultId => w !== 'drop';
/** Looks at everything a rep can get wrong. For an exercise that's only counted, that's nothing. */
export const check = (ex: Exercise, r: Rep, usual: number): Checked => (ex.trust === 'counts' ? {} : { ...ex.checks(r, usual), drop: dropped(ex, r) });
/** What was found, worst first. */
export const found = (c: Checked) => (Object.entries(c) as [Reason, Check][]).filter(([, made]) => made).map(([w]) => w);

const NONE = {} as Rep['far'], BLANK = { far: NONE, first: NONE, most: NONE, least: NONE, back: NONE } as Rep;
/** Everything that can go wrong in an exercise, worst first. */
export const reasons = (ex: Exercise): Reason[] => [...(Object.keys(ex.checks(BLANK, Infinity)) as Reason[]), ...(ex.brisk || ex.timed ? [] : ['drop' as const])];
/** The lights an exercise has. The others have nothing they could go by. */
export function lightsFor(ex: Exercise): LightName[] {
  if (ex.trust === 'counts' || ex.timed) return [];
  const has = reasons(ex);
  return LIGHTS.filter(l => has.some(w => lightOf(w) === l));
}

/** Whether the camera could see how far this rep went. */
const clear = (r: Rep) => !r.blind && r.missed < BLUR;
/** The lights for a rep. `sure` is what's certain. A mistake that's only suspected leaves its light dark. */
export function judge(ex: Exercise, r: Rep, c: Checked, sure: Reason[]): Lights {
  const light = (name: LightName): Check => {
    const about = (Object.entries(c) as [Reason, Check][]).filter(([w]) => lightOf(w) === name);
    return about.some(([w]) => sure.includes(w)) ? false : about.some(([, made]) => made) || about.every(([, made]) => made === null) ? null : true;
  };
  return { depth: ex.trust === 'counts' ? null : !r.full ? false : clear(r) ? true : null, form: light('form'), control: light('control') };
}

/** One rep, as the results show it. */
export interface Noted {
  full: boolean; lights: Lights; /** Reason a light is red. */ why: Reason[];
  /** The furthest the working joint got, in degrees, and null when that couldn't be seen. */
  far: number | null;
  /** Seconds on the way down and on the way up, and null when they can't be trusted. */
  down: number | null; up: number | null;
  /** What it was judged by, for showing it again. */
  rep: Rep; usual: number;
}
export function noted(ex: Exercise, r: Rep, c: Checked, sure: Reason[], usual = Infinity): Noted {
  const known = clear(r) && ex.trust !== 'counts', time = (s: number) => (known && s > 0.05 && s < LONG ? Math.round(s * 10) / 10 : null), [down, up] = ex.lowersFirst ? [r.peak - r.start, r.end - r.peak] : [r.end - r.peak, r.peak - r.start];
  // A counted rep may have turned between two pictures, so it got at least as far as it had to. And rounding never carries one over the line.
  const line = ex.full - ex.dir * ex.grace, near = Math.round(r.extreme), past = (near - line) * ex.dir, far = r.full ? (past < 0 ? line : near) : past >= 0 ? line - ex.dir : near;
  return { full: r.full, lights: judge(ex, r, c, sure), why: sure, far: known ? far : null, down: time(down), up: time(up), rep: r, usual };
}
