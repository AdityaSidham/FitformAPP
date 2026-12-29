// What the squat lab asks and answers.
import { OVER_TOES, past, rise, shinAt, thighAt, type Squat, type Stand } from '../engine/loads';
import type { Build } from '../engine/skeleton';
import type { Workout } from './past';

/** How far each slider goes. Hips over the knees, knees past the toes and the feet apart are in centimetres, the bar is in kilos. */
export const RANGE: Record<'depth' | 'knees' | 'stance' | 'weight', [least: number, most: number]> = { depth: [-16, 32], knees: [-12, 9], stance: [20, 70], weight: [20, 200] };
/** A change smaller than this is only rounding. */
const LEAST: Stand = { thigh: 0.5, shin: 0.5, stance: 0.005, bar: 0.5 };
/** What's different. */
export const changed = (from: Stand, to: Stand) => (['thigh', 'shin', 'stance', 'bar'] as const).filter(k => Math.abs(to[k] - from[k]) > LEAST[k]);

/** The question a change asks. */
export function question(from: Stand, to: Stand): string {
  const what = changed(from, to), more = to[what[0]] > from[what[0]], kg = Math.round(Math.abs(to.bar - from.bar)); if (what.length > 1) return `What if you did ${what.length > 2 ? 'all that' : 'both'}?`;
  switch (what[0]) {
    case 'thigh': return more ? 'What if you went deeper?' : 'What if you stopped higher?';
    case 'shin': return more ? 'What if your knees went further forward?' : 'What if you held your knees back?';
    case 'stance': return more ? 'What if you stood wider?' : 'What if you stood narrower?';
    case 'bar': return more ? `What if you added ${kg} kg?` : `What if you took ${kg} kg off?`;
    default: return 'What if you squatted differently?';
  }
}

/** Your last squat, and whether you had a bar on your back. */
export interface Mine { stand: Stand; barred: boolean }
/** From the newest workout that has one, as far as the sliders go. If you had no bar, you get one that weighs the same, or an empty one. */
export function lastSquat(list: Workout[], build: Build): Mine | null {
  const s = list.flatMap(w => [...(w.sets ?? [])].reverse()).find(k => k.ex === 'squat' && k.low); if (!s) return null;
  const [thigh, shin, stance] = s.low!, within = (x: number, [a, b]: [number, number]) => Math.min(b, Math.max(a, x)), barred = s.kg !== undefined && s.kit !== 'pair';
  const fit = (angle: number, to: (b: Build, x: number) => number, back: (b: Build, x: number) => number, range: [number, number]) => { const cm = to(build, angle) * 100, most = within(cm, range); return cm === most ? angle : back(build, most / 100); };
  return { stand: { thigh: fit(thigh, rise, thighAt, RANGE.depth), shin: fit(shin, past, shinAt, RANGE.knees), stance: within(stance, [RANGE.stance[0] / 100, RANGE.stance[1] / 100]), bar: within((s.kg ?? 0) * (s.kit === 'pair' ? 2 : 1), RANGE.weight) }, barred };
}

/** By how many percent a load went up or down. */
export const percent = (from: number, to: number) => Math.round((to / from - 1) * 100);
const words = (p: number, same = 'the same') => (p ? `${Math.abs(p)}% ${p > 0 ? 'more' : 'less'}` : same);
/** What the change does to the joints. `mine` if it started from your own squat. */
export function answer(from: Squat, to: Squat, was: Stand, is: Stand, mine?: Mine | null): string {
  if (to.falls) return 'You’d fall backwards here. Let your knees come forward, or put more on the bar.';
  const [knee, hip, back] = (['knee', 'hip', 'back'] as const).map(k => percent(from.loads[k], to.loads[k]));
  if (!knee && !hip && !back) {
    const [big, small] = reads.depth(Math.round(rise('man', was.thigh) * 100)), hips = `${big === 'Level' ? 'level' : big} ${small}`, kg = `${Math.round(was.bar)} kg`;
    return mine ? `This is your last squat: hips ${hips}, ${mine.barred ? `${kg} on the bar` : `and now with ${kg} on your back`}.` : `We start with the hips ${hips} and ${kg} on the bar.`;
  }
  const but = is.stance - was.stance > 0.04 ? ' Out wide, the hips also work sideways. Studies disagree how hard.' : is.thigh - was.thigh > 3 ? ' In one study, going deeper loaded the knees more.' : '';
  return `Your knees work ${words(knee)}, your hips ${words(hip)} and your lower back ${words(back)}.${but}`;
}

/** What a slider says: the number, then the rest of the sentence. */
export const reads = {
  depth: (cm: number): [string, string] => (cm ? [`${Math.abs(cm)} cm`, `${cm > 0 ? 'above' : 'below'} the knees`] : ['Level', 'with the knees']),
  knees: (cm: number): [string, string] => (cm ? [`${Math.abs(cm)} cm`, `${cm > 0 ? 'past' : 'behind'} the toes`] : ['Right over', 'the toes']),
  stance: (cm: number): [string, string] => [`${cm} cm`, 'between the feet'], weight: (kg: number): [string, string] => [`${kg} kg`, 'on the bar'],
};

/** One tap each. They change one thing about the squat you started from. */
export const TRY: { name: string; change(from: Stand, build: Build): Partial<Stand> }[] = [
  { name: 'Hold the knees back', change: ({ shin }, build) => ({ shin: shin > OVER_TOES + 2 ? OVER_TOES : shinAt(build, Math.max(RANGE.knees[0] / 100, past(build, shin) - 0.04)) }) },
  { name: 'Stand wider', change: ({ stance }) => ({ stance: Math.min(RANGE.stance[1] / 100, stance + 0.2) }) },
  { name: 'Go deeper', change: ({ thigh }, build) => ({ thigh: thighAt(build, Math.max(RANGE.depth[0] / 100, rise(build, thigh) - 0.1)) }) },
  { name: 'Add 20 kg', change: ({ bar }) => ({ bar: Math.min(RANGE.weight[1], bar + 20) }) },
];
