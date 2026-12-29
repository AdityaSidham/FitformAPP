// What laboratories measured in squats, next to what engine/loads.ts works out for the same positions. The tests and the tables in the README both come from here.
import { bent, OVER_TOES, squat, type Who } from '../src/engine/loads';

const pct = (to: number, from: number) => (to / from - 1) * 100;
/** Both athletes, because the studies had women and men. */
const both = (f: (w: Who) => number, who: Omit<Who, 'build'> = {}) => (f({ ...who, build: 'man' }) + f({ ...who, build: 'woman' })) / 2;

/** How far the shins of 20 lifters leaned at the bottom, on top of how they lean when you just stand: Sinclair 2022. */
const LEANED = 30.5, STANDING = 4.5;
/** Shins in a squat nobody held back. With the feet half as far apart again, they stood that much more upright. */
export const FREE = LEANED + STANDING, UPRIGHT = 30.5 - 24.7;

/** Knees kept behind the toes against knees left free, with nothing, a quarter and half of the lifter's weight on the bar. Knees bent 86 and 106 degrees. Lorenzetti 2012, 20 people. */
export const HELD = { bars: [0, 0.25, 0.5], free: 106, held: 86, knee: [-22.4, -24.6, -25.4], hip: [6.9, 11.3, 14.6] };
export const held = (stance = 0.35) => HELD.bars.map(b => {
  const change = (w: Who, k: 'knee' | 'hip') => { const at = (bend: number, shin: number) => bent(w, bend, { shin, stance, bar: b * squat(w, { thigh: 60, shin, stance, bar: 0 }).kg }).loads[k]; return pct(at(HELD.held, OVER_TOES), at(HELD.free, FREE)); };
  return { bar: b, knee: both(w => change(w, 'knee')), hip: both(w => change(w, 'hip')) };
});

/** The bar as heavy as the lifter, thighs level, N·m. Fry 2003, seven men. Its hip numbers aren't here: they put ten times the load on the hips, which no other study found. */
export const FRY = { free: [150.1, 50.8], held: [117.3, 34.2] } as const;
export const fry = () => { const at = (shin: number) => squat({ build: 'man' }, { thigh: 90, shin, stance: 0.35, bar: 73 }).loads.knee; return { free: at(FREE), held: at(OVER_TOES) }; };

/** Nine ways to stand, each with nothing and with half of the lifter's weight on the bar. For each: how far the knees bent, then knee and hip load in the side view, and the lower back's, in N·m per kg.
 *  Lorenzetti 2018, 21 experienced lifters of 68.9 kg and 1.74 m. */
export const STOOD: { stance: number; toes: number; bar: 0 | 0.5; bend: number; knee: number; hip: number; back: number }[] = ([
  [0.091, 0, [85, 1.0, 1.0, 1.6], [94, 1.4, 1.8, 1.4]], [0.091, 21, [91, 1.0, 1.0, 1.6], [98, 1.4, 1.8, 2.0]], [0.091, 42, [91, 1.0, 0.9, 1.5], [101, 1.4, 1.7, 1.2]],
  [0.24, 0, [89, 1.0, 1.0, 1.5], [98, 1.4, 1.8, 1.9]], [0.24, 21, [95, 1.1, 0.9, 1.5], [103, 1.5, 1.7, 1.9]], [0.24, 42, [99, 1.1, 0.9, 1.5], [107, 1.5, 1.6, 1.4]],
  [0.48, 0, [89, 1.0, 0.9, 1.5], [98, 1.4, 1.7, 1.7]], [0.48, 21, [101, 1.1, 0.8, 1.4], [103, 1.5, 1.5, 1.8]], [0.48, 42, [106, 1.2, 0.7, 1.3], [104, 1.5, 1.5, 1.6]],
] as [number, number, number[], number[]][]).flatMap(([stance, toes, ...rows]) => rows.map(([bend, knee, hip, back], i) => ({ stance, toes, bar: (i ? 0.5 : 0) as 0 | 0.5, bend, knee, hip, back })));
export const stood = () => STOOD.map(({ stance, toes, bar, bend }) => {
  const one = (k: 'knee' | 'hip' | 'back') => both(w => { const s = bent(w, bend, { shin: FREE, stance, toes, bar: bar * 68.9 }); return (k === 'back' ? s.loads.back : s.side[k]) / 68.9; }, { kg: 68.9, tall: 1.74 });
  return { knee: one('knee'), hip: one('hip'), back: one('back') };
});

/** How hard each foot pushes sideways, as a share of how hard it pushes down, for three stances measured in hip widths. Sinclair 2022, 20 lifters of 90 kg and 1.82 m with 91 kg on the bar. */
export const PUSHED = { stance: [1, 1.25, 1.5], bend: [121, 120, 112], shin: [30.5, 29.9, 24.7].map(x => x + STANDING), push: [88.58, 85.3, 82.27].map(a => Math.tan(((90 - a) * Math.PI) / 180)) };
/** From the outside of one hip to the outside of the other, as a share of someone's height: Winter's table, after Drillis and Contini. */
const HIPS = 0.191;
export const pushed = () => PUSHED.stance.map((s, i) => bent({ build: 'man', kg: 90, tall: 1.82 }, PUSHED.bend[i], { shin: PUSHED.shin[i], stance: s * HIPS * 1.82, bar: 91 }).push);

/** From thighs level to well below: how far the knees bent, what was on the bar, and the load on them in N·m. With nothing, half and 85% of the most each lifter could squat to that depth. Cotter 2013, 16 men of 85.4 kg and 1.776 m.
 *  How far their shins leaned isn't in the study, so here they lean the same at both depths. */
export const DEEP = ([['nothing', [125.07, 0, 118.02], [139.89, 0, 129.03]], ['50% of the most they could lift', [125.51, 65.91, 177.82], [141.78, 63.78, 213.66]], ['85% of it', [120.51, 110.65, 195.67], [139.87, 106.53, 246.29]]] as [string, number[], number[]][]).map(([bar, level, below]) => ({ bar, level, below, change: pct(below[2], level[2]) }));
export const deep = () => DEEP.map(({ level, below }) => { const [a, b] = [level, below].map(([bend, bar]) => bent({ build: 'man', kg: 85.4, tall: 1.776 }, bend, { shin: FREE, stance: 0.35, bar }).loads.knee); return pct(b, a); });

/** Competition lifters with their feet a little and far apart, in shoulder widths. The wide ones had more load on knees and hips: Escamilla 2001. How they held their shins isn't in its summary, so that's from Sinclair 2022. */
export const APART = { narrow: 1.07, wide: 1.69 };
export const apart = () => { const [n, w] = [[APART.narrow, FREE], [APART.wide, FREE - UPRIGHT]].map(([k, shin]) => squat({ build: 'man' }, { thigh: 90, shin, stance: k * 0.4, bar: 146 }).loads); return { knee: pct(w.knee, n.knee), hip: pct(w.hip, n.hip) }; };
