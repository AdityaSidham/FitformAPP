// Somebody in front of the camera who isn't exercising. Nothing here may ever count as a rep.
import { bend, pose, still, type P } from '../src/engine/figure';

type Act = (k: number, r: () => number) => { hands?: [P?, P?]; hip?: P; lean?: number; feet?: [P, P] };
const up = (k: number) => (1 - Math.cos(2 * Math.PI * Math.min(1, Math.max(0, k)))) / 2;
const hold = (k: number, edge = 0.25) => { const e = Math.min(1, Math.min(k, 1 - k) / edge); return e * e * (3 - 2 * e); };

export function* stray(seconds: number, fps: number, seed = 11): Generator<{ t: number; pts: P[]; doing: string }> {
  let s = seed;
  const r = () => { s = (s * 48271) % 2147483647; return s / 2147483647; }, between = (a: number, b: number) => a + (b - a) * r();
  const rest = pose(still('squat')), mix = (a: P, b: P, k: number): P => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
  const acts: Record<string, () => { long: number; act: Act }> = {
    'stand about': () => { const a = between(0.01, 0.05), f = between(0.2, 0.5); return { long: between(2, 6), act: k => ({ hip: [a * Math.sin(k * 9 * f), 0, 0] }) }; },
    drink: () => { const side = r() < 0.5 ? 0 : 1, to: P = [side ? -0.06 : 0.06, between(1.42, 1.56), 0.16]; return { long: between(2.5, 6), act: k => ({ hands: side ? [undefined, mix(rest[16], to, hold(k))] : [mix(rest[15], to, hold(k)), undefined] }) }; },
    scratch: () => { const at: P = [between(-0.12, 0.12), between(1.2, 1.7), 0.1], n = Math.round(between(2, 5)); return { long: between(1.5, 3), act: k => { const h = mix(rest[15], at, hold(k, 0.3)); return { hands: [[h[0] + 0.02 * Math.sin(k * n * 6.28), h[1] + 0.03 * Math.sin(k * n * 6.28), h[2]], undefined] }; } }; },
    'reach up': () => { const top = between(1.9, 2.1); return { long: between(3, 7), act: k => ({ hands: [mix(rest[15], [0.15, top, 0.02], hold(k)), mix(rest[16], [-0.15, top, 0.02], hold(k))] }) }; },
    'pick something up': () => { const d = between(0.3, 0.5), l = between(35, 60); return { long: between(1.8, 3.5), act: k => ({ hip: [0, -d * up(k), -0.2 * up(k)], lean: l * up(k), hands: [mix(rest[15], [0.1, 0.15, 0.35], up(k)), mix(rest[16], [-0.1, 0.3, 0.3], up(k))] }) }; },
    'tie a shoe': () => ({ long: between(5, 9), act: k => ({ hip: [0, -0.5 * hold(k, 0.2), -0.15 * hold(k, 0.2)], lean: 55 * hold(k, 0.2), hands: [mix(rest[15], [0.08 + 0.02 * Math.sin(k * 40), 0.14, 0.2], hold(k, 0.2)), mix(rest[16], [-0.02 - 0.02 * Math.sin(k * 40), 0.14, 0.2], hold(k, 0.2))] }) }),
    'look at a phone': () => ({ long: between(4, 10), act: k => ({ hands: [mix(rest[15], [0.04, 1.2, 0.3], hold(k, 0.12)), mix(rest[16], [-0.04 + 0.015 * Math.sin(k * 50), 1.18, 0.3], hold(k, 0.12))] }) }),
    'stretch an arm': () => ({ long: between(5, 9), act: k => ({ hands: [mix(rest[15], [-0.35, 1.38, 0.2], hold(k, 0.15)), mix(rest[16], [-0.1, 1.3, 0.28], hold(k, 0.15))] }) }),
  };
  let x = 0, t = 0, last = '', again = 0;
  while (t < seconds) {
    const walk = r() < 0.4, names = Object.keys(acts).filter(n => n !== last || !again), name = walk ? 'walk' : names[Math.floor(r() * names.length)];
    // The same thing three times over is a rep to any camera, so nobody here does that.
    if (!walk) { again = name === last ? 1 : 0; last = name; }
    const goal = between(-0.9, 0.9), from = x, pace = between(0.5, 1.1), beat = between(0.95, 1.25), big = between(0.14, 0.26);
    const { long, act } = walk ? { long: Math.max(1, Math.abs(goal - x) / pace), act: null } : acts[name]();
    for (let end = t + long, start = t; t < end && t < seconds; t += 1 / fps) {
      const k = (t - start) / long;
      let m: ReturnType<Act> = {}, facing = 0;
      if (walk) {
        x = from + (goal - from) * k; facing = goal > from ? 1 : -1;
        const w = (t - start) * beat * 2 * Math.PI, fade = Math.min(1, Math.min(k, 1 - k) * 6), foot = (ph: number, side: number): P => [facing * big * Math.sin(w + ph) * fade, 0.09 + 0.09 * Math.max(0, Math.cos(w + ph)) * fade, side * 0.09];
        const arm = (ph: number, side: number): P => [facing * 0.2 * Math.sin(w + ph) * fade, 0.82 + 0.03 * Math.cos(2 * w), side * 0.24];
        m = { feet: [foot(0, facing), foot(Math.PI, -facing)], hands: [arm(Math.PI, facing), arm(0, -facing)], hip: [0, 0.012 * Math.cos(2 * w), 0], lean: 3 };
      } else m = act!(k, r);
      yield { t, pts: figure(rest, m, x, facing), doing: name };
    }
  }
}
function figure(rest: P[], m: ReturnType<Act>, x: number, facing: number): P[] {
  const p = rest.map(v => [...v] as P), hip = m.hip ?? [0, 0, 0], a = ((m.lean ?? 0) * Math.PI) / 180, base = (rest[23][1] + rest[24][1]) / 2;
  // Walking sideways across the room turns the body side-on.
  const side = (v: P): P => (facing ? [v[2] * facing, v[1], -v[0] * facing] : v);
  for (let i = 0; i < 25; i++) if (i < 13 || i > 22) { const [px, py, pz] = rest[i], y = py - base; p[i] = side([px, base + y * Math.cos(a) - pz * Math.sin(a), pz * Math.cos(a) + y * Math.sin(a)]); }
  for (let i = 0; i < 25; i++) if (i < 13 || i > 22) p[i] = [p[i][0] + hip[0], p[i][1] + hip[1], p[i][2] + hip[2]];
  for (const s of [0, 1]) {
    const hand = m.hands?.[s] ?? (facing ? side(rest[15 + s]) : ([rest[15 + s][0] + hip[0], rest[15 + s][1] + hip[1], rest[15 + s][2] + hip[2]] as P));
    p[13 + s] = bend(p[11 + s], hand, 0.29, 0.26, facing ? [-facing, -0.6, 0] : [s ? -0.4 : 0.4, -0.5, -1]); p[15 + s] = hand;
    for (const i of [17, 19, 21]) p[i + s] = [hand[0], hand[1] - 0.06, hand[2]];
    if (m.feet) { p[27 + s] = m.feet[s]; const f = m.feet[s]; p[29 + s] = [f[0] - 0.05 * facing, f[1] - 0.06, f[2]]; p[31 + s] = [f[0] + 0.15 * facing, f[1] - 0.06, f[2]]; }
    p[25 + s] = bend(p[23 + s], p[27 + s], 0.42, 0.43, facing ? [facing, 0, 0] : [0, 0, 1]);
  }
  return p.map(v => [v[0] + x, v[1], v[2]] as P);
}
