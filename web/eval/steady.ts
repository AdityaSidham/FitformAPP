// Measures how calmly the athlete copies people on recorded body positions: how often a limb jumps or the whole body spins
// round for a moment, how far it trails behind, and how often it's in a position no body can take.
import { Vector3 } from 'three';
import type { Frame } from '../src/engine/geometry';
import { copyPosture, type BoneName, type Posture } from '../src/engine/skeleton';
import { Mirror } from '../src/engine/track';
import { held, known, type Looks } from './coached';
import type { Clip } from './count';

/** Each limb: the bone's own joint, the next one, and the same two points in the tracker's numbering (the athlete is a reflection). */
const LIMBS: [BoneName, BoneName, number, number][] = [['upperArm.L', 'foreArm.L', 12, 14], ['upperArm.R', 'foreArm.R', 11, 13], ['foreArm.L', 'hand.L', 14, 16], ['foreArm.R', 'hand.R', 13, 15], ['thigh.L', 'shin.L', 24, 26], ['thigh.R', 'shin.R', 23, 25], ['shin.L', 'foot.L', 26, 28], ['shin.R', 'foot.R', 25, 27]];
const HZ = 60, HALF = 12, MOST = 25; // pictures a second, frames either side of the one being judged (0.2 s), and seconds used from each clip
const IDLE = 1.5; // seconds without anybody before the athlete stands easy, as in the app
const JUMP = 15, SPIN = 20, SURE = 0.9; // degrees off its own path that count as a jump or a spin, and how sure the tracker must be before the athlete is held to it
const deg = (r: number) => (r * 180) / Math.PI;

// A smooth curve through 0.4 s of movement. Real movement stays close to it, and a twitch doesn't.
const around = Array.from({ length: 2 * HALF + 1 }, (_, i) => i - HALF), s0 = around.length, s2 = around.reduce((a, x) => a + x * x, 0), s4 = around.reduce((a, x) => a + x ** 4, 0);
const weight = around.map(x => (s4 - s2 * x * x) / (s0 * s4 - s2 * s2));

/** Whether this posture bends a knee forwards, a hip far back, or twists the chest further than people can. */
export function impossible({ at, turn }: Posture): boolean {
  const ahead = new Vector3(0, 0, 1).applyQuaternion(turn.hips), left = new Vector3(1, 0, 0).applyQuaternion(turn.hips), up = new Vector3(0, 1, 0).applyQuaternion(turn.hips);
  for (const s of ['L', 'R'] as const) {
    const thigh = at[`shin.${s}`].clone().sub(at[`thigh.${s}`]).normalize(), shin = at[`foot.${s}`].clone().sub(at[`shin.${s}`]).normalize(), bend = deg(thigh.angleTo(shin));
    // The shin folds back under the thigh. Turning the leg out or in carries that round, but not past a third of a turn.
    const fold = shin.clone().addScaledVector(thigh, -shin.dot(thigh)).normalize(), side = left.clone().addScaledVector(thigh, -left.dot(thigh)).normalize(), back = side.clone().cross(thigh).normalize();
    if (bend > 25 && deg(Math.atan2(Math.abs(fold.dot(side)), fold.dot(back))) > 100) return true;
    if (deg(Math.atan2(-thigh.dot(ahead), -thigh.dot(up))) > 45 && thigh.dot(up) < 0) return true;
  }
  const chest = new Vector3(1, 0, 0).applyQuaternion(turn.chest);
  return deg(Math.atan2(chest.dot(ahead), chest.dot(left))) ** 2 > 60 ** 2;
}

export interface Calm { minutes: number; jumps: number; spins: number; trail: number; trailed: number; odd: number; frames: number }
export function calm(clip: Clip, eyes: Looks = known(clip)): Calm {
  const out: Calm = { minutes: 0, jumps: 0, spins: 0, trail: 0, trailed: 0, odd: 0, frames: 0 }; if (!clip.frames.length) return out;
  const from = clip.frames[0].t, frames = held(clip.frames, undefined, 0), mirror = new Mirror('man'), ways: (Vector3 | null)[][] = LIMBS.map(() => []), sides: Vector3[][] = [[], []]; let k = 0, last: Frame | null = null, seen = -Infinity, p: Posture | null = null;
  for (let t = frames[0].t; t < Math.min(frames.at(-1)!.t, from + MOST); t += 1 / HZ) {
    let looked = false;
    while (k < frames.length && frames[k].t <= t) { const f = eyes.look(frames[k].t, last = frames[k]); k++; looked = true; if (f && eyes.clear !== false) { mirror.update(eyes.fresh ?? f); seen = t; } }
    if (!looked && last && t - last.t > 0.1) eyes.look(t, null); // the tracker found nobody
    if (mirror.frame && t - seen > IDLE) mirror.idle();
    const to = mirror.step(1 / HZ); if (!to) continue; if (p) mirror.sk.glide(p, to, 1 - Math.exp(-mirror.close[1] / HZ)); else p = copyPosture(to); // as on the stage
    if (!last || t < from) continue;
    out.frames++; if (impossible(p)) out.odd++;
    (['hips', 'chest'] as const).forEach((b, n) => sides[n].push(new Vector3(1, 0, 0).applyQuaternion(p!.turn[b])));
    LIMBS.forEach(([a, b, i, j], n) => {
      if (n > 3 && mirror.legs < 0.5) { ways[n].push(null); return; } // legs out of sight aren't drawn
      const way = p!.at[b].clone().sub(p!.at[a]).normalize(), w = last!.world; ways[n].push(way);
      if (Math.min(w[i].visibility, w[j].visibility) > SURE) { out.trail += deg(way.angleTo(new Vector3(w[i].x - w[j].x, w[i].y - w[j].y, w[i].z - w[j].z))); out.trailed++; }
    });
  }
  out.minutes = ways[0].length / HZ / 60;
  const count = (way: (Vector3 | null)[], most: number) => {
    let n = 0, off = false;
    for (let i = HALF; i < way.length - HALF; i++) {
      const path = new Vector3(); if (!around.every((d, k) => { const v = way[i + d]; if (v) path.addScaledVector(v, weight[k]); return v; })) { off = false; continue; }
      const now = deg(way[i]!.angleTo(path)) > most; if (now && !off) n++; off = now;
    }
    return n;
  };
  for (const way of ways) out.jumps += count(way, JUMP);
  for (const side of sides) out.spins += count(side, SPIN);
  return out;
}
export function scoreCalm(list: Clip[]) {
  const rows = list.map(c => ({ action: c.action, ...calm(c) })).filter(r => r.minutes > 0);
  const of = (r: typeof rows) => { const sum = (k: keyof Calm) => r.reduce((s, x) => s + x[k], 0); return { clips: r.length, minutes: sum('minutes'), jumpsPerMinute: sum('jumps') / sum('minutes'), spinsPerMinute: sum('spins') / sum('minutes'), degreesBehind: sum('trail') / sum('trailed'), impossible: sum('odd') / sum('frames') }; };
  return { all: of(rows), by: Object.fromEntries([...new Set(rows.map(r => r.action))].sort().map(a => [a, of(rows.filter(r => r.action === a))])) };
}
