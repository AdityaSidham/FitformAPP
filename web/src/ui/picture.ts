// The camera picture, mirrored, with your joints drawn on it. In the demo there's no camera, so it draws the lifter instead.
import { SHOW } from '../engine/correct';
import type { FaultId } from '../engine/exercises';
import type { Frame, Landmark } from '../engine/geometry';
import type { Shot } from '../pose';
import type { Halo } from './spot';

const LINKS: [number, number][] = [[11, 12], [11, 23], [12, 24], [23, 24], [11, 13], [13, 15], [12, 14], [14, 16], [23, 25], [25, 27], [24, 26], [26, 28], [27, 31], [28, 32]];
const LIMBS: [number, number, number][] = [[24, 26, 0.15], [26, 28, 0.11], [28, 32, 0.07], [12, 14, 0.09], [14, 16, 0.075], [23, 25, 0.15], [25, 27, 0.11], [27, 31, 0.07], [11, 13, 0.09], [13, 15, 0.075]];
const DOTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
/** The tracked points behind each marked part of the body. */
const POINTS: Record<string, number[]> = { shin: [25, 26], thigh: [23, 24], foreArm: [13, 14], hand: [15, 16], foot: [27, 28], spine: [23, 24], chest: [11, 12], hips: [23, 24] };

/** `ring` is only there during the camera check. */
export function picture(ctx: CanvasRenderingContext2D, f: Frame | null, shot: Shot | undefined, fault: FaultId | null, clear: boolean, ring?: { halo: Halo; empty: boolean } | null) {
  const { width: w, height: h } = ctx.canvas;
  ctx.setTransform(-1, 0, 0, 1, w, 0); // a mirror, so your left is on the left
  if (shot) ctx.drawImage(shot, 0, 0, w, h); else { ctx.fillStyle = '#353d42'; ctx.fillRect(0, 0, w, h); }
  if (f) figure(ctx, f, shot, fault, clear);
  ring?.halo.draw(ctx, ring.empty);
}
function figure(ctx: CanvasRenderingContext2D, f: Frame, shot: Shot | undefined, fault: FaultId | null, clear: boolean) {
  const h = ctx.canvas.height, p = f.image, size = Math.max(h * 0.18, Math.hypot(p[11].x - p[23].x, p[11].y - p[23].y) * 2), seen = (i: number) => p[i].visibility > 0.5;
  ctx.lineCap = ctx.lineJoin = 'round';
  if (!shot) body(ctx, p, size * 0.95);
  const line = (width: number, colour: string) => { ctx.lineWidth = width; ctx.strokeStyle = colour; ctx.beginPath(); for (const [a, b] of LINKS) if (seen(a) && seen(b)) { ctx.moveTo(p[a].x, p[a].y); ctx.lineTo(p[b].x, p[b].y); } ctx.stroke(); };
  ctx.globalAlpha = clear ? 1 : 0.4;
  line(Math.max(5, size * 0.03), 'rgb(20 25 28 / 0.55)'); line(Math.max(2.5, size * 0.013), '#e9edec');
  const off = fault ? SHOW[fault].marks.flatMap(b => POINTS[b.split('.')[0]] ?? []) : [];
  for (const i of DOTS) if (seen(i)) { const bad = off.includes(i); ctx.fillStyle = bad ? '#d6202e' : '#e9edec'; ctx.beginPath(); ctx.arc(p[i].x, p[i].y, size * (bad ? 0.055 : 0.022), 0, 7); ctx.fill(); }
  ctx.globalAlpha = 1;
}

function body(ctx: CanvasRenderingContext2D, p: Landmark[], size: number) {
  ctx.strokeStyle = ctx.fillStyle = '#6c777c';
  for (const [a, b, width] of LIMBS) { ctx.lineWidth = width * size; ctx.beginPath(); ctx.moveTo(p[a].x, p[a].y); ctx.lineTo(p[b].x, p[b].y); ctx.stroke(); }
  ctx.lineWidth = size * 0.13; ctx.beginPath(); ctx.moveTo(p[11].x, p[11].y); for (const i of [12, 24, 23]) ctx.lineTo(p[i].x, p[i].y); ctx.closePath(); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.arc((p[7].x + p[8].x) / 2, (p[7].y + p[8].y) / 2 - size * 0.02, size * 0.1, 0, 7); ctx.fill();
}
