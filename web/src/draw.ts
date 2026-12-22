// Draws on top of the camera picture, or draws the whole lifter in the demo.
import { J, type Frame, type Landmark } from './engine/geometry';
import type { ExerciseId, FaultId } from './engine/exercises';

const BONES: [number, number][] = [[11, 12], [11, 23], [12, 24], [23, 24], [11, 13], [13, 15], [12, 14], [14, 16], [23, 25], [25, 27], [24, 26], [26, 28], [27, 31], [28, 32], [29, 31], [30, 32], [27, 29], [28, 30]];
const LIMBS: [number, number, number][] = [[24, 26, 0.15], [26, 28, 0.11], [28, 32, 0.07], [12, 14, 0.09], [14, 16, 0.075], [23, 25, 0.15], [25, 27, 0.11], [27, 31, 0.07], [11, 13, 0.09], [13, 15, 0.075]];
const DOTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32];
/** The joints to light up for each fault. */
const WHERE: Record<FaultId, readonly number[]> = {
  shallow: [...J.hip, ...J.knee], knees: J.knee, lean: [...J.shoulder, ...J.hip], dive: J.hip, lockout: J.elbow, arch: [...J.shoulder, ...J.hip], short: [...J.elbow, ...J.wrist], swing: [...J.shoulder, ...J.hip], elbows: J.elbow,
};
const BONE = '#ece9e1', PERI = '#7c93ff', AMBER = '#ffb25c';

export interface Look { shot?: HTMLCanvasElement; exercise: ExerciseId; drawn: boolean; fault: FaultId | null; tracking: boolean }

export function draw(ctx: CanvasRenderingContext2D, f: Frame | null, { shot, exercise, drawn, fault, tracking }: Look) {
  const { width: w, height: h } = ctx.canvas;
  ctx.clearRect(0, 0, w, h);
  if (shot) ctx.drawImage(shot, 0, 0, w, h); // the frame this pose was found in, so the lines never trail behind
  if (!f) return;
  const p = f.image, size = Math.abs(p[11].y - p[27].y) / 1.45 || h * 0.4; // pixels per metre, roughly
  ctx.lineCap = ctx.lineJoin = 'round';
  if (drawn) body(ctx, p, size, h, exercise);
  const seen = (i: number) => p[i].visibility > 0.5;
  ctx.lineWidth = Math.max(1.5, size * 0.008);
  ctx.strokeStyle = tracking ? BONE : 'rgba(236,233,225,.35)';
  ctx.beginPath();
  for (const [a, b] of BONES) if (seen(a) && seen(b)) { ctx.moveTo(p[a].x, p[a].y); ctx.lineTo(p[b].x, p[b].y); }
  ctx.stroke();
  const lit = fault ? WHERE[fault] : [];
  for (const i of DOTS) if (seen(i)) {
    const on = lit.includes(i);
    ctx.fillStyle = on ? AMBER : tracking ? PERI : 'rgba(124,147,255,.4)';
    ctx.beginPath(); ctx.arc(p[i].x, p[i].y, size * (on ? 0.03 : 0.017), 0, 7); ctx.fill();
  }
}

function body(ctx: CanvasRenderingContext2D, p: Landmark[], size: number, h: number, exercise: ExerciseId) {
  const line = (a: Landmark, b: Landmark, width: number) => { ctx.lineWidth = width * size; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); };
  const floor = Math.max(p[29].y, p[30].y, p[31].y, p[32].y), mid = (p[27].x + p[28].x) / 2;
  const glow = ctx.createRadialGradient(0, 0, 0, 0, 0, size * 0.75);
  glow.addColorStop(0, 'rgba(4,8,18,.75)'); glow.addColorStop(1, 'rgba(4,8,18,0)');
  ctx.save(); ctx.translate(mid, Math.min(floor + size * 0.02, h)); ctx.scale(1, 0.16); ctx.fillStyle = glow; ctx.fillRect(-size, -size, size * 2, size * 2); ctx.restore();
  // Far limbs first, so the near ones overlap them.
  const near = p[23].z < p[24].z ? 1 : 0, depth = (i: number) => (i % 2 === near ? 1 : 0);
  for (const [a, b, width] of [...LIMBS].sort((x, y) => depth(x[0]) - depth(y[0]))) { ctx.strokeStyle = depth(a) ? '#3a4d7b' : '#25345a'; line(p[a], p[b], width); }
  ctx.fillStyle = ctx.strokeStyle = '#2d3e66';
  ctx.lineWidth = size * 0.13;
  ctx.beginPath(); ctx.moveTo(p[11].x, p[11].y); for (const i of [12, 24, 23]) ctx.lineTo(p[i].x, p[i].y); ctx.closePath(); ctx.fill(); ctx.stroke();
  // Ears and nose set the head, so it turns and tips with the body.
  const neck = { x: (p[11].x + p[12].x) / 2, y: (p[11].y + p[12].y) / 2 - size * 0.02 } as Landmark, head = { x: (p[7].x + p[8].x) / 2, y: (p[7].y + p[8].y) / 2 } as Landmark;
  ctx.strokeStyle = '#2d3e66'; line(neck, head, 0.105);
  ctx.save();
  ctx.translate(head.x + (p[0].x - head.x) * 0.25, head.y - size * 0.045); ctx.rotate(Math.atan2(head.x - neck.x, neck.y - head.y) * 0.5);
  ctx.fillStyle = '#3f5384'; ctx.beginPath(); ctx.ellipse(0, 0, size * 0.088, size * 0.118, 0, 0, 7); ctx.fill();
  ctx.restore();
  // The weight: a bar across the back, or a dumbbell in each hand.
  ctx.strokeStyle = '#8d97b3';
  if (exercise === 'squat') {
    const [l, r] = [p[15], p[16]], dx = (l.x - r.x) * 0.75, dy = (l.y - r.y) * 0.75, ends = [{ x: l.x + dx, y: l.y + dy }, { x: r.x - dx, y: r.y - dy }] as Landmark[];
    line(ends[0], ends[1], 0.022);
    for (const e of ends) { ctx.fillStyle = '#59658a'; ctx.beginPath(); ctx.ellipse(e.x, e.y, size * 0.06, size * 0.17, 0, 0, 7); ctx.fill(); }
  } else for (const i of [15, 16]) {
    line({ ...p[i], x: p[i].x - size * 0.09 }, { ...p[i], x: p[i].x + size * 0.09 }, 0.03);
    for (const k of [-0.09, 0.09]) { const x = p[i].x + k * size; line({ ...p[i], x, y: p[i].y - size * 0.035 }, { ...p[i], x, y: p[i].y + size * 0.035 }, 0.045); }
  }
}
