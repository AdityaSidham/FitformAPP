import { describe, expect, it } from 'vitest';
import type { ExerciseId } from '../src/engine/exercises';
import { EXERCISES } from '../src/engine/exercises';
import { PEAK, film, perform, still, type ScriptedRep } from '../src/engine/figure';
import { angleAt, type Frame } from '../src/engine/geometry';
import { Eyes, Person } from '../src/engine/person';
import { VIEW } from './wrong';

const CAM = { yaw: 20, width: 640, height: 720 }, FPS = 25;
const see = (f: Frame, by: number, ...only: number[]): Frame => ({ ...f, size: f.size ?? [640, 720], world: f.world.map((p, i) => (only.length && !only.includes(i) ? p : { ...p, visibility: by })) });
const stand = (t: number, by = 0.95) => see(film(t, still('squat'), CAM), by);
/** Feeds frames in. Says when it was first sure, how many it believed, and how many it passed on. */
function run(p: Person, from: number, to: number, frame: (t: number, i: number) => Frame | null) { let first = Infinity, used = 0, given = 0, n = 0; for (let i = 0; from + i / FPS < to; i++) { const t = from + i / FPS, f = p.check(t, frame(t, i)); n++; if (f) given++; if (f && !p.doubt) { used++; if (first === Infinity) first = t; } } return { first, used, given, n }; }
const found = (how = (t: number) => stand(t)) => { const p = new Person(); run(p, 0, 2, how); expect(p.state).toBe('sure'); return p; };
let s = 5; const rnd = () => { s = (s * 48271) % 2147483647; return s / 2147483647; };
const moved = (f: Frame, x: number, y: number): Frame => ({ ...f, image: f.image.map(p => ({ ...p, x: p.x + x, y: p.y + y })) });
/** The body turned over in the picture and in the room. */
const tipped = (f: Frame, a: number): Frame => { const c = Math.cos(a), k = Math.sin(a), m = { x: (f.image[23].x + f.image[24].x) / 2, y: (f.image[23].y + f.image[24].y) / 2 }; return { ...f, size: [2000, 2000], world: f.world.map(p => ({ ...p, x: p.x * c - p.y * k, y: p.x * k + p.y * c })), image: f.image.map(p => ({ ...p, x: 1000 + (p.x - m.x) * c - (p.y - m.y) * k, y: 1000 + (p.x - m.x) * k + (p.y - m.y) * c })) }; };

describe('being sure there is somebody', () => {
  it('takes a full second of a clear view', () => {
    const p = new Person(), ring: number[] = []; const { first } = run(p, 0, 2, t => { ring.push(p.sure); return stand(t); });
    expect(first).toBeGreaterThan(0.95); expect(first).toBeLessThan(1.2); expect(p.state).toBe('sure'); expect(p.sure).toBe(1);
    expect(ring.every((x, i) => !i || x >= ring[i - 1])).toBe(true); expect(ring[12]).toBeGreaterThan(0.3); expect(ring[12]).toBeLessThan(0.7);
  });
  it('is never sure of an empty room', () => {
    const p = new Person(); expect(run(p, 0, 5, () => null).given).toBe(0); expect(p.doubt).toBe('nobody'); expect(p.sure).toBe(0);
  });
  it('is never sure when the tracker is only half sure', () => {
    const p = new Person(); expect(run(p, 0, 5, t => stand(t, 0.6)).given).toBe(0); expect(p.doubt).toBe('unsure');
  });
  it('is never sure of a body that keeps jumping about', () => {
    const p = new Person(); expect(run(p, 0, 8, t => moved(stand(t), (rnd() - 0.5) * 500, (rnd() - 0.5) * 300)).given).toBe(0);
  });
  it('is never sure of a body that comes and goes', () => {
    const p = new Person(); expect(run(p, 0, 8, (t, i) => (i % 5 < 3 ? stand(t) : null)).given).toBe(0);
  });
  it('is never sure of something that isn\'t built like a person', () => {
    const p = new Person(), odd = (f: Frame): Frame => { const w = f.world.map(q => ({ ...q })); for (const [k, h] of [[25, 23], [26, 24], [27, 23], [28, 24]]) w[k] = { ...w[k], x: w[h].x + (w[k].x - w[h].x) * 2.6, y: w[h].y + (w[k].y - w[h].y) * 2.6, z: w[h].z + (w[k].z - w[h].z) * 2.6 }; return { ...f, world: w }; };
    expect(run(p, 0, 5, t => odd(stand(t))).given).toBe(0); expect(p.doubt).toBe('odd');
  });
  it('is never sure of somebody standing on their head', () => {
    const p = new Person(); expect(run(p, 0, 5, t => tipped(stand(t), Math.PI)).given).toBe(0);
  });
  it('makes do with head and shoulders when the hips are below the picture', () => {
    const cut = (t: number): Frame => { const f = stand(t); return { ...f, size: [640, Math.min(f.image[23].y, f.image[24].y) - 15] }; };
    expect(run(new Person(), 0, 3, cut).first).toBeLessThan(1.3);
    expect(run(new Person(), 0, 3, t => see(cut(t), 0.3, 0, 1, 2, 3, 4, 5, 6, 7, 8)).used).toBe(0); // but not without a face
  });
});

describe('keeping hold of somebody', () => {
  it('uses every frame of every exercise', () => {
    for (const ex of Object.keys(EXERCISES) as ExerciseId[]) {
      const reps: ScriptedRep[] = Array.from({ length: 3 }, () => ({ peak: PEAK[ex], down: 0.6, up: 0.5 })), cam = { ...CAM, yaw: VIEW[EXERCISES[ex].stand] }, p = new Person();
      const { used, n } = run(p, 0, 5.2, t => ({ ...film(t, (t > 1.5 ? perform(ex, reps, t - 1.5) : null) ?? still(ex), cam), size: [2000, 2000] })); expect(used, ex).toBeGreaterThan(n - 1.2 * FPS);
    }
  });
  it('forgives a view that gets worse, and one blurred moment', () => {
    const p = found(); expect(run(p, 2, 4, t => stand(t, 0.55)).used).toBe(2 * FPS);
    const { used, given } = run(p, 4, 4.6, t => stand(t, 0.2)); expect(used).toBe(0); expect(given).toBe(15); expect(p.state).toBe('sure'); // still counting, but the athlete waits
    expect(run(p, 4.6, 5, t => stand(t)).first).toBeLessThan(4.7);
  });
  it('throws out bodies that can\'t be yours', () => {
    const p = found(); for (const wrong of [(t: number) => tipped(stand(t), 2.6), (t: number) => tipped(stand(t), -1.4), (t: number) => moved(stand(t), 260, 0)]) { const r = run(p, p.at, p.at + 0.25, wrong); expect(r.used).toBe(0); expect(run(p, p.at, p.at + 0.4, t => stand(t)).used).toBeGreaterThan(8); }
  });
  it('lets go after two seconds without you, and finds you again quickly', () => {
    const p = found(); run(p, 2, 3.7, () => null); expect(p.state).toBe('sure'); run(p, 3.7, 4.4, () => null); expect(p.state).toBe('lost'); expect(p.doubt).toBe('nobody');
    const { first } = run(p, 4.4, 6, t => stand(t)); expect(first - 4.4).toBeGreaterThan(0.2); expect(first - 4.4).toBeLessThan(0.6); expect(p.state).toBe('sure');
  });
  it('lets go of a body it can\'t make out for longer, and passes nothing on after that', () => {
    const p = found(); run(p, 2, 4.8, t => stand(t, 0.2)); expect(p.state).toBe('sure'); run(p, 4.8, 5.4, t => stand(t, 0.2)); expect(p.state).toBe('lost'); expect(p.doubt).toBe('unsure');
    expect(run(p, 5.4, 7, t => stand(t, 0.2)).given).toBe(0);
  });
  it('takes your word for it when you say you are there', () => {
    const p = new Person(); p.believe(0); expect(p.state).toBe('sure'); expect(run(p, 0, 1, t => stand(t, 0.5)).used).toBe(FPS); // no second to wait, and no certainty needed
    run(p, 1, 5, () => null); expect(p.state).toBe('lost'); // it still lets go when you leave
  });
  it('never lets go when you told it to carry on anyway', () => {
    const p = new Person(); p.believe(0, true); run(p, 0, 9, t => stand(t, 0.2)); expect(p.state).toBe('sure'); expect(run(p, 9, 10, t => stand(t, 0.2)).given).toBe(FPS);
    p.trusting = false; run(p, 10, 14, t => stand(t, 0.2)); expect(p.state).toBe('lost');
  });
  it('takes the full second again for somebody who turns up somewhere else', () => {
    const p = found(); run(p, 2, 4.5, () => null); const { first } = run(p, 4.5, 7.5, t => ({ ...moved(stand(t), 900, 0), size: [2000, 2000] })); expect(first - 4.5).toBeGreaterThan(0.9);
  });
  it('follows you when you really have moved', () => {
    const p = found(); run(p, 2, 2.4, () => null); expect(run(p, 2.4, 4, t => moved(stand(t), 150, 0)).first).toBeLessThan(3.3);
  });
  it('follows somebody down to the floor', () => {
    // From standing to lying on your back in a second and a half, with a tracker that's less sure of people lying down.
    const p = found(t => tipped(stand(t), 0)), { used, n } = run(p, 2, 6, t => { const k = Math.min(1, (t - 2) / 1.5); return see(tipped(stand(t), -k * Math.PI / 2), 0.95 - 0.35 * k); }); expect(used / n).toBeGreaterThan(0.95);
  });
});

describe('eyes', () => {
  it('see nothing until they are sure, and then a cleaned body', () => {
    const e = new Eyes(); let first = Infinity, n = 0;
    for (let t = 0; t < 3; t += 1 / FPS) { const f = e.look(t, stand(t)); if (f) { n++; first = Math.min(first, t); expect(f.size).toEqual([640, 720]); } }
    expect(first).toBeGreaterThan(0.95); expect(n).toBeGreaterThan(1.8 * FPS); expect(e.person.state).toBe('sure');
    expect(e.look(3.1, null)).toBeNull();
  });
  it('keep a fresh view of you for the athlete, and a calm one for counting', () => {
    const e = new Eyes(), knee = (f: Frame) => angleAt(f.world[23], f.world[25], f.world[27]), calm: number[] = [], fresh: number[] = []; expect(e.look(0, null)).toBeNull(); expect(e.fresh).toBeNull();
    for (let t = 0.04; t < 4; t += 1 / FPS) {
      const raw = see(film(t, (t > 2 && perform('squat', [{ peak: 85, down: 0.9, up: 0.9 }], t - 2)) || still('squat'), CAM), 0.95), f = e.look(t, raw); if (!f) { expect(e.fresh).toBeNull(); continue; }
      expect(e.fresh).toMatchObject({ t: f.t, size: [640, 720] }); calm.push(Math.abs(knee(f) - knee(raw))); fresh.push(Math.abs(knee(e.fresh!) - knee(raw)));
    }
    expect(Math.max(...calm)).toBeGreaterThan(4); expect(Math.max(...fresh)).toBeLessThan(0.01);
    e.look(4.1, null); expect(e.fresh).toBeNull();
  });
  it('clean what they see', () => {
    // The tracker takes your back for your front in a single picture.
    const swap = (f: Frame): Frame => { const w = f.world.map(q => ({ ...q, z: -q.z })), p = [...f.image]; for (const [a, b] of [[11, 12], [13, 14], [15, 16], [23, 24], [25, 26], [27, 28]]) { [w[a], w[b]] = [w[b], w[a]]; [p[a], p[b]] = [p[b], p[a]]; } return { ...f, world: w, image: p }; };
    const e = new Eyes(); for (let t = 0; t < 2; t += 1 / FPS) e.look(t, stand(t)); const was = stand(2), f = e.look(2, swap(was))!;
    expect(Math.hypot(f.world[15].x - was.world[15].x, f.world[15].z - was.world[15].z)).toBeLessThan(0.08);
  });
});
