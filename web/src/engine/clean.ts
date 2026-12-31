// Repairs what the tracker gets wrong before anything else sees it: a front taken for a back, swapped legs, joints that
// teleport, jitter, and a camera that isn't level.
import { Quaternion, Vector3 } from 'three';
import { PoseFilter } from './filter';
import { scaleOf } from './features';
import { angleAt, mid, type Frame, type Landmark } from './geometry';

const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const LEGS = [23, 24, 25, 26, 27, 28, 29, 30, 31, 32], ARMS = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22], other = (i: number) => (i % 2 ? i + 1 : i - 1);

const TWIN = (i: number) => (i === 0 ? 0 : i <= 3 ? i + 3 : i <= 6 ? i - 3 : other(i)), FRAME = [11, 12, 13, 14, 23, 24, 25, 26];
const mirrored = (f: Frame): Frame => ({ ...f, image: f.image.map((_, i) => f.image[TWIN(i)]), world: f.world.map((_, i) => { const p = f.world[TWIN(i)]; return { ...p, z: -p.z }; }), ...(f.hands && { hands: [f.hands[1], f.hands[0]] }), ...(f.curl && { curl: [f.curl[1], f.curl[0]] }) });

/** The tracker sometimes takes your front for your back for a moment. The picture looks exactly the same with left and right
 *  swapped and near and far reversed, so it can be undone. A real turn passes through a side view and goes straight through. */
export class Facing {
  private was: Landmark[] | null = null; private t = 0; private reversed = 0;
  /** Seconds the tracker has to insist before it's believed. Every time it takes a flip back, it's believed less. */
  private patience = 0.7;
  apply(f: Frame): Frame {
    const dt = f.t - this.t; this.t = f.t;
    if (!this.was || dt > 0.4 || dt <= 0) { this.reversed = 0; this.patience = 0.7; return this.keep(f); }
    const far = (g: Frame) => FRAME.reduce((s, i) => s + Math.hypot(g.world[i].x - this.was![i].x, g.world[i].y - this.was![i].y, g.world[i].z - this.was![i].z), 0) / FRAME.length;
    const twin = mirrored(f), [now, then] = this.reversed ? [twin, f] : [f, twin], jump = far(now);
    if (jump > 0.1 + 0.6 * dt && far(then) < jump / 2) { if (this.reversed) { this.reversed = 0; this.patience = Math.min(3, this.patience + 0.6); return this.keep(f); } this.reversed = dt; return this.keep(twin); }
    if (!this.reversed) return this.keep(f);
    if ((this.reversed += dt) < this.patience) return this.keep(twin);
    this.reversed = 0; this.patience = 0.7; return this.keep(f);
  }
  private keep(f: Frame): Frame { this.was = f.world; return f; }
}

/** When one leg hides the other, the tracker often mixes up left and right for a moment. Feet that were standing still
 *  give it away: they can't trade places, and they can't both slide along the floor. */
export class Untangle {
  private was: Frame | null = null; private size = 0;
  /** Where the feet have been standing, in the picture, and for how long. */
  private home: [Landmark, Landmark] | null = null; private stood = 0;
  private tangled = 0; private crossed = 0; private lost: number[] = Array(33).fill(0);

  apply(f: Frame): Frame {
    const { was } = this, dt = was ? f.t - was.t : 9, size = scaleOf(f.image, f.world);
    if (!was || dt > 0.4 || dt <= 0) { this.was = f; this.size = size; this.home = null; this.stood = this.tangled = this.crossed = 0; this.lost.fill(0); return f; }
    this.size += (size - this.size) * 0.1;
    const image = [...f.image], world = [...f.world], gap = (a: Landmark, b: Landmark) => Math.hypot(a.x - b.x, a.y - b.y) / this.size;
    const exchange = () => { for (const i of LEGS) { image[i] = f.image[other(i)]; world[i] = f.world[other(i)]; } };
    /** Leaves a point where it was in the room while the hips carry on moving. */
    const hips = mid(f.image[23], f.image[24]), hipsWere = mid(was.image[23], was.image[24]);
    const stay = (i: number, at = was.image[i]) => {
      const w = was.world[i], p = was.image[i];
      image[i] = { ...at }; world[i] = { x: w.x + (at.x - hips.x - (p.x - hipsWere.x)) / this.size, y: w.y + (at.y - hips.y - (p.y - hipsWere.y)) / this.size, z: w.z, visibility: w.visibility };
    };

    const [l, r] = [f.image[27], f.image[28]], home = this.home;
    if (home && this.stood > 0.25) {
      const keep = Math.max(gap(l, home[0]), gap(r, home[1])), swap = Math.max(gap(r, home[0]), gap(l, home[1])), apart = gap(home[0], home[1]), rush = Math.min(gap(l, was.image[27]), gap(r, was.image[28])) / dt;
      if (keep < 0.1 || apart < 0.12) { this.crossed = 0; this.tangled = Math.max(0, this.tangled - dt); if (keep >= 0.1) this.stood = 0; }
      else if (swap < 0.11 && this.crossed < 2.5) { exchange(); this.crossed += dt; this.tangled = 0.6; } // after this long, the tracker was right and the start was wrong
      else if (this.tangled > 0 || (this.stood > 0 && rush > 1.5)) {
        // Neither one nor the other: wait for it to make sense, but not for long.
        this.tangled = this.tangled > 0 ? this.tangled - dt : 0.15;
        if (gap(f.image[26], was.image[25]) + gap(f.image[25], was.image[26]) < gap(f.image[25], was.image[25]) + gap(f.image[26], was.image[26])) exchange();
        for (const s of [0, 1]) for (const i of [27, 29, 31]) stay(i + s);
        if (this.tangled <= 0) this.stood = 0;
      } else this.stood = 0;
    }
    if (home && Math.max(gap(image[27], home[0]), gap(image[28], home[1])) < 0.1) { this.stood += dt; for (const s of [0, 1] as const) { home[s].x += (image[27 + s].x - home[s].x) * 0.1; home[s].y += (image[27 + s].y - home[s].y) * 0.1; } }
    else if (this.tangled <= 0) { this.home = [{ ...image[27] }, { ...image[28] }]; this.stood = 0; }

    // Nobody's knee or hand crosses the picture between two frames. Leave it where it was until it makes sense again.
    for (const i of [...LEGS.slice(2), ...ARMS]) {
      const limit = 0.15 + (i < 23 ? 9 : 6) * Math.min(dt, 0.1);
      if (gap(image[i], was.image[i]) > limit && this.lost[i] < 0.25) { this.lost[i] += dt; stay(i); world[i].visibility *= 0.8; } else this.lost[i] = 0;
    }
    return (this.was = { t: f.t, image, world });
  }
}

/** Works out which way is up. A camera tipped back makes everybody lean, so this straightens the picture. Standing
 *  people keep their shoulders over their ankles, which gives the true upright whenever you stand tall. */
export class Level {
  /** Degrees the camera seems to be tipped. */
  tilt = 0;
  private up = new Vector3(0, 1, 0); private last = 0; private sure = 0;
  /** Learns from this picture which way is up, and straightens it. */
  apply(f: Frame): Frame {
    const w = f.world, dt = clamp(f.t - this.last, 0, 0.2); this.last = f.t;
    const seen = Math.min(...[11, 12, 23, 24, 25, 26, 27, 28].map(i => w[i].visibility));
    const straight = [0, 1].every(s => angleAt(w[23 + s], w[25 + s], w[27 + s]) > 160 && angleAt(w[11 + s], w[23 + s], w[25 + s]) > 158);
    if (seen > 0.6 && straight) {
      const a = mid(w[27], w[28]), b = mid(w[11], w[12]), now = new Vector3(b.x - a.x, a.y - b.y, a.z - b.z).normalize();
      if (now.y > 0.82) { this.sure += dt; this.up.lerp(now, 1 - Math.exp(-dt / Math.min(4, 0.3 + this.sure))).normalize(); }
    }
    this.tilt = (this.up.angleTo(UP) * 180) / Math.PI; return this.straighten(f);
  }
  straighten(f: Frame): Frame {
    if (this.tilt < 1) return f;
    const q = new Quaternion().setFromUnitVectors(this.up, UP), v = new Vector3();
    if (this.tilt > 25) q.slerp(new Quaternion(), 1 - 25 / this.tilt);
    return { ...f, world: f.world.map(p => { v.set(p.x, -p.y, -p.z).applyQuaternion(q); return { x: v.x, y: -v.y, z: -v.z, visibility: p.visibility }; }) };
  }
}
const UP = new Vector3(0, 1, 0);

/** Everything together, in the order it has to happen. */
export class Clean {
  readonly level = new Level();
  private facing = new Facing(); private legs = new Untangle(); private steady = new PoseFilter();
  /** The last picture without the smoothing. That makes counting surer, but the athlete smooths his own movement, and with both he'd only be late. */
  fresh: Frame | null = null;
  apply(raw: Frame): Frame {
    const f = this.facing.apply(raw), mended = this.legs.apply(f), more = { ...(f.size && { size: f.size }), ...(f.hands && { hands: f.hands, curl: f.curl }) }, calm = this.level.apply(this.steady.apply(mended));
    this.fresh = { ...this.level.straighten(mended), ...more }; return { ...calm, ...more };
  }
}
