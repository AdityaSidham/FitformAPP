// The weight: a competition barbell that loads itself, or a pair of dumbbells.
import { BoxGeometry, CanvasTexture, CircleGeometry, Color, CylinderGeometry, Group, LatheGeometry, type Material, Mesh, MeshDepthMaterial, MeshStandardMaterial, type Object3D, RepeatWrapping, RGBADepthPacking, SRGBColorSpace, Vector2 } from 'three';
import { rising } from './rise';

/** Kilograms, colour, radius and thickness in metres. These are the real competition sizes and colours. */
export const PLATES = [
  { kg: 25, colour: '#d6202e', r: 0.225, w: 0.062, ink: '#f4f6f5' }, { kg: 20, colour: '#1d5fd1', r: 0.225, w: 0.054, ink: '#f4f6f5' }, { kg: 15, colour: '#f5b91a', r: 0.225, w: 0.044, ink: '#20262a' },
  { kg: 10, colour: '#1f8f4e', r: 0.225, w: 0.034, ink: '#f4f6f5' }, { kg: 5, colour: '#e9edec', r: 0.115, w: 0.026, ink: '#20262a' }, { kg: 2.5, colour: '#d6202e', r: 0.105, w: 0.019, ink: '#f4f6f5' }, { kg: 1.25, colour: '#98a2a6', r: 0.08, w: 0.014, ink: '#20262a' },
] as const;
export const EMPTY_BAR = 20;

/** The plates for one side of the bar, biggest first. */
export function platesFor(total: number): number[] {
  let left = Math.max(0, total - EMPTY_BAR) / 2;
  return PLATES.flatMap(({ kg }, i) => { const n = Math.floor(left / kg + 1e-6); left -= n * kg; return Array<number>(n).fill(i); });
}

/** How high the middle of the bar is when it lies on the floor. */
export const rimOf = (total: number): number => PLATES[platesFor(total)[0]]?.r ?? 0.026;
/** A dumbbell's ends: how thick they are, how long, and how far their middles are from the hand. */
export function sizeOf(kg: number) { const w = 0.035 + 0.0026 * kg ** 0.75; return { size: 0.036 + 0.0151 * Math.cbrt(kg), w, out: 0.066 + w / 2 }; }

/** The barbell fills in along with the athlete, shadow and all. */
const filling = <T extends Material>(m: T, light = true): T => { m.onBeforeCompile = shader => { rising(shader, light); }; return m; }, shade = filling(new MeshDepthMaterial({ depthPacking: RGBADepthPacking }), false);
const steel = filling(new MeshStandardMaterial({ color: '#c3cacc', metalness: 1, roughness: 0.24 }));
const dark = filling(new MeshStandardMaterial({ color: '#4a5257', metalness: 0.9, roughness: 0.42 }));
let knurl: MeshStandardMaterial | undefined;
function knurled() {
  if (knurl) return knurl;
  const c = Object.assign(document.createElement('canvas'), { width: 64, height: 64 }), x = c.getContext('2d')!;
  x.fillStyle = '#888'; x.fillRect(0, 0, 64, 64); x.strokeStyle = '#222'; x.lineWidth = 5;
  for (let i = -64; i < 128; i += 16) { x.beginPath(); x.moveTo(i, 0); x.lineTo(i + 64, 64); x.moveTo(i + 64, 0); x.lineTo(i, 64); x.stroke(); }
  const t = new CanvasTexture(c); t.wrapS = t.wrapT = RepeatWrapping; t.repeat.set(5, 26);
  return (knurl = filling(new MeshStandardMaterial({ color: '#aeb6b9', metalness: 1, roughness: 0.42, bumpMap: t, bumpScale: 0.6 })));
}

const faces = new Map<number, MeshStandardMaterial[]>();
function plateLook(i: number) {
  if (faces.has(i)) return faces.get(i)!;
  const { kg, colour, ink } = PLATES[i], size = 512, c = Object.assign(document.createElement('canvas'), { width: size, height: size }), x = c.getContext('2d')!;
  x.fillStyle = colour; x.fillRect(0, 0, size, size);
  x.translate(size / 2, size / 2); x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillStyle = ink;
  const ring = (text: string, r: number, px: number, turn: number) => {
    x.font = `800 ${px}px "Anybody Variable", "Arial Black", sans-serif`;
    const wide = [...text].map(ch => x.measureText(ch).width + px * 0.06), all = wide.reduce((a, b) => a + b, 0) / r;
    let a = turn - all / 2;
    [...text].forEach((ch, k) => { a += wide[k] / r / 2; x.save(); x.rotate(a); x.fillText(ch, 0, -r); x.restore(); a += wide[k] / r / 2; });
  };
  ring(String(kg), size * 0.345, size * 0.135, 0); ring(String(kg), size * 0.345, size * 0.135, Math.PI);
  ring('FitForm', size * 0.345, size * 0.07, Math.PI / 2); ring('FitForm', size * 0.345, size * 0.07, -Math.PI / 2);
  x.strokeStyle = ink; x.globalAlpha = 0.55; x.lineWidth = size * 0.006; x.beginPath(); x.arc(0, 0, size * 0.435, 0, 7); x.stroke();
  const t = new CanvasTexture(c); t.colorSpace = SRGBColorSpace; t.anisotropy = 8;
  const look = [filling(new MeshStandardMaterial({ color: new Color(colour), roughness: 0.62 })), filling(new MeshStandardMaterial({ map: t, roughness: 0.58 }))];
  faces.set(i, look);
  return look;
}

function makePlate(i: number): Group {
  const { r, w } = PLATES[i], h = w / 2, g = new Group(), [side, face] = plateLook(i), hub = Math.min(0.062, r * 0.42);
  // A bumper plate in section: a rounded rim, a step down to the face, and a steel hub.
  const rim = new LatheGeometry([[r * 0.9, -h * 0.72], [r * 0.91, -h], [r * 0.975, -h], [r, -h * 0.72], [r, h * 0.72], [r * 0.975, h], [r * 0.91, h], [r * 0.9, h * 0.72]].map(([a, b]) => new Vector2(a, b)), 72);
  g.add(new Mesh(rim, side));
  for (const s of [-1, 1]) {
    const disc = new Mesh(new CircleGeometry(r * 0.905, 64), face);
    disc.rotation.x = s * -Math.PI / 2; disc.position.y = s * h * 0.74;
    const ring = new Mesh(new CylinderGeometry(hub, hub * 1.08, h * 0.3, 48), steel);
    ring.position.y = s * h * 0.86; ring.rotation.x = s < 0 ? Math.PI : 0;
    g.add(disc, ring);
  }
  g.rotation.z = -Math.PI / 2;
  const out = new Group(); out.add(g);
  out.traverse(o => { if (o instanceof Mesh) { o.castShadow = o.receiveShadow = true; o.customDepthMaterial = shade; } });
  return out;
}

const COLLAR = 0.655; export const LENGTH = 2.2; // half the space between the collars, and the whole bar
const rod = (r: number, l: number, m: MeshStandardMaterial, x = 0) => { const o = new Mesh(new CylinderGeometry(r, r, l, 28), m); o.rotation.z = Math.PI / 2; o.position.x = x; o.castShadow = o.receiveShadow = true; return o; };

interface Loaded { plate: Group; clip: boolean; home: number; x: number; v: number; leaving: boolean }

/** A barbell lying along x, centred on its middle. */
export class Barbell {
  readonly group = new Group();
  private sides: { sign: 1 | -1; loaded: Loaded[]; clip: Group }[] = [];
  private kinds: number[] = [];
  constructor() {
    this.group.add(rod(0.014, COLLAR * 2, steel), ...[-1, 1].flatMap(s => [rod(0.0146, 0.38, knurled(), s * 0.38), rod(0.036, 0.03, steel, s * (COLLAR + 0.015)), rod(0.025, LENGTH / 2 - COLLAR - 0.03, steel, s * (COLLAR + 0.03 + (LENGTH / 2 - COLLAR - 0.03) / 2)), rod(0.0252, 0.006, dark, s * (LENGTH / 2 - 0.004))]), rod(0.0146, 0.12, knurled()));
    for (const sign of [1, -1] as const) {
      const clip = new Group(); clip.add(rod(0.04, 0.035, dark), rod(0.047, 0.012, steel, sign * -0.012));
      const lever = new Mesh(new BoxGeometry(0.016, 0.07, 0.016), steel); lever.position.y = 0.055; lever.castShadow = true; clip.add(lever);
      this.group.add(clip);
      this.sides.push({ sign, loaded: [], clip });
    }
    this.group.traverse(o => { if (o instanceof Mesh) o.customDepthMaterial = shade; }); this.load(EMPTY_BAR, true);
  }

  /** Slides plates on or off to reach `total` kilograms. */
  load(total: number, atOnce = false) {
    const want = platesFor(total);
    let same = 0;
    while (same < want.length && want[same] === this.kinds[same]) same++;
    this.kinds = want;
    for (const side of this.sides) {
      const now = side.loaded.filter(l => !l.leaving);
      now.slice(same).forEach(l => { l.leaving = true; l.home = LENGTH / 2 + 0.35; });
      let edge = COLLAR + 0.03;
      want.forEach((kind, k) => {
        const w = PLATES[kind].w, home = edge + w / 2;
        edge += w + 0.0015;
        if (k < same) { now[k].home = home; return; }
        const plate = makePlate(kind);
        if (side.sign < 0) plate.rotation.y = Math.PI;
        this.group.add(plate);
        side.loaded.push({ plate, clip: false, home, x: atOnce ? home : LENGTH / 2 + 0.3 + k * 0.06, v: 0, leaving: false });
      });
      side.clip.userData.home = edge + 0.02;
      if (atOnce) {
        side.clip.position.x = side.sign * (edge + 0.02);
        for (const l of side.loaded) if (l.leaving) this.group.remove(l.plate); else { l.x = l.home; l.v = 0; }
        side.loaded = side.loaded.filter(l => !l.leaving);
      }
    }
    if (atOnce) this.tick(0);
  }

  /** A copy that's fully loaded, however far the plates on this one have come. */
  copy(): Group {
    const g = this.group.clone(true), twin = (o: Object3D) => g.children[this.group.children.indexOf(o)], off: Object3D[] = [];
    for (const { sign, loaded, clip } of this.sides) {
      twin(clip).position.x = sign * (clip.userData.home as number);
      for (const l of loaded) { const p = twin(l.plate); if (l.leaving) off.push(p); p.position.x = sign * l.home; p.scale.setScalar(1); }
    }
    return g.remove(...off);
  }

  /** Moves the plates. True while anything is still sliding. */
  tick(dt: number): boolean {
    let moving = false;
    const step = Math.min(dt, 1 / 30);
    for (const side of this.sides) {
      for (const l of side.loaded) {
        l.v += ((l.home - l.x) * 260 - l.v * 26) * step; l.x += l.v * step;
        if (Math.abs(l.home - l.x) + Math.abs(l.v) > 0.0004) moving = true;
        l.plate.position.x = side.sign * l.x;
        const off = Math.max(0, l.x - LENGTH / 2);
        l.plate.scale.setScalar(Math.max(0.001, 1 - off * 3.4));
      }
      for (const l of side.loaded.filter(l => l.leaving && l.x > LENGTH / 2 + 0.29)) this.group.remove(l.plate);
      side.loaded = side.loaded.filter(l => !(l.leaving && l.x > LENGTH / 2 + 0.29));
      const c = side.clip.position, to = side.sign * (side.clip.userData.home as number);
      c.x += (to - c.x) * Math.min(1, dt * 12);
    }
    return moving;
  }
}

/** One dumbbell lying along x. Its heads grow with the weight, and its bands carry the plate colour nearest to it. */
export function makeDumbbell(kg: number): Group {
  const g = new Group(), { size: r, w, out } = sizeOf(kg), band = [...PLATES].reverse().find(p => p.kg >= kg / 2) ?? PLATES[0];
  const black = new MeshStandardMaterial({ color: '#2c3337', roughness: 0.68 }), tint = new MeshStandardMaterial({ color: band.colour, roughness: 0.5 });
  g.add(rod(0.0155, 0.14, knurled()));
  for (const s of [-1, 1]) {
    const x = s * out, head = new Mesh(new LatheGeometry([[0, -w / 2], [r * 0.86, -w / 2], [r, -w * 0.32], [r, w * 0.32], [r * 0.86, w / 2], [0, w / 2]].map(([a, b]) => new Vector2(a, b)), 48), black);
    head.rotation.z = Math.PI / 2; head.position.x = x;
    const ring = rod(r * 1.012, w * 0.2, tint, x), cap = rod(r * 0.5, 0.004, steel, x + s * w / 2);
    g.add(head, ring, cap);
  }
  g.traverse(o => { if (o instanceof Mesh) o.castShadow = o.receiveShadow = true; });
  return g;
}
