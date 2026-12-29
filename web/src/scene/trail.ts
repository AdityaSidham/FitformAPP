// The way the weight goes in a replay, drawn in the air: this rep in white, the one to aim for in blue. A bar's line runs through the end that's closer to you,
// and only when you look from the side. From the front it would cross the athlete's face and say nothing.
import { Group, Vector3 } from 'three';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { LENGTH } from './bar';
import type { Held } from './hold';

/** Where a weight was at one moment, and which way it lay. */
export type Spot = Held;
type Ways = { mine: Vector3[][]; aim: Vector3[][] };
/** From the bottom up: a dark edge under both lines, then the blue one, then the white one. The width is in the page's pixels. */
const LOOK = { edge: ['#0d1113', 6.4], aim: ['#6aa5ff', 3.4], mine: ['#ffffff', 3.4] } as const;
type Line = keyof typeof LOOK;

/** Every place becomes the middle of itself and its neighbours, which takes the camera's trembling out. The ends stay. */
export const calmer = (path: Vector3[]): Vector3[] => path.map((v, i) => (i && i < path.length - 1 ? path[i - 1].clone().addScaledVector(v, 2).add(path[i + 1]).multiplyScalar(0.25) : v.clone()));
/** One path for every weight, `out` metres along it from its middle. */
const paths = (spots: Spot[][], out: number) => (spots[0] ?? []).map((_, i) => calmer(spots.map(s => new Vector3(out, 0, 0).applyQuaternion(s[i].turn).add(s[i].at))));

export class Trail {
  readonly group = new Group();
  private lines = Object.fromEntries(Object.entries(LOOK).map(([name, [color, linewidth]], i) => {
    // It shows through the body and the plates, like a drawing on top of the film. These settings are the same as for the lines between the dots, so they share one shader.
    const line = new LineSegments2(new LineSegmentsGeometry(), new LineMaterial({ color, linewidth, transparent: true, depthTest: false, toneMapped: false })); line.renderOrder = 6 + i; line.frustumCulled = false; line.geometry.setPositions([0, 0, 0, 0, 0.001, 0]); this.group.add(line); return [name, line];
  })) as unknown as Record<Line, LineSegments2>;
  /** The lines through both ends of the bar. Dumbbells have only one place to run through. */
  private ends: Ways[] = []; private end = -1; private along = new Vector3(); private middle = new Vector3(); private steps = 0; private far = 0; private open = 0;

  constructor() { this.group.visible = false; }
  /** The lines that are up now. */
  get shown(): Ways { return this.ends[this.end] ?? { mine: [], aim: [] }; }
  /** How much of them is drawn, from 0 to 1, and how wide. */
  get drawn() { return this.far; }
  get width() { return (this.lines.mine.material as LineMaterial).linewidth; }

  /** Puts new lines in the air: where the weights were at evenly spaced moments. `bar`: it's one that lies across, not one in each hand. */
  draw(mine: Spot[][], aim: Spot[][], bar: boolean) {
    this.clear(); if (mine.length < 2) return; const first = mine[0][0]; this.steps = mine.length - 1;
    this.ends = (bar ? [LENGTH / 2, -LENGTH / 2] : [0]).map(out => ({ mine: paths(mine, out), aim: paths(aim, out) })); this.along.set(bar ? 1 : 0, 0, 0).applyQuaternion(first.turn); this.middle.copy(first.at);
  }
  clear() { this.ends = []; this.end = -1; this.far = this.open = 0; this.group.visible = false; }
  /** The replay has got this far. The line stays when it starts again. */
  reach(at: number) { if (at > this.far) this.lengthen(at); }
  private lengthen(at: number) { this.far = Math.min(1, at); for (const [name, line] of Object.entries(this.lines)) line.geometry.instanceCount = Math.round(this.far * this.steps) * this.count(name as Line); }
  /** How many lines run side by side. */
  private count(name: Line) { const { mine, aim } = this.shown; return name === 'edge' ? mine.length + aim.length : name === 'mine' ? mine.length : aim.length; }

  /** `eye` is where you look from, and `fine` how many pixels are drawn for each of the page's. */
  tick(dt: number, eye: Vector3, fine: number, quick: boolean) {
    if (!this.ends.length) return;
    const bar = this.ends.length > 1, side = bar ? this.along.dot(eye.clone().sub(this.middle).setY(0).normalize()) : 1, seen = !bar || Math.abs(side) > 0.55, end = side > 0 ? 0 : 1;
    if (end !== this.end && (seen || this.end < 0)) { this.end = end; this.fill(); }
    this.open += ((seen ? 1 : 0) - this.open) * (quick ? 1 : 1 - Math.exp(-9 * dt)); this.group.visible = this.open > 0.03;
    for (const [name, line] of Object.entries(this.lines)) (line.material as LineMaterial).linewidth = LOOK[name as Line][1] * Math.max(fine, 0.8) * this.open;
  }
  /** One step of every line, then the next step, so that any number of steps can be shown. */
  private fill() {
    const { mine, aim } = this.shown;
    for (const [name, all] of Object.entries({ mine, aim, edge: [...aim, ...mine] }) as [Line, Vector3[][]][]) {
      const line = this.lines[name]; line.visible = all.length > 0; if (!all.length) continue;
      const at: number[] = []; for (let i = 0; i < this.steps; i++) for (const p of all) at.push(...p[i].toArray(), ...p[i + 1].toArray());
      line.geometry.dispose(); line.geometry.setPositions(at); // without the first part, three.js never draws more pieces than the line had when it was first drawn
    }
    this.lengthen(this.far);
  }
}
