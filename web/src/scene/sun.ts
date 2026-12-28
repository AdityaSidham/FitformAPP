// The gym's sun. It stands so far away that its light is as good as parallel, and it only gets in through the windows' panes.
// The numbers come from the program that made the room and its light (tools/rooms/gym.py), so both agree.
import { PerspectiveCamera, Vector3 } from 'three';
import GYM from './gym.json';

const AWAY = 400, WIDE = 8.6; // metres to the sun, and half the width it lights
const to = new Vector3(0, 0.85, 0), from = new Vector3(...(GYM.sun as [number, number, number])).multiplyScalar(AWAY).add(to), angle = Math.atan(WIDE / AWAY);
const eye = new PerspectiveCamera((2 * angle * 180) / Math.PI, 1, AWAY - 24, AWAY + 24);
eye.position.copy(from); eye.lookAt(to); eye.updateMatrixWorld(); eye.updateProjectionMatrix();

type Spot = [number, number];
export const beam = {
  from, to, angle, near: eye.near, far: eye.far, power: GYM.power,
  /** Where a point lies in the sun's picture, from 0 to 1 across and up. */
  onto(p: Vector3): Spot { const q = p.clone().project(eye); return [q.x / 2 + 0.5, q.y / 2 + 0.5]; },
};

/** Every pane the sun gets through, as four corners in its picture. */
export function panes(b: Pick<typeof beam, 'onto'>): Spot[][] {
  const [sx, sy, sz] = GYM.sun, { wall, glass, windows, panes: [across, up], bars: [thin, thick] } = GYM, out: Spot[][] = [];
  // The glass sits back in a deep wall, so one side and the sill take some of the light. The bars are 5 cm deep and shade a little more than their width.
  const side = (-sz / sx) * glass, sill = (-sy / sx) * glass, more = [(0.05 * -sz) / sx, (0.05 * -sy) / sx];
  for (const [z, wide, low, high] of windows) {
    const at = (i: number, n: number, from: number, to: number) => from + ((to - from) * i) / n, half = (i: number, n: number, k: number) => ((i === 0 || i === n || (k === 1 && i === 2) ? thick : thin) + more[k]) / 2;
    for (let i = 0; i < across; i++) for (let j = 0; j < up; j++) {
      const z1 = Math.max(at(i, across, z - wide / 2, z + wide / 2) + half(i, across, 0), z - wide / 2 + side), z2 = at(i + 1, across, z - wide / 2, z + wide / 2) - half(i + 1, across, 0);
      const y1 = Math.max(at(j, up, low, high) + half(j, up, 1), low + sill), y2 = at(j + 1, up, low, high) - half(j + 1, up, 1);
      if (z2 > z1 && y2 > y1) out.push(([[z1, y1], [z2, y1], [z2, y2], [z1, y2]] as Spot[]).map(([u, y]) => b.onto(new Vector3(-wall - glass, y, u))));
    }
  }
  return out;
}
