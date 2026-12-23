// Reads an athlete's mesh file without a browser, for tests that need the real surface.
import { readFileSync } from 'node:fs';
import { Surface } from '../src/engine/contact';
import type { Build } from '../src/engine/skeleton';

export function skinOf(build: Build): Surface {
  const f = readFileSync(new URL(`../public/body/${build}.glb`, import.meta.url)), n = f.readUInt32LE(12), j = JSON.parse(f.subarray(20, 20 + n).toString()), from = 28 + n;
  const read = (i: number, size: number) => {
    const a = j.accessors[i], view = j.bufferViews[a.bufferView], at = from + (view.byteOffset ?? 0) + (a.byteOffset ?? 0), wide = { 5121: 1, 5123: 2, 5126: 4 }[a.componentType as 5121]!, step = view.byteStride ?? wide * size, out: number[] = [];
    for (let k = 0; k < a.count; k++) for (let c = 0; c < size; c++) { const o = at + k * step + c * wide; out.push(wide === 1 ? f.readUInt8(o) / (a.normalized ? 255 : 1) : wide === 2 ? f.readUInt16LE(o) : f.readFloatLE(o)); }
    return out;
  };
  const p = j.meshes[0].primitives[0], skin = j.skins[0], scale = read(skin.inverseBindMatrices, 16)[0];
  return new Surface(build, { points: read(p.attributes.POSITION, 3).map(x => x * scale), bones: read(p.attributes.JOINTS_0, 4), weights: read(p.attributes.WEIGHTS_0, 4), names: skin.joints.map((k: number) => j.nodes[k].name), faces: read(p.indices, 1) });
}
