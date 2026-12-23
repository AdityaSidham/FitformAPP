// Reads an athlete's mesh file without a browser, for tests that need the real surface.
import { readFileSync } from 'node:fs';
import { BufferAttribute, BufferGeometry } from 'three';
import { Surface } from '../src/engine/contact';
import type { Build } from '../src/engine/skeleton';
import { outline, refine } from '../src/scene/refine';

/** The mesh as the file has it. `size` turns its units into metres. */
export function meshOf(build: Build): { g: BufferGeometry; size: number; names: string[] } {
  const f = readFileSync(new URL(`../public/body/${build}.glb`, import.meta.url)), n = f.readUInt32LE(12), j = JSON.parse(f.subarray(20, 20 + n).toString()), from = 28 + n, p = j.meshes[0].primitives[0], g = new BufferGeometry();
  const read = (i: number, size: number) => { const a = j.accessors[i], v = j.bufferViews[a.bufferView], wide = { 5120: 1, 5121: 1, 5123: 2, 5126: 4 }[a.componentType as 5121]!, step = v.byteStride ?? wide * size, top = { 5120: 127, 5121: 255, 5123: 65535, 5126: 1 }[a.componentType as 5121]!;
    return Array.from({ length: a.count * size }, (_, k) => { const o = from + (v.byteOffset ?? 0) + Math.floor(k / size) * step + (k % size) * wide, x = a.componentType === 5120 ? f.readInt8(o) : wide === 1 ? f.readUInt8(o) : wide === 2 ? f.readUInt16LE(o) : f.readFloatLE(o); return a.normalized ? x / top : x; }); };
  for (const [name, key, size] of [['position', 'POSITION', 3], ['normal', 'NORMAL', 3], ['uv', 'TEXCOORD_0', 2], ['skinIndex', 'JOINTS_0', 4], ['skinWeight', 'WEIGHTS_0', 4]] as const) g.setAttribute(name, new BufferAttribute(new Float32Array(read(p.attributes[key], size)), size));
  g.setIndex(read(p.indices, 1)); return { g, size: read(j.skins[0].inverseBindMatrices, 16)[0], names: j.skins[0].joints.map((k: number) => j.nodes[k].name) as string[] };
}

/** The surface that the app keeps weights outside. With `whole`, every point of the round body, for checking. */
export function skinOf(build: Build, whole = false): Surface {
  const { g, size, names } = meshOf(build); return new Surface(build, { ...outline(g, refine(g), size, whole ? -1 : undefined), names });
}
