// Writes the numbers the rep model reads for every frame of recorded sets, ready for train.py.
//   node eval/model/looks.mjs folder [folder...] [--turned=3]
// The folders are made by eval/track.py. Each clip gets a .looks file next to it, and with --turned a few more as if the camera stood somewhere else.
import { writeFileSync } from 'node:fs';
import { runnerImport } from 'vite';

const root = new URL('../..', import.meta.url).pathname, load = async f => (await runnerImport(root + f, { root, logLevel: 'error' })).module;
const { clips } = await load('eval/count.ts'), { Looker, LOOKS, MIRRORED } = await load('src/engine/look.ts'), { Clean } = await load('src/engine/clean.ts'), { scaleOf } = await load('src/engine/features.ts');
const args = process.argv.slice(2), turned = +(args.find(a => a.startsWith('--turned='))?.slice(9) ?? 0);

/** The same body seen from further round, `by` radians. The hips stay where the picture had them. */
function turn({ t, world, image }, by) {
  const c = Math.cos(by), s = Math.sin(by), k = scaleOf(image, world), mid = a => (image[23][a] + image[24][a]) / 2, hx = mid('x'), hy = mid('y');
  const w = world.map(p => ({ x: p.x * c + p.z * s, y: p.y, z: p.z * c - p.x * s, visibility: p.visibility }));
  return { t, world: w, image: w.map(p => ({ x: hx + p.x * k, y: hy + p.y * k, z: p.z * k, visibility: p.visibility })) };
}
let seed = 5; const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
for (const folder of args.filter(a => !a.startsWith('--'))) {
  const list = clips(folder);
  for (const c of list) for (let v = 0; v <= turned; v++) {
    const clean = new Clean(), looker = new Looker(), out = new Float32Array(c.frames.length * (LOOKS + 1)), by = v ? (random() - 0.5) * 1.6 : 0;
    c.frames.forEach((raw, i) => { const f = clean.apply(v ? turn(raw, by) : raw); out[i * (LOOKS + 1)] = f.t; out.set(looker.read(f), i * (LOOKS + 1) + 1); });
    writeFileSync(`${folder}/${c.id}.looks${v || ''}`, new Uint8Array(out.buffer));
  }
  writeFileSync(`${folder}/looks.txt`, JSON.stringify({ looks: LOOKS, mirrored: MIRRORED, turned })); console.log(`${folder}: ${list.length} clips, ${LOOKS} numbers a frame`);
}
