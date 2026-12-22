// Puts the pose model and its runtime in public/pose, so the site serves everything itself. Runs before dev and build.
import { copyFile, mkdir, rename, stat, writeFile } from 'node:fs/promises';

const MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';
const from = new URL('../node_modules/@mediapipe/tasks-vision/wasm/', import.meta.url), to = new URL('../public/pose/', import.meta.url);
const size = url => stat(url).then(s => s.size, () => 0);

await mkdir(to, { recursive: true });
// The background worker needs the module build, and the page itself needs the other one. A browser only downloads the one it uses.
for (const f of ['vision_wasm_module_internal.js', 'vision_wasm_module_internal.wasm', 'vision_wasm_internal.js', 'vision_wasm_internal.wasm']) if ((await size(new URL(f, from))) !== (await size(new URL(f, to)))) await copyFile(new URL(f, from), new URL(f, to));
const model = new URL('pose_landmarker_full.task', to);
if (!(await size(model))) {
  console.log('Downloading the pose model (9 MB)');
  const r = await fetch(MODEL);
  if (!r.ok) throw new Error(`Could not download the pose model: ${r.status}`);
  await writeFile(new URL('model.part', to), Buffer.from(await r.arrayBuffer()));
  await rename(new URL('model.part', to), model);
}
