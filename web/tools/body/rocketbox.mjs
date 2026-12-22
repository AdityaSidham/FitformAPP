// Turns two characters from Microsoft's Rocketbox library (MIT licence) into FitForm's athletes.
//   node tools/body/rocketbox.mjs folder-of-downloads
// The folder needs Sports_Male_04/facial.fbx and Female_Adult_17/facial.fbx, from
// https://github.com/microsoft/Microsoft-Rocketbox (Assets/Avatars/.../Export/<name>_facial.fbx).
// It writes public/body/{man,woman}.glb and src/engine/rig.json. kit.py makes the skin and clothes.
import { readFileSync, writeFileSync } from 'node:fs';
globalThis.window = globalThis; globalThis.document = { createElementNS: () => ({ style: {}, addEventListener() {}, removeEventListener() {} }) }; // three.js looks for a page to load pictures into
const { Matrix3, Matrix4, Vector3 } = await import('three'), { FBXLoader } = await import('three/addons/loaders/FBXLoader.js');

const [downloads] = process.argv.slice(2), web = new URL('../..', import.meta.url).pathname;
if (!downloads) { console.log(readFileSync(new URL(import.meta.url), 'utf8').split('\n').filter(l => l.startsWith('//')).slice(0, 5).join('\n')); process.exit(1); }
/** `extra` is the part of the body's picture with something we leave out: a bracelet. */
const PEOPLE = { man: { name: 'Sports_Male_04' }, woman: { name: 'Female_Adult_17', extra: [0.34, 0.86, 0.54, 1] } };
const smooth = (x, a, b) => { const k = Math.min(1, Math.max(0, (x - a) / (b - a))); return k * k * (3 - 2 * k); };

/** Our bones, in the order rig.json lists them. */
const MIDDLE = ['hips', 'spine', 'chest', 'neck', 'head'], HALF = ['clavicle', 'upperArm', 'upperArm2', 'foreArm', 'foreArm2', 'hand', 'thigh', 'thigh2', 'shin', 'shin2', 'foot', 'toes', ...[1, 2, 3, 4, 5].flatMap(f => [1, 2, 3].map(k => `finger${f}${k}`))];
const BONES = [...MIDDLE, ...['L', 'R'].flatMap(s => HALF.map(b => `${b}.${s}`))];

function person({ name, extra }) {
  const b = readFileSync(`${downloads}/${name}/facial.fbx`), scene = new FBXLoader().parse(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), '');
  scene.updateMatrixWorld(true);
  let mesh; scene.traverse(o => { if (o.isSkinnedMesh) mesh ??= o; });
  const g = mesh.geometry, skeleton = mesh.skeleton, materials = [mesh.material].flat().map(m => m.name.split('_')[1]);
  // Every bone is still where it was when the skin was attached, so any one of them gives the way from the file's axes to ours.
  const toWorld = new Matrix4().multiplyMatrices(skeleton.bones[0].matrixWorld, skeleton.boneInverses[0]).multiply(mesh.bindMatrix).premultiply(new Matrix4().makeScale(0.01, 0.01, 0.01)), turn = new Matrix3().getNormalMatrix(toWorld);
  const joints = Object.fromEntries(skeleton.bones.map(x => [x.name.replace('Bip01_', ''), x.getWorldPosition(new Vector3()).multiplyScalar(0.01)]));

  const n = g.attributes.position.count, at = [], out = [], uv = [], blink = [], which = new Uint8Array(n);
  for (const { start, count, materialIndex } of g.groups) which.fill(materialIndex, start, start + count);
  const lids = ['AU_43_L_EyeClosed', 'AU_43_R_EyeClosed'].map(k => g.morphAttributes.position[mesh.morphTargetDictionary[`blendShape1.${k}`]]), relative = g.morphTargetsRelative;
  for (let i = 0; i < n; i++) {
    const p = new Vector3().fromBufferAttribute(g.attributes.position, i), d = new Vector3();
    for (const m of lids) { const q = new Vector3().fromBufferAttribute(m, i); d.add(relative ? q : q.sub(p)); }
    at.push(p.clone().applyMatrix4(toWorld)); blink.push(d.applyMatrix3(new Matrix3().setFromMatrix4(toWorld)));
    out.push(new Vector3().fromBufferAttribute(g.attributes.normal, i).applyMatrix3(turn).normalize());
    uv.push([g.attributes.uv.getX(i), g.attributes.uv.getY(i)]);
  }
  const floor = Math.min(...at.map(p => p.y)); at.forEach(p => { p.y -= floor; }); Object.values(joints).forEach(p => { p.y -= floor; });

  // Where each of our bones starts. The new ones sit part of the way along a limb.
  const rest = { hips: joints.Pelvis, spine: joints.Spine, chest: joints.Spine1.clone().lerp(joints.Spine2, 0.35), neck: joints.Neck, head: joints.Head };
  const weights = i => [0, 1, 2, 3].map(k => [skeleton.bones[g.attributes.skinIndex.getComponent(i, k)].name.replace('Bip01_', ''), g.attributes.skinWeight.getComponent(i, k)]).filter(([, w]) => w > 0.004);
  for (const s of ['L', 'R']) {
    const j = part => joints[`${s}_${part}`], put = (bone, p) => { rest[`${bone}.${s}`] = p.clone(); };
    put('clavicle', j('Clavicle')); put('upperArm', j('UpperArm')); put('foreArm', j('Forearm')); put('hand', j('Hand')); put('thigh', j('Thigh')); put('shin', j('Calf')); put('foot', j('Foot')); put('toes', j('Toe0'));
    put('upperArm2', j('UpperArm').clone().lerp(j('Forearm'), 0.4)); put('foreArm2', j('Forearm').clone().lerp(j('Hand'), 0.5)); put('thigh2', j('Thigh').clone().lerp(j('Calf'), 0.35)); put('shin2', j('Calf').clone().lerp(j('Foot'), 0.5));
    for (let f = 0; f < 5; f++) ['', '1', '2'].forEach((k, i) => put(`finger${f + 1}${i + 1}`, j(`Finger${f}${k}`)));
  }

  /** Shares a bone's pull between our bones, by how far along the limb the skin is. */
  const along = (p, a, b) => { const d = b.clone().sub(a); return p.clone().sub(a).dot(d) / d.lengthSq(); };
  const share = (bone, p) => {
    if (bone === 'Pelvis' || bone === '') return [['hips', 1]];
    if (bone === 'Spine') return [['spine', 1]];
    if (bone === 'Spine1') return [['spine', 0.4], ['chest', 0.6]];
    if (bone === 'Spine2') return [['chest', 1]];
    if (bone === 'Neck') return [['neck', 1]];
    const m = /^([LR])_(Clavicle|UpperArm|Forearm|Hand|Thigh|Calf|Foot|Toe0|Finger(\d)([12]?))$/.exec(bone);
    if (!m) { if (/^[LR]_(Finger|Toe)/.test(bone)) throw new Error(`Nothing to attach ${bone} to`); return [['head', 1]]; } // everything on the face
    const [, s, part, finger, outer] = m, two = (a, k) => [[`${a}.${s}`, 1 - k], [`${a}2.${s}`, k]], j = name => joints[`${s}_${name}`];
    if (part === 'UpperArm') return two('upperArm', smooth(along(p, j('UpperArm'), j('Forearm')), 0.05, 0.75));
    if (part === 'Forearm') return two('foreArm', smooth(along(p, j('Forearm'), j('Hand')), 0.15, 0.95));
    if (part === 'Thigh') return two('thigh', smooth(along(p, j('Thigh'), j('Calf')), 0.05, 0.7));
    if (part === 'Calf') return two('shin', smooth(along(p, j('Calf'), j('Foot')), 0.3, 1));
    if (finger !== undefined) return [[`finger${+finger + 1}${+outer + 1}.${s}`, 1]];
    return [[`${{ Clavicle: 'clavicle', Hand: 'hand', Foot: 'foot', Toe0: 'toes' }[part]}.${s}`, 1]];
  };

  // One corner for each place, direction and spot on the picture. The hair wisps on their own sheets are left out.
  const seen = new Map(), verts = [], index = [[], []];
  for (let i = 0; i < n; i++) {
    const kind = materials[which[i]], [x, y] = uv[i - (i % 3)]; if (kind === 'opacity' || (extra && kind === 'body' && x > extra[0] && x < extra[2] && 1 - y > extra[1] && 1 - y < extra[3])) continue;
    const head = kind === 'head' ? 1 : 0, p = at[i], o = out[i], key = [head, ...p.toArray().map(v => Math.round(v * 2e4)), ...o.toArray().map(v => Math.round(v * 60)), ...uv[i].map(v => Math.round(v * 8192))].join();
    if (!seen.has(key)) {
      const pull = {}; for (const [b, w] of weights(i)) for (const [mine, k] of share(b, p)) pull[mine] = (pull[mine] ?? 0) + w * k;
      const best = Object.entries(pull).filter(([, w]) => w > 0.004).sort((a, b) => b[1] - a[1]).slice(0, 4), sum = best.reduce((x, [, w]) => x + w, 0);
      seen.set(key, verts.push({ p, o, uv: [uv[i][0] - Math.floor(uv[i][0]), uv[i][1] - Math.floor(uv[i][1])], raw: uv[i], head, blink: blink[i], pull: best.map(([b, w]) => [BONES.indexOf(b), w / sum]) }) - 1);
    }
    index[head].push(seen.get(key));
  }
  return { rest, verts, index: index.flat().filter((_, i, all) => { const t = i - (i % 3); return !(all[t] === all[t + 1] || all[t + 1] === all[t + 2] || all[t] === all[t + 2]); }) };
}

/** A small GLB: one mesh, one skeleton, and closed eyes as a shape to blend to. The body's picture is on the left and the head's on the right. */
function glb({ rest, verts, index }) {
  const parts = [], views = [], accessors = []; let size = 0;
  const add = (data, count, type, componentType, extra = {}, target) => {
    const bytes = Buffer.from(data.buffer, data.byteOffset, data.byteLength), pad = (4 - (bytes.length % 4)) % 4;
    views.push({ buffer: 0, byteOffset: size, byteLength: bytes.length, ...(target && { target }) }); parts.push(bytes, Buffer.alloc(pad)); size += bytes.length + pad;
    return accessors.push({ bufferView: views.length - 1, componentType, count, type, ...extra }) - 1;
  };
  const n = verts.length, P = new Float32Array(n * 3), N = new Int8Array(n * 4), U = new Uint16Array(n * 2), J = new Uint8Array(n * 4), W = new Uint8Array(n * 4), D = [], I = [];
  verts.forEach((v, i) => {
    P.set(v.p.toArray(), i * 3); N.set(v.o.toArray().map(x => Math.round(x * 127)), i * 4);
    U.set([Math.round(((v.uv[0] + v.head) / 2) * 65535), Math.round((1 - v.uv[1]) * 65535)], i * 2);
    let left = 255; v.pull.forEach(([b, w], k) => { const x = k === v.pull.length - 1 ? left : Math.min(left, Math.round(w * 255)); J[i * 4 + k] = b; W[i * 4 + k] = x; left -= x; });
    if (v.blink.length() > 2e-4) { I.push(i); D.push(...v.blink.toArray()); }
  });
  const box = f => [0, 1, 2].map(k => verts.reduce((x, v) => f(x, v.p.getComponent(k)), v0(f)));
  const position = add(P, n, 'VEC3', 5126, { min: box(Math.min), max: box(Math.max) }, 34962), normal = add(N, n, 'VEC3', 5120, { normalized: true }, 34962), tex = add(U, n, 'VEC2', 5123, { normalized: true }, 34962), joints = add(J, n, 'VEC4', 5121, {}, 34962), weights = add(W, n, 'VEC4', 5121, { normalized: true }, 34962);
  views[1].byteStride = 4;
  const indices = add(new Uint16Array(index), index.length, 'SCALAR', 5123, {}, 34963);
  const inverse = new Float32Array(BONES.flatMap(b => new Matrix4().makeTranslation(...rest[b].toArray().map(x => -x)).toArray())), binds = add(inverse, BONES.length, 'MAT4', 5126);
  // Only the eyelids move, so only they are stored.
  const which = add(new Uint16Array(I), I.length, 'SCALAR', 5123), by = add(new Float32Array(D), I.length, 'VEC3', 5126); accessors.splice(which, 2);
  const lids = accessors.push({ componentType: 5126, count: n, type: 'VEC3', min: [0, 1, 2].map(k => Math.min(0, ...D.filter((_, i) => i % 3 === k))), max: [0, 1, 2].map(k => Math.max(0, ...D.filter((_, i) => i % 3 === k))), sparse: { count: I.length, indices: { bufferView: which, componentType: 5123 }, values: { bufferView: by } } }) - 1;
  const json = {
    asset: { version: '2.0', generator: 'FitForm tools/body/rocketbox.mjs', copyright: 'Microsoft Rocketbox, MIT licence' }, extensionsUsed: ['KHR_mesh_quantization'], extensionsRequired: ['KHR_mesh_quantization'],
    scene: 0, scenes: [{ nodes: [0, 1, ...BONES.slice(1).map((_, i) => i + 2)] }],
    nodes: [{ mesh: 0, skin: 0, name: 'body' }, ...BONES.map(b => ({ name: b.replace('.', '_'), translation: rest[b].toArray() }))],
    skins: [{ joints: BONES.map((_, i) => i + 1), inverseBindMatrices: binds }],
    meshes: [{ primitives: [{ attributes: { POSITION: position, NORMAL: normal, TEXCOORD_0: tex, JOINTS_0: joints, WEIGHTS_0: weights }, indices, targets: [{ POSITION: lids }] }], extras: { targetNames: ['blink'] } }],
    buffers: [{ byteLength: size }], bufferViews: views, accessors,
  };
  const text = Buffer.from(JSON.stringify(json)), t = Buffer.concat([text, Buffer.alloc((4 - (text.length % 4)) % 4, 32)]), bin = Buffer.concat(parts), head = Buffer.alloc(20), mark = Buffer.alloc(8);
  head.writeUInt32LE(0x46546c67, 0); head.writeUInt32LE(2, 4); head.writeUInt32LE(28 + t.length + bin.length, 8); head.writeUInt32LE(t.length, 12); head.writeUInt32LE(0x4e4f534a, 16); mark.writeUInt32LE(bin.length, 0); mark.writeUInt32LE(0x004e4942, 4);
  return Buffer.concat([head, t, mark, bin]);
}
const v0 = f => (f === Math.min ? Infinity : -Infinity);

const rig = {};
for (const [build, who] of Object.entries(PEOPLE)) {
  const p = person(who), file = glb(p);
  writeFileSync(`${web}/public/body/${build}.glb`, file);
  rig[build] = Object.fromEntries(BONES.map(b => [b, p.rest[b].toArray().map(x => +x.toFixed(4))]));
  const beyond = p.verts.filter(v => v.raw.some(x => x < -0.001 || x > 1.001)).length;
  console.log(`${build}: ${p.verts.length} corners, ${p.index.length / 3} triangles, ${(file.length / 1024).toFixed(0)} KB, ${Math.max(...p.verts.map(v => v.p.y)).toFixed(3)} m tall${beyond ? `, ${beyond} corners outside the picture` : ''}`);
}
writeFileSync(`${web}/src/engine/rig.json`, JSON.stringify(rig) + '\n');
