// Rounds off a body made of few triangles. Each one becomes four, and the new corners follow the curve the surface already hints at (curved PN edges).
// It happens here, once, so the download stays small.
import { BufferAttribute, BufferGeometry, type InterleavedBufferAttribute, Vector3 } from 'three';

const HARD = 0.86; // a place whose directions disagree more than this is a real edge, such as a hem, and stays straight

/** The numbers of an attribute, one after another. Asking three for each of them again and again takes most of the time. */
const read = (a: BufferAttribute | InterleavedBufferAttribute, w: number) => { const n = a.count, l = new Float64Array(n * w); for (let i = 0, at = 0; i < n; i++) for (let k = 0; k < w; k++) l[at++] = a.getComponent(i, k); return l; };

export function refine(g: BufferGeometry): BufferGeometry {
  const { position, normal, uv, skinIndex, skinWeight } = g.attributes, faces = g.index!.array, n = position.count, blink = g.morphAttributes.position?.[0];
  const P = read(position, 3), N = read(normal, 3), U = read(uv, 2), J = read(skinIndex, 4), W = read(skinWeight, 4), L = blink && read(blink, 3);
  // Corners that share a place must move together, or the skin would crack open where the pictures meet.
  const places = new Map<string, number>(), place = new Int32Array(n), sum = new Float64Array(n * 3), of = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const x = i * 3, key = `${Math.round(P[x] * 2e4)},${Math.round(P[x + 1] * 2e4)},${Math.round(P[x + 2] * 2e4)}`; let at = places.get(key); if (at === undefined) places.set(key, (at = places.size)); place[i] = at;
    const long = Math.hypot(N[x], N[x + 1], N[x + 2]) || 1; of[at]++; for (let k = 0; k < 3; k++) sum[at * 3 + k] += N[x + k] / long;
  }
  for (let at = 0; at < places.size; at++) { const x = at * 3, long = Math.hypot(sum[x], sum[x + 1], sum[x + 2]), by = long / of[at] < HARD ? 0 : 1 / (long || 1); for (let k = 0; k < 3; k++) sum[x + k] *= by; }

  // Every edge gets a corner in its middle, and most edges have two sides.
  const most = n + faces.length, pos = new Float32Array(most * 3), nor = new Float32Array(most * 3), uvs = new Float32Array(most * 2), bones = new Uint8Array(most * 4), pull = new Float32Array(most * 4), lids = L && new Float32Array(most * 3), index = new Uint32Array(faces.length * 4), made = new Map<number, number>();
  pos.set(P); nor.set(N); uvs.set(U); bones.set(J); pull.set(W); if (L) lids!.set(L);
  let end = n; const bone = new Float64Array(8), share = new Float64Array(8);
  const middle = (a: number, b: number): number => {
    const key = Math.min(a, b) * n + Math.max(a, b), old = made.get(key); if (old !== undefined) return old;
    const id = end++, o = id * 3, i = a * 3, j = b * 3, na = place[a] * 3, nb = place[b] * 3; made.set(key, id);
    let da = 0, db = 0; for (let k = 0; k < 3; k++) { const d = P[j + k] - P[i + k]; da += d * sum[na + k]; db += d * sum[nb + k]; }
    for (let k = 0; k < 3; k++) { pos[o + k] = (P[i + k] + P[j + k]) * 0.5 - (sum[na + k] * da) / 8 + (sum[nb + k] * db) / 8; if (L) lids![o + k] = (L[i + k] + L[j + k]) / 2; }
    const x = N[i] + N[j], y = N[i + 1] + N[j + 1], z = N[i + 2] + N[j + 2], long = Math.hypot(x, y, z) || 1; nor[o] = x / long; nor[o + 1] = y / long; nor[o + 2] = z / long;
    uvs[id * 2] = (U[a * 2] + U[b * 2]) / 2; uvs[id * 2 + 1] = (U[a * 2 + 1] + U[b * 2 + 1]) / 2;
    // The four bones that pull hardest at both ends together, hardest first.
    let of = 0; for (const c of [a, b]) for (let k = c * 4; k < c * 4 + 4; k++) { if (!W[k]) continue; let at = 0; while (at < of && bone[at] !== J[k]) at++; if (at === of) { bone[of] = J[k]; share[of++] = 0; } share[at] += W[k]; }
    for (let k = 1; k < of; k++) { const w = share[k], f = bone[k]; let at = k; while (at && (share[at - 1] < w || (share[at - 1] === w && bone[at - 1] > f))) { share[at] = share[at - 1]; bone[at] = bone[at - 1]; at--; } share[at] = w; bone[at] = f; }
    let all = 0; const few = Math.min(of, 4); for (let k = 0; k < few; k++) all += share[k]; for (let k = 0; k < few; k++) { bones[id * 4 + k] = bone[k]; pull[id * 4 + k] = share[k] / all; }
    return id;
  };
  for (let i = 0, at = 0; i < faces.length; i += 3) { const a = faces[i], b = faces[i + 1], c = faces[i + 2], x = middle(a, b), y = middle(b, c), z = middle(c, a); index[at++] = a; index[at++] = x; index[at++] = z; index[at++] = x; index[at++] = b; index[at++] = y; index[at++] = z; index[at++] = y; index[at++] = c; index[at++] = x; index[at++] = y; index[at++] = z; }

  const out = new BufferGeometry(), put = (name: string, list: Float32Array | Uint8Array, size: number) => out.setAttribute(name, new BufferAttribute(list.slice(0, end * size), size));
  put('position', pos, 3); put('normal', nor, 3); put('uv', uvs, 2); put('skinWeight', pull, 4); put('skinIndex', bones, 4);
  out.setIndex(new BufferAttribute(end > 65535 ? index : new Uint16Array(index), 1));
  if (lids) { out.morphAttributes.position = [new BufferAttribute(lids.slice(0, end * 3), 3)]; out.morphTargetsRelative = g.morphTargetsRelative; }
  return out;
}

/** The outline to keep weights outside: the simple body's edges, bent only where rounding moved them more than `least` metres. That's a third of the whole round body's points. */
export function outline(simple: BufferGeometry, round: BufferGeometry, size: number, least = 0.002) {
  const f = simple.index!.array, h = round.index!.array, n = simple.attributes.position.count, p = round.attributes.position, used = new Map<number, number>(), edges: number[] = [], extra: number[] = [], done = new Set<number>(), a = new Vector3(), b = new Vector3(), m = new Vector3();
  for (let t = 0; t < f.length; t += 3) for (const [k, l, at] of [[0, 1, 1], [1, 2, 5], [2, 0, 2]]) {
    const i = f[t + k], j = f[t + l], mid = h[t * 4 + at]; if (done.has(mid)) continue; done.add(mid);
    const off = m.fromBufferAttribute(p, mid).distanceTo(a.fromBufferAttribute(p, i).add(b.fromBufferAttribute(p, j)).multiplyScalar(0.5)) * size;
    if (off <= least) { edges.push(i, j); continue; }
    if (!used.has(mid)) { used.set(mid, n + extra.length); extra.push(mid); }
    edges.push(i, used.get(mid)!, used.get(mid)!, j);
  }
  const keep = [...Array(n).keys(), ...extra], read = (name: string, w: number, by = 1) => Float32Array.from({ length: keep.length * w }, (_, i) => round.attributes[name].getComponent(keep[Math.floor(i / w)], i % w) * by);
  return { points: read('position', 3, size), bones: read('skinIndex', 4), weights: read('skinWeight', 4), edges };
}
