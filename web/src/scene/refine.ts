// Rounds off a body made of few triangles. Each one becomes four, and the new corners follow the curve the surface already hints at (curved PN edges).
// It happens here, once, so the download stays small.
import { BufferAttribute, BufferGeometry, Vector3 } from 'three';

const HARD = 0.86; // a place whose directions disagree more than this is a real edge, such as a hem, and stays straight

export function refine(g: BufferGeometry): BufferGeometry {
  const { position: P, normal: N, uv: U, skinIndex: J, skinWeight: W } = g.attributes, faces = g.index!.array, n = P.count, lids = g.morphAttributes.position?.[0];
  // Corners that share a place must move together, or the skin would crack open where the pictures meet.
  const places = new Map<string, { sum: Vector3; of: number }>(), place = Array.from({ length: n }, (_, i) => {
    const key = [P.getX(i), P.getY(i), P.getZ(i)].map(x => Math.round(x * 2e4)).join(); let at = places.get(key); if (!at) places.set(key, (at = { sum: new Vector3(), of: 0 }));
    at.sum.add(new Vector3(N.getX(i), N.getY(i), N.getZ(i)).normalize()); at.of++; return at;
  });
  for (const at of places.values()) { if (at.sum.length() / at.of < HARD) at.sum.set(0, 0, 0); else at.sum.normalize(); }

  const pos: number[] = [], nor: number[] = [], uv: number[] = [], bones: number[] = [], pull: number[] = [], blink: number[] = [], index: number[] = [], made = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    pos.push(P.getX(i), P.getY(i), P.getZ(i)); nor.push(N.getX(i), N.getY(i), N.getZ(i)); uv.push(U.getX(i), U.getY(i)); if (lids) blink.push(lids.getX(i), lids.getY(i), lids.getZ(i));
    for (let k = 0; k < 4; k++) { bones.push(J.getComponent(i, k)); pull.push(W.getComponent(i, k)); }
  }
  const a3 = new Vector3(), b3 = new Vector3(), d = new Vector3(), at = new Vector3();
  const middle = (a: number, b: number): number => {
    const key = Math.min(a, b) * n + Math.max(a, b), old = made.get(key); if (old !== undefined) return old;
    const id = pos.length / 3, na = place[a].sum, nb = place[b].sum; made.set(key, id);
    a3.fromBufferAttribute(P, a); b3.fromBufferAttribute(P, b); d.subVectors(b3, a3);
    at.addVectors(a3, b3).multiplyScalar(0.5).addScaledVector(na, -d.dot(na) / 8).addScaledVector(nb, d.dot(nb) / 8); pos.push(at.x, at.y, at.z);
    at.set(N.getX(a) + N.getX(b), N.getY(a) + N.getY(b), N.getZ(a) + N.getZ(b)).normalize(); nor.push(at.x, at.y, at.z);
    uv.push((U.getX(a) + U.getX(b)) / 2, (U.getY(a) + U.getY(b)) / 2); if (lids) for (let k = 0; k < 3; k++) blink.push((lids.getComponent(a, k) + lids.getComponent(b, k)) / 2);
    const share = new Map<number, number>(); for (const i of [a, b]) for (let k = 0; k < 4; k++) { const w = W.getComponent(i, k); if (w) share.set(J.getComponent(i, k), (share.get(J.getComponent(i, k)) ?? 0) + w); }
    const best = [...share].sort((x, y) => y[1] - x[1] || x[0] - y[0]).slice(0, 4), sum = best.reduce((s, [, w]) => s + w, 0); for (let k = 0; k < 4; k++) { bones.push(best[k]?.[0] ?? 0); pull.push((best[k]?.[1] ?? 0) / sum); }
    return id;
  };
  for (let i = 0; i < faces.length; i += 3) { const [a, b, c] = [faces[i], faces[i + 1], faces[i + 2]], x = middle(a, b), y = middle(b, c), z = middle(c, a); index.push(a, x, z, x, b, y, z, y, c, x, y, z); }

  const out = new BufferGeometry(), put = (name: string, list: number[], size: number) => out.setAttribute(name, new BufferAttribute(new Float32Array(list), size));
  put('position', pos, 3); put('normal', nor, 3); put('uv', uv, 2); put('skinWeight', pull, 4); out.setAttribute('skinIndex', new BufferAttribute(new Uint8Array(bones), 4));
  out.setIndex(new BufferAttribute(pos.length / 3 > 65535 ? new Uint32Array(index) : new Uint16Array(index), 1));
  if (lids) { out.morphAttributes.position = [new BufferAttribute(new Float32Array(blink), 3)]; out.morphTargetsRelative = g.morphTargetsRelative; }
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
