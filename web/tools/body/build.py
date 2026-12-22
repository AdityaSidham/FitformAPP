#!/usr/bin/env python3
"""Makes the coach's 3D athletes (web/public/body/*.glb) from MakeHuman's public-domain (CC0) body.

    python web/tools/body/build.py      needs numpy; downloads its sources on the first run

Each athlete is one mesh and a small skeleton. The bones all start unrotated, so web/src/scene/athlete.ts can place
each one directly. Their starting points also go to web/src/engine/rig.json, for the pose maths. Clothes aren't in the file: they are drawn by the shader.
"""
import hashlib, json, struct, urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES, OUT = HERE / "sources", HERE.parents[1] / "public" / "body"
FROM = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/"
T = "targets/macrodetails/"
BULK = ["torso/torso-vshape-incr", "torso/torso-muscle-dorsi-incr", "torso/torso-muscle-pectoral-incr", "stomach/stomach-tone-incr"] + [f"armslegs/{s}-{m}-muscle-incr" for s in "lr" for m in ("upperarm", "upperarm-shoulder", "lowerarm", "upperleg", "lowerleg")]
bulk = lambda amount: [("targets/" + b, amount) for b in BULK]
# Each shape is a list of (offsets file, how much of it to use).
SHAPES = {
    "man": [(T + f"{r}-male-young", 1 / 3) for r in ("caucasian", "african", "asian")]
    + [(T + "universal-male-young-maxmuscle-averageweight", 0.72), (T + "universal-male-young-maxmuscle-maxweight", 0.4), (T + "proportions/male-young-maxmuscle-averageweight-idealproportions", 0.75)] + bulk(0.38),
    "woman": [(T + f"{r}-female-young", 1 / 3) for r in ("caucasian", "african", "asian")]
    + [(T + "universal-female-young-maxmuscle-averageweight", 0.62), (T + "universal-female-young-averagemuscle-averageweight", 0.38), (T + "proportions/female-young-maxmuscle-averageweight-idealproportions", 0.5)] + bulk(0.2),
}
FINGERS = {f"finger{f}-{k}": f"finger{f}{k}" for f in range(1, 6) for k in range(1, 4)}
# Our bone: (parent, the MakeHuman bones it stands for, the first of which gives its position)
BONES = {
    "hips": (None, ["spine05", "root", "pelvis.L", "pelvis.R", "special01"]),
    "spine": ("hips", ["spine04", "spine03"]),
    "chest": ("spine", ["spine02", "spine01", "breast.L", "breast.R"]),
    "neck": ("chest", ["neck01", "neck02"]),
    "head": ("neck", ["neck03", "head"]),
}
for s in "LR":
    BONES |= {
        f"clavicle.{s}": ("chest", [f"clavicle.{s}", f"shoulder01.{s}"]),
        f"upperArm.{s}": (f"clavicle.{s}", [f"upperarm01.{s}"]), f"upperArm2.{s}": (f"upperArm.{s}", [f"upperarm02.{s}"]),
        f"foreArm.{s}": (f"upperArm2.{s}", [f"lowerarm01.{s}"]), f"foreArm2.{s}": (f"foreArm.{s}", [f"lowerarm02.{s}"]),
        f"hand.{s}": (f"foreArm2.{s}", [f"wrist.{s}"] + [f"metacarpal{i}.{s}" for i in range(1, 5)]),
        f"thigh.{s}": ("hips", [f"upperleg01.{s}"]), f"thigh2.{s}": (f"thigh.{s}", [f"upperleg02.{s}"]),
        f"shin.{s}": (f"thigh2.{s}", [f"lowerleg01.{s}"]), f"shin2.{s}": (f"shin.{s}", [f"lowerleg02.{s}"]),
        f"foot.{s}": (f"shin2.{s}", [f"foot.{s}"]),
        f"toes.{s}": (f"foot.{s}", [f"toe2-1.{s}"] + [f"toe{i}-{k}.{s}" for i in range(1, 6) for k in range(1, 4) if (i, k) != (2, 1)]),
    }
    BONES |= {f"{ours}.{s}": (f"hand.{s}" if ours.endswith("1") else f"{ours[:-1]}{int(ours[-1]) - 1}.{s}", [f"{theirs}.{s}"]) for theirs, ours in FINGERS.items()}
NAMES = list(BONES)


def source(path):
    file = SOURCES / Path(path).name
    if not file.exists():
        SOURCES.mkdir(exist_ok=True)
        urllib.request.urlretrieve(FROM + path, file)
    return file


def read_base():
    """All vertices (the skeleton is measured from hidden ones), and the faces of the body and eyes as triangles."""
    verts, tris, group = [], [], ""
    for line in source("3dobjs/base.obj").read_text().splitlines():
        kind, *rest = line.split() or [""]
        if kind == "v":
            verts.append([float(x) for x in rest])
        elif kind == "g":
            group = rest[0]
        elif kind == "f" and group in ("body", "helper-l-eye", "helper-r-eye"):
            a = [int(x.split("/")[0]) - 1 for x in rest]
            tris += [(a[0], a[i], a[i + 1]) for i in range(1, len(a) - 1)]
    return np.array(verts), np.array(tris)


def shape(base, targets):
    v = base.copy()
    for path, amount in targets:
        for line in source(path + ".target").read_text().splitlines():
            if line and line[0] != "#":
                i, x, y, z = line.split()
                v[int(i)] += amount * np.array([float(x), float(y), float(z)])
    return v


def subdivide(v, tris, w):
    """One smoothing pass (Loop's scheme), so muscles and silhouettes read as curves."""
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
    uniq, inv, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(3, -1).T
    across = np.zeros((len(uniq), 3)); np.add.at(across, inv.ravel(), v[tris[:, [2, 0, 1]].ravel()])
    ends = v[uniq].sum(1)
    mids = np.where((count == 2)[:, None], ends * 3 / 8 + across / 8, ends / 2)
    n = np.zeros(len(v)); np.add.at(n, uniq.ravel(), 1)
    near = np.zeros_like(v); np.add.at(near, uniq[:, 0], v[uniq[:, 1]]); np.add.at(near, uniq[:, 1], v[uniq[:, 0]])
    rim = np.unique(uniq[count == 1])
    beta = (5 / 8 - (3 / 8 + np.cos(2 * np.pi / np.maximum(n, 1)) / 4) ** 2)[:, None]
    moved = v * (1 - beta) + near / np.maximum(n, 1)[:, None] * beta
    moved[rim] = v[rim]
    m = inv + len(v)
    out = np.concatenate([np.stack([tris[:, 0], m[:, 0], m[:, 2]], 1), np.stack([tris[:, 1], m[:, 1], m[:, 0]], 1), np.stack([tris[:, 2], m[:, 2], m[:, 1]], 1), m])
    return np.concatenate([moved, mids]), out, np.concatenate([w, w[uniq].mean(1)])


def normals(v, tris):
    n = np.zeros_like(v)
    f = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    for k in range(3):
        np.add.at(n, tris[:, k], f)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def hollows(v, n, tris, passes):
    """How far each point sits below its surroundings: dark in the lines between muscles, light on top of them."""
    edges = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1), axis=0)
    count = np.bincount(edges.ravel(), minlength=len(v))[:, None]
    flat = v.copy()
    for _ in range(passes):
        near = np.stack([np.bincount(edges[:, 0], flat[edges[:, 1], k], len(v)) + np.bincount(edges[:, 1], flat[edges[:, 0], k], len(v)) for k in range(3)], 1)
        flat = flat * 0.5 + near / count * 0.5
    d = ((flat - v) * n).sum(1)
    return np.clip(0.5 - d / (3 * d.std()) * 0.5, 0, 1)


def write_glb(path, v, n, tris, joints, weights, heads):
    blob, views, accessors = b"", [], []

    def add(a, kind, component, normalized=False, target=None, bounds=False):
        nonlocal blob
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes} | ({"target": target} if target else {})
        if target == 34962 and a.ndim == 2:
            view["byteStride"] = a.strides[0]
        blob += a.tobytes() + b"\0" * (-a.nbytes % 4)
        views.append(view)
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": len(a), "type": kind} | ({"normalized": True} if normalized else {}) | ({"min": a[:, :3].min(0).tolist(), "max": a[:, :3].max(0).tolist()} if bounds else {}))
        return len(accessors) - 1

    pad = lambda a, t: np.concatenate([a, np.zeros((len(a), 1), a.dtype)], 1).astype(t)
    scale = np.abs(v).max()
    pos = pad(np.round(v / scale * 32767), np.int16)
    attributes = {
        "POSITION": add(pos, "VEC3", 5122, True, 34962, True), "NORMAL": add(pad(np.round(n * 127), np.int8), "VEC3", 5120, True, 34962),
        "_HOLLOW": add(np.stack([np.round(hollows(v, n, tris, k) * 255) for k in (6, 40)] + [np.zeros(len(v))] * 2, 1).astype(np.uint8), "VEC4", 5121, True, 34962),
        "JOINTS_0": add(joints.astype(np.uint8), "VEC4", 5121, False, 34962), "WEIGHTS_0": add(weights, "VEC4", 5121, True, 34962),
    }
    index = add(tris.astype(np.uint16 if len(v) < 65536 else np.uint32).ravel(), "SCALAR", 5123 if len(v) < 65536 else 5125, target=34963)
    children = {i: [j for j, b in enumerate(NAMES) if BONES[b][0] == a] for i, a in enumerate(NAMES)}
    nodes = []
    for i, b in enumerate(NAMES):
        parent = BONES[b][0]
        nodes.append({"name": b.replace(".", "_"), "translation": (heads[i] - (heads[NAMES.index(parent)] if parent else 0)).round(5).tolist()} | ({"children": children[i]} if children[i] else {}))
    # The bones expect real metres, so the mesh's own scale goes into their starting matrices.
    inverse = np.stack([np.array([[scale, 0, 0, 0], [0, scale, 0, 0], [0, 0, scale, 0], [*-h, 1]], np.float32) for h in heads])
    ibm = add(inverse.reshape(len(heads), 16), "MAT4", 5126)
    nodes.append({"name": "body", "mesh": 0, "skin": 0})
    gltf = {
        "asset": {"version": "2.0", "generator": "FitForm", "copyright": "Body from MakeHuman, CC0"}, "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"],
        "scene": 0, "scenes": [{"nodes": [0, len(nodes) - 1]}], "nodes": nodes, "skins": [{"joints": list(range(len(NAMES))), "inverseBindMatrices": ibm, "skeleton": 0}],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": index}]}], "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
    }
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def main():
    base, tris = read_base()
    rig, skin = json.loads(source("rigs/default.mhskel").read_text()), json.loads(source("rigs/default_weights.mhw").read_text())["weights"]
    stands_for = {theirs: i for i, b in enumerate(NAMES) for theirs in BONES[b][1]}
    head = NAMES.index("head")
    all_weights = np.zeros((len(base), len(NAMES)))
    for bone, pairs in skin.items():  # face bones all move with the head
        for i, w in pairs:
            all_weights[int(i), stands_for.get(bone, head)] += w
    OUT.mkdir(parents=True, exist_ok=True)
    used = np.unique(tris)
    small = np.full(len(base), -1); small[used] = np.arange(len(used))
    rests = {}
    for name, targets in SHAPES.items():
        full = shape(base, targets) * 0.1  # decimetres to metres
        floor = full[used, 1].min()
        full[:, 1] -= floor
        heads = np.array([full[rig["joints"][rig["bones"][BONES[b][1][0]]["head"]]].mean(0) for b in NAMES])
        rests[name] = {b: h.round(4).tolist() for b, h in zip(NAMES, heads)}
        v, w = full[used], all_weights[used]
        w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
        v, t, w = subdivide(v, small[tris], w)
        best = np.argsort(-w, 1)[:, :4]
        top = np.take_along_axis(w, best, 1)
        top = np.floor(top / top.sum(1, keepdims=True) * 255 + 0.5)
        top[:, 0] += 255 - top.sum(1)
        write_glb(OUT / f"{name}.glb", v, normals(v, t), t, best, top.astype(np.uint8), heads)
        print(f"{name}: {len(v)} points, {len(t)} triangles, {np.ptp(v[:, 1]):.2f} m tall, {(OUT / f'{name}.glb').stat().st_size // 1024} KB")
    (HERE.parents[1] / "src" / "engine" / "rig.json").write_text(json.dumps(rests, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
