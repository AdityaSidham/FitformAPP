#!/usr/bin/env python3
"""Seats people from Microsoft's Rocketbox library (MIT licence) in the arena's stands: web/public/room/crowd.glb.

    python tools/rooms/crowd.py folder-of-downloads

Needs bpy (Blender as a Python module) and numpy. The folder needs <name>/body.fbx and <name>/tex/*_color.tga for
each of PEOPLE, from https://github.com/microsoft/Microsoft-Rocketbox (Assets/Avatars/Adults/<name>/Export and /Textures).
Everyone becomes a few hundred triangles with one colour per corner, once sitting and once cheering.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).parent))
from kit import glb  # noqa: E402

# Name, how they sit and how they cheer.
PEOPLE = [
    ("Male_Adult_01", "knees", "fists"), ("Female_Adult_01", "lap", "clap"), ("Male_Adult_02", "folded", "wave"), ("Female_Adult_05", "knees", "fists"),
    ("Male_Adult_05", "lean", "clap"), ("Female_Adult_09", "lap", "wave"), ("Male_Adult_08", "lap", "fists"), ("Female_Adult_13", "folded", "clap"),
    ("Male_Adult_11", "knees", "wave"), ("Female_Adult_03", "lean", "fists"),
]
TRIANGLES, SEAT = 620, 0.46
# Turns in degrees: forward is positive for the back and head. Arms and legs give the way each part points instead: outward, forward, up.
SIT = {"Thigh": (0.16, 0.98, -0.08), "Calf": (0.03, 0.1, -1), "Foot": (0.1, 0.95, -0.3)}
POSES = {
    "knees": {**SIT, "Spine": 10, "Head": -4, "UpperArm": (0.3, 0.3, -0.9), "Forearm": (-0.12, 0.86, -0.42)},
    "lap": {**SIT, "Spine": 2, "Head": 2, "UpperArm": (0.24, 0.12, -0.95), "Forearm": (-0.6, 0.72, -0.2)},
    "folded": {**SIT, "Spine": 3, "Head": 0, "UpperArm": (0.2, 0.3, -0.92), "Forearm": (-0.93, 0.36, 0.12)},
    "lean": {**SIT, "Spine": 26, "Head": -20, "UpperArm": (0.2, 0.62, -0.74), "Forearm": (-0.42, 0.7, 0.36)},
    "fists": {"Spine": -4, "Head": -8, "UpperArm": (0.55, 0.12, 0.8), "Forearm": (0.02, 0.2, 1)},
    "wave": {"Spine": -2, "Head": -6, "UpperArm": (0.7, 0.05, 0.66), "Forearm": (0.3, 0.12, 0.95)},
    "clap": {"Spine": 4, "Head": 0, "UpperArm": (0.24, 0.66, -0.36), "Forearm": (-0.4, 0.5, 0.74)},
}


def picture(folder, part):
    """A colour picture, small enough that every point is an average of what's around it."""
    f = next(iter(sorted(folder.glob(f"*_{part}_color.tga"))), None)
    if not f:
        return None
    i = bpy.data.images.load(str(f))
    w, h = i.size
    a = np.empty(w * h * 4, np.float32)
    i.pixels.foreach_get(a)
    a, k = a.reshape(h, w, 4), max(1, w // 256)
    return a[: h // k * k, : w // k * k].reshape(h // k, k, w // k, k, 4).mean((1, 3))


def posed(rest, tips, parents, pose):
    """Where each bone's skin goes, as a turn and a step."""
    out = {}
    for name, head in rest.items():
        up = out.get(parents[name], (Matrix.Identity(3), Vector((0, 0, 0)), None))
        want = pose.get(name.replace("Bip01 L ", "").replace("Bip01 R ", "").replace("Bip01 ", ""))
        turn = up[0]
        if isinstance(want, tuple):
            side = -1 if " R " in name else 1  # their left is on our right, and forward is -y here
            turn = (turn @ (tips[name] - head)).rotation_difference(Vector((want[0] * side, -want[1], want[2]))).to_matrix() @ turn
        elif want:
            turn = Matrix.Rotation(math.radians(want), 3, "X") @ turn
        joint = up[0] @ head + up[1]
        out[name] = (turn, joint - turn @ head, joint)
    return out


def inside(tree, f):
    """Whether every way out from this face is blocked close by."""
    a = f.normal.orthogonal().normalized()
    b = f.normal.cross(a)
    ways = [f.normal, *((f.normal + 0.9 * (a * math.cos(t) + b * math.sin(t))).normalized() for t in (0, 1.05, 2.09, 3.14, 4.19, 5.24))]
    return all(tree.ray_cast(f.center + f.normal * 0.05, w, 9)[0] is not None for w in ways)


def calm(at, colour, over, reach):
    """Gives everything above the neck the usual colour of what's around it. From the platform nobody sees lips, eyes or single locks, only specks."""
    head = np.flatnonzero(at[:, 2] > over)
    out = colour.copy()
    for i in head:
        near = head[np.linalg.norm(at[head] - at[i], axis=1) < reach]
        out[i] = np.median(colour[near], axis=0)
    return out


def person(folder, sit, cheer):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.fbx_import(filepath=str(folder / "body.fbx"))
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = max((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
    me, world = body.data, body.matrix_world.copy()
    pictures = {m.name.split("_")[1]: picture(folder / "tex", m.name.split("_")[1]) for m in me.materials}

    # A colour for every corner of the detailed body. See-through hair goes, and so does what nobody can see, like the mouth.
    tree = BVHTree.FromPolygons([v.co for v in me.vertices], [f.vertices for f in me.polygons])
    uv, colour, drop = me.uv_layers.active.data, np.zeros((len(me.vertices), 4), np.float32), []
    for f in me.polygons:
        i = pictures[me.materials[f.material_index].name.split("_")[1]]
        got = [i[int((uv[k].uv.y % 1) * i.shape[0]) % i.shape[0], int((uv[k].uv.x % 1) * i.shape[1]) % i.shape[1]] for k in f.loop_indices]
        if me.materials[f.material_index].name.endswith("opacity") and np.mean([g[3] for g in got]) < 0.25 or inside(tree, f):
            drop.append(f.index)
        for v, g in zip(f.vertices, got):
            colour[v] += (*g[:3], 1)
    neck = (rig.matrix_world @ rig.data.bones["Bip01 Neck"].head_local).z
    colour = calm(np.array([world @ v.co for v in me.vertices]), colour[:, :3] / np.maximum(colour[:, 3:], 1), neck + 0.05, 0.03)
    layer = me.color_attributes.new("tint", "FLOAT_COLOR", "POINT")
    layer.data.foreach_set("color", np.c_[colour, np.ones(len(colour))].astype(np.float32).ravel())
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in drop], context="FACES")
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.02)  # the file is in centimetres
    bm.to_mesh(me)
    bm.free()

    # Fewer triangles, with more of them kept for the head.
    keep = body.vertex_groups.new(name="keep")
    for v in me.vertices:
        z = (world @ v.co).z
        keep.add([v.index], 0.3 if z > neck + 0.03 else 1.0 if z > 0.12 else 0.9, "REPLACE")
    for m in list(body.modifiers):
        body.modifiers.remove(m)
    d = body.modifiers.new("fewer", "DECIMATE")
    faces = sum(len(f.vertices) - 2 for f in me.polygons)
    d.ratio, d.vertex_group, d.vertex_group_factor = TRIANGLES / faces, "keep", 0.8
    small = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    small.calc_loop_triangles()

    bones = {b.name: rig.matrix_world @ b.head_local for b in rig.data.bones}
    parents = {b.name: b.parent.name if b.parent else None for b in rig.data.bones}
    tips = {n: next((bones[c] for c in bones if parents[c] == n and c.rsplit(" ", 1)[-1] in ("Forearm", "Hand", "Calf", "Foot", "Toe0")), at + Vector((0, 0, 1))) for n, at in bones.items()}
    names = {g.index: g.name for g in body.vertex_groups}
    rest = [world @ v.co for v in small.vertices]
    weights = [[(names[g.group], g.weight) for g in v.groups if names[g.group] in bones] for v in small.vertices]

    def shape(pose):
        moved, out = posed(bones, tips, parents, POSES[pose]), []
        for p, w in zip(rest, weights):
            total = sum(k for _, k in w) or 1
            q = Vector((0, 0, 0))
            for n, k in w:
                q += (moved[n][0] @ p + moved[n][1]) * (k / total)
            out.append((q.x, q.z, -q.y))
        out = np.array(out, np.float32)
        # Sitting: the hips rest on the seat, at the front of it. Cheering: feet on the floor, in the same place.
        hips = moved["Bip01 Pelvis"][2]
        feet = np.sort(out[:, 1])[:6].mean()
        out[:, 1] += SEAT + 0.1 - hips.z if pose in ("knees", "lap", "folded", "lean") else -feet
        return out

    tri = np.array([t.vertices[:] for t in small.loop_triangles], np.uint16)
    tint = np.empty(len(small.vertices) * 4, np.float32)
    small.color_attributes["tint"].data.foreach_get("color", tint)
    tint = calm(np.array(rest), tint.reshape(-1, 4)[:, :3], neck + 0.05, 0.05)
    a, b = shape(sit), shape(cheer)
    return {"POSITION": a, "_UP": b, "NORMAL": normals(a, tri), "COLOR_0": np.clip(tint, 0, 1), "indices": tri.ravel()}


def normals(at, tri):
    n = np.cross(at[tri[:, 1]] - at[tri[:, 0]], at[tri[:, 2]] - at[tri[:, 0]])
    out = np.zeros_like(at)
    for k in range(3):
        np.add.at(out, tri[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


if __name__ == "__main__":
    folder, out = Path(sys.argv[1]).resolve(), Path(__file__).resolve().parents[2] / "public" / "room" / "crowd.glb"
    made = {}
    for name, sit, cheer in PEOPLE:
        made[name] = person(folder / name, sit, cheer)
        print(name, len(made[name]["POSITION"]), "corners", len(made[name]["indices"]) // 3, "triangles")
    glb(out, made)
    print(out.stat().st_size // 1024, "KB")
