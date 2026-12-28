#!/usr/bin/env python3
"""Builds the sunlit gymnasium, lights it and stores that light: web/public/room/gym.glb.gz and gym-*.webp.

    python tools/rooms/gym.py                          builds and bakes it (a few minutes)
    python tools/rooms/gym.py picture out.png [turn]   draws it from the site's camera instead

Needs bpy (Blender as a Python module), numpy and pillow.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))
import kit  # noqa: E402
from kit import Paint, boards, box, glow, lamp, lathe, seeded, sheet, tube, worn  # noqa: E402

W, D, H = 8.0, 8.0, 6.6  # half the width, half the depth, and the height
# Where the sun is: degrees up, and degrees round from the left wall towards the camera. It comes in through the windows and lights the middle of the floor.
UP, ROUND, SUN = 19.5, 35.4, 8.0
TO_SUN = Vector((-math.cos(math.radians(UP)) * math.cos(math.radians(ROUND)), math.sin(math.radians(UP)), math.cos(math.radians(UP)) * math.sin(math.radians(ROUND))))
WINDOWS = [(-W, z, 2.5, 1.15, 6.0) for z in (-6.2, -3.1, 0.0, 3.1, 6.2)]  # the wall, the middle, how wide, from and to what height
SKY = ("#e9f1fa", 3.6)
DEEP, THICK, PANES = 0.34, 0.045, (4, 7)  # how far back the glass sits, how wide the bars are, and panes across and up
rng = seeded(4)


def paints():
    wall, wood = "#dfe0da", "#caa572"
    p = {
        "wall": worn("wall", wall, 0.9, by=0.03, scale=0.8), "trim": worn("trim", "#c7ccc8", 0.6, by=0.03), "steel": worn("steel", "#4d585d", 0.5, by=0.06), "iron": worn("iron", "#d5d8d3", 0.55, by=0.02),
        "wood": boards("wood", "#a97c48", wood, 0.4, 3.0, rough=0.5), "beam": boards("beam", "#8f6a40", "#b98f5c", 0.3, 5.0, rough=0.6), "floor": boards("floor", "#bda585", "#ddcaa9", 0.075, 1.9, along="z", gap=0.0015, rough=0.42),
        "leather": worn("leather", "#6d4630", 0.55, by=0.2, scale=6), "tan": worn("tan", "#a06a41", 0.6, by=0.15, scale=8), "rope": worn("rope", "#b79f74", 0.95, by=0.15, scale=40), "clay": worn("clay", "#c9c4b8", 0.8, by=0.05),
        "leaf": worn("leaf", "#4c6b43", 0.6, by=0.35, scale=9), "soil": worn("soil", "#3a2f26", 1), "dark": worn("dark", "#20262a", 0.7), "paper": worn("paper", "#eef0ec", 0.9, by=0.01), "sky": glow("sky", *SKY), "mat": worn("mat", "#5d7480", 0.85, by=0.05),
    }
    return p


def wall(p, across, span, holes, name):
    """One wall as strips round its windows. `across(u, y)` turns a place on the wall into the room's axes."""
    cuts = sorted({-span, span, *(u for z, wide, *_ in holes for u in (z - wide / 2, z + wide / 2))})
    for a, b in zip(cuts, cuts[1:]):
        hole = next((h for h in holes if h[0] - h[1] / 2 <= (a + b) / 2 <= h[0] + h[1] / 2), None)
        for low, high in [(0, hole[2]), (hole[3], H)] if hole else [(0, H)]:
            sheet([across(a, low), across(b, low), across(b, high), across(a, high)], p["wall"], name=name)


def window(p, across, out, z, wide, low, high, name="window"):
    """A tall steel window: small panes, a deep sill, and a cast-iron radiator under it."""
    deep, thick = DEEP, THICK
    at = lambda u, y, d=0.0: tuple(Vector(across(u, y)) + Vector(out) * d)  # noqa: E731
    a, b = z - wide / 2, z + wide / 2
    for ends in [((a, low), (a, high)), ((b, high), (b, low)), ((b, low), (a, low)), ((a, high), (b, high))]:
        (u1, y1), (u2, y2) = ends
        sheet([at(u1, y1), at(u2, y2), at(u2, y2, deep), at(u1, y1, deep)], p["trim"], cuts=3, name="reveal", facing=at(z, (low + high) / 2, deep / 2))
    sheet([at(a, low, deep), at(b, low, deep), at(b, high, deep), at(a, high, deep)], p["sky"], name="sky", facing=at(z, 3, -1))
    turn = 90 if abs(out[0]) > 0.5 else 0
    cols, rows = PANES
    for i in range(cols + 1):
        w = 0.07 if i in (0, cols) else thick
        box((w, high - low, 0.05), at(a + wide * i / cols, (low + high) / 2, deep - 0.05), p["steel"], turn=turn, name="bar")
    for i in range(rows + 1):
        box((wide, 0.07 if i in (0, 2, rows) else thick, 0.05), at((a + b) / 2, low + (high - low) * i / rows, deep - 0.05), p["steel"], turn=turn, name="bar")
    box((wide + 0.24, 0.05, 0.5), at((a + b) / 2, low - 0.02, 0.06), p["trim"], turn=turn, name="sill")


def radiator(p, across, inward, z, long=1.5, high=0.62):
    turn = 90 if abs(inward[0]) > 0.5 else 0
    n = int(long / 0.075)
    for i in range(n):
        u = z - long / 2 + (i + 0.5) * long / n
        box((0.05, high, 0.15), tuple(Vector(across(u, 0.18 + high / 2)) + Vector(inward) * 0.14), p["iron"], turn=turn, name="fin")
    for y in (0.24, 0.11 + high):
        box((long + 0.06, 0.05, 0.07), tuple(Vector(across(z, y)) + Vector(inward) * 0.14), p["iron"], turn=turn, name="pipe")


def ladder(p, across, inward, z, wide=0.95, high=2.55, rungs=14):
    """Wall bars, the kind every old school gym has."""
    turn = 90 if abs(inward[0]) > 0.5 else 0
    put = lambda u, y, d: tuple(Vector(across(u, y)) + Vector(inward) * d)  # noqa: E731
    for s in (-1, 1):
        box((0.045, high, 0.13), put(z + s * wide / 2, high / 2 + 0.02, 0.085), p["wood"], turn=turn, name="post")
    for i in range(rungs):
        y = 0.24 + i * (high - 0.34) / (rungs - 1)
        box((wide - 0.04, 0.036, 0.028), put(z, y, 0.17 if i == rungs - 1 else 0.115), p["wood"], turn=turn, name="rung")


def horse(p, spot, turn):
    """A vaulting box: wooden steps that get narrower, with a leather top."""
    base = Matrix.Translation(spot) @ kit.turned(turn)
    y, long, wide = 0.0, 1.5, 0.82
    for i in range(5):
        h = 0.2
        for s in (-1, 1):
            box((long, h - 0.012, 0.03), tuple(base @ Vector((0, y + h / 2, s * (wide / 2 - 0.015)))), p["wood"], turn=turn, tilt=Matrix.Rotation(-s * 0.09, 4, "X"), name="step")
            box((0.03, h - 0.012, wide - 0.05), tuple(base @ Vector((s * (long / 2 - 0.02), y + h / 2, 0))), p["wood"], turn=turn, name="step")
        y, wide = y + h, wide - 0.075
    box((long - 0.02, 0.13, wide + 0.06), tuple(base @ Vector((0, y + 0.065, 0))), p["leather"], edge=0.05, turn=turn, name="top")


def bench(p, spot, turn, long=3.0):
    base = Matrix.Translation(spot) @ kit.turned(turn)
    box((long, 0.035, 0.24), tuple(base @ Vector((0, 0.32, 0))), p["wood"], turn=turn, name="seat")
    box((long - 0.3, 0.09, 0.03), tuple(base @ Vector((0, 0.1, 0))), p["wood"], turn=turn, name="rail")
    for s in (-0.42, 0, 0.42):
        box((0.045, 0.26, 0.2), tuple(base @ Vector((s * long, 0.17, 0))), p["wood"], turn=turn, name="leg")
        box((0.05, 0.05, 0.32), tuple(base @ Vector((s * long, 0.025, 0))), p["wood"], turn=turn, name="foot")


def ball(p, spot, r, paint="tan"):
    rings = 8
    lathe([(max(0.004, r * math.sin(math.pi * i / rings)), r - r * math.cos(math.pi * i / rings)) for i in range(rings + 1)], spot, p[paint], sides=14, name="ball")


def rings(p, x, z, high=2.45, apart=0.5, turn=0):
    base = Matrix.Translation((x, 0, z)) @ kit.turned(turn)
    for s in (-1, 1):
        middle, r = base @ Vector((s * apart / 2, high, 0)), 0.1
        n = 14
        pts = [middle + (base.to_3x3() @ Vector((math.sin(2 * math.pi * i / n) * r, math.cos(2 * math.pi * i / n) * r, 0))) for i in range(n)]
        for i in range(n):
            tube((pts[i], pts[(i + 1) % n]), 0.016, p["wood"], sides=5, name="ring", cap=False)
        box((0.028, H - 0.35 - high - r, 0.004), (middle.x, (H - 0.35 + high + r) / 2, middle.z), p["dark"], turn=turn, name="strap")


def rope(p, x, z, low=0.42):
    sway = [Vector((x + 0.03 * math.sin(i * 0.7 + x), low + (H - 0.4 - low) * i / 7, z + 0.02 * math.cos(i * 0.9 + z))) for i in range(8)]
    for a, b in zip(sway, sway[1:]):
        tube((a, b), 0.019, p["rope"], sides=6, name="rope", cap=False)
    tube((sway[0] - Vector((0, 0.14, 0)), sway[0]), 0.036, p["rope"], sides=8, name="knot")


def plant(p, spot, high, n):
    x, y, z = spot
    lathe([(0.17, 0), (0.24, 0.4), (0.25, 0.42), (0.22, 0.42), (0.21, 0.38)], spot, p["clay"], sides=16, name="pot")
    lathe([(0.21, 0.37), (0.004, 0.375)], spot, p["soil"], sides=12, name="soil")
    for s in range(3):
        a = 2 * math.pi * s / 3 + rng.random()
        top = Vector((x + math.cos(a) * 0.2, high * (0.72 + 0.28 * rng.random()), z + math.sin(a) * 0.2))
        foot = Vector((x + math.cos(a) * 0.05, 0.36, z + math.sin(a) * 0.05))
        tube((foot, top), 0.012, p["leather"], sides=5, name="stem")
        for i in range(n // 3):
            k = 0.25 + 0.75 * (i + rng.random()) / (n / 3)
            at, a2, up, long = foot.lerp(top, k), rng.random() * 2 * math.pi, 0.15 + 0.75 * rng.random(), 0.22 + 0.16 * rng.random()
            way = Vector((math.cos(a2) * math.cos(up), math.sin(up), math.sin(a2) * math.cos(up)))
            side = way.cross(Vector((0, 1, 0))).normalized() * long * 0.3
            mid, tip = at + way * long * 0.5, at + way * long - Vector((0, long * 0.28, 0))
            sheet([tuple(at), tuple(mid + side), tuple(tip), tuple(mid - side)], p["leaf"], name="leaf")


def room():
    p = paints()
    left, right = (lambda u, y: (-W, y, -u)), (lambda u, y: (W, y, u))
    back, front = (lambda u, y: (u, y, -D)), (lambda u, y: (-u, y, D))
    sheet([(-W, 0, D), (W, 0, D), (W, 0, -D), (-W, 0, -D)], p["floor"], name="floor")
    wall(p, left, D, [(-z, wide, low, high) for _, z, wide, low, high in WINDOWS], "wall")
    high = [(x, 2.2, 3.35, 5.9) for x in (-5.4, -1.8, 1.8, 5.4)]
    wall(p, back, W, high, "wall")
    wall(p, right, D, [], "wall")
    wall(p, front, W, high, "wall")
    sheet([(-W, H, -D), (W, H, -D), (W, H, D), (-W, H, D)], p["paper"], cuts=8, name="ceiling")
    for _, z, wide, low, top in WINDOWS:
        window(p, left, (-1, 0, 0), -z, wide, low, top)
        radiator(p, left, (1, 0, 0), -z)
    for x, wide, low, top in high:
        window(p, back, (0, 0, -1), x, wide, low, top)
        window(p, front, (0, 0, 1), x, wide, low, top)
    for u in (-4.05, -3.07, -2.09, 2.6, 3.58, 4.56, 5.54):
        ladder(p, back, (0, 0, 1), u)
    for u in (5.6, 4.62, 3.64, -1.4, -2.38):
        ladder(p, right, (-1, 0, 0), u)
    for u in (-5.2, -4.22, -3.24, -2.26, 3.2, 4.18):
        ladder(p, front, (0, 0, -1), u)
    # Double doors with a window each, a clock, and a line of trim round the room.
    for s in (-1, 1):
        box((0.06, 2.3, 0.86), (W - 0.04, 1.16, 0.3 + s * 0.44), p["steel"], edge=0.01, name="door")
        box((0.07, 0.7, 0.4), (W - 0.045, 1.6, 0.3 + s * 0.44), p["paper"], name="glass")
    for z in (-0.62, 1.22):
        box((0.12, 2.45, 0.1), (W - 0.05, 1.22, z), p["trim"], name="frame")
    box((0.12, 0.1, 1.94), (W - 0.05, 2.46, 0.3), p["trim"], name="frame")
    lathe([(0.004, 0), (0.27, 0), (0.29, 0.02), (0.29, 0.05), (0.27, 0.06)], (W - 0.01, 3.3, 0.3), p["dark"], sides=32, turn=Matrix.Rotation(math.pi / 2, 4, "Z"), name="clock")
    lathe([(0.004, 0.055), (0.262, 0.055)], (W - 0.01, 3.3, 0.3), p["paper"], sides=32, turn=Matrix.Rotation(math.pi / 2, 4, "Z"), name="clock")
    for a, long, w in ((52, 0.19, 0.018), (-58, 0.13, 0.026)):
        t = Matrix.Rotation(math.radians(a), 4, "X")
        box((0.012, long, w), tuple(Vector((W - 0.08, 3.3, 0.3)) + t.to_3x3() @ Vector((0, long / 2, 0))), p["dark"], tilt=t, name="hand")
    for spot, size in [((0, 0.06, -D + 0.012), (2 * W, 0.12, 0.024)), ((0, 0.06, D - 0.012), (2 * W, 0.12, 0.024)), ((-W + 0.012, 0.06, 0), (0.024, 0.12, 2 * D)), ((W - 0.012, 0.06, 0), (0.024, 0.12, 2 * D))]:
        box(size, spot, p["trim"], name="skirting")
    for z in (-5.4, -1.8, 1.8, 5.4):  # roof beams
        box((2 * W, 0.34, 0.2), (0, H - 0.17, z), p["beam"], name="beam")
    for x in (-5, 0, 5):
        box((0.14, 0.2, 2 * D), (x, H - 0.1, 0), p["beam"], name="beam")
    # Things to train on, kept clear of where the athlete and their shadow fall.
    horse(p, (4.9, 0, -5.0), -24)
    bench(p, (-3.0, 0, -7.0), 0)
    bench(p, (6.9, 0, -2.0), 90)
    bench(p, (-6.9, 0, 1.2), 90)
    for spot, r in [((3.55, 0, -5.9), 0.17), ((3.2, 0, -5.45), 0.14), ((3.75, 0, -5.4), 0.12)]:
        ball(p, spot, r, "tan" if r > 0.13 else "leather")
    rings(p, 6.3, -3.4, turn=60)
    for x, z in ((-5.6, -5.4), (-4.7, -5.4), (-3.8, -5.4)):
        rope(p, x, z)
    plant(p, (-7.3, 0, -7.35), 2.3, 48)
    plant(p, (7.2, 0, 6.9), 2.0, 39)
    plant(p, (7.35, 0, -7.3), 1.6, 30)
    for i in range(4):  # folded mats
        box((1.9, 0.055, 0.95), (6.7, 0.03 + i * 0.058, 4.4 + 0.02 * (i % 2)), p["mat"], edge=0.02, turn=2 * (i % 2), name="mat")
    return p


def lights():
    s = bpy.context.scene
    s.world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
    lamp("SUN", tuple(TO_SUN * 30), SUN, "#fff0da", 0.02, aim=(0, 0, 0))


# Where each wall sits in the picture that holds their light: left, top, wide and high, as shares of it. Only the back one has sunlight on it, so it gets the most room.
SHEET = (1024, 608)
SPOTS = {"back": (0, 0, 1024, 422), "left": (0, 430, 336, 170), "right": (344, 430, 336, 170), "front": (688, 430, 336, 170)}


def side(n):
    """Which wall this is, from the way it faces."""
    return ("left" if n.x > 0.5 else "right") if abs(n.x) > 0.5 else "back" if n.z > 0.5 else "front"


def light_places(o, floor):
    """Gives every corner of the floor or the walls its place in the light picture."""
    me, back = o.data, kit.AXES.transposed()
    uv = me.uv_layers.new(name="light").data
    for f in me.polygons:
        n = back @ f.normal
        for k in f.loop_indices:
            v = back @ me.vertices[me.loops[k].vertex_index].co
            if floor:
                uv[k].uv = (0.5 + v.x / (2 * W), 0.5 - v.z / (2 * D))
                continue
            x, y, w, h = SPOTS[side(n)]
            u = {"left": 0.5 - v.z / (2 * D), "right": 0.5 + v.z / (2 * D), "back": 0.5 + v.x / (2 * W), "front": 0.5 - v.x / (2 * W)}[side(n)]
            uv[k].uv = ((x + 1 + u * (w - 2)) / SHEET[0], 1 - (y + 1 + (1 - v.y / H) * (h - 2)) / SHEET[1])


def bake(o, name, size, kind, passes, samples):
    """Stores the light on `o` in a picture and returns its numbers."""
    s = bpy.context.scene
    i = bpy.data.images.new(name, *size, float_buffer=True, is_data=True)
    for m in o.data.materials:
        n = m.node_tree.nodes.new("ShaderNodeTexImage")
        n.image, m.node_tree.nodes.active = i, n
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    s.cycles.samples = samples
    bpy.ops.object.bake(type=kind, pass_filter=passes, margin=6 if name != "corners" else 0, use_clear=True)
    a = np.empty(size[0] * size[1] * 4, np.float32)
    i.pixels.foreach_get(a)
    for m in o.data.materials:
        m.node_tree.nodes.remove(m.node_tree.nodes.active)
    return a.reshape(size[1], size[0], 4)[::-1, :, :3]


def join(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def probes(o):
    """One tiny square just off every corner, facing the same way. Its light is one point of a picture."""
    me = o.data
    me.calc_loop_triangles()
    n = len(me.loops)
    wide = math.ceil(math.sqrt(n))
    at, faces, uv, which = [], [], np.empty((n * 4, 2), np.float32), []
    for f in me.polygons:
        for k in f.loop_indices:
            v = me.vertices[me.loops[k].vertex_index]
            normal = v.normal if f.use_smooth else f.normal
            into = f.center - v.co
            p = v.co + into * min(0.3, 0.06 / max(into.length, 1e-6)) + normal * 0.002  # a little in from the edge, so touching things don't blacken it
            a = normal.orthogonal().normalized() * 0.0006
            b = normal.cross(a)
            i = len(at)
            at += [p - a - b, p + a - b, p + a + b, p - a + b]
            faces.append((i, i + 1, i + 2, i + 3))
            which.append(f.material_index)
            x, y = k % wide, k // wide
            uv[i : i + 4] = np.array([(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]) / wide
    order = [l for f in me.polygons for l in f.loop_indices]
    m = bpy.data.meshes.new("probes")
    m.from_pydata(at, [], faces)
    m.uv_layers.new(name="light").data.foreach_set("uv", uv.ravel())
    for x in me.materials:
        m.materials.append(x)
    m.polygons.foreach_set("material_index", which)
    out = bpy.data.objects.new("probes", m)
    bpy.context.collection.objects.link(out)
    for way in ("diffuse", "glossy", "shadow", "transmission", "volume_scatter"):
        setattr(out, f"visible_{way}", False)
    return out, wide, order


TOP = 2.4  # the brightest light that's stored


def packed(a):
    """Light as 8-bit numbers. The square root keeps the dark parts smooth."""
    return np.sqrt(np.clip(a / TOP, 0, 1))


def store(a, file, quality=88):
    from PIL import Image

    out = Path(__file__).resolve().parents[2] / "public" / "room" / file
    a = packed(a) * 255
    a += np.random.default_rng(1).random(a.shape) - 0.5  # so slow changes don't show steps
    Image.fromarray(np.clip(np.round(a), 0, 255).astype(np.uint8)).save(out, quality=quality, method=6)
    print(file, a.shape[1], "x", a.shape[0], out.stat().st_size // 1024, "KB")


def made(quick):
    """Bakes everything and writes the files."""
    import gzip

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    sun = next(o for o in bpy.data.objects if o.type == "LIGHT")
    kinds = {k: [o for o in meshes if (o.name.split(".")[0] if o.name.split(".")[0] in ("floor", "wall", "sky") else "rest") == k] for k in ("floor", "wall", "sky", "rest")}
    floor, walls, panes, rest = (join(kinds[k]) for k in ("floor", "wall", "sky", "rest"))
    panes.visible_shadow = False  # they glow, but they let the sun through
    light_places(floor, True)
    light_places(walls, False)
    n, all_ways = (0.12 if quick else 1), {"DIRECT", "INDIRECT", "DIFFUSE", "EMIT"}
    few = lambda k: max(8, int(k * n))  # noqa: E731

    # The floor keeps everything except the sun itself, which the page draws so the athlete can stand in it.
    sun.hide_render = True
    sky = bake(floor, "sky", (512, 512), "DIFFUSE", {"DIRECT", "INDIRECT"}, few(500))
    sun.hide_render = False
    pane = panes.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"]
    was, pane.default_value = pane.default_value, 0
    bounce = bake(floor, "bounce", (512, 512), "DIFFUSE", {"INDIRECT"}, few(500))
    pane.default_value = was
    store(smooth(sky + bounce), "gym-floor.webp")
    store(smooth(bake(walls, "walls", SHEET, "COMBINED", all_ways, few(400)), 0.6), "gym-walls.webp")

    points, wide, order = probes(rest)
    light = bake(points, "corners", (wide, wide), "COMBINED", all_ways, few(1600))[::-1].reshape(-1, 3)
    me = rest.data
    back = np.array(kit.AXES.transposed())
    at = np.array([v.co for v in me.vertices]) @ back.T
    same = {}  # corners that belong to one surface share their light, so it changes slowly along it
    for f in me.polygons:
        for k in f.loop_indices:
            v = me.loops[k].vertex_index
            same.setdefault((v, f.material_index, *np.round(np.array(me.vertices[v].normal if f.use_smooth else f.normal), 1) + 0.0), []).append(k)
    for ks in same.values():
        light[ks] = light[ks].mean(0)
    keep = [f for f in me.polygons if light[list(f.loop_indices)].max() > 0.004]  # what's black is inside something
    corners, index, where = [], [], {}
    for f in keep:
        ids = []
        for k in f.loop_indices:
            v = me.loops[k].vertex_index
            key = (v, *np.round(packed(light[k]) * 255).astype(int))
            if key not in where:
                where[key] = len(corners)
                corners.append((at[v], packed(light[k])))
            ids.append(where[key])
        index += [i for j in range(1, len(ids) - 1) for i in (ids[0], ids[j], ids[j + 1])]
    parts = {"things": {"POSITION": np.array([c[0] for c in corners]), "COLOR_0": np.array([c[1] for c in corners]), "indices": np.array(index)}}
    print("things:", len(corners), "corners", len(index) // 3, "triangles")
    corners, index, shine = [], [], np.array(kit.tint(SKY[0])[:3]) * SKY[1]
    for f in panes.data.polygons:  # the sky, a little darker towards the bottom
        first = len(corners)
        for v in f.vertices:
            spot = np.array(panes.data.vertices[v].co) @ back.T
            corners.append((spot, packed(shine * (0.62 + 0.38 * min(1, max(0, (spot[1] - 1) / 3))))))
        index += [first, first + 1, first + 2, first, first + 2, first + 3]
    parts["panes"] = {"POSITION": np.array([c[0] for c in corners]), "COLOR_0": np.array([c[1] for c in corners]), "indices": np.array(index)}
    for name, o in (("floor", floor), ("walls", walls)):
        m, uv = o.data, o.data.uv_layers["light"].data
        m.calc_loop_triangles()
        loops = [k for t in m.loop_triangles for k in t.loops]
        spots = np.array([m.vertices[m.loops[k].vertex_index].co for k in loops]) @ back.T
        flat = np.array([uv[k].uv for k in loops])
        both, first = np.unique(np.round(np.c_[spots, flat], 5), axis=0, return_inverse=True)
        parts[name] = {"POSITION": both[:, :3], "TEXCOORD_1": np.c_[both[:, 3], 1 - both[:, 4]], "indices": first.ravel()}
    out = Path(__file__).resolve().parents[2] / "public" / "room" / "gym.glb"
    kit.glb(out, parts)
    raw = out.read_bytes()
    out.unlink()
    Path(f"{out}.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
    print("gym.glb.gz", len(raw) // 1024, "KB,", Path(f"{out}.gz").stat().st_size // 1024, "KB packed")
    notes = {"wall": W, "windows": [w[1:] for w in WINDOWS], "glass": DEEP - 0.05, "panes": PANES, "bars": [THICK, 0.07], "sun": [round(v, 5) for v in TO_SUN], "power": SUN, "top": TOP}
    (out.parents[2] / "src" / "scene" / "gym.json").write_text(json.dumps(notes) + "\n")


def smooth(a, much=1.0):
    """Takes the last of the grain out without blurring edges."""
    try:
        import cv2
    except ImportError:
        return a
    a = np.ascontiguousarray(a, np.float32)
    root = np.sqrt(np.maximum(a, 0))
    for _ in range(2):
        root = cv2.bilateralFilter(root, 0, 0.035 * much, 1.6)
    return root**2


if __name__ == "__main__":
    s = kit.fresh()
    room()
    lights()
    for o in bpy.data.objects:
        if o.name.startswith("sky"):
            o.visible_shadow = False
    if len(sys.argv) > 1 and sys.argv[1] == "picture":
        n = dict(a.split("=") for a in sys.argv[3:])
        s.cycles.samples, s.cycles.use_denoising = int(n.pop("samples", 48)), True
        kit.watch(**{k: float(v) for k, v in n.items()})
        s.view_settings.view_transform = "Khronos PBR Neutral"
        s.render.filepath = str(Path(sys.argv[2]).resolve())
        bpy.ops.render.render(write_still=True)
    else:
        made("quick" in sys.argv)
