"""Shapes and materials both rooms are made of. Positions are the site's own: x to the right, y up, z towards you, in metres."""
import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

AXES = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))  # the site's axes in Blender's


def at(x, y, z):
    return Vector((x, -z, y))


def fresh():
    """An empty scene that Cycles draws."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.world = bpy.data.worlds.new("dark")
    s.world.use_nodes = True
    s.world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
    return s


def tint(value):
    """A CSS colour as linear light."""
    v = [int(value[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in v) + (1,)


class Paint:
    """A material, built up from nodes."""

    def __init__(self, name, colour="#ffffff", rough=0.8, metal=0.0):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.t = self.m.node_tree
        self.b = self.t.nodes["Principled BSDF"]
        self.b.inputs["Base Color"].default_value = tint(colour) if isinstance(colour, str) else colour
        self.b.inputs["Roughness"].default_value = rough
        self.b.inputs["Metallic"].default_value = metal

    def node(self, kind, **settings):
        n = self.t.nodes.new(f"ShaderNode{kind}")
        for k, v in settings.items():
            if k in n.bl_rna.properties:
                setattr(n, k, v)
            else:
                n.inputs[k.replace("_", " ")].default_value = v
        return n

    def link(self, a, b):
        self.t.links.new(a, b)
        return self

    def where(self, scale=(1, 1, 1), turn=(0, 0, 0)):
        """Position in the room, so patterns run on from one shape to the next."""
        g, m = self.node("NewGeometry"), self.node("Mapping")
        m.inputs["Scale"].default_value = scale
        m.inputs["Rotation"].default_value = turn
        self.link(g.outputs["Position"], m.inputs["Vector"])
        return m.outputs["Vector"]

    def mix(self, k, a, b, how="MIX"):
        """Blends two colours. `k`, `a` and `b` can be values or the output of another node."""
        n = self.node("Mix", data_type="RGBA", blend_type=how)
        for spot, v in ((n.inputs[0], k), (n.inputs[6], a), (n.inputs[7], b)):
            if hasattr(v, "links"):
                self.link(v, spot)
            else:
                spot.default_value = v
        return n.outputs[2]

    def noise(self, scale, detail=4, stretch=(1, 1, 1), low=0.35, high=0.65):
        n, r = self.node("TexNoise", Scale=scale, Detail=detail), self.node("MapRange", From_Min=low, From_Max=high)
        self.link(self.where(stretch), n.inputs["Vector"])
        self.link(n.outputs["Fac"], r.inputs["Value"])
        return r.outputs["Result"]

    def colour(self, out):
        return self.link(out, self.b.inputs["Base Color"])

    def bump(self, out, high=0.01, strength=0.5):
        n = self.node("Bump", Strength=strength, Distance=high)
        self.link(out, n.inputs["Height"])
        return self.link(n.outputs["Normal"], self.b.inputs["Normal"])


def worn(name, colour, rough=0.75, metal=0.0, by=0.12, scale=3.0):
    """A plain colour with a little life in it."""
    p, c = Paint(name, colour, rough, metal), tint(colour)
    p.colour(p.mix(p.noise(scale), tuple(v * (1 - by) for v in c[:3]) + (1,), tuple(min(1, v * (1 + by)) for v in c[:3]) + (1,)))
    return p.m


def glow(name, colour, power):
    p = Paint(name)
    p.b.inputs["Base Color"].default_value = (0, 0, 0, 1)
    p.b.inputs["Emission Color"].default_value = tint(colour)
    p.b.inputs["Emission Strength"].default_value = power
    return p.m


def boards(name, dark, light, wide=0.12, long=1.6, along="x", gap=0.004, rough=0.55):
    """Planks with their own shade each, and grain along them."""
    p = Paint(name, light, rough)
    turn = {"x": (0, 0, 0), "z": (0, 0, math.pi / 2), "y": (0, math.pi / 2, 0)}[along]
    v = p.where(turn=turn)
    b = p.node("TexBrick", offset=0.37, offset_frequency=2, squash=1.0, Scale=1.0, Mortar_Size=gap, Mortar_Smooth=0.1, Bias=0.0, Brick_Width=long, Row_Height=wide)
    b.inputs["Color1"].default_value, b.inputs["Color2"].default_value, b.inputs["Mortar"].default_value = (0.05, 0.05, 0.05, 1), (0.95, 0.95, 0.95, 1), (0.5, 0.5, 0.5, 1)
    p.link(v, b.inputs["Vector"])
    stretch = {"x": (1.4, 26, 26), "z": (26, 1.4, 26), "y": (26, 26, 1.4)}[along]
    shade = p.mix(p.noise(1.0, 6, stretch, 0.3, 0.7), tint(dark), tint(light))
    shade = p.mix(0.55, shade, p.mix(b.outputs["Color"], tint(dark), tint(light)))
    p.colour(p.mix(b.outputs["Fac"], shade, tuple(c * 0.18 for c in tint(dark)[:3]) + (1,)))
    return p.m


def shape(name, bm, paint, smooth=False):
    """Turns a drawn shape into an object in the room."""
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.transform(AXES.to_4x4())
    for f in me.polygons:
        f.use_smooth = smooth
    o = bpy.data.objects.new(name, me)
    o.data.materials.append(paint)
    bpy.context.collection.objects.link(o)
    return o


def turned(turn):
    return Matrix.Rotation(math.radians(turn), 4, "Y")


def box(size, spot, paint, edge=0.0, turn=0, tilt=None, name="box"):
    """`spot` is its middle. `edge` rounds the corners, which is what catches the light. Long ones get more corners, because light is stored per corner."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    for axis in range(3):
        n = math.ceil(size[axis] / 1.2)
        for i in range(1, n):
            way = Vector([float(k == axis) for k in range(3)])
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=way * (size[axis] * (i / n - 0.5)), plane_no=way)
    if edge:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=min(edge, min(size) * 0.45), segments=2, affect="EDGES", profile=0.7)
    m = Matrix.Translation(spot) @ turned(turn) @ (tilt or Matrix())
    bmesh.ops.transform(bm, matrix=m, verts=bm.verts)
    return shape(name, bm, paint)


def tube(ends, radius, paint, sides=12, name="tube", cap=True):
    """A round bar from one point to another."""
    a, b = Vector(ends[0]), Vector(ends[1])
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=cap, segments=sides, radius1=radius, radius2=radius, depth=(b - a).length)
    m = Matrix.Translation((a + b) / 2) @ (b - a).to_track_quat("Z", "Y").to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=m, verts=bm.verts)
    return shape(name, bm, paint, smooth=sides > 8)


def lathe(outline, spot, paint, sides=28, turn=None, name="lathe"):
    """Spins an outline of (radius, height) points round an upright axis."""
    bm = bmesh.new()
    rings = [[bm.verts.new((r * math.cos(a), h, r * math.sin(a))) for a in (2 * math.pi * i / sides for i in range(sides))] for r, h in outline]
    for low, high in zip(rings, rings[1:]):
        for i in range(sides):
            j = (i + 1) % sides
            bm.faces.new((low[i], high[i], high[j], low[j]))
    bm.faces.new(rings[0])
    bm.faces.new(rings[-1][::-1])
    bmesh.ops.transform(bm, matrix=Matrix.Translation(spot) @ (turn or Matrix()), verts=bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return shape(name, bm, paint, smooth=True)


def sheet(corners, paint, cuts=1, name="sheet", facing=None):
    """A flat piece with four corners, anticlockwise as you look at its front. `facing` is a point its front should see."""
    bm = bmesh.new()
    a, b, _, d = (Vector(c) for c in corners)
    if facing and (b - a).cross(d - a).dot(Vector(facing) - a) < 0:
        corners = corners[::-1]
    f = bm.faces.new([bm.verts.new(c) for c in corners])
    if cuts > 1:
        bmesh.ops.subdivide_edges(bm, edges=f.edges[:], cuts=cuts - 1, use_grid_fill=True)
    return shape(name, bm, paint)


def lamp(kind, spot, power, colour="#ffffff", size=0.1, aim=None, **settings):
    """A light. `aim` is the point it's turned to."""
    data = bpy.data.lights.new(kind.lower(), kind)
    data.energy = power
    data.color = tint(colour)[:3]
    if kind == "AREA":
        data.shape, data.size, data.size_y = "RECTANGLE", *size
    elif kind == "SUN":
        data.angle = size
    else:
        data.shadow_soft_size = size
    for k, v in settings.items():
        setattr(data, k, v)
    o = bpy.data.objects.new(kind.lower(), data)
    o.location = at(*spot)
    if aim:
        o.rotation_euler = (at(*aim) - at(*spot)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(o)
    return o


def watch(turn=24, rise=6, far=5.6, look=0.95, lens=27, aside=0.0, size=(960, 570)):
    """The site's camera, with the same numbers as `View` in stage.ts."""
    s, a, r = bpy.context.scene, math.radians(turn), math.radians(rise)
    data = bpy.data.cameras.new("eye")
    data.sensor_fit = "VERTICAL"
    data.angle = math.radians(lens)
    data.shift_x = -aside * size[0] / size[1]
    o = bpy.data.objects.new("eye", data)
    p = (math.sin(a) * math.cos(r) * far, look + math.sin(r) * far, math.cos(a) * math.cos(r) * far)
    o.location = at(*p)
    o.rotation_euler = (at(0, look, 0) - at(*p)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(o)
    s.camera, s.render.resolution_x, s.render.resolution_y = o, *size


def seeded(n):
    return random.Random(n)


KINDS = {"POSITION": ("int16", "VEC3"), "_UP": ("int16", "VEC3"), "NORMAL": ("int8", "VEC3"), "COLOR_0": ("uint8", "VEC3"), "TEXCOORD_0": ("float32", "VEC2"), "TEXCOORD_1": ("uint16", "VEC2")}
CODES = {"int8": 5120, "uint8": 5121, "int16": 5122, "uint16": 5123, "float32": 5126}


def glb(path, meshes):
    """Writes meshes as one small binary file. `meshes`: name -> {attribute: numbers, "indices": numbers}.

    Positions are stored in steps of a 32767th of the mesh's size, which three.js undoes by itself.
    """
    import json
    import struct

    import numpy as np

    data, views, accessors, nodes, out = b"", [], [], [], []

    def put(a, target):
        nonlocal data
        wide = a.itemsize * (a.shape[1] if a.ndim > 1 else 1)
        step = (wide + 3) // 4 * 4 if a.ndim > 1 else wide  # each corner starts on a multiple of four bytes
        raw = a.tobytes() if step == wide else np.pad(a.reshape(len(a), -1).view(np.uint8).reshape(len(a), wide), ((0, 0), (0, step - wide))).tobytes()
        view = {"buffer": 0, "byteOffset": len(data), "byteLength": len(raw), "target": target}
        if a.ndim > 1:
            view["byteStride"] = step
        views.append(view)
        data += raw + b"\0" * (-len(raw) % 4)
        return len(views) - 1

    for name, m in meshes.items():
        every = np.concatenate([m[k] for k in ("POSITION", "_UP") if k in m])
        low, high = every.min(0), every.max(0)
        middle, size = (low + high) / 2, float((high - low).max() / 2)
        attributes = {}
        for key, (kind, shape) in KINDS.items():
            if key not in m:
                continue
            a = np.asarray(m[key], np.float32)
            if key in ("POSITION", "_UP"):
                a = (a - middle) / size
            top = {"int8": 127, "uint8": 255, "int16": 32767, "uint16": 65535}.get(kind)
            q = np.round(a * top).astype(kind) if top else a.astype(kind)
            entry = {"bufferView": put(q, 34962), "componentType": CODES[kind], "count": len(q), "type": shape}
            if top:
                entry["normalized"] = True
            if key == "POSITION":
                entry["min"], entry["max"] = q.min(0).tolist(), q.max(0).tolist()
            accessors.append(entry)
            attributes[key] = len(accessors) - 1
        index = np.asarray(m["indices"], np.uint16 if len(m["POSITION"]) < 65536 else np.uint32)
        accessors.append({"bufferView": put(index, 34963), "componentType": 5123 if index.dtype == np.uint16 else 5125, "count": len(index), "type": "SCALAR"})
        out.append({"name": name, "primitives": [{"attributes": attributes, "indices": len(accessors) - 1}]})
        nodes.append({"name": name, "mesh": len(out) - 1, "translation": [round(float(v), 6) for v in middle], "scale": [size] * 3})
    top = {"asset": {"version": "2.0"}, "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"], "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
           "nodes": nodes, "meshes": out, "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(data)}]}
    head = json.dumps(top, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(data)) + struct.pack("<I4s", len(head), b"JSON") + head + struct.pack("<I4s", len(data), b"BIN\0") + data)
