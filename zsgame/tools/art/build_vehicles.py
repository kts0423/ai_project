"""버려진 차량 4종과 배 2종, 헬기 2종(모양은 helis.py)을 Blender(bpy)로 만들고, 칠·녹·때·그늘을 그림 한 장으로 굽는다. 남의 모델은 쓰지 않는다.

사용: python -I build_vehicles.py 결과폴더 [car_pickup car_truck army_truck army_pickup boat_motor raft heli_light heli_cargo] [--size=1024] [--samples=12] [--drive]
--drive = 고쳐서 모는 차(이름_drive): 운전석을 파내고 의자·계기판을 넣으며, 유리·등·핸들·바퀴를 따로 움직일 조각으로 나눈다.
좌표: X 폭, -Y 앞, Z 위(m). glTF로 나가면 +Z가 앞. 크기는 data/loot.json의 size와 같다.
"""
import math
import os
import sys

import bpy  # bmesh·mathutils보다 먼저
import bmesh
import numpy as np
from mathutils import Matrix, Vector

ARGS = [a for a in sys.argv[2:] if not a.startswith("--")]
OPT = dict(a[2:].split("=") for a in sys.argv if a.startswith("--") and "=" in a)
OUT = sys.argv[1]
SIZE = int(OPT.get("size", 1024))
SAMPLES = int(OPT.get("samples", 12))
DRIVE = "--drive" in sys.argv
MATS = {}
PARTS = []
TAG = ["body"]  # 지금 만드는 도형이 들어갈 조각(--drive에서만 나눈다)
FAR = 20.0  # 바퀴·핸들은 이만큼 떨어뜨려 구워 차체 그늘이 묻지 않게 한다
PIVOT = {}  # 조각 -> 만든 자리(저장할 때 원점으로 되돌림)

# 운전석(--drive): tub = 파낼 상자, wheel = 핸들 가운데, dash·seat = 계기판·의자 상자들, tyres = (바퀴 가운데 폭, 반지름, 타이어 폭, 두 겹)
CABS = {
    "car_pickup": {"tub": ((-0.84, 0.84), (-0.8, 0.62), (0.52, 1.25)), "wheel": (0.4, -0.4, 1.12), "dash": ((-0.84, 0.84), (-0.82, -0.56), (0.86, 1.1)),
                   "seats": [((-0.72, 0.72), (0.02, 0.5), (0.52, 0.84)), ((-0.72, 0.72), (0.44, 0.6), (0.8, 1.36))], "tyres": [("wheel", 0.375, 0.24, False)], "rim": "rim"},
    "car_truck": {"tub": ((-0.95, 0.95), (-2.4, -1.04), (1.06, 1.55)), "wheel": (0.45, -1.98, 1.52), "dash": ((-0.95, 0.95), (-2.42, -2.16), (1.2, 1.46)),
                  "seats": [((0.16, 0.76), (-1.58, -1.14), (1.06, 1.36)), ((0.16, 0.76), (-1.2, -1.06), (1.32, 1.95)), ((-0.76, -0.16), (-1.58, -1.14), (1.06, 1.36)), ((-0.76, -0.16), (-1.2, -1.06), (1.32, 1.95))],
                  "tyres": [("wheel", 0.45, 0.26, False), ("wheel2", 0.45, 0.24, True)], "rim": "rim"},
    "army_truck": {"tub": ((-0.95, 0.95), (-1.4, -0.4), (0.98, 1.75)), "wheel": (0.45, -1.04, 1.6), "dash": ((-0.95, 0.95), (-1.42, -1.22), (1.3, 1.62)),
                   "seats": [((0.16, 0.76), (-0.86, -0.46), (0.98, 1.34)), ((0.16, 0.76), (-0.5, -0.4), (1.3, 1.85)), ((-0.76, -0.16), (-0.86, -0.46), (0.98, 1.34)), ((-0.76, -0.16), (-0.5, -0.4), (1.3, 1.85))],
                   "tyres": [("wheel", 0.52, 0.3, False)], "rim": "olive"},
    "army_pickup": {"tub": ((-0.93, 0.93), (-0.86, 0.86), (0.7, 1.4)), "wheel": (0.45, -0.46, 1.3), "dash": ((-0.93, 0.93), (-0.88, -0.64), (1.0, 1.24)),
                    "seats": [((0.16, 0.76), (-0.12, 0.34), (0.7, 0.98)), ((0.16, 0.76), (0.28, 0.42), (0.94, 1.5)), ((-0.76, -0.16), (-0.12, 0.34), (0.7, 0.98)), ((-0.76, -0.16), (0.28, 0.42), (0.94, 1.5))],
                    "tyres": [("wheel", 0.47, 0.31, False)], "rim": "olive"},
}


# ---------------------------------------------------------------- 재질

# 이름: (색, 거칠기, 금속, 녹, 때)
LOOK = {
    "steel": ((0.16, 0.165, 0.17), 0.55, 0.7, 0.55, 0.5), "dark": ((0.018, 0.019, 0.02), 0.8, 0.0, 0.0, 0.6),
    "gap": ((0.006, 0.006, 0.006), 0.95, 0.0, 0.0, 0.0), "rubber": ((0.022, 0.021, 0.02), 0.9, 0.0, 0.0, 0.8),
    "glass": ((0.03, 0.042, 0.045), 0.12, 0.0, 0.0, 0.42), "chrome": ((0.42, 0.42, 0.41), 0.3, 0.9, 0.35, 0.4),
    "lamp": ((0.42, 0.41, 0.36), 0.2, 0.0, 0.0, 0.35), "red": ((0.28, 0.02, 0.015), 0.25, 0.0, 0.0, 0.35),
    "rim": ((0.3, 0.3, 0.29), 0.5, 0.5, 0.8, 0.35), "amber": ((0.5, 0.17, 0.02), 0.25, 0.0, 0.0, 0.35), "wood": ((0.15, 0.1, 0.06), 0.9, 0.0, 0.0, 0.5),
    "canvas": ((0.115, 0.115, 0.07), 0.95, 0.0, 0.0, 0.4), "seat": ((0.05, 0.045, 0.04), 0.9, 0.0, 0.0, 0.5),
}


def material(name, spec=None):
    """칠한 철판: 바탕색 + 모서리·아래쪽·얼룩에 녹 + 흙먼지 + 구석의 그늘. 굽기용으로 색·거칠기·금속을 따로 낸다."""
    if name in MATS:
        return MATS[name]
    color, rough, metal, rust, dirt = spec or LOOK[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    N = lambda k, **kw: _node(t, k, **kw)
    L = t.links.new
    geo, tc = N("ShaderNodeNewGeometry"), N("ShaderNodeTexCoord")
    sep = N("ShaderNodeSeparateXYZ")
    L(tc.outputs["Object"], sep.inputs[0])

    def noise(scale, detail=6, stretch=None):
        n = N("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        src = tc.outputs["Object"]
        if stretch:
            mp = N("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = stretch
            L(src, mp.inputs[0])
            src = mp.outputs[0]
        L(src, n.inputs["Vector"])
        return n.outputs[0]

    def math_(op, a, b=0.5, c=None):
        n = N("ShaderNodeMath", operation=op)
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]

    def ramp(v, lo, hi):
        n = N("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        L(v, n.inputs["Value"])
        n.inputs["From Min"].default_value, n.inputs["From Max"].default_value = lo, hi
        return n.outputs[0]

    def blend(fac, a, b):
        n = N("ShaderNodeMix", data_type="RGBA")
        L(fac, n.inputs["Factor"]) if not isinstance(fac, float) else setattr(n.inputs["Factor"], "default_value", fac)
        for k, v in ((6, a), (7, b)):
            if isinstance(v, tuple):
                n.inputs[k].default_value = (*v, 1)
            else:
                L(v, n.inputs[k])
        return n.outputs[2]

    ao = N("ShaderNodeAmbientOcclusion", samples=8)
    ao.inputs["Distance"].default_value = 0.45
    near = N("ShaderNodeAmbientOcclusion", samples=8)
    near.inputs["Distance"].default_value = 0.09
    # 바랜 칠
    fade = ramp(noise(2.2), 0.35, 0.7)
    c = blend(fade, tuple(x * 0.78 for x in color), tuple(min(1, x * 1.25 + 0.012) for x in color))
    masks_rough = rough
    rust_mask = None
    if rust > 0:
        blot = noise(5.5, 9)
        fine = noise(38, 5)
        edge = ramp(math_("SUBTRACT", 1.0, near.outputs["AO"]), 0.18, 0.6)
        low = ramp(math_("SUBTRACT", 1.15, sep.outputs[2]), 0.2, 0.9)
        v = math_("ADD", math_("MULTIPLY", blot, 0.72), math_("MULTIPLY", fine, 0.28))
        v = math_("ADD", v, math_("MULTIPLY", edge, 0.09))
        v = math_("ADD", v, math_("MULTIPLY", low, 0.07))
        at = 0.78 - rust * 0.24
        rust_mask = ramp(v, at, at + 0.035)
        halo = ramp(v, at - 0.05, at + 0.01)
        c = blend(math_("MULTIPLY", halo, 0.55), c, (0.16, 0.085, 0.045))
        brown = blend(ramp(fine, 0.38, 0.62), (0.055, 0.022, 0.012), (0.21, 0.085, 0.032))
        c = blend(rust_mask, c, brown)
        streak = ramp(noise(9, 3, (1.0, 1.0, 0.07)), 0.56, 0.72)
        c = blend(math_("MULTIPLY", streak, 0.3 * rust + 0.08), c, (0.12, 0.06, 0.03))
    if dirt > 0:
        grime = ramp(math_("ADD", noise(3.3, 8), math_("MULTIPLY", math_("SUBTRACT", 0.9, sep.outputs[2]), 0.32)), 0.46, 0.78)
        up = N("ShaderNodeSeparateXYZ")
        L(geo.outputs["Normal"], up.inputs[0])
        dust = math_("MULTIPLY", ramp(up.outputs[2], 0.3, 0.95), ramp(noise(6, 8), 0.3, 0.7))
        c = blend(math_("MULTIPLY", grime, dirt), c, (0.105, 0.082, 0.055))
        c = blend(math_("MULTIPLY", dust, dirt * 0.75), c, (0.2, 0.17, 0.125))
        masks_rough = math_("ADD", rough, math_("MULTIPLY", math_("MAXIMUM", grime, dust), dirt * 0.7))
    if rust_mask is not None:
        masks_rough = math_("MAXIMUM", masks_rough, math_("MULTIPLY", rust_mask, 0.92))
    shade = math_("MULTIPLY", ramp(ao.outputs["AO"], -0.15, 0.95), math_("ADD", 0.35, math_("MULTIPLY", ramp(near.outputs["AO"], 0.0, 0.85), 0.65)))
    c = blend(shade, (0.004, 0.0035, 0.003), c)
    metal_v = metal if rust_mask is None else math_("MULTIPLY", metal, math_("SUBTRACT", 1.0, rust_mask))
    orm = N("ShaderNodeCombineColor")
    orm.inputs[0].default_value = 1.0
    for i, v in ((1, masks_rough), (2, metal_v)):
        if isinstance(v, (int, float)):
            orm.inputs[i].default_value = v
        else:
            L(v, orm.inputs[i])
    # 찌그러짐과 녹의 두께
    bump = N("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.02
    bump.inputs["Strength"].default_value = 0.5
    h = math_("MULTIPLY", noise(4.0, 2), 0.7 if name not in ("glass", "lamp") else 0.1)
    if rust_mask is not None:
        h = math_("ADD", h, math_("MULTIPLY", rust_mask, math_("MULTIPLY", noise(60, 4), 0.22)))
    if name == "canvas":
        h = math_("ADD", h, math_("MULTIPLY", noise(9, 3, (1.0, 0.35, 1.0)), 0.9))
    if name == "rubber":  # 트고 닳은 결
        h = math_("ADD", h, math_("MULTIPLY", noise(26, 1, (0.35, 1.0, 1.0)), 0.8))
    L(h, bump.inputs["Height"])
    em, bs = N("ShaderNodeEmission"), N("ShaderNodeBsdfDiffuse")
    L(bump.outputs[0], bs.inputs["Normal"])
    out = N("ShaderNodeOutputMaterial")
    img = N("ShaderNodeTexImage")
    MATS[name] = m
    m["pins"] = 1
    PINS[name] = (t, em, bs, out, c, orm.outputs[0], img)
    return m


PINS = {}


def _node(t, kind, **kw):
    n = t.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


# ---------------------------------------------------------------- 도형

def obj(bm, mat, bevel=0.0, seg=2, smooth=35):
    me = bpy.data.meshes.new("part")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new("part", me)
    bpy.context.collection.objects.link(o)
    me.materials.append(material(mat))
    if bevel:
        b = o.modifiers.new("b", "BEVEL")
        b.width, b.segments, b.limit_method, b.angle_limit = bevel, seg, "ANGLE", math.radians(38)
        b.harden_normals = False
    o["smooth"] = smooth
    o["part"] = TAG[0]
    PARTS.append(o)
    return o


def box(mat, x, y, z, bevel=0.012, turn=None):
    """x·y·z = (작은 쪽, 큰 쪽). turn = (축, 도) 가운데를 중심으로 돌림."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    c = Vector([(a[0] + a[1]) / 2 for a in (x, y, z)])
    s = [abs(a[1] - a[0]) for a in (x, y, z)]
    m = Matrix.Diagonal((*s, 1))
    if turn:
        m = Matrix.Rotation(math.radians(turn[1]), 4, turn[0]) @ m
    bm.transform(Matrix.Translation(c) @ m)
    return obj(bm, mat, min(bevel, min(s) * 0.45), 2 if bevel > 0.01 else 1)


def both(fn):
    for s in (-1, 1):
        fn(s)


def sbox(mat, s, x, y, z, bevel=0.012, turn=None):
    x = sorted((x[0] * s, x[1] * s))
    if turn and turn[0] != "X":
        turn = (turn[0], turn[1] * s)
    return box(mat, x, y, z, bevel, turn)


def prism(mat, outline, x0, x1, bevel=0.02, taper=None):
    """옆모습(y, z) 목록을 폭 방향으로 밀어낸다. taper(y, z) → 폭 배율."""
    bm = bmesh.new()
    rows = [[bm.verts.new((x * (taper(y, z) if taper else 1), y, z)) for y, z in outline] for x in (x0, x1)]
    bm.faces.new(rows[0])
    bm.faces.new(rows[1][::-1])
    n = len(outline)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((rows[0][i], rows[1][i], rows[1][j], rows[0][j]))
    return obj(bm, mat, bevel, 2)


def arch(cy, cz, r, z0, n=9, flat=0.0):
    """바퀴 자리(앞에서 뒤로): z0 높이에서 시작해 위로 도는 호."""
    a0 = math.asin(max(-0.95, min(0.95, (z0 - cz) / r)))
    a = np.linspace(math.pi - a0, a0, n)
    return [(cy + math.cos(t) * r, cz + math.sin(t) * r * (1 - flat)) for t in a]


def lathe(mat, profile, at, segs=28, side=1, bevel=0.0):
    """(폭 방향 x, 반지름) 목록을 바퀴 축(X)으로 돌린다."""
    bm = bmesh.new()
    rings = []
    for x, r in profile:
        ring = []
        for k in range(segs):
            a = 2 * math.pi * k / segs
            ring.append(bm.verts.new((at[0] + x * side, at[1] + math.cos(a) * r, at[2] + math.sin(a) * r)))
        rings.append(ring)
    for a, b in zip(rings, rings[1:]):
        for k in range(segs):
            j = (k + 1) % segs
            bm.faces.new((a[k], a[j], b[j], b[k]))
    for ring in (rings[0], rings[-1]):
        bm.faces.new(ring)
    return obj(bm, mat, bevel, 1, 40)


def cyl(mat, a, b, r, segs=12, bevel=0.0):
    a, b = Vector(a), Vector(b)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r, radius2=r, depth=(b - a).length)
    bm.transform(Matrix.Translation((a + b) / 2) @ (b - a).to_track_quat("Z", "Y").to_matrix().to_4x4())
    return obj(bm, mat, bevel, 1, 50)


def pipe(mat, pts, r, segs=8):
    for a, b in zip(pts, pts[1:]):
        cyl(mat, a, b, r, segs)


def wheel(s, x, y, r, w, rim="steel", flat=0.0, dual=False, mud=True):
    """타이어 + 휠. s = 바깥쪽(±1), x = 타이어 가운데. flat = 바람 빠져 내려앉은 정도(m)."""
    if DRIVE and TAG[0] == "body":  # 바퀴는 fit_out이 하나씩 따로 만든다
        return
    z = r - flat
    for k in ((0, 1) if dual else (0,)):
        cx = s * (x - k * (w + 0.05))
        h = w / 2
        lathe("rubber", [(-h * 0.62, r * 0.56), (-h * 0.95, r * 0.66), (-h, r * 0.82), (-h * 0.86, r * 0.96), (-h * 0.5, r), (-h * 0.36, r), (-h * 0.33, r - 0.012), (-h * 0.25, r - 0.012), (-h * 0.22, r), (h * 0.22, r), (h * 0.25, r - 0.012), (h * 0.33, r - 0.012), (h * 0.36, r), (h * 0.5, r),
                         (h * 0.86, r * 0.96), (h, r * 0.82), (h * 0.95, r * 0.66), (h * 0.62, r * 0.56)], (cx, y, z), 40)
        lathe(rim, [(h * 0.35, r * 0.05), (h * 0.35, r * 0.2), (h * 0.12, r * 0.26), (h * 0.02, r * 0.42), (h * 0.5, r * 0.5), (h * 0.72, r * 0.585), (h * 0.55, r * 0.6), (-h * 0.6, r * 0.58)],
              (cx, y, z), 24, s)
        if k == 0:
            lathe("steel", [(h * 0.3, r * 0.17), (h * 0.62, r * 0.15), (h * 0.7, r * 0.08)], (cx, y, z), 12, s)
            for i in range(6):
                a = math.pi / 3 * i
                p = (cx + s * h * 0.12, y + math.cos(a) * r * 0.24, z + math.sin(a) * r * 0.24)
                cyl("chrome", p, (p[0] + s * 0.03, p[1], p[2]), 0.013, 6)
                q = (cx + s * h * 0.03, y + math.cos(a + 0.5) * r * 0.36, z + math.sin(a + 0.5) * r * 0.36)
                cyl("gap", q, (q[0] + s * 0.012, q[1], q[2]), r * 0.055, 8)


def cabin(mat, y0, y1, z0, x0, ry0, ry1, z1, x1, windows=("front", "back", "side"), split=None, frame=0.055, sill=0.05):
    """위가 좁은 유리 칸: 기둥만 남기고 창을 파낸 뒤 때 낀 유리를 넣는다. split = 옆 창을 나누는 기둥의 y."""
    lo = [Vector((-x0, y0, z0)), Vector((x0, y0, z0)), Vector((x0, y1, z0)), Vector((-x0, y1, z0))]
    hi = [Vector((-x1, ry0, z1)), Vector((x1, ry0, z1)), Vector((x1, ry1, z1)), Vector((-x1, ry1, z1))]
    bm = bmesh.new()
    vl, vh = [bm.verts.new(v) for v in lo], [bm.verts.new(v) for v in hi]
    bm.faces.new(vh)
    if not DRIVE:
        bm.faces.new(vl[::-1])
    names = ["front", "side", "back", "side"]
    glass = []

    def pane(a, b, c, d, open_):
        """a·b 아래, c·d 위(b 위가 c). 창틀을 남기고 판다."""
        q = [a, b, c, d]
        if not open_:
            bm.faces.new([bm.verts.new(v) for v in q])
            return
        w, h = ((b - a).length + (c - d).length) / 2, ((d - a).length + (c - b).length) / 2
        fu, f0, f1 = frame / w, sill / h, frame / h
        at = lambda u, v: (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v
        inner = [at(fu, f0), at(1 - fu, f0), at(1 - fu, 1 - f1), at(fu, 1 - f1)]
        n = (b - a).cross(d - a).normalized() * 0.028
        o_, i_ = [bm.verts.new(v) for v in q], [bm.verts.new(v) for v in inner]
        deep = [bm.verts.new(v - n) for v in inner]
        for k in range(4):
            j = (k + 1) % 4
            bm.faces.new((o_[k], o_[j], i_[j], i_[k]))
            bm.faces.new((i_[k], i_[j], deep[j], deep[k]))
        glass.append([v - n * 0.9 for v in inner])

    for k in range(4):
        j = (k + 1) % 4
        a, b, c, d = lo[k], lo[j], hi[j], hi[k]
        kind = names[k]
        if kind == "side" and split is not None and kind in windows:
            u = (split - a.y) / (b.y - a.y)
            m0, m1 = a.lerp(b, u), d.lerp(c, u)
            pane(a, m0, m1, d, True)
            pane(m0, b, c, m1, True)
        else:
            pane(a, b, c, d, kind in windows)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)
    shell = obj(bm, mat, 0.018, 2)
    if DRIVE:  # 안에서도 보이게 두께를 준다
        thick = shell.modifiers.new("t", "SOLIDIFY")
        thick.thickness, thick.offset = 0.03, -1.0
    mid = sum(lo + hi, Vector()) / 8
    for q in glass:  # 유리는 바깥만 보이면 된다(속은 안 보이게 때가 낌)
        gm = bmesh.new()
        gm.faces.new([gm.verts.new(v) for v in q])
        TAG[0] = "glass"
        pane_ = obj(gm, "glass").data
        TAG[0] = "body"
        if pane_.polygons[0].normal.dot(sum(q, Vector()) / 4 - mid) < 0:
            pane_.flip_normals()
    return glass


def line(s, x, pts, w=0.007):
    """문틈: 겉면에 붙인 검은 줄(y, z 점들)."""
    for (y0, z0), (y1, z1) in zip(pts, pts[1:]):
        a, b = Vector((s * x, y0, z0)), Vector((s * x, y1, z1))
        d = (b - a).normalized()
        n = Vector((s, 0, 0)).cross(d) * w / 2
        e = Vector((s * 0.0015, 0, 0))
        bm = bmesh.new()
        bm.faces.new([bm.verts.new(v + e) for v in (a - n, b - n, b + n, a + n)])
        o = obj(bm, "gap")
        # 겉을 보게
        if (o.data.polygons[0].normal.x > 0) != (s > 0):
            o.data.flip_normals()


# ---------------------------------------------------------------- 차

def car_pickup():
    P = "paint"
    material(P, ((0.1, 0.175, 0.225), 0.42, 0.15, 0.78, 0.55))
    r, fy, ry, zb = 0.375, -1.62, 1.5, 0.4
    # 앞부분(보닛·문 아래)
    front = [(-2.45, 0.5)] + arch(fy, r, 0.47, zb)[0:] + [(0.72, zb), (0.72, 1.1), (-0.9, 1.1), (-1.5, 1.075), (-2.3, 1.02), (-2.44, 0.97)]
    prism(P, front, -0.96, 0.96, 0.028, lambda y, z: 1.0 - 0.045 * max(0, (z - 0.8) / 0.3) - 0.05 * max(0, (-y - 1.9) / 0.55))
    box("dark", (-0.6, 0.6), (-2.3, 2.3), (0.36, 0.6), 0.02)
    # 짐칸
    def side(s):
        o = [(0.76, 0.45), (ry - 0.47, 0.45)] + arch(ry, r, 0.47, 0.45)[1:-1] + [(ry + 0.47, 0.45), (2.45, 0.52), (2.45, 1.1), (0.76, 1.1)]
        prism(P, o, s * 0.83, s * 0.96, 0.018)
        sbox(P, s, (0.8, 0.975), (0.76, 2.45), (1.09, 1.135), 0.014)
        sbox("dark", s, (0.62, 0.84), (ry - 0.5, ry + 0.5), (0.5, 0.92), 0.03)
        # 문
        line(s, 0.962, [(-0.86, 1.03), (-0.86, 0.5), (0.5, 0.5), (0.62, 0.62), (0.62, 1.03)])
        sbox("chrome", s, (0.955, 0.985), (0.38, 0.54), (0.93, 0.965), 0.008)
        sbox("dark", s, (0.955, 0.972), (-1.05, 2.4), (0.72, 0.765), 0.006)  # 옆 몰딩
        # 거울
        sbox("dark", s, (0.93, 1.05), (-0.74, -0.7), (1.14, 1.17), 0.006)
        sbox("dark", s, (1.0, 1.16), (-0.79, -0.69), (1.1, 1.3), 0.02)
        # 등
        sbox("dark", s, (0.55, 0.9), (-2.475, -2.4), (0.74, 0.96), 0.01)
        sbox("lamp", s, (0.575, 0.8), (-2.492, -2.45), (0.765, 0.935), 0.012)
        sbox("amber", s, (0.81, 0.885), (-2.488, -2.42), (0.765, 0.935), 0.01)
        sbox("red", s, (0.835, 0.95), (2.44, 2.475), (0.74, 1.04), 0.01)
        sbox("lamp", s, (0.84, 0.945), (2.44, 2.478), (0.66, 0.73), 0.008)
        wheel(s, 0.84, fy, r, 0.24, "rim", 0.02 if s > 0 else 0.0)
        wheel(s, 0.84, ry, r, 0.24, "rim", 0.0 if s > 0 else 0.03)
        sbox("dark", s, (0.86, 0.95), (ry + 0.48, ry + 0.5), (0.22, 0.5), 0.004)
    both(side)
    box("steel", (-0.84, 0.84), (0.78, 2.4), (0.66, 0.72), 0.006)
    for i in range(9):
        box("steel", (-0.68 + i * 0.17 - 0.035, -0.68 + i * 0.17 + 0.035), (0.8, 2.38), (0.72, 0.735), 0.005)
    box(P, (-0.86, 0.86), (0.75, 0.81), (0.5, 1.12), 0.014)
    box(P, (-0.83, 0.83), (2.39, 2.46), (0.6, 1.12), 0.016)
    box("dark", (-0.16, 0.16), (2.455, 2.468), (0.96, 1.02), 0.008)
    box(P, (-0.6, 0.6), (2.455, 2.466), (0.72, 0.9), 0.02)
    # 앞 얼굴
    box("dark", (-0.54, 0.54), (-2.47, -2.42), (0.75, 0.95), 0.01)
    for i in range(4):
        box("chrome", (-0.54, 0.54), (-2.485, -2.455), (0.765 + i * 0.05, 0.783 + i * 0.05), 0.005)
    box("chrome", (-0.96, 0.96), (-2.59, -2.45), (0.5, 0.66), 0.03)
    box("dark", (-0.4, 0.4), (-2.596, -2.55), (0.54, 0.62), 0.01)
    box("chrome", (-0.95, 0.95), (2.45, 2.59), (0.5, 0.64), 0.025)
    line_hood = [(-0.62, -2.35), (-0.7, -1.0)]
    for s in (-1, 1):
        a, b = line_hood
        box("gap", (s * 0.67 - 0.004, s * 0.67 + 0.004), (-2.3, -1.0), (1.02, 1.03), 0.0)
        box(P, sorted((s * 0.2, s * 0.24)), (-2.1, -1.05), (1.045, 1.086), 0.02, ("X", 2.2))
    # 유리 칸
    cabin(P, -0.92, 0.66, 1.08, 0.9, -0.32, 0.52, 1.83, 0.73, split=None)
    box(P, (-0.7, 0.7), (-0.3, 0.5), (1.815, 1.85), 0.02)
    for x in (-0.3, 0.28):
        box("dark", (x - 0.22, x + 0.22), (-0.9, -0.885), (1.135, 1.15), 0.004, ("Y", 5))
    cyl("dark", (0.84, -0.98, 1.09), (0.86, -0.85, 1.7), 0.006, 6)
    if DRIVE:
        return
    # 짐칸에 남은 것
    box("wood", (-0.5, 0.35), (1.1, 1.95), (0.735, 0.77), 0.006, ("Z", 9))
    lathe("rubber", [(-0.1, 0.2), (-0.12, 0.27), (-0.07, 0.35), (0.07, 0.35), (0.12, 0.27), (0.1, 0.2)], (0.0, 0, 0), 24)
    o = PARTS[-1]
    o.matrix_world = Matrix.Translation((0.42, 1.95, 0.86)) @ Matrix.Rotation(math.radians(82), 4, "Y")


def car_truck():
    P, C = "paint", "cargo"
    material(P, ((0.3, 0.29, 0.25), 0.45, 0.1, 0.74, 0.6))
    material(C, ((0.36, 0.37, 0.36), 0.5, 0.2, 0.7, 0.55))
    r, fy, ry = 0.45, -1.72, 1.55
    # 차대
    for s in (-1, 1):
        box("steel", sorted((s * 0.36, s * 0.46)), (-2.3, 2.55), (0.62, 0.82), 0.01)
    for y in (-0.6, 0.4, 2.3):
        box("steel", (-0.4, 0.4), (y - 0.04, y + 0.04), (0.65, 0.78), 0.008)
    cyl("steel", (-0.95, ry, r), (0.95, ry, r), 0.07)
    cyl("steel", (-0.95, fy, r), (0.95, fy, r), 0.05)
    lathe("steel", [(-0.17, 0.05), (-0.13, 0.15), (0.13, 0.15), (0.17, 0.05)], (0, ry, r), 14)
    # 운전석(엔진 위)
    cab = [(-2.56, 0.62)] + arch(fy, r, 0.56, 0.62) + [(-0.98, 0.62), (-0.98, 1.42), (-2.5, 1.42), (-2.57, 1.2)]
    prism(P, cab, -1.04, 1.04, 0.035)
    cabin(P, -2.5, -0.98, 1.4, 1.03, -2.28, -1.02, 2.3, 0.95, ("front", "side"), None, 0.07)
    box(P, (-0.94, 0.94), (-2.26, -1.04), (2.285, 2.35), 0.035)
    box("dark", (-0.8, 0.8), (-2.2, -0.96), (0.66, 1.2), 0.02)
    box("dark", (-0.78, 0.78), (-2.595, -2.54), (0.98, 1.2), 0.012)
    for i in range(4):
        box("steel", (-0.76, 0.76), (-2.605, -2.58), (1.0 + i * 0.05, 1.02 + i * 0.05), 0.004)
    box("steel", (-1.05, 1.05), (-2.62, -2.52), (0.52, 0.78), 0.03)
    for x in (-0.42, 0.42):
        box("dark", (x - 0.3, x + 0.3), (-2.51, -2.495), (1.47, 1.485), 0.004, ("Y", 4))
    def side(s):
        line(s, 1.042, [(-1.08, 1.4), (-1.08, 0.95), (-1.2, 0.72), (-2.1, 1.0), (-2.36, 1.0), (-2.36, 1.4)])
        sbox("dark", s, (1.035, 1.065), (-1.32, -1.15), (1.24, 1.28), 0.008)
        sbox("steel", s, (0.8, 1.06), (-1.2, -0.96), (0.42, 0.47), 0.008)
        sbox("dark", s, (0.62, 0.98), (-2.6, -2.54), (0.8, 0.96), 0.01)
        sbox("lamp", s, (0.65, 0.86), (-2.618, -2.56), (0.82, 0.945), 0.014)
        sbox("amber", s, (0.87, 0.965), (-2.612, -2.56), (0.82, 0.945), 0.01)
        cyl("dark", (s * 1.0, -2.36, 1.55), (s * 1.24, -2.42, 1.6), 0.012, 6)
        cyl("dark", (s * 1.0, -2.3, 2.1), (s * 1.24, -2.42, 2.08), 0.012, 6)
        cyl("dark", (s * 1.24, -2.42, 1.58), (s * 1.24, -2.42, 2.1), 0.012, 6)
        sbox("dark", s, (1.13, 1.34), (-2.45, -2.38), (1.64, 2.03), 0.02)
        wheel(s, 0.92, fy, r, 0.26, "rim", 0.0)
        wheel(s, 1.02, ry, r, 0.24, "rim", 0.0, True)
        prism("dark", arch(ry, r, 0.56, 0.62, 9) + arch(ry, r, 0.53, 0.62, 9)[::-1], s * 0.72, s * 1.17, 0.0)
        # 옆 보호대, 연료통
        for z in (0.55, 0.74):
            sbox("steel", s, (1.1, 1.13), (-0.75, 0.92), (z, z + 0.07), 0.008)
        for y in (-0.6, 0.75):
            sbox("steel", s, (1.08, 1.1), (y, y + 0.05), (0.55, 0.95), 0.004)
        sbox("red", s, (0.85, 1.05), (2.54, 2.6), (0.62, 0.74), 0.01)
    both(side)
    lathe("steel", [(-0.02, 0.19), (0.0, 0.21), (0.72, 0.21), (0.74, 0.19)], (0, 0, 0), 20)
    PARTS[-1].matrix_world = Matrix.Translation((-0.82, -0.6, 0.64)) @ Matrix.Rotation(math.radians(90), 4, "Z")
    box("dark", (0.62, 1.02), (-0.55, 0.1), (0.48, 0.8), 0.02)
    # 짐 상자
    x, y0, y1, z0, z1 = 1.18, -0.88, 2.6, 0.95, 2.86
    box("wood", (-x, x), (y0, y1), (z0 - 0.07, z0), 0.008)
    box(C, (-x, x), (y0, y1), (z0, z1), 0.012)
    for s in (-1, 1):
        for i in range(12):
            y = y0 + 0.17 + i * (y1 - y0 - 0.3) / 11
            box(C, sorted((s * x, s * (x + 0.02))), (y - 0.035, y + 0.035), (z0 + 0.12, z1 - 0.1), 0.009)
        box("steel", sorted((s * (x - 0.01), s * (x + 0.025))), (y0, y1), (z0, z0 + 0.09), 0.006)
        box("steel", sorted((s * (x - 0.01), s * (x + 0.025))), (y0, y1), (z1 - 0.07, z1 + 0.02), 0.006)
        for y in (y0, y1):
            box("steel", sorted((s * (x - 0.05), s * (x + 0.025))), (y - 0.03, y + 0.03), (z0, z1 + 0.02), 0.006)
    # 뒤 말아 올리는 문
    for i in range(11):
        z = z0 + 0.12 + i * 0.158
        box(C, (-x + 0.09, x - 0.09), (y1 - 0.005, y1 + 0.012), (z, z + 0.148), 0.006)
    box("steel", (-0.12, 0.12), (y1, y1 + 0.03), (z0 + 0.1, z0 + 0.2), 0.006)
    box("steel", (-1.1, 1.1), (2.5, 2.6), (0.45, 0.56), 0.012)


def army_wheels(s, x, ys, r, w):
    for y in ys:
        wheel(s, x, y, r, w, "olive", 0.0)


OLIVE = ((0.078, 0.088, 0.045), 0.72, 0.05, 0.62, 0.62)


def army_truck():
    O = "olive"
    material(O, OLIVE)
    r, fy, ys = 0.52, -1.95, (0.88, 1.98)
    for s in (-1, 1):
        box("steel", sorted((s * 0.38, s * 0.5)), (-2.65, 2.7), (0.78, 0.98), 0.012)
    for y in (fy, *ys):
        cyl("steel", (-1.1, y, r), (1.1, y, r), 0.075)
        lathe("steel", [(-0.2, 0.05), (-0.14, 0.17), (0.14, 0.17), (0.2, 0.05)], (0, y, r), 14)
    # 보닛
    prism(O, [(-2.6, 0.95), (-1.42, 0.95), (-1.42, 1.72), (-2.5, 1.6), (-2.6, 1.52)], -0.62, 0.62, 0.05)
    box("dark", (-0.5, 0.5), (-2.625, -2.57), (1.0, 1.5), 0.012)
    for i in range(9):
        x = -0.44 + i * 0.11
        box(O, (x - 0.022, x + 0.022), (-2.645, -2.6), (1.0, 1.5), 0.01)
    box("gap", (-0.004, 0.004), (-2.48, -1.44), (1.655, 1.665), 0, ("X", -6.3))
    # 앞 범퍼와 보호대
    box("steel", (-1.2, 1.2), (-2.79, -2.68), (0.72, 0.96), 0.02)
    for x in (-0.55, 0.55):
        pipe("steel", [(x, -2.74, 0.9), (x, -2.74, 1.56)], 0.026)
    for z in (1.18, 1.54):
        pipe("steel", [(-0.95, -2.7, z), (-0.55, -2.74, z), (0.55, -2.74, z), (0.95, -2.7, z)], 0.024)
    for x in (-0.8, 0.8):
        lathe("steel", [(-0.02, 0.03), (0.0, 0.055), (0.03, 0.055), (0.05, 0.03)], (x, -2.8, 0.84), 10)
    # 운전석
    prism(O, [(-1.5, 0.9), (-0.32, 0.9), (-0.32, 1.62), (-1.5, 1.62)], -1.05, 1.05, 0.03)
    cabin(O, -1.46, -0.34, 1.6, 1.03, -1.34, -0.36, 2.28, 0.98, ("front", "side", "back"), None, 0.07)
    box("canvas", (-1.0, 1.0), (-1.4, -0.33), (2.26, 2.36), 0.045)
    box(O, (-0.03, 0.03), (-1.475, -1.38), (1.62, 2.26), 0.008, ("X", -10))
    def side(s):
        # 앞 흙받기(평평한 판)
        prism(O, [(-2.72, 1.16), (-2.55, 1.24), (-1.5, 1.24), (-1.34, 0.98), (-1.3, 0.76), (-1.26, 0.76), (-1.3, 1.02), (-1.47, 1.29), (-2.56, 1.29), (-2.74, 1.2)], s * 0.6, s * 1.24, 0.012)
        sbox("steel", s, (0.95, 1.24), (-1.3, -0.4), (0.62, 0.67), 0.012)
        sbox("steel", s, (0.98, 1.0), (-1.2, -1.15), (0.66, 0.92), 0.004)
        cyl("dark", (s * 0.88, -2.62, 1.38), (s * 0.88, -2.44, 1.38), 0.125, 18, 0.01)
        cyl("lamp", (s * 0.88, -2.635, 1.38), (s * 0.88, -2.6, 1.38), 0.105, 18, 0.01)
        cyl("steel", (s * 0.88, -2.5, 1.27), (s * 0.88, -2.5, 1.38), 0.03)
        sbox("amber", s, (1.05, 1.16), (-2.6, -2.5), (1.29, 1.37), 0.015)
        line(s, 1.052, [(-1.4, 1.6), (-1.4, 0.98), (-0.44, 0.98), (-0.44, 1.6)])
        sbox("steel", s, (1.045, 1.08), (-0.62, -0.5), (1.46, 1.49), 0.006)
        cyl("steel", (s * 1.02, -1.38, 1.72), (s * 1.36, -1.5, 1.82), 0.012, 6)
        sbox("dark", s, (1.27, 1.47), (-1.53, -1.48), (1.72, 2.05), 0.015)
        wheel(s, 1.02, fy, r, 0.3, O)
        for y in ys:
            wheel(s, 1.06, y, r, 0.3, O)
        # 짐칸 옆판과 나무 살
        sbox(O, s, (1.2, 1.27), (-0.2, 2.76), (1.2, 1.62), 0.014)
        for i in range(6):
            y = -0.05 + i * 0.54
            sbox(O, s, (1.26, 1.3), (y, y + 0.07), (1.2, 1.66), 0.01)
        sbox("dark", s, (0.72, 1.24), (2.7, 2.72), (0.35, 0.95), 0.004)
        sbox("red", s, (1.05, 1.2), (2.72, 2.78), (1.02, 1.12), 0.012)
        # 연료통·공구함
        if s > 0:
            lathe("olive", [(0, 0.17), (0.02, 0.2), (0.6, 0.2), (0.62, 0.17)], (0, 0, 0), 18)
            PARTS[-1].matrix_world = Matrix.Translation((0.95, -0.3, 0.82)) @ Matrix.Rotation(math.radians(90), 4, "Z")
        else:
            box(O, (-1.18, -0.72), (-0.3, 0.26), (0.66, 1.04), 0.02)
            box("steel", (-1.2, -1.18), (-0.06, 0.02), (0.84, 0.9), 0.004)
    both(side)
    box("wood", (-1.24, 1.24), (-0.2, 2.76), (1.12, 1.2), 0.01)
    box(O, (-1.22, 1.22), (-0.24, -0.18), (1.2, 1.9), 0.014)
    box(O, (-1.2, 1.2), (2.7, 2.77), (1.18, 1.62), 0.016)
    for x in (-0.7, 0, 0.7):
        box(O, (x - 0.04, x + 0.04), (2.765, 2.79), (1.2, 1.6), 0.01)
    # 천막: 살 사이가 처진 지붕
    bm = bmesh.new()
    prof = [(-1.25, 1.6), (-1.25, 2.1), (-1.23, 2.42), (-1.12, 2.65), (-0.86, 2.8), (-0.45, 2.87), (0, 2.89), (0.45, 2.87), (0.86, 2.8), (1.12, 2.65), (1.23, 2.42), (1.25, 2.1), (1.25, 1.6)]
    rows = []
    n = 29
    for i in range(n):
        t = i / (n - 1)
        y = -0.2 + 2.92 * t
        sag = abs(math.sin(t * math.pi * 5)) ** 1.3
        row = []
        for x, z in prof:
            k = 1 - 0.028 * sag * (1.5 if z > 2.3 else 0.8)
            wob = 0.012 * math.sin(z * 17 + i * 1.7 + x * 5)
            row.append(bm.verts.new((x * k + wob * (1 if x > 0 else -1), y, 1.6 + (z - 1.6) * (1 - 0.04 * sag * (1 if z > 2.6 else 0.3)))))
        rows.append(row)
    for a, b in zip(rows, rows[1:]):
        for k in range(len(prof) - 1):
            bm.faces.new((a[k], a[k + 1], b[k + 1], b[k]))
    bm.faces.new(rows[0])
    o = obj(bm, "canvas", 0, 1, 60)
    # 뒤는 어두운 속
    bm = bmesh.new()
    bm.faces.new([bm.verts.new((x * 0.997, 2.712, z)) for x, z in prof])
    back = obj(bm, "canvas").data
    if back.polygons[0].normal.y < 0:
        back.flip_normals()
    for x in (-0.35, 0.38):  # 뒤 천막을 묶은 끈
        box("dark", (x - 0.02, x + 0.02), (2.71, 2.73), (1.6, 2.8), 0.004)


def army_pickup():
    O = "olive"
    material(O, OLIVE)
    r, fy, ry = 0.47, -1.72, 1.62
    body = [(-2.62, 0.72)] + arch(fy, r, 0.6, 0.55) + arch(ry, r, 0.6, 0.55) + [(2.6, 0.72), (2.62, 1.22), (0.95, 1.26), (-1.05, 1.26), (-2.35, 1.12), (-2.6, 1.0)]
    prism(O, body, -1.1, 1.1, 0.035, lambda y, z: 1.0 - 0.07 * max(0.0, (z - 0.95) / 0.3))
    box("dark", (-0.72, 0.72), (-2.4, 2.4), (0.42, 0.75), 0.03)
    for y in (fy, ry):
        cyl("steel", (-1.0, y, r), (1.0, y, r), 0.06)
    cabin(O, -1.0, 0.92, 1.24, 1.0, -0.66, 0.84, 1.86, 0.86, split=-0.02, frame=0.075)
    box(O, (-0.84, 0.84), (-0.62, 0.8), (1.85, 1.885), 0.014)
    # 지붕 해치
    lathe(O, [(0.0, 0.36), (0.0, 0.4), (0.07, 0.4), (0.07, 0.34), (0.1, 0.32)], (0, 0, 0), 24)
    PARTS[-1].matrix_world = Matrix.Translation((0, 0.12, 1.88)) @ Matrix.Rotation(math.radians(-90), 4, "Y")
    box(O, (-0.045, 0.045), (-0.855, -0.81), (1.2, 1.9), 0.008, ("X", -29))
    # 앞
    box("dark", (-0.55, 0.55), (-2.645, -2.58), (0.76, 1.0), 0.012)
    for i in range(6):
        x = -0.45 + i * 0.18
        box(O, (x - 0.03, x + 0.03), (-2.655, -2.61), (0.75, 1.01), 0.01)
    box("steel", (-1.08, 1.08), (-2.75, -2.6), (0.5, 0.72), 0.025)
    for x in (-0.62, 0.62):
        pipe("steel", [(x, -2.72, 0.68), (x, -2.72, 1.02), (x, -2.5, 1.12)], 0.024)
    pipe("steel", [(-0.62, -2.72, 1.02), (0.62, -2.72, 1.02)], 0.024)
    box("steel", (-0.14, 0.14), (-2.77, -2.7), (0.54, 0.68), 0.02)
    box(O, (-0.42, 0.42), (-2.05, -1.25), (1.17, 1.235), 0.03, ("X", 6.2))
    for i in range(6):
        box("gap", (-0.34, 0.34), (-1.95 + i * 0.1, -1.92 + i * 0.1), (1.21 + i * 0.011, 1.216 + i * 0.011), 0.0)
    def side(s):
        sbox("dark", s, (0.68, 0.98), (-2.61, -2.5), (0.8, 1.0), 0.012)
        cyl("lamp", (s * 0.83, -2.64, 0.9), (s * 0.83, -2.57, 0.9), 0.085, 18, 0.01)
        sbox("amber", s, (0.98, 1.07), (-2.56, -2.45), (0.86, 0.96), 0.012)
        for a, b in ((-0.98, -0.05), (0.03, 0.9)):
            line(s, 1.09, [(a, 1.02), (a, 0.62), (b, 0.62), (b, 1.02)])
            sbox("steel", s, (1.075, 1.115), (b - 0.2, b - 0.06), (0.98, 1.02), 0.008)
            sbox(O, s, (1.07, 1.115), (a + 0.12, b - 0.24), (0.7, 0.92), 0.018)  # 덧댄 방탄판
        cyl("dark", (s * 1.0, -0.96, 1.3), (s * 1.2, -1.02, 1.36), 0.012, 6)
        sbox("dark", s, (1.14, 1.32), (-1.06, -1.0), (1.3, 1.52), 0.015)
        sbox("steel", s, (1.06, 1.2), (-1.0, 0.9), (0.44, 0.49), 0.012)
        for y in (fy, ry):
            prism("dark", arch(y, r, 0.625, 0.55, 9) + arch(y, r, 0.59, 0.55, 9)[::-1], s * 1.04, s * 1.19, 0.0)
            wheel(s, 1.0, y, r, 0.31, O)
        sbox("red", s, (0.92, 1.05), (2.6, 2.65), (0.95, 1.08), 0.012)
        # 짐칸 둘레
        sbox(O, s, (0.94, 1.0), (0.96, 2.6), (1.24, 1.46), 0.014)
        for y in (1.2, 1.7, 2.2):
            sbox("steel", s, (0.995, 1.02), (y, y + 0.05), (1.24, 1.47), 0.006)
    both(side)
    box(O, (-0.96, 0.96), (2.55, 2.61), (1.24, 1.46), 0.014)
    box("dark", (-0.93, 0.93), (0.98, 2.54), (1.262, 1.275), 0.0)
    if DRIVE:
        return
    # 실린 것: 상자, 기름통, 말아 둔 천막
    box(O, (-0.8, -0.1), (1.7, 2.35), (1.27, 1.62), 0.02)
    box("steel", (-0.82, -0.08), (1.98, 2.06), (1.26, 1.635), 0.006)
    for i in range(3):
        box(O, (0.1 + i * 0.22, 0.27 + i * 0.22), (1.95, 2.3), (1.27, 1.72), 0.03)
        box("steel", (0.15 + i * 0.22, 0.22 + i * 0.22), (2.02, 2.22), (1.72, 1.755), 0.012)
    cyl("canvas", (-0.8, 1.3, 1.42), (0.78, 1.34, 1.42), 0.14, 16, 0.03)
    # 뒤 예비 바퀴
    wheel(1, 0.0, 0.0, 0.4, 0.24, O)


# ---------------------------------------------------------------- 배

def loft(mat, rings, bevel=0.0, smooth=50, close=True):
    """같은 수의 점으로 된 단면(앞에서 뒤로)을 이어 붙인 통. close = 단면이 닫힌 고리."""
    bm = bmesh.new()
    rows = [[bm.verts.new(p) for p in ring] for ring in rings]
    n = len(rows[0])
    for a, b in zip(rows, rows[1:]):
        for i in range(n if close else n - 1):
            j = (i + 1) % n
            bm.faces.new((a[i], a[j], b[j], b[i]))
    if close:
        bm.faces.new(rows[0])
        bm.faces.new(rows[-1][::-1])
    return obj(bm, mat, bevel, 1, smooth)


def boat_motor():
    """바깥에 엔진을 단 작은 고기잡이배. 물에 0.26m 잠기고 바닥 널은 그보다 위(0.36m)에 있다."""
    P = "paint"
    material(P, ((0.42, 0.45, 0.43), 0.45, 0.1, 0.42, 0.6))
    material("stripe", ((0.05, 0.16, 0.23), 0.45, 0.1, 0.5, 0.5))
    # 앞(-y)에서 뒤로: (y, 바닥 가운데 높이, 모서리 폭, 모서리 높이, 뱃전 폭, 뱃전 높이)
    st = [(-2.52, 0.62, 0.03, 0.72, 0.07, 0.98), (-2.3, 0.3, 0.16, 0.5, 0.36, 0.95), (-1.9, 0.12, 0.42, 0.34, 0.66, 0.9), (-1.3, 0.03, 0.66, 0.24, 0.88, 0.84),
          (-0.5, 0.0, 0.78, 0.2, 0.96, 0.79), (0.6, 0.0, 0.8, 0.18, 0.98, 0.76), (2.2, 0.0, 0.76, 0.17, 0.93, 0.76)]
    t = 0.045
    rings = []
    for y, k, cw, cz, w, g in st:
        f = max(0.36, k + 0.1)
        iw = max(0.012, cw + (w - cw) * max(0.0, (f - cz) / max(g - cz, 0.01)) - t)
        rings.append([(0, y, k), (cw, y, cz), (w, y, g), (max(w - t, 0.015), y, g), (iw, y, min(f, g - 0.05)), (0, y, min(f, g - 0.05)),
                      (-iw, y, min(f, g - 0.05)), (-max(w - t, 0.015), y, g), (-w, y, g), (-cw, y, cz)])
    loft(P, rings, 0.006, 40)
    both(lambda s: loft("stripe", [[(s * (w + 0.004 - (w - cw) * 0.2), y, g - (g - cz) * 0.2), (s * (w + 0.006 - (w - cw) * 0.36), y, g - (g - cz) * 0.36)] for y, k, cw, cz, w, g in st], 0, 50, False))
    both(lambda s: pipe("rubber", [(s * (w + 0.005), y, g) for y, k, cw, cz, w, g in st], 0.03, 8))
    box(P, (-0.9, 0.9), (2.16, 2.23), (0.12, 0.8), 0.015)
    for y in np.arange(-1.55, 2.1, 0.29):  # 바닥 널
        w = float(np.interp(y, [a[0] for a in st], [a[2] for a in st])) - 0.02
        box("wood", (-w, w), (y, y + 0.27), (0.352, 0.375), 0.004)
    # 앞쪽 짐 상자, 가운데 조종대, 앉는 자리
    box("wood", (-0.42, 0.42), (-1.62, -1.12), (0.37, 0.7), 0.012)
    box("wood", (-0.45, 0.45), (-1.65, -1.09), (0.7, 0.74), 0.01)
    box("steel", (-0.07, 0.07), (-1.098, -1.085), (0.6, 0.7), 0.004)
    box(P, (-0.36, 0.36), (-0.5, -0.12), (0.37, 1.02), 0.03, None)
    box("dark", (-0.33, 0.33), (-0.47, -0.1), (1.0, 1.05), 0.012, ("X", -10))
    loft("glass", [[(-0.33, -0.5, 1.04), (0.33, -0.5, 1.04)], [(-0.27, -0.36, 1.36), (0.27, -0.36, 1.36)]], 0, 30, False)
    pipe("chrome", [(-0.33, -0.5, 1.04), (-0.27, -0.36, 1.36), (0.27, -0.36, 1.36), (0.33, -0.5, 1.04)], 0.011, 8)
    for i, x in enumerate((-0.2, -0.07, 0.24)):
        cyl("chrome", (x, -0.13, 0.86), (x, -0.112, 0.86), 0.045, 16)
        cyl("dark", (x, -0.125, 0.86), (x, -0.108, 0.86), 0.038, 16)
    box("wood", (-0.42, 0.42), (0.62, 1.02), (0.37, 0.78), 0.012)
    box("seat", (-0.4, 0.4), (0.62, 1.0), (0.78, 0.86), 0.03)
    box("seat", (-0.4, 0.4), (1.0, 1.07), (0.8, 1.16), 0.03)
    box("wood", (-0.84, 0.84), (1.62, 1.98), (0.62, 0.66), 0.01)
    # 밧줄, 고리, 연료통, 앞등과 뒷등
    for a in range(3):
        ring = [(-0.52 + math.cos(k * math.pi / 8) * (0.15 - a * 0.02), 1.36 + math.sin(k * math.pi / 8) * (0.15 - a * 0.02), 0.39 + a * 0.028) for k in range(17)]
        pipe("canvas", ring, 0.017, 6)
    material("can", ((0.36, 0.045, 0.025), 0.4, 0.0, 0.3, 0.4))
    box("can", (0.36, 0.66), (1.22, 1.44), (0.37, 0.62), 0.03)
    cyl("steel", (0, -2.3, 0.94), (0, -2.3, 1.03), 0.02, 8)
    cyl("steel", (-0.09, -2.3, 1.03), (0.09, -2.3, 1.03), 0.016, 8)
    both(lambda s: cyl("steel", (s * 0.95, 1.9, 0.79), (s * 0.95, 2.05, 0.79), 0.018, 8))
    box("dark", (-0.16, 0.16), (-0.57, -0.49), (0.86, 0.98), 0.012)
    box("lamp", (-0.14, 0.14), (-0.585, -0.56), (0.875, 0.965), 0.01)
    box("red", (-0.86, -0.76), (2.225, 2.245), (0.66, 0.72), 0.006)
    box("red", (0.76, 0.86), (2.225, 2.245), (0.66, 0.72), 0.006)
    # 엔진: 뒤판에 걸어 두고, 꺾으면 함께 돈다
    if DRIVE:
        TAG[0] = "motor"
        PIVOT["motor"] = (0.0, 2.34, 0.6)
    box("steel", (-0.13, 0.13), (2.14, 2.3), (0.56, 0.86), 0.015)
    box("dark", (-0.17, 0.17), (2.2, 2.62), (0.84, 1.2), 0.06)
    box("stripe", (-0.172, 0.172), (2.24, 2.58), (0.93, 0.99), 0.004)
    box("steel", (-0.07, 0.07), (2.3, 2.46), (0.1, 0.86), 0.03)
    box("steel", (-0.13, 0.13), (2.28, 2.62), (0.09, 0.105), 0.004)
    prism("steel", [(2.3, 0.1), (2.5, 0.1), (2.44, -0.14), (2.34, -0.14)], -0.012, 0.012, 0.004)
    cyl("steel", (0, 2.26, -0.02), (0, 2.58, -0.02), 0.05, 12, 0.015)
    for k in range(3):
        a = 2 * math.pi * k / 3
        box("steel", (math.cos(a) * 0.08 - 0.045, math.cos(a) * 0.08 + 0.045), (2.57, 2.582), (-0.02 + math.sin(a) * 0.08 - 0.045, -0.02 + math.sin(a) * 0.08 + 0.045), 0.004, ("Y", 30))
    TAG[0] = "body"


def raft():
    """통나무를 밧줄로 묶은 뗏목. 물에 0.2m 잠긴다. 노(steer)는 따로 움직인다."""
    material("log", ((0.13, 0.085, 0.05), 0.92, 0.0, 0.0, 0.5))
    material("cut", ((0.3, 0.2, 0.11), 0.9, 0.0, 0.0, 0.4))
    n = 8
    for i in range(n):
        x = -1.12 + i * 0.32
        r = 0.158 + 0.016 * math.sin(i * 2.3)
        y0, y1 = -1.62 + 0.09 * math.sin(i * 1.7), 1.6 + 0.08 * math.cos(i * 2.1)
        cyl("log", (x, y0, 0.16), (x, y1, 0.16), r, 14, 0.02)
        for y, d in ((y0, -1), (y1, 1)):
            cyl("cut", (x, y - d * 0.01, 0.16), (x, y + d * 0.004, 0.16), r * 0.86, 14)
    for y in (-1.1, 0.0, 1.1):
        cyl("log", (-1.26, y, 0.34), (1.26, y, 0.34), 0.055, 10, 0.01)
        for i in range(n):
            x = -1.12 + i * 0.32
            for e in (-0.05, 0.0, 0.05):
                pipe("canvas", [(x - 0.17, y + e - 0.02, 0.3), (x - 0.05, y + e, 0.41), (x + 0.05, y + e, 0.41), (x + 0.17, y + e + 0.02, 0.3)], 0.013, 5)
    for i in range(7):  # 가운데 널
        box("wood", (-0.62, 0.62), (-0.86 + i * 0.25, -0.63 + i * 0.25), (0.392, 0.418), 0.005, ("Z", (-1) ** i * 0.8))
    box("wood", (-0.3, 0.3), (0.18, 0.56), (0.418, 0.7), 0.012)  # 앉는 나무 상자
    box("wood", (-0.33, 0.33), (0.15, 0.59), (0.7, 0.73), 0.008)
    if DRIVE:
        TAG[0] = "steer"
        PIVOT["steer"] = (0.0, FAR, 0.0)
        cyl("wood", (0, FAR, 0.75), (0, FAR, -0.75), 0.021, 10)
        cyl("wood", (-0.07, FAR, 0.75), (0.07, FAR, 0.75), 0.019, 8)
        prism("wood", [(FAR - 0.013, -0.7), (FAR + 0.013, -0.7), (FAR + 0.009, -1.22), (FAR - 0.009, -1.22)], -0.085, 0.085, 0.008)
        TAG[0] = "body"
    else:
        cyl("wood", (0.85, -0.7, 0.44), (0.85, 0.8, 0.44), 0.021, 10)
        box("wood", (0.765, 0.935), (0.78, 1.3), (0.43, 0.452), 0.006)


VEHICLES = {"car_pickup": car_pickup, "car_truck": car_truck, "army_truck": army_truck, "army_pickup": army_pickup, "boat_motor": boat_motor, "raft": raft}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helis  # noqa: E402

VEHICLES.update(helis.make(globals()))


def split_boat():
    """배: 앞등·뒷등·유리를 나누고 핸들을 따로 만든다. 운전석은 파낼 것이 없다."""
    for o in PARTS:
        mat = o.data.materials[0].name
        if mat in ("lamp", "glass") or mat == "red":
            o["part"] = {"red": "tail"}.get(mat, mat)
    if "steer" not in PIVOT:
        TAG[0] = "steer"
        helm()
        TAG[0] = "body"


def helm():
    """핸들: 원점에 세워 만들고(축 = Y) 게임에서 기울인다."""
    TAG[0] = "steer"
    PIVOT["steer"] = (0.0, FAR, 0.0)
    at = lambda a, r: (math.cos(a) * r, FAR, math.sin(a) * r)
    ring = [at(2 * math.pi * k / 28, 0.185) for k in range(29)]
    pipe("dark", ring, 0.0145, 8)
    for a in (math.pi * 0.5 * 3, math.radians(18), math.radians(162)):
        cyl("dark", (0, FAR - 0.02, 0), at(a, 0.18), 0.012, 8)
    cyl("dark", (0, FAR - 0.035, 0), (0, FAR + 0.012, 0), 0.045, 16, 0.008)


def fit_out(name):
    """몰 수 있게 꾸민다: 운전석을 파내고 의자·계기판·핸들을 넣고, 바퀴를 따로 만들고, 등을 나눈다."""
    cab = CABS[name]
    for o in PARTS:  # 앞등과 뒷등은 켜고 끌 조각
        mat, y = o.data.materials[0].name, sum(v.co.y for v in o.data.vertices) / len(o.data.vertices)
        if mat == "lamp" and y < 0:
            o["part"] = "lamp"
        elif mat == "red":
            o["part"] = "tail"
    lo, hi = [[a[i] for a in cab["tub"]] for i in (0, 1)]
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    bm.transform(Matrix.Translation([(a + b) / 2 for a, b in zip(lo, hi)]) @ Matrix.Diagonal((*[b - a for a, b in zip(lo, hi)], 1)))
    me = bpy.data.meshes.new("tub")
    bm.to_mesh(me)
    bm.free()
    tub = bpy.data.objects.new("tub", me)
    bpy.context.collection.objects.link(tub)
    bpy.context.view_layer.update()
    for o in PARTS:
        if o["part"] != "body" or o.modifiers.get("t"):
            continue
        ps = [o.matrix_world @ v.co for v in o.data.vertices]
        if all(max(p[i] for p in ps) > lo[i] and min(p[i] for p in ps) < hi[i] for i in range(3)):
            cut = o.modifiers.new("cut", "BOOLEAN")
            cut.object, cut.operation, cut.solver = tub, "DIFFERENCE", "EXACT"
    x, y, z = cab["dash"]
    box("dark", x, y, z, 0.03)
    wx, wy, wz = cab["wheel"]
    box("gap", (wx - 0.17, wx + 0.17), (y[1] - 0.05, y[1] - 0.02), (z[1] - 0.02, z[1] + 0.075), 0.01)
    for i, (dx, r) in enumerate(((-0.09, 0.036), (0.0, 0.028), (0.09, 0.036))):  # 계기
        cyl("chrome", (wx + dx, y[1] - 0.022, z[1] + 0.022), (wx + dx, y[1] - 0.014, z[1] + 0.022), r + 0.004, 16)
        cyl("dark", (wx + dx, y[1] - 0.02, z[1] + 0.022), (wx + dx, y[1] - 0.011, z[1] + 0.022), r, 16)
        box("lamp", (wx + dx - 0.002, wx + dx + 0.002), (y[1] - 0.012, y[1] - 0.008), (z[1] + 0.022, z[1] + 0.02 + r * 0.8), 0, ("Y", 40 - i * 45))
    box("gap", (-0.14, 0.14), (y[1] - 0.012, y[1] + 0.004), (z[0] + 0.1, z[0] + 0.17), 0.006)  # 라디오 자리
    box("steel", (-0.62, -0.26), (y[1] - 0.012, y[1] + 0.003), (z[0] + 0.05, z[0] + 0.17), 0.008)  # 물건 넣는 칸
    for a, b, c in cab["seats"]:
        box("seat", a, b, c, 0.045)
    floor = cab["tub"][2][0]
    cyl("dark", (0.02, wy + 0.18, floor), (0.02, wy + 0.1, z[1] - 0.02), 0.012, 8)  # 변속기 막대
    lathe("dark", [(-0.03, 0.012), (-0.015, 0.028), (0.015, 0.028), (0.03, 0.012)], (0.02, wy + 0.1, z[1]), 12)
    cyl("dark", (wx, y[1] - 0.03, wz - 0.1), (wx, wy - 0.015, wz - 0.01), 0.03, 10)
    helm()
    for i, (tag, r, w, dual) in enumerate(cab["tyres"]):
        TAG[0] = tag
        PIVOT[tag] = (FAR * (i + 1), 0.0, 0.0)
        wheel(1, PIVOT[tag][0] + (0 if not dual else (w + 0.05) / 2), 0.0, r, w, cab["rim"], r, dual)
    TAG[0] = "body"


# ---------------------------------------------------------------- 굽기와 저장

def join():
    dg = bpy.context.evaluated_depsgraph_get()
    bpy.context.view_layer.update()
    bm = bmesh.new()
    mats = []
    tags = []
    layer = bm.faces.layers.int.new("part")
    for o in PARTS:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        me.transform(o.matrix_world)
        name = o.data.materials[0]
        if name not in mats:
            mats.append(name)
        me.polygons.foreach_set("material_index", [mats.index(name)] * len(me.polygons))
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.set_sharp_from_angle(angle=math.radians(o["smooth"]))
        first = len(bm.faces)
        bm.from_mesh(me)
        if o["part"] not in tags:
            tags.append(o["part"])
        bm.faces.ensure_lookup_table()
        for k in range(first, len(bm.faces)):
            bm.faces[k][layer] = tags.index(o["part"])
    me = bpy.data.meshes.new("car")
    bm.to_mesh(me)
    for m in mats:
        me.materials.append(m)
    me["tags"] = tags
    car = bpy.data.objects.new("car", me)
    for o in PARTS:
        bpy.data.objects.remove(o)
    bpy.context.collection.objects.link(car)
    bpy.context.view_layer.objects.active = car
    car.select_set(True)
    return car


def bake(car, name):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.use_denoising = False
    sc.render.bake.margin = 6
    for i, (kind, samples, space) in enumerate((("color", SAMPLES, "sRGB"), ("orm", 1, "Non-Color"), ("normal", 2, "Non-Color"))):
        img = bpy.data.images.new(kind, SIZE, SIZE, float_buffer=False)
        img.colorspace_settings.name = space
        sc.cycles.samples = samples
        for t, em, bs, out, c, orm, tex in PINS.values():
            t.links.new((bs if kind == "normal" else em).outputs[0], out.inputs[0])
            if kind != "normal":
                t.links.new(c if kind == "color" else orm, em.inputs[0])
            tex.image = img
            t.nodes.active = tex
        bpy.ops.object.bake(type="NORMAL" if kind == "normal" else "EMIT")
        px = np.empty(SIZE * SIZE * 4, np.float32)
        img.pixels.foreach_get(px)
        a = (np.clip(px.reshape(SIZE, SIZE, 4)[::-1, :, :3], 0, 1) * 255 + 0.5).astype(np.uint8)
        from PIL import Image
        Image.fromarray(a).save(f"{OUT}/{name}{['', '_orm', '_n'][i]}.webp", quality=90, method=4)


def save(car, name):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "people"))
    from rig import write_glb
    me = car.data
    me.calc_loop_triangles()
    n = len(me.loops)
    vi, uv, no = np.empty(n, np.int32), np.empty(n * 2), np.empty(n * 3)
    co = np.empty(len(me.vertices) * 3)
    me.loops.foreach_get("vertex_index", vi)
    me.uv_layers[0].data.foreach_get("uv", uv)
    me.corner_normals.foreach_get("vector", no)
    me.vertices.foreach_get("co", co)
    turn = lambda v: v.reshape(-1, 3)[:, [0, 2, 1]] * [1, 1, -1]
    pos, no = turn(co)[vi], turn(no)
    uv = uv.reshape(-1, 2) * [1, -1] + [0, 1]
    tri = np.array([t.loops[:] for t in me.loop_triangles]).reshape(-1)
    if DRIVE:
        return save_parts(me, name, write_glb, pos, no, uv, tri, turn)
    key = np.round(np.concatenate([pos * 1e4, no * 100, uv * 8192], 1)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    blobs = [(pos[first].astype(np.float32), "VEC3", 34962), (no[first].astype(np.float32), "VEC3", 34962), (uv[first].astype(np.float32), "VEC2", 34962),
             (inv[tri].astype(np.uint32), "SCALAR", 34963)]
    write_glb(f"{OUT}/{name}.glb", {"scenes": [{"nodes": [0]}], "nodes": [{"name": name, "mesh": 0}],
              "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}]}]}, blobs)
    print(f"{name}: 삼각형 {len(tri) // 3}, 꼭짓점 {len(first)}, 크기 {np.ptp(pos, 0).round(2)}, 바닥 {pos[:, 1].min():.2f}")


def save_parts(me, name, write_glb, pos, no, uv, tri, turn):
    """조각마다 메시 하나(이름 = 조각). 핸들과 바퀴는 제 원점으로 옮긴다."""
    part = np.empty(len(me.polygons), np.int32)
    me.attributes["part"].data.foreach_get("value", part)
    of_tri = np.empty(len(me.loop_triangles), np.int32)
    me.loop_triangles.foreach_get("polygon_index", of_tri)
    of_tri = part[of_tri]
    blobs, nodes, meshes = [], [], []
    for k, tag in enumerate(me["tags"]):
        t = tri.reshape(-1, 3)[of_tri == k].reshape(-1)
        p = pos[t] - (turn(np.array(PIVOT[tag])) if tag in PIVOT else 0)
        key = np.round(np.concatenate([p * 1e4, no[t] * 100, uv[t] * 8192], 1)).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        n = len(blobs)
        blobs += [(p[first].astype(np.float32), "VEC3", 34962), (no[t][first].astype(np.float32), "VEC3", 34962), (uv[t][first].astype(np.float32), "VEC2", 34962),
                  (inv.reshape(-1).astype(np.uint32), "SCALAR", 34963)]
        nodes.append({"name": tag, "mesh": k})
        meshes.append({"name": tag, "primitives": [{"attributes": {"POSITION": n, "NORMAL": n + 1, "TEXCOORD_0": n + 2}, "indices": n + 3}]})
        print(f"{name} {tag}: 삼각형 {len(t) // 3}, 크기 {np.ptp(p, 0).round(2)}, 가운데 {((p.max(0) + p.min(0)) / 2).round(2)}")
    write_glb(f"{OUT}/{name}.glb", {"scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes}, blobs)


def build(name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    MATS.clear(); PINS.clear(); PARTS.clear()
    PIVOT.clear()
    TAG[0] = "body"
    VEHICLES[name]()
    if DRIVE:
        if name in CABS:
            fit_out(name)
        else:
            split_boat()
        name += "_drive"
    car = join()
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.0015)
    bpy.ops.object.mode_set(mode="OBJECT")
    save(car, name)
    if SAMPLES:
        bake(car, name)


for v in (ARGS or VEHICLES):
    build(v)
