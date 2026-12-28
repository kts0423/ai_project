"""1인칭 팔 모델: 공개 사람 모델(Microsoft Rocketbox, MIT)의 오른팔을 떼어 곱게 나누고 손가락 마디마다 뼈를 심는다.

사용: python -I build_arm.py <people/read_source.py로 읽은 Sports_Male_01.npz> <중간 결과 폴더>
결과: arm.npz(살 메시·뼈·뼈 무게). 다음 단계는 dress_arm.py(소매와 장갑), paint_arm.py(그림).
좌표(m): 손목 = 원점, +X = 손등, +Y = 엄지 쪽, +Z = 팔꿈치 쪽. 왼팔은 게임이 좌우를 뒤집어 쓴다.
Blender 모듈(bpy)이 필요하다.
"""
import os
import sys

import bpy
import bmesh
import numpy as np

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
BONES = ["Root", "UpperArm", "Fore0", "Fore1", "Fore2", "Hand"] + [f"{f}{k}" for f in FINGERS for k in range(3)]
PARENT = [-1, 0, 0, 0, 0, 0] + [5 if k == 0 else 6 + f * 3 + k - 1 for f in range(5) for k in range(3)]
TRIANGLES = 11000  # 어깨까지 모두. 손에 약 7000개, 아래팔에 약 1200개가 남는다
SKIN_END = 0.235  # 손목에서 이만큼 위까지만 살을 남긴다(그 위는 늘 소매가 덮음)
# 나누면서 야윈 손가락을 사람 굵기로 되돌리는 배율: 손가락마다 [첫마디, 가운뎃마디, 끝마디]의 폭
STOUT = [(1.0, 1.03, 1.16), (1.05, 1.18, 1.20), (1.0, 1.18, 1.19), (1.0, 1.17, 1.19), (1.06, 1.30, 1.17)]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def grid(x, z):
    """x·z 축으로 만든 축 틀(열 = 축)."""
    z = unit(z)
    x = unit(x - z * (x @ z))
    return np.stack([x, np.cross(z, x), z], 1)


def source(path):
    d = np.load(path)
    names = [str(b) for b in d["bones"]]
    rest = d["rest"]

    def joint(n):
        return rest[names.index("Bip01 R " + n)][:3, 3]

    wrist = joint("Hand")
    z = unit(wrist - joint("Finger2"))
    y = joint("Finger1") - joint("Finger4")
    frame = np.stack([np.cross(unit(y - z * (y @ z)), z), unit(y - z * (y @ z)), z], 1)
    return d, names, wrist, frame


def bones(names, rest, wrist, frame):
    """뼈마다 (3×3 축, 자리). 손가락: +X = 굽히는 축, +Y = 손끝 쪽. 팔: +X = 팔꿈치가 접히는 축, +Z = 어깨 쪽."""
    def at(n):
        return (rest[names.index("Bip01 R " + n)][:3, 3] - wrist) @ frame

    def axis(n, c):
        return unit(frame.T @ rest[names.index("Bip01 R " + n)][:3, c])

    shoulder, elbow = at("UpperArm"), at("Forearm")
    upper, fore = unit(elbow - shoulder), unit(-elbow)
    hinge = unit(np.cross(upper, fore))
    out = np.tile(np.eye(4), (len(BONES), 1, 1))
    out[1, :3, :3], out[1, :3, 3] = grid(hinge, -upper), shoulder
    for k in range(3):
        out[2 + k, :3, :3], out[2 + k, :3, 3] = grid(hinge, -fore), elbow * (1 - k * 0.5)
    for f in range(5):
        for k in range(3):
            n = f"Finger{f}{k if k else ''}"
            x, y = axis(n, 2), axis(n, 0)
            y = unit(y - x * (x @ y))
            i = 6 + f * 3 + k
            out[i, :3, :3], out[i, :3, 3] = np.stack([x, y, np.cross(x, y)], 1), at(n)
    return out


def subdivide(pos, tri, uv, wei, names):
    """삼각형 짝을 사각형으로 되돌려 두 번 나누고, 굽은 곳을 더 촘촘히 남기며 줄인다."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("arm")
    me.from_pydata(pos.tolist(), [], tri.tolist())
    me.uv_layers.new(name="uv").data.foreach_set("uv", uv.astype(np.float32).reshape(-1))
    o = bpy.data.objects.new("arm", me)
    bpy.context.scene.collection.objects.link(o)
    for i, n in enumerate(names):
        g = o.vertex_groups.new(name=n)
        for v in np.nonzero(wei[:, i] > 0)[0]:
            g.add([int(v)], float(wei[v, i]), "REPLACE")
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.join_triangles(bm, faces=bm.faces, angle_face_threshold=0.7, angle_shape_threshold=1.2, cmp_uvs=True)
    bm.to_mesh(me)
    bm.free()
    s = o.modifiers.new("fine", "SUBSURF")
    s.levels = s.render_levels = 2
    s.uv_smooth = "PRESERVE_BOUNDARIES"
    fine = extract(o, names)
    d = o.modifiers.new("less", "DECIMATE")
    d.ratio = TRIANGLES / len(fine["tri"])
    d.use_collapse_triangulate = True
    return fine, extract(o, names)


def extract(o, names):
    m = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    m.calc_loop_triangles()

    def read(items, key, n, kind=float):
        a = np.empty(len(items) * n, kind)
        items.foreach_get(key, a)
        return a.reshape(-1, n) if n > 1 else a

    wei = np.zeros((len(m.vertices), len(names)), np.float32)
    group = [names.index(g.name) if g.name in names else -1 for g in o.vertex_groups]
    for v in m.vertices:
        for g in v.groups:
            if group[g.group] >= 0:
                wei[v.index, group[g.group]] = g.weight
    return {"pos": read(m.vertices, "co", 3), "nor": read(m.vertices, "normal", 3), "wei": wei,
            "corner": read(m.loops, "vertex_index", 1, np.int32), "uv": read(m.uv_layers[0].data, "uv", 2),
            "tri": np.array([t.loops[:] for t in m.loop_triangles])}


def stout(m, rest):
    """손가락을 뼈를 축으로 굵게 한다. 두께는 폭보다 덜 늘린다."""
    pos = m["pos"]
    move = np.zeros_like(pos)
    for f in range(5):
        for k in range(3):
            i = 6 + f * 3 + k
            axes, wide = rest[i, :3, :3], STOUT[f][k] - 1
            v = (pos - rest[i, :3, 3]) @ axes
            move += m["wei"][:, i:i + 1] * (v * [wide, 0, wide * 0.6]) @ axes.T
    m["pos"] = pos + move
    t = m["pos"][m["corner"][m["tri"]]]
    face = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    if (face * m["nor"][m["corner"][m["tri"]]].mean(1)).sum() < 0:
        face = -face
    nor = np.zeros_like(pos)
    for k in range(3):
        np.add.at(nor, m["corner"][m["tri"][:, k]], face)
    m["nor"] = unit(nor)


def weights(wei, pos, rest):
    """원본 뼈 무게 → 게임 뼈. 아래팔은 비틀림을 셋으로 나눠 맡는다."""
    elbow = rest[2, :3, 3]
    t = np.clip(((pos - elbow) @ unit(-elbow)) / np.linalg.norm(elbow), 0, 1)
    out = np.zeros((len(pos), len(BONES)))
    out[:, 1] = wei[:, 0]
    out[:, 2] = wei[:, 1] * np.clip(1 - 2 * t, 0, 1)
    out[:, 3] = wei[:, 1] * (1 - np.abs(2 * t - 1))
    out[:, 4] = wei[:, 1] * np.clip(2 * t - 1, 0, 1)
    out[:, 5:] = wei[:, 2:]
    return out / out.sum(1, keepdims=True)


def main():
    src, folder = sys.argv[1:3]
    d, names, wrist, frame = source(src)
    rest = bones(names, d["rest"], wrist, frame)
    ours = ["UpperArm", "Forearm", "Hand"] + [f"Finger{f}{k if k else ''}" for f in range(5) for k in range(3)]
    wei = d["wei"].reshape(-1, 3, len(names))
    pick = [names.index("Bip01 R " + n) for n in ours]
    faces = wei[:, :, pick].sum(2).mean(1) > 0.5
    pos = ((d["pos"].reshape(-1, 3, 3)[faces] - wrist) @ frame).reshape(-1, 3)
    w = wei[faces].reshape(-1, len(names))
    arm = w[:, pick]
    arm[:, 0] += w.sum(1) - arm.sum(1)  # 쇄골과 등은 위팔로
    _, first, inv = np.unique(np.round(pos, 5), axis=0, return_index=True, return_inverse=True)
    fine, less = subdivide(pos[first], inv.reshape(-1, 3), d["uv"].reshape(-1, 3, 2)[faces].reshape(-1, 2), arm[first], ours)
    out = {"bones": BONES, "parent": PARENT, "rest": rest}
    for key, m in (("fine", fine), ("less", less)):
        m["wei"] = weights(m["wei"], m["pos"], rest)
        stout(m, rest)
        for k, v in m.items():
            out[f"{key}_{k}"] = v
        z = m["pos"][m["corner"][m["tri"]]][:, :, 2].mean(1)
        print(key, "정점", len(m["pos"]), "삼각형", len(m["tri"]), "손", int((z < 0.012).sum()), "아래팔", int(((z >= 0.012) & (z < SKIN_END)).sum()))
    np.savez_compressed(os.path.join(folder, "arm.npz"), **out)


main()
