"""1인칭 손 모델(arm.glb)을 읽어 손가락을 굽히고 살을 움직인다. 좌표(m): 손목 = 원점, +X = 손등, +Y = 엄지 쪽, +Z = 팔꿈치 쪽.

손가락 각도 q[손가락] = [벌림, 굽힘1, 굽힘2, 굽힘3, 돌림](라디안). 게임의 HandPose·ArmRig와 같은 차례와 축이다.
"""
import json
import os
import struct

import numba as nb
import numpy as np

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../assets/models/player_arms/arm.glb")
THUMB, INDEX, MIDDLE, RING, LITTLE = range(5)
HAND, FIRST = 5, 6  # 뼈 번호: 손, 첫 손가락 마디
KINDS = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "<u1"}
SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rot(axis, angle):
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], float)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def bone(f, k):
    return FIRST + f * 3 + k


def read_glb(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    d, body = json.loads(b[20:20 + n]), b[28 + n:]

    def get(i):
        a = d["accessors"][i]
        c, s = SIZES[a["type"]], d["bufferViews"][a["bufferView"]]["byteOffset"]
        return np.frombuffer(body, KINDS[a["componentType"]], a["count"] * c, s).reshape(a["count"], c)

    return d, get


@nb.njit(cache=True)
def _turn(axis, angle):
    """x(0)·y(1)·-z(2)축으로 돌리는 회전."""
    c, s = np.cos(angle), np.sin(angle)
    if axis == 0:
        return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


@nb.njit(cache=True)
def _bend(q, joint, axes, r, o):
    for f in range(5):
        turn, at, last = np.eye(3), joint[HAND].copy(), HAND
        for k in range(3):
            i = FIRST + f * 3 + k
            at = at + turn @ (joint[i] - joint[last])
            last = i
            a = _turn(0, q[f, 1 + k])
            if k == 0:
                a = _turn(2, q[f, 0]) @ a @ _turn(1, q[f, 4])
            turn = turn @ axes[i] @ a @ axes[i].T
            r[i], o[i] = turn, at


@nb.njit(cache=True, fastmath=True)
def _skin(p, who, much, joint, r, o, out):
    for v in range(p.shape[0]):
        x = y = z = 0.0
        for n in range(4):
            w, i = much[v, n], who[v, n]
            if w <= 0:
                continue
            if i < HAND:  # 아래팔에 딸린 살은 손목에 붙어 있는 것으로 친다
                x, y, z = x + w * p[v, 0], y + w * p[v, 1], z + w * p[v, 2]
                continue
            a, b, c = p[v, 0] - joint[i, 0], p[v, 1] - joint[i, 1], p[v, 2] - joint[i, 2]
            x += w * (r[i, 0, 0] * a + r[i, 0, 1] * b + r[i, 0, 2] * c + o[i, 0])
            y += w * (r[i, 1, 0] * a + r[i, 1, 1] * b + r[i, 1, 2] * c + o[i, 1])
            z += w * (r[i, 2, 0] * a + r[i, 2, 1] * b + r[i, 2, 2] * c + o[i, 2])
        out[v, 0], out[v, 1], out[v, 2] = x, y, z


class Hand:
    """메시 하나(Palm = 맨손, Glove, Fore …)와 뼈."""

    def __init__(s, mesh="Palm"):
        d, get = read_glb(MODEL)
        names = [n["name"] for n in d["nodes"]]
        joints = d["skins"][0]["joints"]
        s.rest = np.linalg.inv(get(d["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float))
        s.bones = [names[j] for j in joints]
        p = d["meshes"][d["nodes"][names.index(mesh)]["mesh"]]["primitives"][0]
        a = p["attributes"]
        s.pos, s.nor = get(a["POSITION"]).astype(float), get(a["NORMAL"]).astype(float)
        s.tri = get(p["indices"]).reshape(-1, 3).astype(np.int64)
        s.wei = np.zeros((len(s.pos), len(s.bones)))
        s.who, s.much = get(a["JOINTS_0"]).astype(np.int64), get(a["WEIGHTS_0"]).astype(float)
        for j, w in zip(s.who.T, s.much.T):
            s.wei[np.arange(len(s.pos)), j] += w
        t = s.pos[s.tri]
        each = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 6
        s.area = np.zeros(len(s.pos))  # 정점마다 맡은 넓이
        for k in range(3):
            np.add.at(s.area, s.tri[:, k], each)
        s.joint = s.rest[:, :3, 3].copy()
        s.axes = s.rest[:, :3, :3].copy()
        if (s.wei[:, FIRST:] > 0.8).any():  # 손가락이 있는 메시
            s.tip = np.array([s._tip(f) for f in range(5)])
            s.thick = np.array([[s._radius(f, k) for k in range(3)] for f in range(5)])

    def _tip(s, f):
        i = bone(f, 2)
        v = s.pos[s.wei[:, i] > 0.8] - s.joint[i]
        return s.joint[i] + s.axes[i][:, 1] * (v @ s.axes[i][:, 1]).max()

    def _radius(s, f, k):
        """마디 가운데의 폭의 절반."""
        i = bone(f, k)
        v = (s.pos[s.wei[:, i] > 0.5] - s.joint[i]) @ s.axes[i]
        long = np.linalg.norm((s.joint[i + 1] if k < 2 else s.tip[f]) - s.joint[i])
        v = v[(v[:, 1] > long * 0.3) & (v[:, 1] < long * 0.7)]
        return (v[:, 0].max() - v[:, 0].min()) / 2

    def finger(s, f):
        """손가락 f에 딸린 정점."""
        return np.nonzero(s.wei[:, FIRST + f * 3:FIRST + f * 3 + 3].sum(1) > 0.55)[0]

    def phalanx(s, f, k, least=0.6):
        return np.nonzero(s.wei[:, bone(f, k)] > least)[0]

    def pad(s, f, least=0.6):
        """손끝마디의 지문 쪽 살."""
        i = bone(f, 2)
        v = np.nonzero(s.wei[:, i] > 0.8)[0]
        return v[(s.nor[v] @ s.inner(f)) > least]

    def inner(s, f):
        """손끝마디에서 지문이 보는 쪽."""
        return np.cross(s.axes[bone(f, 2)][:, 0], s.axes[bone(f, 2)][:, 1])

    def bend(s, q):
        """뼈마다 (3×3 회전, 자리). 회전은 쉬는 자세에서 얼마나 돌았는가(손 기준)."""
        r, o = np.tile(np.eye(3), (len(s.bones), 1, 1)), s.joint.copy()
        _bend(np.ascontiguousarray(q, float), s.joint, s.axes, r, o)
        return r, o

    def skin(s, posed, sel=slice(None)):
        p = s.pos[sel]
        out = np.empty_like(p)
        _skin(p, s.who[sel], s.much[sel], s.joint, *posed, out)
        return out

    def skin_normals(s, posed):
        turn = np.concatenate([np.tile(np.eye(3), (HAND, 1, 1)), posed[0][HAND:]])
        return unit(np.einsum("vb,bij,vj->vi", s.wei, turn, s.nor))

    def capsules(s, posed):
        """손가락 마디마다 [처음, 끝, 반지름]. 끝마디는 손끝에서 반지름만큼 안쪽까지."""
        r, o = posed
        out = np.zeros((5, 3, 7))
        for f in range(5):
            for k in range(3):
                i = bone(f, k)
                end = o[i + 1] if k < 2 else o[i] + r[i] @ (s.tip[f] - s.joint[i] - unit(s.tip[f] - s.joint[i]) * s.thick[f, 2])
                out[f, k] = [*o[i], *end, s.thick[f, k]]
        return out


@nb.njit(cache=True, fastmath=True)
def between(a, b):
    """두 선분 [처음 xyz, 끝 xyz, …] 사이의 가장 가까운 거리."""
    aa = bb = cc = dd = ee = 0.0
    for k in range(3):
        u, v, w = a[3 + k] - a[k], b[3 + k] - b[k], a[k] - b[k]
        aa, bb, cc, dd, ee = aa + u * u, bb + u * v, cc + v * v, dd + u * w, ee + v * w
    den = aa * cc - bb * bb
    s = min(max((bb * ee - cc * dd) / den, 0.0), 1.0) if den > 1e-12 else 0.0
    t = min(max((bb * s + ee) / cc, 0.0), 1.0)
    s = min(max((bb * t - dd) / aa, 0.0), 1.0)
    out = 0.0
    for k in range(3):
        out += (a[k] - b[k] + (a[3 + k] - a[k]) * s - (b[3 + k] - b[k]) * t) ** 2
    return np.sqrt(out)


if __name__ == "__main__":
    np.set_printoptions(precision=1, suppress=True)
    h = Hand()
    print("정점", len(h.pos), "삼각형", len(h.tri))
    for f in range(5):
        print(h.bones[bone(f, 0)][:-1], "마디", h.joint[bone(f, 0):bone(f, 2) + 1] * 1000, "끝", h.tip[f] * 1000, "반지름", h.thick[f] * 1000)
