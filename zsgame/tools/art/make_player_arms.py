"""1인칭 손·팔 모델 생성(개발용, 직접 만든 모양: 외부 모델 없음).
손가락 마디·손바닥·팔뚝을 부드럽게 이어 붙인 거리 함수(SDF)로 적고, 표면을 뽑아 삼각형을 줄인다.
실행: python3 tools/art/make_player_arms.py [자세 …]  (저장소 루트에서, numpy·scikit-image·fast-simplification 필요)
결과: assets/models/player_arms/arm_<right|left>_<자세>.glb (면 0 = 살, 면 1 = 걷은 소매)

좌표(손 기준, 단위 m): 원점 = 쥔 물건의 가운데, +Y = 엄지 쪽(쥔 막대가 뻗는 방향), +Z = 팔꿈치 쪽,
오른손은 +X가 손등. data/models.json "held"의 hands가 이 좌표로 무기에 손을 놓는다.
정점 색 rgb = 살색(그늘 포함), a = 그늘만(장갑·옷 색에 곱함). UV.x = 손톱이면 1,
UV.y = 손목에서 팔꿈치 쪽으로 잰 거리(m, 손은 음수).
"""
import json
import os
import struct
import sys

import fast_simplification
import numpy as np
from skimage.measure import marching_cubes

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "assets/models/player_arms")
VOXEL = 0.0016
TRIANGLES = 10000
# 자세: bar = 쥔 막대 반지름(m), index = 검지를 방아쇠에 거는가, sides = 만드는 손
POSES = {
    "grip": {"bar": 0.0145, "sides": ("right", "left")},
    "fist": {"bar": 0.0075, "sides": ("right", "left")},
    "trigger": {"bar": 0.0165, "index": True, "sides": ("right",)},
    "support": {"bar": 0.0215, "sides": ("left",)},
}
# 손가락: 시작 높이 y, 막대 표면에서 손가락 뿌리까지 거리 보정, 뿌리 z, 마디 길이 셋, 반지름 넷(뿌리·둘째 마디·끝마디·끝)
FINGERS = [
    ("index", 0.0290, 0.000, 0.000, (0.044, 0.026, 0.021), (0.0106, 0.0098, 0.0087, 0.0074)),
    ("middle", 0.0093, 0.003, -0.004, (0.049, 0.030, 0.022), (0.0109, 0.0100, 0.0089, 0.0076)),
    ("ring", -0.0102, 0.001, 0.001, (0.045, 0.028, 0.022), (0.0104, 0.0095, 0.0085, 0.0073)),
    ("little", -0.0285, -0.003, 0.009, (0.035, 0.021, 0.019), (0.0092, 0.0083, 0.0075, 0.0064)),
]
WRIST_Z = 0.090
WRIST_BEND = np.radians(16.0)  # 팔뚝이 새끼손가락 쪽으로 꺾인 각도
SLEEVE_START = 0.185  # 손목에서 소매 끝까지(m)
SKIN = np.array([0.625, 0.462, 0.368])
RED = np.array([0.610, 0.365, 0.290])
NAIL = np.array([0.700, 0.545, 0.470])
SHADE = np.array([0.36, 0.17, 0.12])  # 그늘진 살의 색 배율


def unit(v):
    return v / np.linalg.norm(v)


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def cone(p, a, b, r1, r2):
    """굵기가 a에서 b로 바뀌는 둥근 막대까지의 거리."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - a - t[:, None] * ab, axis=1) - (r1 + (r2 - r1) * t)


def ball(p, c, r):
    return np.linalg.norm(p - np.asarray(c, np.float32), axis=1) - r


def ellipsoid(p, c, r, axes=np.eye(3)):
    """축(axes 행)마다 반지름이 다른 공까지의 어림 거리."""
    q = ((p - np.asarray(c, np.float32)) @ np.asarray(axes, np.float32).T) / np.asarray(r, np.float32)
    return (np.linalg.norm(q, axis=1) - 1.0) * min(r)


class Hand:
    """한 자세의 뼈대와 거리 함수."""

    def __init__(self, bar, index=False):
        self.bar = bar
        self.palm_x = bar + 0.0185  # 손바닥뼈가 놓인 깊이
        self.fingers = []
        for name, y, dx, z, lengths, radii in FINGERS:
            at = np.array([self.palm_x + 0.003 + dx, z])
            joints = [at]
            for k, length in enumerate(lengths):
                if index and name == "index":  # 방아쇠: 앞으로 뻗었다가 끝마디만 굽힌다
                    turn = np.radians([24.0, 56.0, 84.0][k])
                    way = np.array([-np.sin(turn), -np.cos(turn)])
                else:  # 마디마다 막대 겉면에 닿는 방향으로 감는다
                    far = np.linalg.norm(at)
                    lean = np.arcsin(min(1.0, (bar + radii[k + 1]) / far))
                    to = -at / far
                    way = np.array([to[0] * np.cos(lean) + to[1] * np.sin(lean), -to[0] * np.sin(lean) + to[1] * np.cos(lean)])
                    if way[1] > 0 and k == 0:
                        way = np.array([to[0] * np.cos(lean) - to[1] * np.sin(lean), to[0] * np.sin(lean) + to[1] * np.cos(lean)])
                at = at + way * length
                joints.append(at)
            lift = 0.010 if index and name == "index" else 0.0
            gather = np.linspace(0.0, 1.0, 4) * -0.05 * y + lift * np.linspace(0.0, 1.0, 4)  # 끝으로 갈수록 조금 모인다
            points = [np.array([j[0], y + g, j[1]]) for j, g in zip(joints, gather)]
            self.fingers.append((points, radii))
        side = bar - 0.0145  # 굵은 것을 쥘수록 엄지가 바깥으로
        self.thumb = [np.array([0.020 + side, 0.021, 0.078]), np.array([0.006 + side * 0.4, 0.043, 0.046]),
                      np.array([-0.0175 - side, 0.047, 0.020]), np.array([-0.0330 - side * 1.6, 0.0345, -0.004])]
        self.wrist = np.array([self.palm_x - 0.003, -0.002, WRIST_Z])
        self.axis = np.array([0.0, -np.sin(WRIST_BEND), np.cos(WRIST_BEND)])
        self.up = np.array([0.0, np.cos(WRIST_BEND), np.sin(WRIST_BEND)])
        self.nails = []
        for points, radii in self.fingers + [(self.thumb[1:], (0.0, 0.0115, 0.0112, 0.0092))]:
            way = unit(points[-1] - points[-2])
            bend = unit(points[-2] - points[-3])
            back = unit(bend - way * (bend @ way)) if abs(bend @ way) < 0.999 else np.array([1.0, 0.0, 0.0])
            self.nails.append((points[-1], way, back, radii[-1]))

    def along(self, p):
        return (p - self.wrist) @ self.axis

    def distance(self, p):
        p = p.astype(np.float32)
        x = self.palm_x
        # 손바닥: 손목에서 손가락 뿌리로 뻗은 뼈 넷 + 엄지두덩 + 새끼두덩
        palm = None
        for i, (points, radii) in enumerate(self.fingers):
            root = self.wrist + np.array([0.001, 0.0135 - 0.0095 * i, 0.002])
            bone = cone(p, root, points[0] + [0.0005, 0, 0.002], 0.0145, radii[0] + 0.0022)
            palm = bone if palm is None else smin(palm, bone, 0.012)
        palm = smin(palm, ellipsoid(p, [x - 0.005, -0.002, 0.045], (0.0125, 0.034, 0.040)), 0.008)
        palm = smin(palm, cone(p, [x - 0.007, -0.026, 0.070], [x - 0.006, -0.032, 0.030], 0.0135, 0.0115), 0.012)
        t = self.thumb
        palm = smin(palm, cone(p, t[0], t[1], 0.0165, 0.0125), 0.014)
        palm = smin(palm, cone(p, [x - 0.004, 0.030, 0.045], [x - 0.001, 0.033, 0.012], 0.0085, 0.0070), 0.012)  # 엄지와 검지 사이
        # 팔뚝: 손목에서 팔꿈치로 갈수록 굵어지는 타원 기둥
        q = p - self.wrist
        s = q @ self.axis.astype(np.float32)
        u, v = q[:, 0], q @ self.up.astype(np.float32)
        thick = np.interp(s, [-0.02, 0.02, 0.10, 0.22, 0.32], [0.0175, 0.0185, 0.0260, 0.0360, 0.0400])
        wide = np.interp(s, [-0.02, 0.02, 0.10, 0.22, 0.32], [0.0250, 0.0265, 0.0330, 0.0420, 0.0450])
        arm = (np.sqrt((u / thick) ** 2 + (v / wide) ** 2) - 1.0) * thick
        arm = -smin(-arm, s + 0.030, 0.030)
        body = smin(palm, arm, 0.030)
        body = smin(body, ellipsoid(p, self.wrist + [0.0135, -0.018, 0.010], (0.008, 0.009, 0.010)), 0.010)  # 손목 옆 뼈
        # 손등 힘줄과 손가락 뿌리 뼈
        for i, (points, radii) in enumerate(self.fingers):
            root = self.wrist + np.array([0.0125, 0.008 - 0.006 * i, -0.004])
            body = smin(body, cone(p, root, points[0] + [radii[0] * 0.86, 0, 0.004], 0.0022, 0.0026), 0.006)
            body = smin(body, ball(p, points[0] + [0.0036, 0, 0], radii[0] * 0.98), 0.007)
        # 손가락
        digits = None
        for points, radii in self.fingers + [(t[1:], (0.0125, 0.0116, 0.0092))]:
            one = None
            last = len(points) - 2
            for k in range(len(points) - 1):
                mid = radii[k + 1] * (0.97 if k < last else 1.0)
                seg = cone(p, points[k], points[k + 1], radii[k], mid)
                one = seg if one is None else smin(one, seg, 0.0035)
            for k in range(1, len(points) - 1):  # 마디 뼈
                out = unit(unit(points[k] - points[k - 1]) - unit(points[k + 1] - points[k]))
                one = smin(one, ball(p, points[k] + out * 0.0012, radii[k] * 1.03), 0.004)
            root = cone(p, points[0], points[0] + (points[1] - points[0]) * 0.45, radii[0], radii[0] * 0.96)
            body = smin(body, root, 0.007)
            digits = one if digits is None else smin(digits, one, 0.0014)
        body = smin(body, digits, 0.0024)
        return body


def noise(p, scale, seed):
    """부드러운 3차원 잡음(-1~1)."""
    q = p * scale
    cell = np.floor(q).astype(np.int64)
    f = q - cell
    f = f * f * (3 - 2 * f)
    out = np.zeros(len(p))
    for c in range(8):
        o = np.array([c & 1, c >> 1 & 1, c >> 2 & 1])
        k = cell + o
        h = (k[:, 0] * 73856093 ^ k[:, 1] * 19349663 ^ k[:, 2] * 83492791 ^ seed * 2654435761) & 0xFFFFFF
        h = ((h * 1103515245 + 12345) & 0x7FFFFFFF) / 0x3FFFFFFF - 1.0
        out += h * np.prod(np.where(o, f, 1 - f), axis=1)
    return out


def build(hand):
    lo = np.array([-0.055, -0.150, -0.075])
    hi = np.array([0.105, 0.075, WRIST_Z + 0.255])
    axes = [np.arange(a, b, VOXEL, dtype=np.float32) for a, b in zip(lo, hi)]
    shape = [len(a) for a in axes]
    grid = np.empty(shape, np.float32)
    yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), -1).reshape(-1, 2)
    for i in range(0, shape[0], 12):
        xs = axes[0][i:i + 12]
        p = np.c_[np.repeat(xs, len(yz)), np.tile(yz, (len(xs), 1))]
        grid[i:i + 12] = hand.distance(p).reshape(len(xs), shape[1], shape[2])
    pos, tris, _, _ = marching_cubes(grid, 0.0, spacing=(VOXEL,) * 3)
    pos = pos.astype(np.float32) + lo.astype(np.float32)
    pos, tris = fast_simplification.simplify(pos, tris.astype(np.int32), target_count=TRIANGLES)

    def gradient(q):
        e = 0.0007
        g = np.stack([hand.distance(q + d) - hand.distance(q - d) for d in np.eye(3) * e], 1)
        return g / np.maximum(np.linalg.norm(g, axis=1), 1e-9)[:, None]

    nor = gradient(pos)
    pos = pos - nor * np.clip(hand.distance(pos), -0.001, 0.001)[:, None]
    nor = gradient(pos)
    s = hand.along(pos)
    keep = (s[tris] < SLEEVE_START + 0.03).any(1)  # 소매 속은 버린다
    tris = tris[keep]
    used, tris = np.unique(tris, return_inverse=True)
    tris = tris.reshape(-1, 3)
    pos, nor, s = pos[used], nor[used], s[used]
    face = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    if np.einsum("ij,ij->i", face, nor[tris[:, 0]]).mean() < 0:
        tris = tris[:, ::-1]
    # 그늘: 법선 쪽으로 나아가며 얼마나 막혔는지
    ao = np.zeros(len(pos))
    for h, w in ((0.002, 0.30), (0.005, 0.30), (0.010, 0.25), (0.018, 0.15)):
        ao += w * np.clip(hand.distance(pos + nor * h) / h, 0.0, 1.0)
    ao = np.clip(ao * 1.08, 0.0, 1.0)
    return pos, nor, tris, s, ao


def skin_color(hand, pos, nor, s, ao):
    red = np.zeros(len(pos))
    for points, radii in hand.fingers + [(hand.thumb[1:], (0.012, 0.0108, 0.0082))]:
        for k, amount in zip(range(len(points)), (0.55, 0.5, 0.45, 0.75)):
            red = np.maximum(red, amount * np.exp(-(np.linalg.norm(pos - points[k], axis=1) / (radii[k] * 1.5)) ** 2))
    red += 0.16 * noise(pos, 70.0, 3) + 0.10 * noise(pos, 190.0, 5)
    color = SKIN + (RED - SKIN) * np.clip(red, 0.0, 1.0)[:, None]
    color = color * (1.0 + 0.05 * noise(pos, 45.0, 7) + 0.05 * noise(pos, 260.0, 9))[:, None]
    dirt = np.clip(noise(pos, 38.0, 11) * 0.9 + noise(pos, 120.0, 13) * 0.5 - 0.15, 0.0, 1.0)
    color = color * (1.0 - 0.28 * dirt[:, None] * np.array([0.8, 1.0, 1.1]))
    for at, way, back, r in hand.nails:  # 손톱 둘레 살은 조금 어둡고 붉게
        q = pos - at
        edge = np.hypot((q @ way + 0.1 * r) / (r * 1.15), (q @ np.cross(way, back)) / (r * 1.05))
        color[(q @ back > r * 0.25) & (q @ back < r * 1.3) & (edge < 1.0)] *= np.array([0.86, 0.72, 0.68])
    shade = SHADE + (1.0 - SHADE) * ao[:, None] ** 0.8
    return np.clip(color * shade, 0.0, 1.0)


def nails(hand):
    """손톱: 끝마디 등에 얹은 휜 판. 끝은 살보다 조금 나온다."""
    pos, nor, color, tris = [], [], [], []
    rows, cols = 7, 7
    for at, way, back, r in hand.nails:
        across = np.cross(way, back)
        base = len(pos)
        for j in range(rows):
            v = 2.0 * j / (rows - 1) - 1.0
            width = np.radians(56.0) * (1.0 - 0.28 * max(0.0, -v - 0.3) ** 1.5 - 0.22 * max(0.0, v - 0.4))
            for i in range(cols):
                a = (2.0 * i / (cols - 1) - 1.0) * width
                bulge = np.sqrt(max(0.0, 1.0 - (2.0 * i / (cols - 1) - 1.0) ** 2))
                out = np.cos(a) * back + np.sin(a) * across
                lift = 1.035 if 0 < i < cols - 1 and j > 0 else 0.97
                pos.append(at + way * r * (-0.16 + 0.80 * v + 0.14 * bulge * v) + out * r * lift)
                nor.append(unit(out + way * 0.12 * v))
                tone = NAIL * (1.06 if v < -0.6 else 0.98)
                if v > 0.6:
                    tone = np.array([0.70, 0.64, 0.54])
                if i in (0, cols - 1) or j == 0:
                    tone = tone * [0.62, 0.48, 0.44]
                color.append(np.r_[tone, 0.95])
        for j in range(rows - 1):
            for i in range(cols - 1):
                q = base + j * cols + i
                tris += [[q, q + 1, q + cols + 1], [q, q + cols + 1, q + cols]]
    pos, nor, color, tris = np.array(pos), np.array(nor), np.array(color), np.array(tris)
    face = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    back_side = np.einsum("ij,ij->i", face, nor[tris[:, 0]]) < 0
    tris[back_side] = tris[back_side][:, ::-1]
    return pos, nor, color, tris


def sleeve(hand):
    """걷어 올린 소매: 접힌 단과 주름진 천."""
    sides, rows = 28, []
    axis, up, right = hand.axis, hand.up, np.array([1.0, 0.0, 0.0])
    # [손목에서 거리, 팔 겉에서 뜬 두께, 주름 크기, 그늘]
    profile = [(0.012, 0.0005, 0.0, 0.35), (0.000, 0.0045, 0.0006, 0.75), (0.002, 0.0085, 0.0010, 1.0), (0.012, 0.0100, 0.0012, 1.0),
               (0.024, 0.0098, 0.0012, 0.95), (0.031, 0.0080, 0.0010, 0.7), (0.030, 0.0050, 0.0010, 0.5), (0.040, 0.0068, 0.0022, 0.85),
               (0.060, 0.0085, 0.0038, 1.0), (0.085, 0.0090, 0.0045, 1.0), (0.115, 0.0095, 0.0045, 1.0), (0.160, 0.0100, 0.0040, 1.0),
               (0.230, 0.0120, 0.0040, 1.0), (0.340, 0.0140, 0.0030, 1.0), (0.560, 0.0160, 0.0, 1.0)]
    for d, thick, fold, shade in profile:
        at = SLEEVE_START + d
        a = np.interp(at, [0.10, 0.22, 0.32, 0.8], [0.0260, 0.0360, 0.0400, 0.0440]) + thick
        b = np.interp(at, [0.10, 0.22, 0.32, 0.8], [0.0330, 0.0420, 0.0450, 0.0490]) + thick
        ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        ring = np.outer(np.cos(ang) * a, right) + np.outer(np.sin(ang) * b, up)
        out = ring / np.linalg.norm(ring, axis=1)[:, None]
        p = hand.wrist + axis * at + ring
        wave = noise(p * [1.0, 1.0, 1.9], 52.0, 21) + 0.5 * noise(p, 105.0, 23)
        rows.append((p + out * (wave * fold)[:, None], wave, shade, at))
    pos = np.concatenate([r[0] for r in rows])
    tris = []
    for j in range(len(rows) - 1):
        for i in range(sides):
            a, b, c, d = j * sides + i, j * sides + (i + 1) % sides, (j + 1) * sides + i, (j + 1) * sides + (i + 1) % sides
            tris += [[a, b, d], [a, d, c]]
    tris = np.array(tris)
    face = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    nor = np.zeros_like(pos)
    for k in range(3):
        np.add.at(nor, tris[:, k], face)
    nor /= np.linalg.norm(nor, axis=1)[:, None]
    outward = pos - (hand.wrist + np.outer(hand.along(pos), axis))
    if np.einsum("ij,ij->i", nor, outward)[sides * 9:].mean() < 0:
        nor, tris = -nor, tris[:, ::-1]
    shade = np.concatenate([np.clip(r[2] * (0.92 + 0.22 * np.clip(r[1], -1, 1)), 0.2, 1.0) for r in rows])
    s = np.concatenate([np.full(sides, r[3]) for r in rows])
    return pos, nor, tris, s, shade


def write_glb(path, surfaces):
    blobs, views, accessors, prims = [], [], [], []
    for pos, nor, color, uv, tris in surfaces:
        ids = []
        for data, target, kind in [(pos.astype("<f4"), 34962, "VEC3"), (nor.astype("<f4"), 34962, "VEC3"), (color.astype("<f4"), 34962, "VEC4"),
                                   (uv.astype("<f4"), 34962, "VEC2"), (tris.astype("<u2").reshape(-1, 1), 34963, "SCALAR")]:
            raw = data.tobytes()
            raw += b"\0" * (-len(raw) % 4)
            views.append({"buffer": 0, "byteOffset": sum(map(len, blobs)), "byteLength": data.nbytes, "target": target})
            acc = {"bufferView": len(views) - 1, "componentType": 5123 if target == 34963 else 5126, "count": len(data), "type": kind}
            if not ids:
                acc["min"], acc["max"] = data.min(0).tolist(), data.max(0).tolist()
            ids.append(len(accessors))
            accessors.append(acc)
            blobs.append(raw)
        prims.append({"attributes": {"POSITION": ids[0], "NORMAL": ids[1], "COLOR_0": ids[2], "TEXCOORD_0": ids[3]}, "indices": ids[4]})
    blob = b"".join(blobs)
    name = os.path.splitext(os.path.basename(path))[0]
    doc = {"asset": {"version": "2.0", "generator": "tools/art/make_player_arms.py"}, "scene": 0, "scenes": [{"nodes": [0]}],
           "nodes": [{"name": name, "mesh": 0}], "meshes": [{"name": name, "primitives": prims}],
           "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accessors}
    head = json.dumps(doc, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(blob)))
        f.write(struct.pack("<I4s", len(head), b"JSON") + head)
        f.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def main():
    os.makedirs(OUT, exist_ok=True)
    for pose in sys.argv[1:] or POSES:
        cfg = POSES[pose]
        hand = Hand(cfg["bar"], cfg.get("index", False))
        pos, nor, tris, s, ao = build(hand)
        color = np.c_[skin_color(hand, pos, nor, s, ao), ao]
        n_pos, n_nor, n_color, n_tris = nails(hand)
        tris = np.r_[tris, n_tris + len(pos)]
        is_nail = np.r_[np.zeros(len(pos)), np.ones(len(n_pos))]
        pos, nor, color, s = np.r_[pos, n_pos], np.r_[nor, n_nor], np.r_[color, n_color], np.r_[s, hand.along(n_pos)]
        c_pos, c_nor, c_tris, c_s, c_shade = sleeve(hand)
        for side in cfg["sides"]:
            flip = np.array([1.0 if side == "right" else -1.0, 1.0, 1.0])
            turn = 1 if side == "right" else -1
            write_glb(os.path.join(OUT, "arm_%s_%s.glb" % (side, pose)), [
                (pos * flip, nor * flip, color, np.c_[is_nail, s], tris[:, ::turn]),
                (c_pos * flip, c_nor * flip, np.repeat(c_shade[:, None], 4, 1), np.c_[np.zeros(len(c_s)), c_s], c_tris[:, ::turn])])
        print("%s: 정점 %d, 삼각형 %d + %d" % (pose, len(pos), len(tris), len(c_tris)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
