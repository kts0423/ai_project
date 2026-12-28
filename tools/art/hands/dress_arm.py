"""1인칭 팔에 입힐 걷은 소매·긴 소매·작업 장갑을 짓고, 살과 함께 뼈가 든 모델 하나로 묶는다.

사용: python -I dress_arm.py <중간 결과 폴더(arm.npz)> <저장소>   (numpy·scipy·Pillow·libigl 필요)
결과: assets/models/player_arms/arm.glb
        Palm(맨손)·Fore(아래팔 살)·Glove(장갑)·Cuff(장갑의 목)·Rolled(걷은 소매)·Sleeve(긴 소매). 게임이 입은 것에 맞춰 켜고 끈다.
      assets/textures/hands/sleeve.webp·sleeve_nor.png, glove.webp·glove_nor.png(밝기와 요철. 색과 천의 결은 게임이 입힌다)
UV2 = 쥔 자세마다 구워 둔 그늘(solve_grips.py)을 읽는 자리.
"""
import os
import sys

import igl
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "people")]
from rig import quat, write_glb
from sheet import Noise, arm_uv, raster, smooth

WRIST_CUT = 0.012  # 손과 아래팔 메시가 나뉘는 곳(손목에서 m)
SKIN_END = 0.215
GLOVE_END = 0.052
TUCKED = 0.014  # 긴 소매를 입으면 장갑은 여기까지만 보인다(나머지는 소매 속)
SHADE_COLUMNS = 64
SHEET = (1024, 2048)  # 소매 그림: 가로 = 팔 둘레, 세로 = 긴 소매 위에 걷은 소매 아래
ROWS = {"Sleeve": (0.0, 0.60, -0.02, 0.40), "Rolled": (0.62, 0.97, 0.155, 0.40)}  # 그림의 세로 구간, 팔에서의 구간(손목에서 m)
CUFF = 0.050
ROLL = (0.178, 0.044)  # 걷어 올린 띠가 시작하는 곳과 폭


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ---------------------------------------------------------------- 살

def corners(m, key):
    """면의 세 모서리마다 펼친 살 메시."""
    v = m[f"{key}_corner"][m[f"{key}_tri"]].reshape(-1)
    pos = m[f"{key}_pos"][v]
    near, i = cKDTree(m["fine_pos"]).query(pos, k=3)  # 줄이기 전의 매끈한 법선
    w = 1 / np.maximum(near, 1e-7)
    nor = unit((m["fine_nor"][i] * w[..., None]).sum(1))
    return {"pos": pos, "nor": nor, "uv": arm_uv(m[f"{key}_uv"])[m[f"{key}_tri"]].reshape(-1, 2), "wei": m[f"{key}_wei"][v]}


def clip(m, z, above):
    """평면 z에서 반듯하게 자른다."""
    t = {k: v.reshape(-1, 3, v.shape[1]) for k, v in m.items()}
    side = (t["pos"][:, :, 2] - z) * (1 if above else -1)
    out = {k: [v[(side >= 0).all(1)].reshape(-1, v.shape[2])] for k, v in t.items()}
    for i in np.nonzero((side >= 0).any(1) & (side < 0).any(1))[0]:
        poly = []
        for a in range(3):
            b = (a + 1) % 3
            if side[i, a] >= 0:
                poly.append({k: v[i, a] for k, v in t.items()})
            if (side[i, a] >= 0) != (side[i, b] >= 0):
                u = side[i, a] / (side[i, a] - side[i, b])
                poly.append({k: v[i, a] * (1 - u) + v[i, b] * u for k, v in t.items()})
        for a in range(1, len(poly) - 1):
            for k in out:
                out[k].append(np.stack([poly[0][k], poly[a][k], poly[a + 1][k]]))
    return {k: np.concatenate(v) for k, v in out.items()}


def weld(m):
    """같은 모서리를 합친다 → (정점마다의 값, 삼각형)."""
    key = np.concatenate([np.round(m["pos"], 6), np.round(m["uv"], 5)], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    tri = inv.reshape(-1, 3)
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    return {k: v[first] for k, v in m.items()}, tri


def points(m):
    """UV 이음새로 갈라진 정점을 자리로 묶는다."""
    _, first, inv = np.unique(np.round(m["pos"], 5), axis=0, return_index=True, return_inverse=True)
    return first, inv.reshape(-1)


def normals(pos, tri, group):
    n = np.zeros((group.max() + 1, 3))
    face = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    for k in range(3):
        np.add.at(n, group[tri[:, k]], face)
    return unit(n)[group]


# ---------------------------------------------------------------- 소매

class Arm:
    """팔을 따라가는 축과, 축에서 살갗까지의 거리."""

    def __init__(self, m):
        self.rest = m["rest"]
        self.elbow, self.shoulder = self.rest[2, :3, 3], self.rest[1, :3, 3]
        self.fore, self.upper = np.linalg.norm(self.elbow), np.linalg.norm(self.shoulder - self.elbow)
        self.v = np.asfortranarray(m["fine_pos"])
        self.f = np.asfortranarray(m["fine_corner"][m["fine_tri"]].astype(np.int64))

    def axis(self, s):
        """손목에서 s만큼 올라간 곳의 자리와 방향. 팔꿈치에서 둥글게 꺾인다."""
        s = np.asarray(s, float)
        a, b = unit(self.elbow), unit(self.shoulder - self.elbow)
        r = 0.05
        k = np.clip((s - self.fore + r) / (2 * r), 0, 1)
        low, high = a * s[:, None], self.elbow + b * (s - self.fore)[:, None]
        t = np.clip(s - self.fore + r, 0, 2 * r)
        bend = a * (self.fore - r) + a * t[:, None] + (b - a) * (t ** 2 / (4 * r))[:, None]
        at = np.where((s < self.fore - r)[:, None], low, np.where((s > self.fore + r)[:, None], high, bend))
        return at, unit(a + (b - a) * k[:, None])

    def frame(self, s):
        at, d = self.axis(s)
        x = unit(np.array([1.0, 0, 0]) - d * d[:, :1])
        return at, x, np.cross(d, x), d

    def radius(self, s, turn):
        at, x, y, _ = self.frame(s)
        far = np.arange(0.012, 0.088, 0.001)
        way = x[:, None] * np.cos(turn)[..., None] + y[:, None] * np.sin(turn)[..., None]
        p = at[:, None, None] + way[:, :, None] * far[:, None]
        d = igl.signed_distance(np.asfortranarray(p.reshape(-1, 3)), self.v, self.f, igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0]
        d = d.reshape(p.shape[:3])
        r = far[np.maximum((d < 0).cumsum(2).argmax(2), 0)]
        return ndimage.gaussian_filter(r, (1.0, 1.2), mode=("nearest", "wrap"))

    def weights(self, s, stiff=0.075):
        """천은 살보다 둥글게 꺾인다."""
        out = np.zeros((len(s), len(self.rest)))
        up = smooth(s, self.fore - stiff, self.fore + stiff)
        t = np.clip(s / self.fore, 0, 1)  # 0 = 손목
        out[:, 1] = up
        out[:, 4] = np.clip(1 - 2 * t, 0, 1) * (1 - up)
        out[:, 3] = (1 - np.abs(2 * t - 1)) * (1 - up)
        out[:, 2] = np.clip(2 * t - 1, 0, 1) * (1 - up)
        return out / out.sum(1, keepdims=True)


def ridge(x, sharp=1.6):
    return (0.5 + 0.5 * np.cos(2 * np.pi * x)) ** sharp


def cloth(kind, s, turn, fore, noise):
    """천의 높이(m, 살에서 띄운 것에 더함)와 바늘땀 자국(0~1). s = 손목에서의 거리."""
    p = np.stack([np.cos(turn) * 0.05, np.sin(turn) * 0.05, s], -1).astype(np.float32)
    lap = turn / (2 * np.pi)
    warp, warp2 = noise.fbm(p, 9, 3) - 0.5, noise.fbm(p + 0.7, 9, 3) - 0.5
    inner = 0.5 - 0.5 * np.cos(turn)  # 팔꿈치가 접히는 안쪽
    elbow = np.exp(-(((s - fore) / 0.062) ** 2))
    fold = 0.0016 + 0.0050 * elbow * (0.35 + 0.65 * inner)
    h = ridge(s * 26 + lap * 2 + warp * 2.6) * fold + ridge(s * 21 - lap * 3 + warp2 * 2.6) * fold * 0.8
    h += (noise.fbm(p, 26, 3) - 0.5) * 0.0016
    dash = np.zeros_like(s)

    def stitch(at, period=0.0032, r=0.045):
        line = np.exp(-(((s - at) / 0.0005) ** 2))
        return line * (np.sin(turn * r / period * 2 * np.pi) > -0.2)

    if kind == "Sleeve":
        gather = np.exp(-np.maximum(s - CUFF, 0) / 0.030) * (s > CUFF)
        h += ridge(lap * 11 + warp * 1.5) * 0.0024 * gather
        band = 1 - smooth(s, CUFF - 0.002, CUFF + 0.001)
        h = h * (1 - band * 0.8) + band * 0.0028
        h -= 0.0013 * np.exp(-(((s - CUFF - 0.001) / 0.0011) ** 2))
        dash = stitch(CUFF - 0.0045) + stitch(CUFF - 0.0085) + stitch(0.0005)
        # 단추와 트임(새끼손가락 쪽)
        side = (np.angle(np.exp(1j * (turn + 1.75)))) * 0.045
        slit = np.exp(-((np.abs(side) - 0.0095) / 0.0007) ** 2) * (s < 0.13)
        h += 0.0010 * (np.abs(side) < 0.0095) * (s < 0.13) - 0.0008 * slit
        dash += np.exp(-((np.abs(side) - 0.0078) / 0.0005) ** 2) * (s < 0.127) * (np.sin(s / 0.0032 * 2 * np.pi) > -0.2)
        for at in (0.021, 0.092):
            d = np.hypot(side, s - at)
            h += 0.0016 * smooth(d, 0.0058, 0.0050) - 0.0007 * smooth(d, 0.0040, 0.0034)
            dash += 1.4 * (np.hypot(np.abs(side) - 0.0011, np.abs(s - at) - 0.0011) < 0.00065)
    else:
        t = (s - ROLL[0] - 0.005 * np.cos(turn - 0.8) - warp * 0.010) / ROLL[1]
        band = smooth(t, -0.02, 0.06) * (1 - smooth(t, 0.95, 1.03))
        layer = np.abs(np.sin(np.pi * np.clip(t, 0, 1) * 3 + warp2 * 0.8)) ** 0.6
        h = h * (1 - band * 0.5) + band * (0.0040 + 0.0028 * layer)
        h -= 0.0016 * np.exp(-(((t - 1.02) / 0.03) ** 2))
        dash = stitch(ROLL[0] + ROLL[1] * 0.30)
    return h, np.clip(dash, 0, 1.5)


def sleeve_sheet(arm, noise):
    """소매 그림 두 벌을 한 장에: 밝기와 요철."""
    w, h = SHEET
    shade, nor = np.full((h, w), 0.8, np.float32), np.zeros((h, w, 3), np.float32)
    nor[..., 2] = 1
    for kind, (v0, v1, s0, s1) in ROWS.items():
        r0, r1 = round(v0 * h), round(v1 * h)
        s = np.linspace(s0, s1, r1 - r0, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
        turn = (np.arange(w, dtype=np.float32) + 0.5)[None] / w * 2 * np.pi * np.ones_like(s)
        high, dash = cloth(kind, s, turn, arm.fore, noise)
        high = high - dash * 0.0005
        step = (s1 - s0) / (r1 - r0)
        round_ = 2 * np.pi * 0.047 / w
        dy = np.gradient(high, axis=0) / step
        dx = (np.roll(high, -1, 1) - np.roll(high, 1, 1)) / (2 * round_)
        nor[r0:r1] = unit(np.stack([-dx, dy, np.ones_like(dx)], -1))
        wide = ndimage.gaussian_filter(high, (14, 16), mode=("nearest", "wrap"))
        near = ndimage.gaussian_filter(high, (4, 4), mode=("nearest", "wrap"))
        p = np.stack([np.cos(turn) * 0.05, np.sin(turn) * 0.05, s], -1).astype(np.float32)
        worn = noise.fbm(p + 3.1, 16, 4)
        a = 0.86 + np.clip((high - wide) * 95, -0.40, 0.14) + np.clip((high - near) * 130, -0.16, 0.08)
        a *= 0.90 + 0.22 * worn
        shade[r0:r1] = np.clip(a - dash * 0.16, 0.25, 1.0)
    return shade, nor


def tube(arm, kind, noise):
    v0, v1, s0, s1 = ROWS[kind]
    start = -0.004 if kind == "Sleeve" else ROLL[0]
    if kind == "Sleeve":
        s = np.r_[start, start + 0.0015, 0.008, 0.022, 0.036, CUFF - 0.003, CUFF + 0.0015, 0.060, np.arange(0.071, 0.205, 0.0115), np.arange(0.210, 0.345, 0.0095), 0.37, 0.42, arm.fore + arm.upper]
        gap = 0.0062
    else:
        s = np.r_[start, start + 0.002, start + 0.007, start + 0.0145, start + 0.022, start + 0.029, start + 0.036, start + 0.043, start + 0.047, np.arange(start + 0.056, 0.345, 0.0095), 0.37, 0.42, arm.fore + arm.upper]
        gap = 0.0048
    n = 30
    turn = np.arange(n + 1) / n * 2 * np.pi
    s2, t2 = np.meshgrid(s, turn, indexing="ij")
    body = arm.radius(s, t2)
    high = np.empty_like(s2)
    for i, x in enumerate(s):  # 고리 사이의 잔주름은 요철 그림이 맡고, 메시는 넓은 굴곡만
        around = np.stack([cloth(kind, np.full(n + 1, x + d), turn + e, arm.fore, noise)[0] for d in (-0.003, 0, 0.003) for e in (-0.08, 0, 0.08)])
        high[i] = around.mean(0)
    slack = 0.004 * smooth(s2, 0.07, 0.20) + 0.004 * smooth(s2, 0.20, 0.30)
    r = body + gap + slack + high
    if kind == "Rolled":
        s2 = s2 + (0.005 * np.cos(t2 - 0.8)) * (1 - smooth(s2, start + 0.05, start + 0.12))
    # 끝을 안으로 접어 두께가 보이게
    lip = [(0.014, -0.0040), (0.004, -0.0034)]
    s2 = np.concatenate([np.stack([s2[0] + a for a, _ in lip]), s2])
    r = np.concatenate([np.stack([r[0] + b for _, b in lip]), r])
    r[2] -= 0.0008
    t2 = np.concatenate([t2[:2], t2])
    rows = len(s2)
    at, x, y, _ = arm.frame(s2.reshape(-1))
    a = t2.reshape(-1, 1)
    pos = at + (x * np.cos(a) + y * np.sin(a)) * r.reshape(-1, 1)
    i = np.arange(rows - 1)[:, None] * (n + 1) + np.arange(n)
    quad = np.stack([i, i + 1, i + n + 2, i + n + 1], -1).reshape(-1, 4)
    tri = np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])
    v = v0 + (np.clip(s2.reshape(-1), s0 + 0.001, s1 - 0.001) - s0) / (s1 - s0) * (v1 - v0)
    out = {"pos": pos, "uv": np.stack([t2.reshape(-1) / (2 * np.pi), v], 1), "wei": arm.weights(s2.reshape(-1))}
    _, group = points(out)
    out["nor"] = normals(pos, tri, group)
    if ((out["nor"] * (pos - at)).sum(1)).mean() < 0:
        tri = tri[:, ::-1]
        out["nor"] = -out["nor"]
    return out, tri


# ---------------------------------------------------------------- 장갑

def glove_mesh(skin):
    """맨손을 한 겹 부풀려 손톱과 잔주름을 지우고, 손목에 넉넉한 목을 단다."""
    m, tri = weld(clip(skin, GLOVE_END, False))
    first, group = points(m)
    pos = m["pos"][first].copy()
    t = group[tri]
    pairs = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    count = np.zeros(len(pos))
    np.add.at(count, pairs.reshape(-1), 1)
    edge = pos[:, 2] > GLOVE_END - 1e-5
    for step in (0.6, -0.56, 0.6, -0.56, 0.6, -0.5):  # 부피를 지키며 고르게(Taubin)
        near = np.zeros_like(pos)
        np.add.at(near, pairs[:, 0], pos[pairs[:, 1]])
        np.add.at(near, pairs[:, 1], pos[pairs[:, 0]])
        move = (near / count[:, None] - pos) * step
        move[edge] = 0
        pos += move
    nor = normals(pos[group], tri, group)[first]
    z = pos[:, 2]
    thick = 0.0019 + 0.0030 * smooth(z, -0.012, 0.030) + 0.0012 * smooth(z, GLOVE_END - 0.008, GLOVE_END - 0.004)
    flat = nor.copy()
    flat[:, 2] *= 1 - smooth(z, -0.01, 0.02)
    pos += unit(flat) * thick[:, None]
    m["pos"], m["nor"] = pos[group], normals(pos[group], tri, group)
    # 목 끝을 안으로 접는다
    ring = np.nonzero(edge[group])[0]
    ends = set(ring.tolist())
    rim = [(a, b) for q in tri for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[0])) if a in ends and b in ends]
    base = len(m["pos"])
    new = {v: base + i for i, v in enumerate(ring)}
    inward = {k: v[ring].copy() for k, v in m.items()}
    c = m["pos"][ring].mean(0)
    way = m["pos"][ring] - c
    way[:, 2] = 0
    inward["pos"] = m["pos"][ring] - unit(way) * 0.0042 - [0, 0, 0.007]
    m = {k: np.concatenate([v, inward[k]]) for k, v in m.items()}
    more = [q for a, b in rim for q in ((b, a, new[a]), (b, new[a], new[b]))]
    return m, np.concatenate([tri, np.array(more)])


def glove_sheet(m, noise):
    """장갑 그림: 손가락 옆과 손바닥을 두르는 박음질, 마디의 주름, 닳은 자국."""
    size = (1024, 1365)
    at, face = raster(m, size)
    p, px = at[..., :3], 0.01 / (size[0] / 36.1)  # 그림 한 점의 크기(m)
    rest = m["rest"]
    side = face[..., 0] - 0.05
    slope = np.hypot(*np.gradient(ndimage.gaussian_filter(side, 1.5))) + 1e-6
    line = np.abs(side) / slope * px  # 손등과 손바닥이 갈리는 선까지의 거리
    long_ = p[..., 2] < 0.03
    seam = np.exp(-((line / 0.0007) ** 2)) * long_
    puff = np.exp(-((line / 0.0032) ** 2)) * long_
    dash = np.exp(-(((line - 0.0028) / 0.0005) ** 2)) * (np.sin((p[..., 2] + p[..., 1] * 0.7) / 0.0030 * 2 * np.pi) > -0.1) * long_
    crease = np.zeros(line.shape, np.float32)
    for f in range(5):
        for k in range(3):
            b = rest[6 + f * 3 + k]
            q = p - b[:3, 3]
            near = np.exp(-(np.linalg.norm(q, axis=-1) / 0.014) ** 2)
            crease += near * ridge((q @ b[:3, 1]) / 0.0052 + (noise.fbm(p, 60, 2) - 0.5) * 1.6, 2.2) * (0.6 + 0.4 * (face[..., 0] < 0))
    wrist = np.exp(-(((p[..., 2] + 0.004) / 0.016) ** 2))
    crease += wrist * ridge(p[..., 2] / 0.0085 + (noise.fbm(p, 30, 3) - 0.5) * 3.0, 1.8)
    hem = np.exp(-(((p[..., 2] - GLOVE_END + 0.009) / 0.0006) ** 2))
    dash = np.clip(dash + hem * (np.sin(np.arctan2(p[..., 1], p[..., 0]) * 90) > -0.1), 0, 1)
    lump = noise.fbm(p, 55, 4)
    high = puff * 0.0010 - seam * 0.0011 - crease * 0.0011 - dash * 0.0004 + (lump - 0.5) * 0.0013
    dy, dx = np.gradient(ndimage.gaussian_filter(high, 0.7))
    nor = unit(np.stack([-dx / px, dy / px, np.ones_like(dx)], -1))
    rub = smooth(noise.fbm(p + 1.7, 20, 4), 0.42, 0.72)
    palm = smooth(-face[..., 0], 0.0, 0.7)
    a = 0.80 - seam * 0.38 - np.clip(crease, 0, 1) * 0.26 + dash * 0.10 + (lump - 0.5) * 0.35 - palm * rub * 0.24 + (1 - palm) * rub * 0.10
    a = np.where(at[..., 3] > 0, a, 0.75)
    return np.clip(a, 0.2, 1.0), nor


# ---------------------------------------------------------------- 묶기

def nodes_of(rest, parent, names):
    out = []
    for i, n in enumerate(names):
        t = rest[i] if parent[i] < 0 else np.linalg.inv(rest[parent[i]]) @ rest[i]
        d = {"name": str(n), "translation": t[:3, 3].tolist(), "rotation": quat(t[:3, :3]).tolist()}
        kids = [k for k, q in enumerate(parent) if q == i]
        if kids:
            d["children"] = kids
        out.append(d)
    return out


def spots(n):
    """그늘 그림에서 정점마다의 자리."""
    i = np.arange(n)
    rows = (n + SHADE_COLUMNS - 1) // SHADE_COLUMNS
    return np.stack([(i % SHADE_COLUMNS + 0.5) / SHADE_COLUMNS, (i // SHADE_COLUMNS + 0.5) / rows], 1)


def compact(m, tri):
    """삼각형이 쓰는 정점만 남긴다."""
    used, new = np.unique(tri, return_inverse=True)
    return {k: v[used] for k, v in m.items() if k != "rest"}, new.reshape(-1, 3)


def primitive(blobs, m, tri):
    top = np.argsort(-m["wei"], axis=1)[:, :4]
    w = np.take_along_axis(m["wei"], top, 1).astype(np.float32)
    w /= w.sum(1, keepdims=True)
    first = len(blobs)
    blobs += [(m["pos"].astype(np.float32), "VEC3", 34962), (m["nor"].astype(np.float32), "VEC3", 34962), (m["uv"].astype(np.float32), "VEC2", 34962),
              (m["spot"].astype(np.float32), "VEC2", 34962), (top.astype(np.uint16), "VEC4", 34962), (w, "VEC4", 34962), (tri.reshape(-1).astype(np.uint32), "SCALAR", 34963)]
    keys = ["POSITION", "NORMAL", "TEXCOORD_0", "TEXCOORD_1", "JOINTS_0", "WEIGHTS_0"]
    return {"attributes": {k: first + j for j, k in enumerate(keys)}, "indices": first + 6}


def main():
    folder, repo = sys.argv[1:3]
    m = dict(np.load(os.path.join(folder, "arm.npz")))
    noise = Noise(3)
    arm = Arm(m)
    skin = corners(m, "less")
    parts = {"Palm": weld(clip(skin, WRIST_CUT, False)), "Fore": weld(clip(clip(skin, WRIST_CUT, True), SKIN_END, False)), "Glove": glove_mesh(skin),
             "Rolled": tube(arm, "Rolled", noise), "Sleeve": tube(arm, "Sleeve", noise)}
    for part, _ in parts.values():
        part["spot"] = spots(len(part["pos"]))
    glove, tri = parts["Glove"]
    inside = (glove["pos"][tri][:, :, 2] > TUCKED).any(1)
    parts["Glove"], parts["Cuff"] = (glove, tri[~inside]), compact(glove, tri[inside])  # Glove는 정점을 그대로 둔다: 구운 그늘이 정점 차례를 따른다
    names, parent, rest = [str(b) for b in m["bones"]], m["parent"].tolist(), m["rest"]
    nodes, blobs, meshes = nodes_of(rest, parent, names), [], []
    for name, (part, tri) in parts.items():
        face = np.cross(part["pos"][tri[:, 1]] - part["pos"][tri[:, 0]], part["pos"][tri[:, 2]] - part["pos"][tri[:, 0]])
        if (face * part["nor"][tri].mean(1)).sum() < 0:
            tri = tri[:, ::-1]
        meshes.append({"name": name, "primitives": [primitive(blobs, part, tri)]})
        nodes.append({"name": name, "mesh": len(meshes) - 1, "skin": 0})
        print(name, "정점", len(part["pos"]), "삼각형", len(tri))
    blobs.append((np.linalg.inv(rest).transpose(0, 2, 1).astype(np.float32), "MAT4", None))
    nodes.append({"name": "Arm", "children": [0] + list(range(len(names), len(nodes)))})
    path = os.path.join(repo, "assets/models/player_arms/arm.glb")
    write_glb(path, {"scenes": [{"nodes": [len(nodes) - 1]}], "nodes": nodes, "meshes": meshes,
                     "skins": [{"joints": list(range(len(names))), "skeleton": 0, "inverseBindMatrices": len(blobs) - 1}]}, blobs)
    out = os.path.join(repo, "assets/textures/hands")
    for name, (shade, nor) in (("sleeve", sleeve_sheet(arm, noise)), ("glove", glove_sheet(m, noise))):
        Image.fromarray((shade * 255).round().astype(np.uint8), "L").convert("RGB").save(os.path.join(out, name + ".webp"), quality=90, method=6)
        Image.fromarray(((nor * 0.5 + 0.5) * 255).round().astype(np.uint8)).save(os.path.join(out, name + "_nor.png"))


if __name__ == "__main__":
    main()
