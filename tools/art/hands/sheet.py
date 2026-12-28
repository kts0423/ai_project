"""팔 그림의 공통 조각: 원본 그림에서 팔이 차지하는 자리, 그림 점마다의 3차원 자리, 잡음."""
import numpy as np
from scipy import ndimage

AREA = (0.26, 0.3467)  # 원본 그림(왼쪽 아래가 원점)에서 팔이 있는 가로·세로
SIZE = (1536, 2048)


def arm_uv(uv):
    """원본 UV → 오린 그림의 UV(왼쪽 위가 원점)."""
    return np.stack([uv[..., 0] / AREA[0], 1 - uv[..., 1] / AREA[1]], -1)


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Noise:
    """3차원 부드러운 잡음(몸 위의 자리로 읽어 이음새가 없다)."""

    def __init__(self, seed):
        self.g = np.random.default_rng(seed).random((48, 48, 48)).astype(np.float32)

    def at(self, p, scale):
        q = np.moveaxis(p * scale + 20.0, -1, 0)
        return ndimage.map_coordinates(self.g, q, order=1, mode="grid-wrap")

    def fbm(self, p, scale, octaves=4, stretch=(1, 1, 1)):
        s, a, t = 0, 1.0, 0
        for o in range(octaves):
            s = s + a * self.at(p * np.asarray(stretch, np.float32) + o * 0.17, scale * 2 ** o)
            t += a
            a *= 0.55
        return s / t


def raster(m, size=SIZE, grow=6):
    """그림 점마다 살 위의 자리(x, y, z, 덮임)와 면이 보는 쪽."""
    w, h = size
    corner, tri = m["fine_corner"], m["fine_tri"]
    q = arm_uv(m["fine_uv"])[tri] * [w, h] - 0.5
    pos, nor = m["fine_pos"][corner[tri]], m["fine_nor"][corner[tri]]
    out = np.zeros((h, w, 4), np.float32)
    face = np.zeros((h, w, 3), np.float32)
    for t in range(len(tri)):
        a, b, c = q[t]
        lo, hi = np.floor(q[t].min(0)).astype(int), np.ceil(q[t].max(0)).astype(int) + 1
        lo, hi = np.maximum(lo, 0), np.minimum(hi, [w, h])
        den = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if (hi <= lo).any() or abs(den) < 1e-9:
            continue
        x, y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
        v = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / den
        u = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / den
        k = (u >= -0.02) & (v >= -0.02) & (u + v <= 1.02)
        s = np.stack([1 - u - v, v, u], -1)[k]
        out[y[k], x[k], :3], out[y[k], x[k], 3] = s @ pos[t], 1
        face[y[k], x[k]] = s @ nor[t]
    # 조각 가장자리를 조금 넓혀 이음새가 새지 않게
    far, (iy, ix) = ndimage.distance_transform_edt(out[..., 3] == 0, return_indices=True)
    near = far <= grow
    out[near], face[near] = out[iy[near], ix[near]], face[iy[near], ix[near]]
    face /= np.maximum(np.linalg.norm(face, axis=-1, keepdims=True), 1e-6)
    return out, face
