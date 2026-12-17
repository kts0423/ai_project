"""3D 지면용 이음새 없는(tileable) 노이즈 텍스처 생성.
R = 큰 얼룩, G = 중간 결, B = 잔무늬. 지면 셰이더가 지역 색을 입힌다."""
import numpy as np
from PIL import Image
import os

N = 512
OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "art3d")


def periodic_value_noise(n, cells, rng):
    """cells x cells 격자를 주기적으로 보간한 값 노이즈 (n x n)."""
    lat = rng.random((cells, cells))
    xs = np.arange(n) * cells / n
    i0 = np.floor(xs).astype(int)
    f = xs - i0
    f = f * f * f * (f * (f * 6 - 15) + 10)   # quintic
    i1 = (i0 + 1) % cells
    i0 = i0 % cells
    # 행 보간 후 열 보간
    a = lat[np.ix_(i0, i0)]
    b = lat[np.ix_(i0, i1)]
    c = lat[np.ix_(i1, i0)]
    d = lat[np.ix_(i1, i1)]
    fx = f[None, :]
    fy = f[:, None]
    top = a + (b - a) * fx
    bot = c + (d - c) * fx
    return top + (bot - top) * fy


def fbm(n, base_cells, octaves, rng, gain=0.5):
    out = np.zeros((n, n))
    amp = 1.0
    total = 0.0
    cells = base_cells
    for _ in range(octaves):
        out += periodic_value_noise(n, cells, rng) * amp
        total += amp
        amp *= gain
        cells *= 2
    out /= total
    lo, hi = np.percentile(out, 1), np.percentile(out, 99)
    return np.clip((out - lo) / (hi - lo), 0, 1)


def main():
    rng = np.random.default_rng(7)
    r = fbm(N, 4, 5, rng)
    g = fbm(N, 8, 4, rng)
    b = fbm(N, 32, 3, rng, 0.6)
    img = np.stack([r, g, b], axis=-1)
    Image.fromarray((img * 255).astype(np.uint8), "RGB").save(os.path.join(OUT, "noise.png"))
    print("saved noise.png")


if __name__ == "__main__":
    main()
