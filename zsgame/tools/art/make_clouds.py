#!/usr/bin/env python3
"""하늘 셰이더(game/world/sky.gdshader)가 읽는 이어 붙는 구름 무늬를 만든다(직접 만든 그림, 외부 자료 없음).

R = 뭉게구름 덩어리, G = 잔 결. 실행: python3 tools/art/make_clouds.py assets/textures/sky/clouds.png
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

N = 1024


def octave(rng, freq):
    """주기 freq로 이어지는 값 잡음(부드러운 보간)."""
    g = rng.random((freq, freq))
    t = np.arange(N) / N * freq
    i = t.astype(int)
    f = t - i
    f = f * f * f * (f * (f * 6 - 15) + 10)
    j = (i + 1) % freq
    a = g[np.ix_(i, i)] * (1 - f)[None, :] + g[np.ix_(i, j)] * f[None, :]
    b = g[np.ix_(j, i)] * (1 - f)[None, :] + g[np.ix_(j, j)] * f[None, :]
    return a * (1 - f)[:, None] + b * f[:, None]


def warp(img, dx, dy, amount):
    y, x = np.mgrid[0:N, 0:N]
    return img[(y + (dy - 0.5) * amount).astype(int) % N, (x + (dx - 0.5) * amount).astype(int) % N]


def fbm(rng, base, octaves, gain, billow=False):
    out = np.zeros((N, N))
    amp, total = 1.0, 0.0
    for k in range(octaves):
        o = octave(rng, base * 2 ** k)
        if billow:
            o = 1.0 - np.abs(o * 2 - 1)
        out += o * amp
        total += amp
        amp *= gain
    return out / total


def spread(a):
    lo, hi = np.percentile(a, [0.5, 99.5])
    return np.clip((a - lo) / (hi - lo), 0, 1)


def main():
    rng = np.random.default_rng(20261222)
    big = fbm(rng, 4, 8, 0.52)
    puff = fbm(rng, 12, 6, 0.55, True)
    big = warp(big, fbm(rng, 5, 5, 0.5), fbm(rng, 5, 5, 0.5), 150)
    r = spread(big * 0.8 + puff * 0.2)
    g = spread(warp(fbm(rng, 16, 6, 0.6, True), fbm(rng, 8, 4, 0.5), fbm(rng, 8, 4, 0.5), 60))
    img = np.dstack([r, g, np.zeros_like(r)])
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(out)


main()
