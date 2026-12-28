"""겉면이 고르게 밋밋해 보이지 않게 덧입히는 그림 두 장을 만든다(개발용, 모두 계산으로 만든 무늬, 사방으로 이어짐).
wear.png: r = 넓은 얼룩, g = 위에서 흘러내린 자국, b = 금(갈라진 틈), a = 가까이서 보이는 잔무늬. r·g·a는 0.5가 보통
skin.png: r = 붉은 기, g = 살결(땀구멍·잔주름), b = 때와 그을림, a = 솜털
실행: python3 -I tools/art/make_wear_maps.py assets/textures
"""
import os
import sys

import numpy as np
from PIL import Image

S = 1024
rng = np.random.default_rng(41)
FY = np.fft.fftfreq(S)[:, None] * S
FX = np.fft.rfftfreq(S)[None] * S


def noise(low, high, slope=1.0, sx=1.0, sy=1.0):
    """이어지는 잡음: 한 장에 low~high번 물결. sx·sy가 크면 그쪽 결이 촘촘하다. 평균 0, 표준편차 1."""
    f = np.sqrt((FX / sx) ** 2 + (FY / sy) ** 2)
    band = np.where((f >= low) & (f <= high), 1.0 / np.maximum(f, 1e-3) ** slope, 0.0)
    a = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((S, S))) * band, (S, S))
    return ((a - a.mean()) / a.std()).astype(np.float32)


def step(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def cells(n, warp):
    """이어지는 보로노이의 경계까지 거리(점)."""
    p = rng.random((n, 2)) * S
    all_p = np.concatenate([p + np.array([i, j]) * S for i in (-1, 0, 1) for j in (-1, 0, 1)]).astype(np.float32)
    all_p = all_p[((all_p > -S * 0.3) & (all_p < S * 1.3)).all(1)]
    y, x = np.mgrid[0:S, 0:S].astype(np.float32)
    x = x + warp[0]
    y = y + warp[1]
    a = np.full((S, S), 1e9, np.float32)
    b = a.copy()
    for px, py in all_p:
        d = np.hypot(x - px, y - py)
        b = np.where(d < a, a, np.minimum(b, d))
        a = np.minimum(a, d)
    return b - a


def wear():
    stain = 0.5 + 0.17 * noise(1, 40, 1.25) + 0.09 * step(noise(3, 60, 1.1), 0.7, 1.6) - 0.16 * step(noise(2, 90, 1.2), 0.9, 1.8)
    run = noise(2, 260, 0.75, 7.0, 0.55)
    run = 0.5 + 0.15 * run - 0.2 * step(run, 1.0, 2.2) * step(noise(1, 12), -0.4, 1.0)
    warp = [noise(3, 80, 1.5) * 13 for _ in range(2)]
    wide = cells(26, [w * 0.6 for w in warp])
    fine = cells(150, [w * 0.35 for w in warp])
    here = step(noise(1, 8), 0.0, 1.0)
    there = step(noise(2, 10), 0.8, 1.5)
    crack = np.maximum(np.clip(1 - wide / np.clip(2.4 + 0.7 * noise(8, 60), 0.8, 4), 0, 1) * here, np.clip(1 - fine / 1.6, 0, 1) * there * 0.8)
    grain = 0.5 + 0.13 * noise(40, 500, 0.35) - 0.25 * step(noise(60, 300, 0.4), 2.0, 3.0) + 0.05 * noise(6, 40, 0.8)
    return np.dstack([stain, run, crack, grain])


def skin():
    flush = 0.5 + 0.16 * noise(2, 24, 1.0) + 0.1 * noise(12, 90, 0.6)
    lines = np.minimum(cells(1500, [noise(8, 60) * 5 for _ in range(2)]), 5) / 5
    pores = 0.5 + 0.22 * (lines - 0.7) + 0.1 * noise(60, 420, 0.3) - 0.3 * step(noise(70, 200, 0.3), 2.1, 3.0)
    dirt = np.clip(step(noise(2, 70, 1.1), 0.5, 2.2) + 0.5 * step(noise(20, 200, 0.7), 1.6, 2.6), 0, 1)
    hair = np.zeros((S, S), np.float32)
    for _ in range(900):
        x, y = rng.random(2) * S
        turn = rng.normal(0, 0.3)
        long = rng.uniform(22, 60)
        bend = rng.normal(0, 0.35)
        for t in np.linspace(0, 1, int(long * 1.5)):
            a = turn + bend * t
            i, j = int(y + np.cos(a) * long * t) % S, int(x + np.sin(a) * long * t) % S
            hair[i, j] = max(hair[i, j], 1 - 0.7 * t)
    return np.dstack([flush, pores, dirt, hair])


out = sys.argv[1]
for path, a in {"surface/wear.png": wear(), "hands/skin.png": skin()}.items():
    os.makedirs(os.path.dirname(f"{out}/{path}"), exist_ok=True)
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(f"{out}/{path}")
    print(path, a.mean((0, 1)).round(3), a.std((0, 1)).round(3))
