"""1인칭 팔의 살갗 그림: 사람 사진(Microsoft Rocketbox, MIT)에서 팔 부분을 오려 키우고, 핏줄·털·손때·마디의 붉은 기를 그려 넣는다.

사용: python -I paint_arm.py <중간 결과 폴더(arm.npz)> <m021_body_color.tga> <m021_body_normal.tga> <저장소>
결과: assets/textures/hands/arm.webp(색), arm_nor.png(요철). 그림 좌표는 arm_uv()로 바꾼 값.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sheet import AREA, SIZE, Noise, raster, smooth

W, H = SIZE
NOR = (1152, 1536)
TONE = np.array([0.775, 0.785, 0.735], np.float32)  # 사진의 분홍 기를 빼고 볕에 그을린 색으로
DIRT = np.array([0.50, 0.40, 0.31], np.float32)


def photo(path, mode):
    im = Image.open(path).convert(mode)
    n = im.size[0]
    im = im.crop((0, round(n * (1 - AREA[1])), round(n * AREA[0]), n))
    return np.asarray(im.resize((W, H), Image.LANCZOS), np.float32) / 255.0


def hairs(at, facing, flow, sure, rng):
    """팔등의 털: 사진에 찍힌 결을 따라 가늘고 짧은 선을 긋는다."""
    over = 2
    im = Image.new("L", (W * over, H * over))
    d = ImageDraw.Draw(im)
    ys, xs = np.nonzero(at[..., 3] > 0)
    pick = rng.choice(len(ys), 60000)
    n = 0
    for y, x in zip(ys[pick], xs[pick]):
        p, f = at[y, x, :3], facing[y, x]
        # 손등 쪽·새끼 쪽에 많고, 손바닥과 손가락 끝에는 없다
        want = smooth(p[2], -0.045, 0.05) * smooth(f[0] * 0.9 - f[1] * 0.45, -0.25, 0.55)
        want = max(want * 0.8, 0.10 * smooth(f[0], 0.4, 0.8) * (-0.105 < p[2] < -0.045))
        if rng.random() > want * (0.4 + 0.6 * sure[y, x]):
            continue
        a = flow[y, x] + rng.normal(0, 0.22)
        bend = rng.normal(0, 0.035)
        length = rng.uniform(0.35, 1.0) * (44 if p[2] > 0.02 else 24)
        q = [(x * over, y * over)]
        for _ in range(5):
            q.append((q[-1][0] + np.cos(a) * length * over / 5, q[-1][1] + np.sin(a) * length * over / 5))
            a += bend
        d.line(q, fill=int(rng.uniform(90, 215)), width=1)
        n += 1
    print("털", n)
    return np.asarray(im.resize((W, H), Image.BOX), np.float32) / 255.0


def veins(at, facing, noise):
    """손등과 아래팔의 도드라진 핏줄(높이 0~1)."""
    x, y, z = at[..., 0], at[..., 1], at[..., 2]
    wob = (noise.fbm(at[..., :3], 22, 2) - 0.5)
    out = np.zeros((H, W), np.float32)
    lines = [  # (손목에서의 y, 손마디 쪽 y, 팔꿈치 쪽 y, 굵기 m, 시작 z, 끝 z)
        (0.004, 0.019, 0.022, 0.0021, -0.082, 0.16), (-0.006, 0.000, -0.012, 0.0019, -0.080, 0.05), (-0.013, -0.020, -0.030, 0.0020, -0.076, 0.20), (0.020, 0.030, 0.034, 0.0019, -0.055, 0.13)]
    for y0, ya, yb, r, z0, z1 in lines:
        t = np.where(z < 0, np.clip(-z / 0.085, 0, 1), np.clip(z / 0.2, 0, 1))
        mid = np.where(z < 0, y0 + (ya - y0) * t, y0 + (yb - y0) * t) + wob * 0.022
        g = np.exp(-(((y - mid) / r) ** 2)) * smooth(z, z0, z0 + 0.02) * (1 - smooth(z, z1 - 0.04, z1))
        out = np.maximum(out, g)
    return out * smooth(facing[..., 0], 0.15, 0.6)


def main():
    folder, color, normal, repo = sys.argv[1:5]
    m = np.load(os.path.join(folder, "arm.npz"))
    rest = m["rest"]
    at, facing = raster(m)
    noise, rng = Noise(7), np.random.default_rng(11)
    rgb, nor = photo(color, "RGB"), photo(normal, "RGB") * 2 - 1
    inside = at[..., 3] > 0
    rgb = np.clip(rgb + 0.7 * (rgb - ndimage.gaussian_filter(rgb, (2.4, 2.4, 0))), 0, 1)
    grey = rgb @ np.array([0.3, 0.59, 0.11], np.float32)
    fine = grey - ndimage.gaussian_filter(grey, 7)

    # 털의 결: 사진의 가는 무늬가 뻗은 쪽
    gy, gx = np.gradient(ndimage.gaussian_filter(grey, 1.6))
    xx, yy, xy = (ndimage.gaussian_filter(a, 26) for a in (gx * gx, gy * gy, gx * gy))
    flow = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    sure = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / np.maximum(xx + yy, 1e-9)
    flow = np.where(np.sin(flow) < 0, flow + np.pi, flow)  # 손 쪽(그림 아래)으로 눕는다
    hair = hairs(at, facing, flow, np.clip(sure * 1.6, 0, 1), rng)

    p = at[..., :3]
    back = smooth(facing[..., 0], -0.1, 0.5)
    knuckle = np.zeros((H, W), np.float32)
    for f in range(5):
        for k in range(3):
            o = rest[6 + f * 3 + k, :3, 3]
            knuckle = np.maximum(knuckle, np.exp(-(np.linalg.norm(p - o - [0.006, 0, 0], axis=-1) / (0.013 if k == 0 else 0.009)) ** 2))
    vein = veins(at, facing, noise)

    c = rgb * TONE
    c *= 1 + (knuckle * back)[..., None] * np.array([0.02, -0.05, -0.05], np.float32)
    c *= 1 - vein[..., None] * np.array([0.065, 0.03, 0.015], np.float32)
    blotch = noise.fbm(p, 34, 3) - 0.5  # 핏기가 고르지 않은 살
    c *= 1 + blotch[..., None] * np.array([0.04, -0.10, -0.11], np.float32)
    # 골(주름·손톱 가장자리)에 낀 때와 손등의 얼룩
    crease = np.clip(-fine * 9.0, 0, 1)
    smear = smooth(noise.fbm(p, 17, 4, (1, 1, 0.6)), 0.52, 0.74)
    tips = np.zeros((H, W), np.float32)
    for f in range(5):
        i = 6 + f * 3 + 2
        tips = np.maximum(tips, smooth((p - rest[i, :3, 3]) @ rest[i, :3, 1], 0.006, 0.022) * (np.linalg.norm(p - rest[i, :3, 3], axis=-1) < 0.034))
    grime = np.clip(crease * (0.30 + 0.45 * tips) + smear * 0.20 * (0.45 + 0.55 * (p[..., 2] < 0.03)) + tips * 0.10, 0, 0.8)
    c = c * (1 - grime[..., None]) + c * DIRT * grime[..., None]
    c *= 1 - hair[..., None] * np.array([0.50, 0.58, 0.62], np.float32)
    c = np.where(inside[..., None], c, rgb * TONE)
    out = os.path.join(repo, "assets/textures/hands")
    Image.fromarray((np.clip(c, 0, 1) * 255).round().astype(np.uint8)).save(os.path.join(out, "arm.webp"), quality=90, method=6)

    # 요철: 원본 + 사진의 잔주름 + 핏줄
    high = fine * 0.9 + vein * 0.7 - hair * 0.05
    dy, dx = np.gradient(ndimage.gaussian_filter(high, 0.8))
    n = np.stack([nor[..., 0] * 1.15 - dx * 5.0, nor[..., 1] * 1.15 + dy * 5.0, np.maximum(nor[..., 2], 0.2)], -1)
    n = np.stack([ndimage.zoom(n[..., k], (NOR[1] / H, NOR[0] / W), order=1) for k in range(3)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Image.fromarray(((n * 0.5 + 0.5) * 255).round().astype(np.uint8)).save(os.path.join(out, "arm_nor.png"))


main()
