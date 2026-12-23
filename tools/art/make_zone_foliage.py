#!/usr/bin/env python3
"""눈 지대·마른 땅의 식물 카드 그림(2048x1024)을 만든다. TreeMesh가 foliage.png 대신 쓴다.

윗줄: 눈 덮인 전나무 가지 두 장(1024x512, foliage.png의 가지 위에 눈을 얹음).
아랫줄: 야자 잎(1024x512, 왼쪽이 줄기 쪽), 마른 덤불 두 장(512x512, 아래 가운데가 밑동). 모두 직접 그린 모양이라 새 원본이 없다.
선인장 껍질(cactus_diff·cactus_nor, 512x512)도 같은 폴더에 만든다. 가로 = 한 바퀴(골 11개), 세로로 이어진다.
실행: python3 -I tools/art/make_zone_foliage.py assets/textures/nature/foliage.png assets/textures/nature/foliage_zones.png
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter

SS = 2


def soft_noise(rng, h, w, sigma):
    n = gaussian_filter(rng.standard_normal((h, w)), sigma)
    return (n - n.mean()) / n.std()


def bleed(rgb, alpha):
    """투명한 자리에 가까운 잎의 색을 번지게 한다(밉맵 가장자리가 검게 되지 않게)."""
    idx = distance_transform_edt(alpha < 110, return_distances=False, return_indices=True)
    near = rgb[idx[0], idx[1]]
    soft = np.dstack([gaussian_filter(near[..., k], 3) for k in range(3)])
    return np.where((alpha >= 110)[..., None], rgb, soft)


def snowy(rng, card):
    """가지 위에 쌓인 눈: 잎이 촘촘한 곳에 두껍게, 가장자리의 바늘잎은 드러나게."""
    rgb, a = card[..., :3].astype(np.float32), card[..., 3].astype(np.float32)
    h, w = a.shape
    dense = gaussian_filter(a / 255.0, 9)
    lump = soft_noise(rng, h, w, 11) * 0.6 + soft_noise(rng, h, w, 4) * 0.4
    fine = soft_noise(rng, h, w, 1.2)
    lit = rgb.mean(2)
    lit = (lit - gaussian_filter(lit, 6)) / 40.0
    k = np.clip((dense - 0.58) * 2.6 + lump * 0.36 + lit * 1.25 + fine * 0.1, 0, 1)
    thick = gaussian_filter(k, 2.5)
    gy, gx = np.gradient(gaussian_filter(thick + lump * 0.05, 1.5))
    light = np.clip(0.88 - gy * 5.0 - gx * 2.0 + fine * 0.02, 0.6, 1.03)
    snow = np.dstack([light * 238, light * 243, light * 250])
    # 눈에 덮인 틈도 조금 메운다
    a2 = np.maximum(a, np.clip((thick - 0.8) * 700, 0, 255) * (dense > 0.42))
    rgb = rgb * 0.92 + 6
    out = rgb * (1 - k[..., None]) + snow * k[..., None]
    return np.dstack([bleed(out, a2), a2])


def canvas(w, h):
    im = Image.new("RGBA", (w * SS, h * SS))
    return im, ImageDraw.Draw(im)


def finish(im, rng, grain):
    w, h = im.width // SS, im.height // SS
    p = np.asarray(im, np.float32)
    al = p[..., 3:] / 255.0
    small = (np.dstack([p[..., :3] * al, p[..., 3]])).reshape(h, SS, w, SS, 4).mean((1, 3))
    a = small[..., 3]
    rgb = small[..., :3] / np.maximum(a[..., None] / 255.0, 1e-3)
    rgb *= (1.0 + soft_noise(rng, h, w, 0.8) * grain + soft_noise(rng, h, w, 14) * grain * 0.8)[..., None]
    return np.dstack([bleed(np.clip(rgb, 0, 255), a), a])


def blade(dr, base, angle, length, width, color, bend, light):
    """끝이 뾰족한 잎 한 장(가운데 잎맥을 경계로 두 빛깔)."""
    k = 9
    t = np.linspace(0, 1, k)
    ang = angle + bend * t
    step = length / (k - 1)
    x = base[0] + np.concatenate([[0], np.cumsum(np.cos(ang[:-1]) * step)])
    y = base[1] + np.concatenate([[0], np.cumsum(np.sin(ang[:-1]) * step)])
    wide = width * np.interp(t, [0, 0.18, 0.6, 1], [0.55, 1.0, 0.75, 0.0])
    nx, ny = -np.sin(ang), np.cos(ang)
    mid = list(zip(x, y))
    for side, gain in [(1, 1.0), (-1, 0.8)]:
        edge = list(zip(x + nx * wide * side, y + ny * wide * side))
        c = tuple(int(min(v * light * gain, 255)) for v in color)
        dr.polygon(mid + edge[::-1], fill=c + (255,))


def palm_frond(rng):
    """가운데 줄기 양쪽으로 가는 잎이 촘촘히 난 깃 모양 잎. 끝 쪽 몇 장은 마르고 찢어졌다."""
    im, dr = canvas(1024, 512)
    w, h = im.size
    n = 64
    for layer, light in [(0, 0.62), (1, 1.0)]:
        for i in range(n):
            s = (i + rng.uniform(0.1, 0.9)) / n
            x = w * (0.10 + 0.78 * s)
            reach = h * 0.50 * np.interp(s, [0, 0.12, 0.4, 0.8, 1.0], [0.45, 0.85, 1.0, 0.72, 0.42]) * rng.uniform(0.84, 1.03)
            lean = np.deg2rad(np.interp(s, [0, 0.5, 1.0], [74, 58, 26]) + rng.normal(0, 4))
            dry = rng.random() < 0.10 + 0.12 * s
            green = np.array([92, 112, 46]) * rng.uniform(0.82, 1.15) + np.array([18, 6, 0]) * rng.random()
            color = np.array([150, 122, 70]) if dry else green
            for side in (-1, 1):
                if rng.random() < 0.05:
                    continue
                blade(dr, (x, h * 0.5), side * lean, reach * (rng.uniform(0.5, 0.8) if dry else 1.0), 8.5 * SS * 0.5, color,
                      -side * rng.uniform(0.05, 0.32), light * rng.uniform(0.9, 1.1))
        if layer == 0:
            dr.line([(0, h * 0.5), (w * 0.92, h * 0.5)], fill=(112, 104, 56, 255), width=7 * SS)
    dr.polygon([(0, h * 0.5 - 7 * SS), (w * 0.92, h * 0.5 - SS), (w * 0.92, h * 0.5 + SS), (0, h * 0.5 + 7 * SS)], fill=(150, 138, 82, 255))
    return finish(im, rng, 0.05)


def dry_bush(rng, leaves):
    """잔가지가 갈라져 나온 마른 덤불. leaves = 남은 잎 수."""
    im, dr = canvas(512, 512)
    w, h = im.size
    tips = []

    def grow(x, y, ang, length, width, depth, light):
        k = 7
        bend = rng.normal(0, 0.12)
        px, py = x, y
        base = np.array([138, 116, 88]) * light * rng.uniform(0.85, 1.12)
        for i in range(k):
            ang += bend / k + rng.normal(0, 0.05)
            qx, qy = px + np.sin(ang) * length / k, py - np.cos(ang) * length / k
            dr.line([(px, py), (qx, qy)], fill=tuple(int(v) for v in base) + (255,), width=max(2, int(width * (1 - 0.45 * i / k))))
            px, py = qx, qy
            if depth > 0 and i >= 1 and rng.random() < 0.75:
                side = 1 if rng.random() < 0.5 else -1
                grow(px, py, ang + side * rng.uniform(0.35, 0.85), length * rng.uniform(0.42, 0.62), width * 0.6, depth - 1, light)
        tips.append((px, py, ang))

    for layer, light in [(0, 0.6), (1, 1.0)]:
        for i in range(9):
            a = np.deg2rad(np.linspace(-66, 66, 9)[i] + rng.normal(0, 6))
            grow(w * 0.5 + rng.normal(0, 8), h * 0.985, a, h * rng.uniform(0.42, 0.58) * (1 - 0.25 * abs(np.sin(a))), 6.5 * SS, 3, light)
    for _ in range(leaves):
        x, y, ang = tips[rng.integers(len(tips))]
        c = np.array([168, 142, 88]) * rng.uniform(0.75, 1.15)
        blade(dr, (x + rng.normal(0, 6), y + rng.normal(0, 6)), ang - np.pi / 2 + rng.normal(0, 0.7), rng.uniform(12, 24) * SS, 3.4 * SS, c, rng.normal(0, 0.3), 1.0)
    return finish(im, rng, 0.07)


def cactus_skin(rng, folder):
    """골이 진 초록 껍질: 등마다 가시 뭉치가 줄지어 난다."""
    n = 1024
    ribs = 11
    u = np.arange(n) / n
    wave = np.cos(u * ribs * 2 * np.pi)  # 1 = 등(메시의 짝수 변), -1 = 골
    stain = gaussian_filter(rng.standard_normal((n, n)), 26, mode="wrap")
    stain /= stain.std()
    fine = gaussian_filter(rng.standard_normal((n, n)), 1.6, mode="wrap")
    fine /= fine.std()
    light = 0.70 + 0.24 * wave[None, :] + 0.05 * stain + 0.035 * fine
    rgb = np.dstack([light * v for v in (86, 104, 62)])
    dry = np.clip(stain * 0.5 - 0.55, 0, 1)[..., None]
    rgb = rgb * (1 - dry) + np.array([146, 128, 84]) * light[..., None] * dry
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    bump = Image.fromarray(np.clip(110 + wave[None, :].repeat(n, 0) * 0 + fine * 6, 0, 255).astype(np.uint8))
    dr, db = ImageDraw.Draw(im), ImageDraw.Draw(bump)
    rows = 20
    for r in range(ribs):
        for q in range(rows):
            x, y = (r + rng.normal(0, 0.02)) / ribs * n, (q + 0.5 * (r % 2) + rng.normal(0, 0.05)) / rows * n
            for dx in (0, n) if x < 60 else (0, -n) if x > n - 60 else (0,):
                dr.ellipse([x + dx - 6, y - 5, x + dx + 6, y + 5], fill=(196, 182, 146))
                db.ellipse([x + dx - 7, y - 6, x + dx + 7, y + 6], fill=190)
                for _ in range(9):
                    a, ln = rng.uniform(0, 2 * np.pi), rng.uniform(12, 25)
                    dr.line([x + dx, y, x + dx + np.cos(a) * ln, y + np.sin(a) * ln], fill=(226, 214, 184), width=2)
    im.resize((512, 512), Image.LANCZOS).save(folder / "cactus_diff.jpg", quality=92)
    h = gaussian_filter(np.asarray(bump, np.float32), 1.5, mode="wrap") / 255.0
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 6
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 6
    nrm = np.dstack([-gx, gy, np.ones_like(h)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    Image.fromarray(((nrm * 0.5 + 0.5) * 255).astype(np.uint8)).resize((512, 512), Image.LANCZOS).save(folder / "cactus_nor.jpg", quality=93)


def main():
    rng = np.random.default_rng(20261224)
    fir = np.asarray(Image.open(sys.argv[1]).convert("RGBA"))
    out = np.zeros((1024, 2048, 4), np.float32)
    out[:512, :1024] = snowy(rng, fir[:512, :1024])
    out[:512, 1024:] = snowy(rng, fir[:512, 1024:])
    out[512:, :1024] = palm_frond(rng)
    out[512:, 1024:1536] = dry_bush(rng, 260)
    out[512:, 1536:] = dry_bush(rng, 40)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(sys.argv[2])
    cactus_skin(np.random.default_rng(7), Path(sys.argv[2]).parent)


main()
