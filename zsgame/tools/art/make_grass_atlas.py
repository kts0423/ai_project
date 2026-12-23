#!/usr/bin/env python3
"""마른 풀 사진 조각을 겹쳐 풀 카드 그림(8장, 512x256)을 만든다.

원본은 Poly Haven(CC0) grass_medium_01·grass_medium_02의 dry diffuse / alpha 2k. 장부: docs/licenses/asset_ledger.csv
색은 평균 밝기를 GAIN으로 맞춰 저장한다. 실제 색은 땅 색(바이옴)이 곱해진다.
실행: python3 -I tools/art/make_grass_atlas.py <원본 폴더> assets/textures/grass/grass_cards.png
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

COLS, ROWS = 2, 4
W, H = 512, 256
SS = 2  # 크게 그린 뒤 줄인다
GAIN = 0.46  # grass.gdshader의 CARD_GAIN과 같아야 한다(sRGB 평균)
# grass_medium_01 2k 그림에서 덤불·이삭 자리(1400px로 줄인 그림 기준 x0, y0, x1, y1)
TUFTS = [(268, 1036, 699, 1236), (820, 1054, 1118, 1196), (35, 1214, 286, 1369), (333, 1236, 698, 1379), (805, 1203, 1112, 1394)]
HEADS = [(1160, 8, 1284, 236), (1287, 15, 1387, 300), (1310, 308, 1392, 780), (948, 398, 990, 782), (668, 428, 812, 842)]


def rgba(src, name):
    c = Image.open(src / name / f"{name}_dry_diff_2k.jpg").convert("RGB")
    a = Image.open(src / name / f"{name}_alpha_2k.png").convert("L")
    out = np.dstack([np.asarray(c), np.asarray(a)]).copy()
    out[out[..., :3].max(2) < 26, 3] = 0  # 쓰지 않는 검은 자리
    return out


def crop(img, box):
    k = 2048 / 1400
    x0, y0, x1, y1 = [int(v * k) for v in box]
    return img[y0:y1, x0:x1]


def biggest(piece):
    """가장 큰 덩어리만 남긴다(옆 조각이 딸려 온 것을 지움)."""
    lab, n = label(piece[..., 3] > 60)
    if n > 1:
        keep = np.argmax(np.bincount(lab.ravel())[1:]) + 1
        piece = piece.copy()
        piece[(lab != keep), 3] = 0
    return piece


def blades(img):
    lab, n = label(img[..., 3] > 100)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(ys) < 4000 or np.ptp(ys) < np.ptp(xs) * 1.5:
            continue
        p = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
        p[lab[ys.min():ys.max() + 1, xs.min():xs.max() + 1] != i, 3] = 0
        out.append(p)
    return out


def match(piece, target):
    """조각의 평균 색을 덤불 색에 맞춘다(원본 두 묶음의 밝기가 달라서)."""
    m = piece[piece[..., 3] > 128][:, :3].mean(0)
    out = piece.astype(np.float32)
    out[..., :3] *= target / m
    return np.clip(out, 0, 255).astype(np.uint8)


def pointed(piece):
    """끝이 뾰족한 잎만(잘린 줄기 토막은 뺌)."""
    w = (piece[..., 3] > 100).sum(1)
    return w[: max(4, len(w) // 40)].mean() < 0.3 * w.max()


def bend(piece, amount, width_scale, height, flip):
    """세로로 height px, 위로 갈수록 옆으로 휘게 줄마다 민다."""
    im = Image.fromarray(piece)
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    w = max(3, int(im.width * height / im.height * width_scale))
    a = np.asarray(im.resize((w, height), Image.LANCZOS))
    pad = int(abs(amount)) + 2
    out = np.zeros((height, w + pad * 2, 4), np.uint8)
    for y in range(height):
        t = 1.0 - y / height
        s = pad + int(round(amount * t * t))
        out[y, s:s + w] = a[y]
    return out


def paste(card, piece, x, shade, root_dark=0.30):
    """아래 가운데가 (x, 바닥)에 오게 얹는다. shade = 전체 밝기, 뿌리 쪽은 더 어둡게."""
    h, w = piece.shape[:2]
    H_, W_ = card.shape[:2]
    x0, y0 = int(x - w / 2), H_ - h
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1 = min(w, W_ - x0)
    if sx1 <= sx0:
        return
    p = piece[sy0:, sx0:sx1].astype(np.float32)
    yy = (np.arange(y0 + sy0, H_) / H_)[:, None, None]
    grad = 1.0 - (1.0 - root_dark) * np.clip((yy - 0.45) / 0.55, 0, 1) ** 1.3
    a = p[..., 3:] / 255.0
    dst = card[y0 + sy0:, x0 + sx0:x0 + sx1]
    dst[..., :3] = dst[..., :3] * (1 - a) + p[..., :3] * shade * grad * a
    dst[..., 3:] = 255.0 * (a + dst[..., 3:] / 255.0 * (1 - a))


def make_card(rng, tufts, heads, blade_list, lush):
    w, h = W * SS, H * SS
    card = np.zeros((h, w, 4), np.float32)
    # 뒤쪽 잎 → 덤불 → 앞쪽 잎 → 이삭
    for layer in range(3):
        depth = 0.62 + layer * 0.19
        for _ in range(int(20 * lush)):
            b = blade_list[rng.integers(len(blade_list))]
            hh = int(h * rng.uniform(0.42, 0.9))
            x = rng.uniform(0.08, 0.92) * w
            lean = (x / w - 0.5) * 0.5 + rng.normal(0, 0.28)
            paste(card, bend(b, lean * hh * 0.75, rng.uniform(0.45, 0.8), hh, rng.random() < 0.5), x, depth * rng.uniform(0.85, 1.15))
        for _ in range(3):
            t = tufts[rng.integers(len(tufts))]
            hh = int(h * rng.uniform(0.5, 0.78))
            x = rng.uniform(0.18, 0.82) * w
            paste(card, bend(t, rng.normal(0, 0.1) * hh, rng.uniform(0.9, 1.15), hh, rng.random() < 0.5), x, depth * rng.uniform(0.95, 1.15))
    for _ in range(rng.integers(2, 6)):
        p = heads[rng.integers(len(heads))]
        hh = int(h * rng.uniform(0.72, 0.98))
        x = rng.uniform(0.15, 0.85) * w
        paste(card, bend(p, rng.normal(0, 0.2) * hh, rng.uniform(0.8, 1.1), hh, rng.random() < 0.5), x, 1.05)
    # 옆 끝은 부드럽게 줄여 네모난 가장자리가 보이지 않게
    xx = np.abs(np.linspace(-1, 1, w))
    card[..., 3] *= np.clip((1.0 - xx) / 0.05, 0, 1)
    # 뿌리는 들쭉날쭉하게 끊어 땅에 닿는 줄이 곧게 보이지 않게
    ragged = np.repeat(rng.random(w // 6 + 1), 6)[:w] * 0.09 * h
    yy = h - 1 - np.arange(h)[:, None]
    card[..., 3] *= np.clip((yy - ragged[None, :]) / 5.0, 0, 1)
    a = card[..., 3:] / 255.0
    pre = np.dstack([card[..., :3] * a, card[..., 3:]])
    pre = pre.reshape(H, SS, W, SS, 4).mean((1, 3))
    a = np.maximum(pre[..., 3:] / 255.0, 1e-3)
    return np.dstack([np.clip(pre[..., :3] / a, 0, 255), pre[..., 3]])


def fill_edges(img):
    """투명한 곳의 색을 가장 가까운 풀 색으로 채워 밉맵 가장자리가 검게 번지지 않게."""
    idx = distance_transform_edt(img[..., 3] < 128, return_distances=False, return_indices=True)
    rgb = img[..., :3][idx[0], idx[1]]
    soft = np.dstack([gaussian_filter(rgb[..., k], 3) for k in range(3)])
    m = (img[..., 3:] >= 128)
    return np.dstack([np.where(m, img[..., :3], soft), img[..., 3]])


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    rng = np.random.default_rng(20261222)
    g1, g2 = rgba(src, "grass_medium_01"), rgba(src, "grass_medium_02")
    tufts = [biggest(crop(g1, b)) for b in TUFTS]
    heads = [biggest(crop(g1, b)) for b in HEADS]
    tone = np.mean([t[t[..., 3] > 128][:, :3].mean(0) for t in tufts], axis=0)
    heads = [match(p, tone * 1.18) for p in heads]
    blade_list = [match(p, tone * 1.08) for p in blades(g2) if pointed(p)]
    atlas = np.zeros((H * ROWS, W * COLS, 4), np.float32)
    for i in range(COLS * ROWS):
        card = make_card(rng, tufts, heads, blade_list, 1.0 if i < 6 else 0.6)
        atlas[i // COLS * H:(i // COLS + 1) * H, i % COLS * W:(i % COLS + 1) * W] = fill_edges(card)
    solid = atlas[..., 3] > 128
    top = atlas[:, :, :3][solid]
    atlas[..., :3] *= GAIN * 255.0 / top.mean(0)
    print("blades", len(blade_list), "coverage %.2f" % solid.mean(), "mean before", top.mean(0))
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(atlas, 0, 255).astype(np.uint8)).save(out)


main()
