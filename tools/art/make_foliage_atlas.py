#!/usr/bin/env python3
"""나무·덤불 카드 그림(2048x1024)을 사진 조각으로 만든다.

윗줄: 전나무 가지 두 장(1024x512, 왼쪽이 줄기 쪽). 아랫줄: 활엽수 잎 뭉치 두 장, 마른 잎 뭉치, 열매 덤불(512x512, 아래 가운데가 밑동).
원본은 Poly Haven(CC0) fir_tree_01 잔가지, island_tree_02 잎의 diffuse/alpha 2k. 장부: docs/licenses/asset_ledger.csv
실행: python3 -I tools/art/make_foliage_atlas.py <원본 폴더> assets/textures/nature/foliage.png
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label

SS = 2


def rgba(src, name, part):
    c = Image.open(src / name / f"{name}_{part}_diff_2k.jpg").convert("RGB")
    a = Image.open(src / name / f"{name}_{part}_alpha_2k.png").convert("L")
    return np.dstack([np.asarray(c), np.asarray(a)])


def pieces(img, x0, y1, least, grow=6):
    """알파로 떨어진 조각들을 잘라낸다. x0 오른쪽, y1 위쪽만."""
    m = img[..., 3] > 90
    m[:, : int(x0 * 2048)] = False
    m[int(y1 * 2048):] = False
    lab, n = label(binary_dilation(m, iterations=grow))
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where((lab == i) & m)
        if len(ys) < least:
            continue
        p = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
        p[lab[ys.min():ys.max() + 1, xs.min():xs.max() + 1] != i, 3] = 0
        rgb = p[p[..., 3] > 90][:, :3].mean(0)
        if rgb[1] > rgb[0]:  # 잎 없는 막대기는 뺀다
            out.append(Image.fromarray(p))
    return out


def premultiplied(im):
    a = np.asarray(im, np.float32).copy()
    a[..., :3] *= a[..., 3:] / 255.0
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


class Card:
    """미리 곱한 알파로 겹쳐 그리는 판."""

    def __init__(self, w, h):
        self.w, self.h = w * SS, h * SS
        self.px = np.zeros((self.h, self.w, 4), np.float32)

    def stamp(self, piece, base, angle, length, shade, tint=(1.0, 1.0, 1.0), squash=1.0):
        """밑동(조각의 아래 가운데)이 base에 오고 angle(위 = 0, 시계 방향, 도)으로 자라게 찍는다."""
        k = length / piece.height
        im = piece.resize((max(2, int(piece.width * k * squash)), max(2, int(length))), Image.LANCZOS)
        side = int(np.hypot(im.width, im.height) * 2) + 4
        big = Image.new("RGBA", (side, side))
        big.paste(im, (side // 2 - im.width // 2, side // 2 - im.height))
        p = np.asarray(big.rotate(-angle, Image.BICUBIC), np.float32)
        x, y = int(base[0]) - side // 2, int(base[1]) - side // 2
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + side, self.w), min(y + side, self.h)
        if x1 <= x0 or y1 <= y0:
            return
        p = p[y0 - y:y1 - y, x0 - x:x1 - x].copy()
        p[..., :3] *= shade * np.array(tint, np.float32)
        d = self.px[y0:y1, x0:x1]
        d[:] = p + d * (1.0 - p[..., 3:] / 255.0)

    def stem(self, pts, w0, w1, color):
        im = Image.new("RGBA", (self.w, self.h))
        dr = ImageDraw.Draw(im)
        for i in range(len(pts) - 1):
            t = i / max(len(pts) - 1, 1)
            dr.line([tuple(pts[i]), tuple(pts[i + 1])], fill=color + (255,), width=max(1, int(w0 + (w1 - w0) * t)))
        p = np.asarray(im, np.float32)
        self.px[:] = p + self.px * (1.0 - p[..., 3:] / 255.0)

    def finish(self):
        a = self.px.reshape(self.h // SS, SS, self.w // SS, SS, 4).mean((1, 3))
        al = np.maximum(a[..., 3:] / 255.0, 1e-3)
        rgb = np.clip(a[..., :3] / al, 0, 255)
        solid = a[..., 3] > 110
        idx = distance_transform_edt(~solid, return_distances=False, return_indices=True)
        near = rgb[idx[0], idx[1]]
        soft = np.dstack([gaussian_filter(near[..., k], 3) for k in range(3)])
        return np.dstack([np.where(solid[..., None], rgb, soft), a[..., 3]])


def fir_branch(rng, twigs, dead=0.0):
    """왼쪽(줄기)에서 오른쪽 끝으로 뻗은 전나무 가지."""
    c = Card(1024, 512)
    w, h = c.w, c.h
    n = 60
    ys = h * 0.5 + np.cumsum(rng.normal(0, h * 0.0022, n))
    pts = np.stack([np.linspace(0, w * 0.93, n), ys], 1)
    wide = [t for t in twigs if t.width > t.height * 0.62]
    for depth, shade in [(0, 0.55), (1, 0.8), (2, 1.0)]:
        if depth == 1:
            c.stem(pts, 15, 4, (74, 58, 44))
        for side in (-1, 1):
            count = 15
            for i in range(count):
                s = (i + rng.uniform(0.1, 0.9)) / count
                s = 0.05 + s * 0.9
                p = pts[min(int(s * n), n - 1)]
                # 줄기 쪽은 잔가지가 짧고 가운데가 가장 넓다
                reach = h * 0.5 * np.interp(s, [0, 0.12, 0.35, 0.8, 1.0], [0.25, 0.62, 1.0, 0.62, 0.36]) * rng.uniform(0.85, 1.08)
                ang = 90 + side * (rng.uniform(46, 66) - s * 14)
                t = wide[rng.integers(len(wide))]
                g = rng.uniform(0.9, 1.1)
                c.stamp(t, p, ang, reach, shade * rng.uniform(0.88, 1.12), (g * 1.02, g, g * 0.95))
    c.stamp(max(wide, key=lambda t: t.height), (w * 0.86, pts[-1][1]), 90, w * 0.135, 1.08)
    return c.finish()


def leaf_cluster(rng, leaves, tint, count=1100, berries=0, spread=1.0, bark=(84, 70, 56)):
    """아래 가운데에서 부채꼴로 퍼지는 잔가지와 잎."""
    c = Card(512, 512)
    w, h = c.w, c.h
    root = np.array([w * 0.5, h * 0.97])
    twigs = []
    for i in range(13):
        a = np.deg2rad(np.linspace(-78, 78, 13)[i] * spread + rng.normal(0, 6))
        length = h * rng.uniform(0.6, 0.84) * (1.0 - 0.42 * abs(np.sin(a)))
        k = 16
        t = np.linspace(0, 1, k)[:, None]
        bend = rng.normal(0, 0.16)
        d = np.stack([np.sin(a + bend * t[:, 0]), -np.cos(a + bend * t[:, 0])], 1)
        twigs.append(root + np.cumsum(d, 0) * length / k)
    for depth, shade in [(0, 0.5), (1, 0.76), (2, 1.0)]:
        if depth < 2:
            for tw in twigs[depth::2]:
                c.stem(tw, 7, 2, tuple(int(v * (0.7 + depth * 0.3)) for v in bark))
        for _ in range(count // 3):
            tw = twigs[rng.integers(len(twigs))]
            s = rng.uniform(0.12, 1.0) ** 0.62
            p = tw[min(int(s * len(tw)), len(tw) - 1)] + rng.normal(0, w * 0.05, 2)
            out = np.rad2deg(np.arctan2(p[0] - root[0], root[1] - p[1]))
            size = w * rng.uniform(0.055, 0.088)
            g = rng.uniform(0.78, 1.18)
            v = rng.normal(0, 0.05)
            c.stamp(leaves[rng.integers(len(leaves))], p, out + rng.normal(0, 55), size, shade * g,
                    (tint[0] * (1 + v), tint[1], tint[2] * (1 - v)), rng.uniform(0.55, 1.0))
    if berries:
        im = Image.new("RGBA", (c.w, c.h))
        dr = ImageDraw.Draw(im)
        for _ in range(berries):
            tw = twigs[rng.integers(len(twigs))]
            q = tw[rng.integers(6, len(tw))] + rng.normal(0, w * 0.05, 2)
            for _k in range(rng.integers(2, 5)):
                x, y = q + rng.normal(0, w * 0.016, 2)
                r = w * rng.uniform(0.0085, 0.012)
                dr.ellipse([x - r, y - r, x + r, y + r], fill=(118, 22, 24, 255))
                dr.ellipse([x - r * 0.6, y - r * 0.75, x + r * 0.3, y + r * 0.1], fill=(186, 52, 44, 255))
        p = np.asarray(im, np.float32)
        c.px[:] = p + c.px * (1.0 - p[..., 3:] / 255.0)
    return c.finish()


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    rng = np.random.default_rng(20261222)
    twigs = [premultiplied(t) for t in pieces(rgba(src, "fir_tree_01", "twig"), 0.17, 0.86, 9000)]
    leaves = [premultiplied(t) for t in pieces(rgba(src, "island_tree_02", "leaves"), 0.0, 1.0, 20000, 2)]
    print("twigs", [t.size for t in twigs], "leaves", [t.size for t in leaves])
    atlas = np.zeros((1024, 2048, 4), np.float32)
    atlas[:512, :1024] = fir_branch(rng, twigs)
    atlas[:512, 1024:] = fir_branch(rng, twigs)
    atlas[512:, :512] = leaf_cluster(rng, leaves, (0.80, 0.94, 0.72))
    atlas[512:, 512:1024] = leaf_cluster(rng, leaves, (0.92, 0.96, 0.66), 1000)
    atlas[512:, 1024:1536] = leaf_cluster(rng, leaves, (1.45, 0.92, 0.55), 800)
    atlas[512:, 1536:] = leaf_cluster(rng, leaves, (0.78, 0.92, 0.74), 1000, 30, 1.05)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(atlas, 0, 255).astype(np.uint8)).save(out)


main()
