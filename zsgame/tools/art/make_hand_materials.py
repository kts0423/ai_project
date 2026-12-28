"""1인칭 손·옷에 쓰는 질감을 만든다(개발용).
- skin_nor.png(직접 만든 잡음): 살의 잔주름과 땀구멍 법선 그림
- cloth.jpg·leather.jpg: Poly Haven(CC0) 천·가죽 사진을 회색으로 바꾸고 평균 밝기를 맞춤(색은 게임이 입힌다)
실행: python3 -I tools/art/make_hand_materials.py <원본 폴더> assets/textures/hands
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

N = 512
MEAN = 0.72  # 회색 사진의 평균 밝기(sRGB). garment.gdshader의 PHOTO_GAIN과 짝


def skin(path):
    rng = np.random.default_rng(52)
    yy, xx = np.mgrid[0:N, 0:N].astype(float)
    height = np.zeros((N, N))
    for count, weight in ((2600, 1.0), (700, 0.7)):  # 잘고 굵은 잔주름: 이웃한 세포 사이의 골
        pts = rng.uniform(0, N, (count, 2))
        tiled = np.concatenate([pts + [a * N, b * N] for a in (-1, 0, 1) for b in (-1, 0, 1)])
        d, _ = cKDTree(tiled).query(np.c_[yy.ravel(), xx.ravel()], k=2)
        gap = (d[:, 1] - d[:, 0]).reshape(N, N)
        height += weight * np.clip(gap / np.sqrt(N * N / count) / 0.35, 0, 1) ** 0.6
    height += 0.25 * gaussian_filter(rng.standard_normal((N, N)), 1.2, mode="wrap") * 3
    height = gaussian_filter(height, 0.8, mode="wrap")
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.9
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.9
    nor = np.stack([-dx, dy, np.ones_like(dx)], -1)
    nor /= np.linalg.norm(nor, axis=-1, keepdims=True)
    Image.fromarray(((nor * 0.5 + 0.5) * 255).round().astype(np.uint8)).save(path)


def photo(src, dst):
    grey = np.asarray(Image.open(src).convert("L").resize((N, N), Image.LANCZOS)) / 255.0
    grey = grey - gaussian_filter(grey, 60, mode="wrap") + grey.mean()  # 큰 얼룩을 빼서 이어 붙은 티가 안 나게
    out = np.clip((grey - grey.mean()) * 1.25 / max(grey.std() * 6.0, 0.35) + MEAN, 0, 1)
    Image.fromarray((out * 255).round().astype(np.uint8), "L").save(dst, quality=92)


def main():
    src, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    skin(os.path.join(out, "skin_nor.png"))
    for name, folder, diff in (("cloth", "rough_linen", "diff"), ("leather", "brown_leather", "albedo")):
        photo(f"{src}/{folder}/{folder}_{diff}_1k.jpg", f"{out}/{name}.jpg")
        Image.open(f"{src}/{folder}/{folder}_nor_gl_1k.jpg").convert("RGB").resize((N, N), Image.LANCZOS).save(f"{out}/{name}_nor.jpg", quality=92)


main()
