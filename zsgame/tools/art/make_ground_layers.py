#!/usr/bin/env python3
"""지면 사진 재질 7장을 세로로 이어 붙여 Texture2DArray 원본 두 장(색·법선+높이)을 만든다.

원본은 Poly Haven(CC0) 1k diffuse / nor_gl / displacement. 장부: docs/licenses/asset_ledger.csv
색은 장마다 평균으로 나눠 저장한다(평균 = GAIN). 실제 색은 바이옴 색이 정하고, 사진은 무늬만 준다.
실행: python3 -I tools/art/make_ground_layers.py <원본 폴더> assets/textures/ground
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

SIZE = 1024
GAIN = 0.42  # terrain_layers.gdshaderinc의 LAYER_GAIN과 같아야 한다
# (재질, 큰 얼룩을 고르게 펴는 정도, 색 변화 남기는 정도)
LAYERS = [
    ("forrest_ground_01", 0.6, 0.55),  # 0 풀밭
    ("forest_leaves_03", 0.4, 0.9),    # 1 숲 바닥
    ("coast_sand_01", 0.7, 0.9),       # 2 모래
    ("forest_ground_04", 0.6, 0.9),    # 3 흙·자갈
    ("rock_face_03", 0.3, 0.7),        # 4 바위
    ("snow_02", 0.8, 0.5),             # 5 눈
    ("mud_cracked_dry_03", 0.6, 0.6),  # 6 갈라진 마른 땅
]


def to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055)


def load(src, name, kind, mode):
    im = Image.open(src / name / f"{name}_{kind}_1k.jpg").convert(mode)
    return np.asarray(im.resize((SIZE, SIZE), Image.LANCZOS), np.float32) / 255.0


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    color = np.zeros((SIZE * len(LAYERS), SIZE, 3), np.uint8)
    shape = np.zeros_like(color)
    for i, (name, flatten, chroma) in enumerate(LAYERS):
        c = to_linear(load(src, name, "diff", "RGB"))
        lum = c @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        # 타일이 반복돼 보이게 하는 큰 얼룩을 줄인다
        big = gaussian_filter(lum, SIZE / 12, mode="wrap")
        c = c * ((big.mean() / big) ** flatten)[..., None]
        c = c / c.mean((0, 1))
        grey = (c @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
        c = grey + (c - grey) * chroma
        color[i * SIZE:(i + 1) * SIZE] = (to_srgb(np.clip(c * GAIN, 0, 1)) * 255 + 0.5).astype(np.uint8)
        n = load(src, name, "nor_gl", "RGB")
        h = load(src, name, "disp", "L")
        h = h - gaussian_filter(h, SIZE / 16, mode="wrap")  # 돌·잎 크기의 높낮이만
        lo, hi = np.percentile(h, [1, 99])
        n[..., 2] = np.clip((h - lo) / max(hi - lo, 1e-3), 0, 1)
        shape[i * SIZE:(i + 1) * SIZE] = (n * 255 + 0.5).astype(np.uint8)
    Image.fromarray(color).save(out / "ground_color.jpg", quality=92, subsampling=0)
    Image.fromarray(shape).save(out / "ground_shape.jpg", quality=93, subsampling=0)


main()
