#!/usr/bin/env python3
"""대도시 건물 외벽 사진 4장을 세로로 이어 붙여 Texture2DArray 원본 두 장(색·법선)을 만든다(facade.gdshader).

원본은 Poly Haven(CC0) 1k diffuse / nor_gl. 장부: docs/licenses/asset_ledger.csv
색은 큰 얼룩을 고르게 펴서, 넓은 벽에 되풀이해도 무늬가 눈에 덜 띄게 한다.
실행: python3 -I tools/art/make_facade_walls.py <원본 폴더> assets/textures/city
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

SIZE = 1024
# (재질, 얼룩을 고르게 펴는 정도, 평균 밝기): 순서 = 정점 UV2.x의 벽 번호, 실제 크기(m)는 facade.gdshader WALL_M
LAYERS = [
    ("red_brick_03", 0.7, 0.36),
    ("factory_brick", 0.7, 0.45),
    ("concrete_wall_008", 0.5, 0.52),
    ("grey_plaster_03", 0.75, 0.56),
]


def load(src, name, kind):
    im = Image.open(src / name / f"{name}_{kind}_1k.jpg").convert("RGB")
    return np.asarray(im.resize((SIZE, SIZE), Image.LANCZOS), np.float32) / 255.0


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    colors, normals = [], []
    for name, flat, mean in LAYERS:
        c = load(src, name, "diff")
        blur = np.stack([gaussian_filter(c[..., k], 90, mode="wrap") for k in range(3)], -1)
        c = c * (blur.mean((0, 1)) / np.maximum(blur, 0.02)) ** flat
        c = c * (mean / c.mean())
        colors.append(np.clip(c, 0, 1))
        normals.append(load(src, name, "nor_gl"))
    for name, stack in (("facade_color", colors), ("facade_nor", normals)):
        im = (np.concatenate(stack, 0) * 255 + 0.5).astype(np.uint8)
        Image.fromarray(im).save(out / f"{name}.jpg", quality=90)


main()
