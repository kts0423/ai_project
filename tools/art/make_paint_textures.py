#!/usr/bin/env python3
"""칠한 겉면용 그림: 어둡거나 색이 진한 사진 재질을 옅은 회색 무늬로 바꾼다(색을 곱해도 얼룩지지 않게).
결과의 평균 색과 원래 그림의 평균 색을 data/decor.json의 means에 적을 수 있게 출력한다.
사용: python3 tools/art/make_paint_textures.py"""
import os
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
SRC = os.path.join(ROOT, "assets/textures/polyhaven")
OUT = os.path.join(ROOT, "assets/textures/paint")
# 그림 이름: (무늬 세기, 남길 색기)
JOBS = {
    "weathered_brown_planks": (0.42, 0.10), "weathered_planks": (0.42, 0.10), "wood_planks_grey": (0.45, 0.10),
    "rustic_stone_wall_02": (0.6, 0.12), "rusty_metal_sheet": (0.45, 0.2),
}
GREEN = "rusty_painted_metal_green.jpg"
LEVEL = 0.6  # 결과의 평균 밝기(선형)


def lin(a):
    return ((a + 0.055) / 1.055) ** 2.4


def srgb(a):
    return 1.055 * np.clip(a, 0, 1) ** (1 / 2.4) - 0.055


def paint(path, out, power, chroma):
    a = lin(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255)
    y = a @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    f = np.maximum(y / y.mean(), 0.02) ** power
    tone = a / a.mean((0, 1)) / np.maximum(y / y.mean(), 0.02)[..., None]
    res = f[..., None] * np.clip(tone, 0.3, 2.5) ** chroma
    res = np.clip(res * LEVEL / res.mean(), 0, 1)
    Image.fromarray((srgb(res) * 255 + 0.5).astype(np.uint8)).save(out, quality=90)
    m = srgb(lin(np.asarray(Image.open(out), dtype=np.float32) / 255).mean((0, 1)))
    print(os.path.basename(out), "#%02x%02x%02x" % tuple(int(round(v * 255)) for v in m))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, (power, chroma) in JOBS.items():
        paint(os.path.join(SRC, name + "_diff_1k.jpg"), os.path.join(OUT, name + ".jpg"), power, chroma)
    paint(os.path.join(SRC, GREEN), os.path.join(OUT, "corrugated.jpg"), 0.4, 0.2)
