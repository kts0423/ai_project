"""벽·바닥 사진 재질의 요철(법선) 그림, 칠한 금속 재질, 컨테이너 재질, 스캔 소품 그림을 만든다(개발용).
원본: Poly Haven(CC0) 폴더.
실행: python3 -I tools/art/make_surface_maps.py <원본 폴더> assets/textures
"""
import os
import sys

import numpy as np
from PIL import Image

SURFACES = [
    "weathered_planks", "weathered_brown_planks", "cracked_concrete_wall", "rusty_metal_sheet", "painted_plaster_wall",
    "rustic_stone_wall_02", "wood_planks_grey", "concrete_floor_worn_001", "grey_roof_tiles", "asphalt_01",
]
PROPS = {  # 저장 이름: (원본 모델, 원본 그림 이름, 크기)
    "tool_chest": ("metal_tool_chest", "", 512), "mil_crate": ("wooden_military_crate", "", 512),
    "army_crate": ("old_military_crate", "", 512), "med_box": ("medical_box", "", 512),
    "cabinet": ("painted_wooden_cabinet", "", 1024), "cupboard": ("painted_wooden_cabinet_02", "", 1024),
    "rack": ("worn_metal_rack", "", 512), "carton": ("cardboard_box_01", "", 512), "utility_box": ("utility_box_01", "", 512),
    "wood_chest": ("wooden_crate_02", "", 512), "desk": ("metal_office_desk", "", 512), "hydrant": ("fire_hydrant", "fire_hydrant_aged", 512),
    "trash_bag": ("trashbag", "", 512), "barrier_striped": ("concrete_road_barrier", "", 512),
    "barrier_plain": ("concrete_road_barrier_02", "", 512), "tyre": ("old_tyre", "", 512), "drum": ("barrel_03", "", 512),
    "drum_red": ("Barrel_01", "Barrel_01_explosive", 512), "fire_pit": ("stone_fire_pit", "", 512), "vice": ("bench_vice_01", "", 512),
    "table": ("wooden_table_02", "", 512), "covered_car": ("covered_car", "", 1024), "generator": ("portable_generator", "", 1024),
    "cask": ("wooden_barrels_01", "wooden_barrels_01_barrel01", 512),
}


def load(path, size):
    return Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)


def gray(im):
    a = np.asarray(im, np.float32) / 255.0
    return a @ np.array([0.3, 0.59, 0.11], np.float32)


def blur(a, r):
    """이어지는 그림의 넓은 흐림(주파수 영역)."""
    f = np.fft.rfft2(a)
    y = np.fft.fftfreq(a.shape[0])[:, None]
    x = np.fft.rfftfreq(a.shape[1])[None]
    return np.fft.irfft2(f * np.exp(-2 * (np.pi * r) ** 2 * (x * x + y * y)), a.shape).astype(np.float32)


def flat(im, r=60):
    g = gray(im)
    return g / np.maximum(blur(g, r), 0.02)


def save(a, path, q=88):
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path, quality=q)


def paint(root, out):
    """칠한 금속: 가운데 밝기 0.8의 회색(색은 쓰는 쪽에서 곱함). 칠이 벗겨진 곳은 어두운 녹색, 넓은 얼룩과 긁힌 자국."""
    s = 512
    plate = flat(load(f"{root}/blue_metal_plate/blue_metal_plate_diff_1k.jpg", s))
    spots = load(f"{root}/green_metal_rust/green_metal_rust_diff_1k.jpg", s)
    fine = flat(spots, 30)
    rust = load(f"{root}/rusty_painted_metal/rusty_painted_metal_diff_1k.jpg", s)
    wide = gray(rust)
    chips = np.clip((0.2 - wide) / 0.12, 0, 1)
    base = 0.8 * np.clip(0.55 + 0.3 * plate + 0.15 * fine, 0.5, 1.25)
    brown = np.array([0.42, 0.27, 0.17], np.float32)
    rgb = base[..., None] * (1 - 0.75 * chips[..., None]) + brown * 0.75 * chips[..., None]
    save(rgb, f"{out}/polyhaven/paint.jpg")
    save(base[..., None] * (1 - 0.22 * chips[..., None] * (1 - brown)), f"{out}/polyhaven/paint_soft.jpg")  # 차량처럼 창이 있는 모델용: 녹을 옅게
    nor = np.asarray(load(f"{root}/blue_metal_plate/blue_metal_plate_nor_gl_1k.jpg", s), np.float32) / 255
    nor2 = np.asarray(load(f"{root}/green_metal_rust/green_metal_rust_nor_gl_1k.jpg", s), np.float32) / 255
    n = nor[..., :2] - 0.5 + (nor2[..., :2] - 0.5)
    n[..., 0] += np.clip(np.roll(chips, 1, 1) - np.roll(chips, -1, 1), -1, 1) * 0.12
    n[..., 1] += np.clip(np.roll(chips, -1, 0) - np.roll(chips, 1, 0), -1, 1) * 0.12
    save(np.dstack([n[..., 0] + 0.5, n[..., 1] + 0.5, np.ones((s, s), np.float32)]), f"{out}/polyhaven/paint_nor.jpg")


def timber(root, out):
    """색을 곱해 쓰는 나무 판자: 가운데 밝기 0.8, 색은 나뭇결 정도만 남긴다."""
    im = load(f"{out}/polyhaven/weathered_brown_planks_diff_1k.jpg", 512)
    a = np.asarray(im, np.float32) / 255
    tone = a / np.maximum(gray(im)[..., None], 0.05)
    rgb = 0.8 * np.clip(flat(im, 90), 0.25, 1.35)[..., None] * (0.5 + 0.5 * tone / tone.mean((0, 1)))
    save(rgb, f"{out}/polyhaven/timber.jpg")
    load(f"{root}/weathered_brown_planks/weathered_brown_planks_nor_gl_1k.jpg", 512).save(f"{out}/polyhaven/timber_nor.jpg", quality=88)


def container(root, out):
    """화물 컨테이너 옆면(녹슨 골판): 원본 붉은색과, 칠만 녹색으로 바꾼 것."""
    im = load(f"{root}/rusty_painted_metal/rusty_painted_metal_diff_1k.jpg", 512)
    im.save(f"{out}/polyhaven/rusty_painted_metal_diff_1k.jpg", quality=90)
    a = np.asarray(im, np.float32) / 255
    painted = np.clip((a[..., 0] - a[..., 1] - 0.1) / 0.12, 0, 1)[..., None]
    green = np.dstack([a[..., 0] * 0.46, a[..., 0] * 0.6, a[..., 0] * 0.43])
    save(a * (1 - painted) + green * painted, f"{out}/polyhaven/rusty_painted_metal_green.jpg", 90)
    nor = load(f"{root}/rusty_painted_metal/rusty_painted_metal_nor_gl_1k.jpg", 512)
    for name in ("rusty_painted_metal", "rusty_painted_metal_green"):
        nor.save(f"{out}/polyhaven/{name}_nor.jpg", quality=88)


def main():
    root, out = sys.argv[1:3]
    os.makedirs(f"{out}/props", exist_ok=True)
    for n in SURFACES:
        load(f"{root}/{n}/{n}_nor_gl_1k.jpg", 512).save(f"{out}/polyhaven/{n}_nor.jpg", quality=88)
    container(root, out)
    paint(root, out)
    timber(root, out)
    for name, (model, tex, size) in PROPS.items():
        t = f"{root}/{model}/textures/{tex or model}"
        for kind in ("diff", "nor_gl", "arm"):
            load(f"{t}_{kind}_1k.jpg", size if kind == "diff" else 512).save(f"{out}/props/{name}_{kind.split('_')[0]}.jpg", quality=88)


main()
