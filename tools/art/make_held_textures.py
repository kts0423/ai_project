"""손에 드는 물건의 사진 재질을 크기만 줄여 가져온다(개발용). 원본: Poly Haven(CC0) 모델·재질 폴더.
실행: python3 -I tools/art/make_held_textures.py <원본 폴더> assets/textures/held
"""
import glob
import os
import sys

from PIL import Image

MODELS = {  # 저장 이름: 원본 모델
    "rifle": "bolt_action_rifle_7_62", "pistol": "service_pistol", "axe_a": "wooden_axe", "axe_b": "wooden_axe_02",
    "pickaxe": "picke_dirty_01", "bat": "baseball_bat", "machete": "machete", "hammer": "cross_pein_hammer",
}
SURFACES = {"steel": "metal_plate_02", "rust": "rusty_metal_04", "raw_wood": "rough_wood", "stock_wood": "wood_table_worn"}


def save(src, dst, size):
    Image.open(src).convert("RGB").resize((size, size), Image.LANCZOS).save(dst, quality=90)


def main():
    root, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    for name, src in MODELS.items():
        for kind, size in (("diff", 1024), ("nor_gl", 1024), ("arm", 512)):
            save(f"{root}/{src}/textures/{src}_{kind}_1k.jpg", f"{out}/{name}_{kind.split('_')[0]}.jpg", size)
    for kind, size in (("diff", 1024), ("nor_gl", 512), ("arm", 512)):  # 소총 조준경·위장망
        for f in glob.glob(f"{root}/bolt_action_rifle_7_62/textures/*accesories_{kind}_1k.jpg"):
            save(f, f"{out}/scope_{kind.split('_')[0]}.jpg", size)
    for name, src in SURFACES.items():
        for kind in ("diff", "nor_gl"):
            save(f"{root}/{src}/{src}_{kind}_1k.jpg", f"{out}/{name}_{kind.split('_')[0]}.jpg", 512)


main()
