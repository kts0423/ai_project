"""좀비 피부색 변형 텍스처 생성(개발용). Quaternius Zombie_Atlas(CC0)에서 초록 피부 칸만 다른 색으로 바꾼 사본을 만든다.
실행: python3 -I tools/art/make_zombie_variants.py  (저장소 루트에서)
결과: assets/models/quaternius_zombies/variants/*.png  (data/models.json zombie.types.*.texture 에서 사용)
"""
import colorsys
import os
import sys

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "assets/models/quaternius_zombies/Zombie_Basic_Zombie_Atlas.png")
OUT = os.path.join(ROOT, "assets/models/quaternius_zombies/variants")

# 이름: (목표 색상 hue 0~1, 채도 배율, 명도 배율). 초록(hue 0.17~0.45, 채도 0.15 이상) 픽셀만 바꾼다.
VARIANTS = {
    "basic_runner": (0.02, 0.85, 0.95),   # 벗겨진 붉은 살
    "basic_screamer": (0.58, 0.30, 1.30),  # 창백한 푸른 회색
}


def recolor(img, hue, sat_mul, val_mul):
    px = img.load()
    w, h = img.size
    changed = 0
    for y in range(h):
        for x in range(w):
            p = px[x, y]
            r, g, b = p[0] / 255.0, p[1] / 255.0, p[2] / 255.0
            hh, s, v = colorsys.rgb_to_hsv(r, g, b)
            if 0.17 <= hh <= 0.45 and s >= 0.15:
                nr, ng, nb = colorsys.hsv_to_rgb(hue, min(1.0, s * sat_mul), min(1.0, v * val_mul))
                q = (round(nr * 255), round(ng * 255), round(nb * 255))
                px[x, y] = q + tuple(p[3:])
                changed += 1
    return changed


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, (hue, sm, vm) in VARIANTS.items():
        img = Image.open(SRC).convert("RGB")
        n = recolor(img, hue, sm, vm)
        path = os.path.join(OUT, name + ".png")
        img.save(path, optimize=True)
        print(name, "changed px", n, "->", os.path.relpath(path, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
