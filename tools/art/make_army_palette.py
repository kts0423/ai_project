"""군용 색 팔레트 생성(개발용). Quaternius 마을 팔레트(CC0, 색을 가라앉힌 zombie_atlas_muted.png)의 차체 색을 올리브색으로 바꾼다.
실행: python3 -I tools/art/make_army_palette.py  (저장소 루트에서)
결과: assets/models/quaternius_army/Textures/atlas_army.png
"""
import colorsys
import os

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "assets/models/quaternius_town/Textures/zombie_atlas_muted.png")
OUT = os.path.join(ROOT, "assets/models/quaternius_army/Textures/atlas_army.png")
OLIVE_HUE = 0.205
OLIVE_SAT = 0.36


def olive(rgb):
    h, s, v = colorsys.rgb_to_hsv(*[c / 255.0 for c in rgb])
    if s < 0.09:
        return rgb  # 타이어·쇠·유리 같은 무채색은 그대로
    if s > 0.5 and h < 0.09:
        return tuple(round(c * 255) for c in colorsys.hsv_to_rgb(0.12, 0.34, v * 0.95))  # 갈색 → 흙색
    return tuple(round(c * 255) for c in colorsys.hsv_to_rgb(OLIVE_HUE, OLIVE_SAT, max(v * 0.86, 0.3)))


def main():
    img = Image.open(SRC).convert("RGB")
    table = {}
    data = list(img.getdata())
    for c in set(data):
        table[c] = olive(c)
    img.putdata([table[c] for c in data])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    img.save(OUT, optimize=True)
    print(os.path.relpath(OUT, ROOT), img.size)


if __name__ == "__main__":
    main()
