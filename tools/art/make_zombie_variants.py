"""좀비 피부색 변형 텍스처 생성(개발용). Quaternius 좀비 모델의 Zombie_Atlas(CC0)에서 피부 칸만 다른 색으로 바꾼 사본을 만든다.
실행: python3 -I tools/art/make_zombie_variants.py  (저장소 루트에서)
결과: assets/models/quaternius_zombies/variants/*.png  (data/models.json zombie.types.*.texture 에서 사용)
"""
import colorsys
import os
import sys

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(ROOT, "assets/models/quaternius_zombies")
OUT = os.path.join(ROOT, "assets/models/quaternius_zombies/variants")

# 이름(앞부분 = 모델): (목표 색상 hue 0~1, 채도 배율, 명도 배율). 모델의 피부색(SKIN) 픽셀만 바꾼다.
VARIANTS = {
    "basic_runner": (0.02, 0.85, 0.95),   # 벗겨진 붉은 살
    "basic_screamer": (0.58, 0.30, 1.30),  # 창백한 푸른 회색
    "basic_spitter": (0.80, 0.55, 0.95),  # 멍든 보라
    "basic_stalker": (0.64, 0.50, 0.50),  # 밤색에 가까운 어두운 청회색
    "basic_worker": (0.13, 0.42, 0.98),  # 누렇게 뜬 살(작업복은 CLOTHES)
    "basic_soldier": (0.16, 0.34, 1.05),  # 잿빛 도는 살(군복은 CLOTHES)
    "basic_researcher": (0.55, 0.22, 1.05),  # 핏기 없는 푸른 살(가운은 CLOTHES)
    "arm_subject": (0.93, 0.45, 0.85),  # 실핏줄이 비치는 분홍빛 회색
    "arm_armored": (0.24, 0.35, 0.72),  # 칙칙한 회녹색
    "arm_tyrant": (0.00, 0.72, 0.62),  # 검붉은 살
}
# 옷까지 바꾸는 변형: 원래 색 → 새 색(정확히 같은 픽셀만)
CLOTHES = {
    "basic_worker": {
        (151, 151, 112): (74, 92, 118),  # 윗옷 → 파란 작업복
        (63, 83, 99): (52, 64, 84),  # 바지
        (102, 69, 49): (58, 44, 30),  # 허리띠
        (151, 72, 112): (96, 40, 38),  # 드러난 속
    },
    "basic_researcher": {
        (151, 151, 112): (206, 210, 202),  # 윗옷 → 흰 가운
        (63, 83, 99): (70, 76, 84),  # 바지
        (102, 69, 49): (44, 40, 38),  # 허리띠
        (151, 72, 112): (112, 44, 42),  # 드러난 속
    },
    "basic_soldier": {
        (151, 151, 112): (82, 88, 58),  # 윗옷 → 올리브 군복
        (63, 83, 99): (64, 68, 46),  # 바지
        (102, 69, 49): (46, 42, 32),  # 허리띠
        (151, 72, 112): (96, 40, 38),  # 드러난 속
    },
}
# 모델별 원래 피부색 범위: (hue 최소, hue 최대, 채도 최소)
SKIN = {"basic": (0.17, 0.45, 0.15), "arm": (0.10, 0.125, 0.75)}


def recolor(img, skin, hue, sat_mul, val_mul, clothes):
    px = img.load()
    w, h = img.size
    changed = 0
    for y in range(h):
        for x in range(w):
            p = px[x, y]
            if tuple(p[:3]) in clothes:
                px[x, y] = clothes[tuple(p[:3])]
                changed += 1
                continue
            r, g, b = p[0] / 255.0, p[1] / 255.0, p[2] / 255.0
            hh, s, v = colorsys.rgb_to_hsv(r, g, b)
            if skin[0] <= hh <= skin[1] and s >= skin[2]:
                nr, ng, nb = colorsys.hsv_to_rgb(hue, min(1.0, s * sat_mul), min(1.0, v * val_mul))
                q = (round(nr * 255), round(ng * 255), round(nb * 255))
                px[x, y] = q + tuple(p[3:])
                changed += 1
    return changed


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, (hue, sm, vm) in VARIANTS.items():
        model = name.split("_")[0]
        img = Image.open(os.path.join(SRC_DIR, "Zombie_%s_Zombie_Atlas.png" % model.capitalize())).convert("RGB")
        n = recolor(img, SKIN[model], hue, sm, vm, CLOTHES.get(name, {}))
        path = os.path.join(OUT, name + ".png")
        img.save(path, optimize=True)
        print(name, "changed px", n, "->", os.path.relpath(path, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
