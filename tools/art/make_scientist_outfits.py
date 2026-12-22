"""무장 과학자 옷 텍스처 생성(개발용). Quaternius 사람 모델(Matt)의 Zombie_Atlas(CC0)에서 색칸을 방호복 색으로 바꾼 사본을 만든다.
실행: python3 -I tools/art/make_scientist_outfits.py  (저장소 루트에서)
결과: assets/models/quaternius_survivors/outfits/*.png  (data/scientists.json types.*.outfit 에서 사용)
"""
import os
import sys

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "assets/models/quaternius_survivors/Characters_Matt_Zombie_Atlas.png")
OUT = os.path.join(ROOT, "assets/models/quaternius_survivors/outfits")

# 원래 색칸: 살(얼굴·팔), 윗옷 어두운 천, 겉옷, 머리카락, 바지, 주머니, 밝은 천, 눈, 수염, 단추
SKIN, DARK, COAT, HAIR, PANTS, POCKET, TRIM, EYES, BEARD = (
    (124, 78, 38), (42, 41, 39), (175, 108, 28), (49, 37, 21), (78, 105, 75), (70, 100, 105), (175, 141, 104), (20, 20, 20), (95, 49, 30))


def suit(main, shade, glove, trim):
    return {SKIN: main, DARK: glove, COAT: main, HAIR: shade, PANTS: shade, POCKET: trim, TRIM: trim, BEARD: shade}


OUTFITS = {
    "guard": suit((196, 201, 192), (150, 158, 152), (44, 48, 50), (206, 122, 38)),  # 흰 방호복, 주황 띠
    "heavy": suit((66, 76, 84), (50, 58, 64), (28, 30, 33), (150, 120, 44)),  # 짙은 청회색 전투복
    "marksman": suit((112, 116, 92), (86, 92, 72), (40, 42, 36), (70, 74, 60)),  # 흙빛 위장색
    "warden": suit((74, 98, 122), (52, 60, 70), (36, 34, 32), (196, 160, 62)),  # 안전 거점 경비: 푸른 작업복, 노란 띠
}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, table in OUTFITS.items():
        img = Image.open(SRC).convert("RGB")
        px = img.load()
        n = 0
        for y in range(img.size[1]):
            for x in range(img.size[0]):
                if px[x, y] in table:
                    px[x, y] = table[px[x, y]]
                    n += 1
        img.save(os.path.join(OUT, name + ".png"), optimize=True)
        print(name, "changed px", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
