#!/usr/bin/env python3
"""게임 아이콘을 직접 그린다(외부 에셋 없음, 자체 제작물). 결과: assets/icon/icon.png(512), icon.ico(16~256).
밤하늘·달·땅 위로 뻗은 좀비 손. 같은 입력이면 같은 그림(난수 없음).
실행: python3 tools/gen_icon.py
"""
import math
import os
from PIL import Image, ImageDraw, ImageFilter

S = 1024  # 그릴 크기(나중에 줄임)
OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "icon")


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))


def capsule(d, p0, p1, w, fill):
    d.line([p0, p1], fill=fill, width=w)
    r = w / 2
    for p in (p0, p1):
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=fill)


def finger(d, base, angle_deg, lengths, w, fill):
    """마디 두세 개로 굽은 손가락. 각 마디는 조금씩 안쪽으로 꺾인다."""
    x, y = base
    a = math.radians(angle_deg)
    for i, L in enumerate(lengths):
        nx, ny = x + math.sin(a) * L, y - math.cos(a) * L
        capsule(d, (x, y), (nx, ny), int(w * (1.0 - 0.12 * i)), fill)
        x, y = nx, ny
        a += math.radians(14 if angle_deg < 0 else -14) * 0.6


def draw_hand(d, ox, oy, scale, fill):
    k = scale
    # 팔뚝(땅에서 올라옴)
    capsule(d, (ox, oy + 330 * k), (ox + 10 * k, oy + 40 * k), int(150 * k), fill)
    # 손바닥
    d.polygon([(ox - 95 * k, oy + 40 * k), (ox + 105 * k, oy + 30 * k), (ox + 120 * k, oy - 120 * k),
               (ox - 110 * k, oy - 110 * k)], fill=fill)
    capsule(d, (ox - 80 * k, oy - 60 * k), (ox + 90 * k, oy - 70 * k), int(120 * k), fill)
    # 손가락 네 개 + 엄지
    w = int(52 * k)
    finger(d, (ox - 85 * k, oy - 120 * k), -22, [95 * k, 80 * k, 60 * k], w, fill)
    finger(d, (ox - 28 * k, oy - 135 * k), -6, [120 * k, 95 * k, 70 * k], w, fill)
    finger(d, (ox + 30 * k, oy - 135 * k), 8, [112 * k, 90 * k, 66 * k], w, fill)
    finger(d, (ox + 85 * k, oy - 118 * k), 24, [88 * k, 72 * k, 55 * k], int(w * 0.92), fill)
    finger(d, (ox - 105 * k, oy - 20 * k), -62, [85 * k, 70 * k], int(w * 1.05), fill)


def main():
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    # 둥근 사각형 바탕: 위는 푸른 밤, 아래는 짙은 안개색
    bg = Image.new("RGBA", (S, S))
    bd = ImageDraw.Draw(bg)
    top, bottom = (16, 28, 36, 255), (44, 56, 46, 255)
    for y in range(S):
        bd.line([(0, y), (S, y)], fill=lerp(top, bottom, y / S))
    # 달과 달무리
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([520, 90, 940, 510], fill=(220, 210, 160, 90))
    glow = glow.filter(ImageFilter.GaussianBlur(60))
    bg = Image.alpha_composite(bg, glow)
    bd = ImageDraw.Draw(bg)
    bd.ellipse([600, 170, 860, 430], fill=(226, 218, 178, 255))
    bd.ellipse([690, 240, 740, 290], fill=(205, 196, 156, 255))
    bd.ellipse([770, 320, 805, 355], fill=(208, 199, 160, 255))
    # 손: 모양 하나(mask)로 테두리(넓힌 모양)·본체·오른쪽 아래 그늘을 만든다
    m = Image.new("L", (S, S), 0)
    draw_hand(ImageDraw.Draw(m), 470, 560, 1.15, 255)
    outline = m.filter(ImageFilter.MaxFilter(21))
    bg.paste((24, 32, 22, 255), (0, 0), outline)
    bg.paste((104, 132, 74, 255), (0, 0), m)
    lit = Image.new("L", (S, S), 0)
    lit.paste(m, (-14, -14))  # 왼쪽 위로 민 모양과 겹치지 않는 곳 = 그늘
    from PIL import ImageChops
    shadow = ImageChops.subtract(m, lit)
    bg.paste((72, 94, 52, 255), (0, 0), shadow)
    # 땅(손목을 덮는 흙더미와 풀)
    bd = ImageDraw.Draw(bg)
    bd.polygon([(0, 830), (180, 790), (330, 805), (470, 770), (640, 800), (820, 780), (1024, 815), (1024, 1024), (0, 1024)],
               fill=(14, 18, 14, 255))
    for i, x in enumerate(range(20, 1024, 46)):
        h = 30 + (i * 37) % 45
        bd.polygon([(x, 830), (x + 12, 830 - h), (x + 24, 830)], fill=(20, 27, 19, 255))
    # 둥근 사각형으로 자르기
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=180, fill=255)
    img.paste(bg, (0, 0), mask)
    os.makedirs(OUT, exist_ok=True)
    big = img.resize((512, 512), Image.LANCZOS)
    big.save(os.path.join(OUT, "icon.png"))
    sizes = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    img.resize((256, 256), Image.LANCZOS).save(os.path.join(OUT, "icon.ico"), sizes=sizes)
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
