#!/usr/bin/env python3
"""기지 식구의 맡은 일·명령 그림(흰색, 96×96, 투명 바탕)을 직접 그린다(외부 에셋 없음, 난수 없음).
원형 메뉴와 창에서 색을 곱해 쓴다. 실행: python3 tools/art/make_crew_icons.py  →  assets/prep/icons/crew/*.png
"""
import math
import os

from PIL import Image, ImageDraw

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "prep", "icons", "crew")
K = 8  # 96칸 그림을 여덟 배로 그려 줄인다


class Pen:
    def __init__(self):
        self.im = Image.new("L", (96 * K, 96 * K), 0)
        self.d = ImageDraw.Draw(self.im)

    def line(self, pts, w=7, v=255):
        p = [(x * K, y * K) for x, y in pts]
        self.d.line(p, fill=v, width=int(w * K), joint="curve")
        for x, y in (p[0], p[-1]):
            r = w * K / 2
            self.d.ellipse([x - r, y - r, x + r, y + r], fill=v)

    def poly(self, pts, v=255):
        self.d.polygon([(x * K, y * K) for x, y in pts], fill=v)

    def dot(self, x, y, r, v=255):
        self.d.ellipse([(x - r) * K, (y - r) * K, (x + r) * K, (y + r) * K], fill=v)

    def ring(self, x, y, r, w=6, v=255):
        self.d.ellipse([(x - r) * K, (y - r) * K, (x + r) * K, (y + r) * K], outline=v, width=int(w * K))

    def person(self, x, y, s=1.0):
        """서 있는 사람(머리와 어깨). y = 어깨 아래 끝."""
        self.dot(x, y - 31 * s, 9.5 * s)
        self.d.rounded_rectangle([(x - 14 * s) * K, (y - 19 * s) * K, (x + 14 * s) * K, (y + 6 * s) * K], radius=int(11 * s * K), fill=255)
        self.d.rectangle([(x - 14 * s) * K, (y - 6 * s) * K, (x + 14 * s) * K, y * K], fill=255)
        self.d.rectangle([(x - 14 * s) * K, y * K, (x + 14 * s) * K, (y + 7 * s) * K], fill=0)

    def save(self, name):
        a = self.im.resize((96, 96), Image.LANCZOS)
        white = Image.new("L", (96, 96), 255)
        Image.merge("RGBA", (white, white, white, a)).save(os.path.join(OUT, name + ".png"))


def bezier(a, b, c, n=24):
    return [((1 - t) ** 2 * a[0] + 2 * t * (1 - t) * b[0] + t * t * c[0], (1 - t) ** 2 * a[1] + 2 * t * (1 - t) * b[1] + t * t * c[1]) for t in (i / n for i in range(n + 1))]


def leaf(p, a, b, bulge):
    """a에서 b로 뻗은 잎."""
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy)
    ox, oy = -dy / n * bulge, dx / n * bulge
    p.poly(bezier(a, (mx + ox, my + oy), b) + bezier(b, (mx - ox, my - oy), a))


def head(p, tip, ang, size=15):
    """화살촉."""
    a = math.radians(ang)
    pts = [(size, 0), (-size * 0.55, size * 0.8), (-size * 0.55, -size * 0.8)]
    p.poly([(tip[0] + x * math.cos(a) - y * math.sin(a), tip[1] + x * math.sin(a) + y * math.cos(a)) for x, y in pts])


def role_home(p):
    p.line([(10, 47), (48, 14), (86, 47)], 8)
    p.poly([(21, 46), (48, 23), (75, 46), (75, 84), (21, 84)])
    p.line([(60, 38), (45, 62)], 5, 0)
    p.poly([(48, 57), (40, 53), (28, 72), (44, 80)], 0)


def role_farm(p):
    p.line(bezier((48, 74), (47, 56), (48, 40)), 6)
    leaf(p, (48, 47), (16, 22), 20)
    leaf(p, (48, 40), (80, 12), 21)
    p.poly(bezier((10, 86), (48, 58), (86, 86)))


def role_escort(p):
    p.poly([(48, 8), (82, 20), (82, 46), (75, 66), (48, 88), (21, 66), (14, 46), (14, 20)])
    p.ring(48, 45, 17, 5, 0)
    for a in (0, 90, 180, 270):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        p.line([(48 + 12 * c, 45 + 12 * s), (48 + 24 * c, 45 + 24 * s)], 5, 0)


def order_follow(p):
    p.person(26, 80, 1.12)
    p.line([(50, 52), (70, 52)], 8)
    head(p, (77, 52), 0)


def order_stay(p):
    p.person(48, 66, 1.2)
    p.line([(20, 84), (76, 84)], 7)


def order_free(p):
    p.ring(48, 48, 27, 7)
    for a in (0, 90, 180, 270):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        p.line([(48 + 18 * c, 48 + 18 * s), (48 + 38 * c, 48 + 38 * s)], 6)
    p.dot(48, 48, 5)


def order_quiet(p):
    order_free(p)
    p.line([(16, 80), (80, 16)], 17, 0)
    p.line([(16, 80), (80, 16)], 7)


def order_home(p):
    p.line([(40, 45), (64, 24), (88, 45)], 7)
    p.poly([(47, 45), (64, 30), (81, 45), (81, 74), (47, 74)])
    p.poly([(58, 74), (58, 56), (70, 56), (70, 74)], 0)
    p.line([(8, 60), (26, 60)], 8)
    head(p, (32, 60), 0, 13)


def order_bag(p):
    p.d.rounded_rectangle([20 * K, 30 * K, 76 * K, 86 * K], radius=13 * K, fill=255)
    p.d.arc([33 * K, 9 * K, 63 * K, 45 * K], 180, 360, fill=255, width=7 * K)
    p.line([(20, 51), (76, 51)], 4, 0)
    p.d.rounded_rectangle([34 * K, 60 * K, 62 * K, 77 * K], radius=4 * K, outline=0, width=4 * K)
    p.d.rounded_rectangle([43 * K, 46 * K, 53 * K, 57 * K], radius=2 * K, fill=0)


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in (role_home, role_farm, role_escort, order_follow, order_stay, order_free, order_quiet, order_home, order_bag):
        p = Pen()
        f(p)
        p.save(f.__name__)


if __name__ == "__main__":
    main()
