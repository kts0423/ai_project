"""간판 표시 그림(칠한 스텐실, 24칸)과 액자 그림(8칸)을 그린다(개발용). 모두 코드로 그린 자체 제작 그림이다.
실행: python3 tools/art/make_sign_art.py assets/textures/signs
표시 순서(왼쪽 위부터, 가로 6칸): MARKS. 그림 순서(가로 4칸): PICTURES.
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

MARKS = ["home", "storage", "workshop", "food", "medical", "water",
         "power", "farm", "garage", "dock", "bed", "fire",
         "armory", "danger", "no_entry", "animals", "arrow_left", "arrow_right",
         "arrow_up", "mine", "trade", "radio", "star", "fish"]
PICTURES = ["sea_sunset", "mountains", "forest_mist", "lighthouse", "night_field", "still_life", "river", "abstract"]
S = 256
K = 4  # 크게 그려 줄인다


class Pen:
    """0~100 좌표로 그리는 흰 붓."""

    def __init__(self):
        self.im = Image.new("L", (S * K, S * K), 0)
        self.d = ImageDraw.Draw(self.im)
        self.u = S * K / 100.0

    def p(self, pts):
        return [(x * self.u, y * self.u) for x, y in pts]

    def poly(self, pts, on=255):
        self.d.polygon(self.p(pts), fill=on)

    def rect(self, x0, y0, x1, y1, on=255, r=0):
        self.d.rounded_rectangle([x0 * self.u, y0 * self.u, x1 * self.u, y1 * self.u], r * self.u, fill=on)

    def dot(self, x, y, r, on=255, ry=None):
        ry = ry or r
        self.d.ellipse([(x - r) * self.u, (y - ry) * self.u, (x + r) * self.u, (y + ry) * self.u], fill=on)

    def line(self, pts, w, on=255):
        q = self.p(pts)
        self.d.line(q, fill=on, width=int(w * self.u), joint="curve")
        for x, y in (q[0], q[-1]):
            r = w * self.u / 2
            self.d.ellipse([x - r, y - r, x + r, y + r], fill=on)

    def arc(self, x, y, r, a, b, w, on=255):
        self.d.arc([(x - r) * self.u, (y - r) * self.u, (x + r) * self.u, (y + r) * self.u], a, b, fill=on, width=int(w * self.u))


def home(g):
    g.poly([(50, 14), (90, 50), (80, 50), (80, 86), (20, 86), (20, 50), (10, 50)])
    g.rect(42, 58, 58, 86, 0)


def storage(g):
    g.rect(14, 26, 86, 84, r=2)
    g.rect(20, 32, 80, 78, 0)
    g.line([(20, 32), (80, 78)], 6)
    g.line([(80, 32), (20, 78)], 6)


def wrench(g, a):
    c, s = math.cos(a), math.sin(a)

    def t(x, y):
        return 50 + x * c - y * s, 50 + x * s + y * c
    g.poly([t(-5, -26), t(5, -26), t(5, 38), t(-5, 38)])
    g.dot(*t(0, -30), 14)
    g.poly([t(-5, -50), t(5, -50), t(5, -28), t(-5, -28)], 0)


def workshop(g):
    wrench(g, math.pi / 4)
    g.line([(24, 78), (66, 36)], 13, 0)
    g.line([(24, 78), (64, 38)], 8)
    g.poly([(54, 18), (84, 48), (74, 58), (44, 28)])


def food(g):
    for x in (24, 32, 40):
        g.rect(x - 2, 14, x + 2, 40, r=2)
    g.rect(22, 36, 42, 44, r=3)
    g.rect(29, 42, 35, 88, r=3)
    g.poly([(62, 14), (72, 20), (77, 36), (76, 54), (68, 56), (62, 56)])
    g.rect(62, 50, 69, 88, r=3)


def medical(g):
    g.rect(38, 14, 62, 86, r=2)
    g.rect(14, 38, 86, 62, r=2)


def drop(g, x, y, r, on=255):
    g.dot(x, y, r, on)
    g.poly([(x, y - r * 2.3), (x + r * 0.93, y - r * 0.36), (x - r * 0.93, y - r * 0.36)], on)


def water(g):
    drop(g, 50, 62, 25)
    g.arc(50, 62, 16, 90, 170, 5, 0)


def power(g):
    g.poly([(58, 8), (24, 56), (46, 56), (38, 92), (76, 40), (54, 40)])


def farm(g):
    g.line([(50, 88), (50, 40)], 6)
    for y, w in ((36, 22), (56, 28)):
        for s in (-1, 1):
            g.poly([(50, y + 14), (50 + s * w * 0.5, y + 8), (50 + s * w, y - 10), (50 + s * w * 0.4, y - 6)])
    g.poly([(50, 10), (58, 26), (50, 42), (42, 26)])
    g.rect(16, 86, 84, 91, r=2)


def garage(g):
    g.poly([(24, 50), (32, 30), (68, 30), (76, 50)])
    g.poly([(33, 48), (38, 36), (62, 36), (67, 48)], 0)
    g.rect(14, 48, 86, 70, r=5)
    g.rect(20, 66, 32, 80, r=2)
    g.rect(68, 66, 80, 80, r=2)
    g.dot(26, 58, 4.5, 0)
    g.dot(74, 58, 4.5, 0)


def dock(g):
    g.dot(50, 20, 9)
    g.dot(50, 20, 4, 0)
    g.rect(46, 28, 54, 84)
    g.rect(32, 36, 68, 43, r=2)
    g.arc(50, 52, 34, 20, 160, 8)
    for s in (-1, 1):
        g.poly([(50 + s * 41, 52), (50 + s * 36, 72), (50 + s * 22, 60)])


def bed(g):
    g.rect(12, 26, 19, 82, r=2)
    g.rect(12, 58, 88, 70, r=2)
    g.rect(81, 58, 88, 82, r=2)
    g.dot(30, 47, 8)
    g.poly([(42, 55), (42, 42), (74, 42), (86, 55)])


def fire(g):
    g.dot(50, 62, 26)
    g.poly([(24.6, 57), (30, 36), (40, 46), (46, 10), (64, 34), (68, 30), (75.4, 57)])
    drop(g, 50, 72, 11, 0)


def armory(g):
    for s in (-1, 1):  # 엇갈린 화살 두 대
        g.line([(50 - s * 32, 82), (50 + s * 30, 20)], 6)
        g.poly([(50 + s * 38, 12), (50 + s * 34, 32), (50 + s * 19, 17)])
        g.poly([(50 - s * 40, 80), (50 - s * 28, 66), (50 - s * 18, 76), (50 - s * 30, 90)])


def danger(g):
    g.poly([(50, 10), (94, 88), (6, 88)])
    g.poly([(50, 26), (80, 80), (20, 80)], 0)
    g.poly([(45, 40), (55, 40), (53, 62), (47, 62)])
    g.dot(50, 70, 4.5)


def no_entry(g):
    g.dot(50, 50, 40)
    g.dot(50, 50, 31, 0)
    g.line([(28, 28), (72, 72)], 9)


def animals(g):
    g.dot(50, 64, 18, ry=15)
    for x, y in ((25, 46), (41, 30), (59, 30), (75, 46)):
        g.dot(x, y, 8, ry=10)


def arrow(g, a):
    c, s = math.cos(a), math.sin(a)
    g.poly([(50 + x * c - y * s, 50 + x * s + y * c) for x, y in [(40, 0), (6, 34), (6, 14), (-38, 14), (-38, -14), (6, -14), (6, -34)]])


def mine(g):
    g.line([(30, 86), (62, 30)], 8)
    pts = [(20, 34), (34, 20), (54, 15), (76, 24), (90, 46), (72, 35), (54, 30), (36, 31)]
    g.poly(pts)


def trade(g):
    for y, s in ((34, 1), (66, -1)):
        g.rect(20, y - 6, 80, y + 6)
        x = 50 + s * 26
        g.poly([(x + s * 18, y), (x - s * 4, y - 17), (x - s * 4, y + 17)])


def radio(g):
    g.poly([(50, 40), (68, 90), (58, 90), (50, 62), (42, 90), (32, 90)])
    g.dot(50, 34, 7)
    for r in (20, 32):
        g.arc(50, 34, r, -45, 45, 6)
        g.arc(50, 34, r, 135, 225, 6)


def star(g):
    g.poly([(50 + (42 if i % 2 == 0 else 17) * math.sin(i * math.pi / 5), 53 - (42 if i % 2 == 0 else 17) * math.cos(i * math.pi / 5)) for i in range(10)])


def fish(g):
    g.dot(44, 50, 32, ry=17)
    g.poly([(66, 50), (92, 30), (86, 50), (92, 70)])
    g.dot(26, 46, 3.5, 0)
    g.arc(30, 50, 15, -60, 60, 3, 0)


def marks(path, rng):
    sheet = np.zeros((S * 4, S * 6), np.uint8)
    for i, name in enumerate(MARKS):
        g = Pen()
        if name.startswith("arrow"):
            arrow(g, {"left": math.pi, "right": 0.0, "up": -math.pi / 2}[name[6:]])
        else:
            globals()[name](g)
        a = np.asarray(g.im.resize((S, S), Image.LANCZOS), np.float32)
        # 붓 자국과 벗겨진 칠
        n = np.asarray(Image.fromarray((rng.random((S // 4, S // 4)) * 255).astype(np.uint8)).resize((S, S), Image.BICUBIC), np.float32) / 255
        f = np.asarray(Image.fromarray((rng.random((S, S)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255
        a *= np.clip((0.62 * n + 1.6 * (f - 0.5) + 0.12) * 9, 0.0, 1.0) * 0.5 + 0.5
        a[(n < 0.17) & (f < 0.52)] *= 0.25
        a[:3] = a[-3:] = 0
        a[:, :3] = a[:, -3:] = 0
        r, c = divmod(i, 6)
        sheet[r * S:(r + 1) * S, c * S:(c + 1) * S] = np.clip(a, 0, 255)
    white = np.full(sheet.shape + (3,), 255, np.uint8)
    Image.fromarray(np.dstack([white, sheet])).save(path)


# ---------------------------------------------------------------- 액자 그림

PW, PH = 512, 384


def fbm(rng, w, h, base=4, octaves=5, stretch=1.0):
    out = np.zeros((h, w), np.float32)
    amp = 1.0
    for o in range(octaves):
        n = base * 2 ** o
        small = (rng.random((max(2, int(n * stretch)), n + 1)) * 255).astype(np.uint8)
        out += amp * (np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC), np.float32) / 255 - 0.5)
        amp *= 0.55
    return out


def grad(stops):
    ys = np.linspace(0, 1, PH)
    at = [s[0] for s in stops]
    cols = np.array([[int(s[1][i:i + 2], 16) for i in (1, 3, 5)] for s in stops], np.float32)
    g = np.stack([np.interp(ys, at, cols[:, k]) for k in range(3)], 1)
    return np.repeat(g[:, None, :], PW, 1).astype(np.float32)


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


Y, X = np.mgrid[0:PH, 0:PW].astype(np.float32)


def put(a, mask, c, k=1.0):
    m = np.clip(mask, 0, 1)[..., None] * k
    return a * (1 - m) + (rgb(c) if isinstance(c, str) else c) * m


def ridge(rng, y, amp, base=3):
    return y + amp * fbm(rng, PW, 8, base, 6)[0]


def below(line):
    return np.clip(Y - line[None, :], 0, 1)


def glow(x, y, r):
    return np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (r * r))


def sea_sunset(rng):
    a = grad([(0, "#3b4a72"), (0.3, "#b4666a"), (0.52, "#f0a860"), (0.56, "#f6c878"), (1, "#f6c878")])
    a = put(a, np.clip(fbm(rng, PW, PH, 3, 5, 3.0) * 2.2, 0, 1) * (Y < 200), "#6d4a66", 0.7)
    a = put(a, glow(300, 200, 90), "#ffe6a8", 0.8)
    a = put(a, np.hypot(X - 300, Y - 196) < 26, "#fff2c8")
    sea = grad([(0, "#c98a68"), (0.56, "#c98a68"), (0.7, "#5b5a78"), (1, "#232f4a")])
    a = np.where((Y > 214)[..., None], sea, a)
    w = fbm(rng, PW, PH, 6, 5, 9.0)
    a = put(a, (Y > 214) * (w > 0.08) * np.exp(-((X - 300) / (24 + (Y - 214) * 0.55)) ** 2), "#ffdca0", 0.9)
    return put(a, below(ridge(rng, 340, 60) + 0.0004 * (np.arange(PW) - 80) ** 2), "#1c2028")


def mountains(rng):
    a = grad([(0, "#5f8db4"), (0.6, "#cfe0e4"), (1, "#cfe0e4")])
    a = put(a, np.clip(fbm(rng, PW, PH, 3, 5, 2.0) * 2, 0, 1) * (Y < 180), "#f4f6f4", 0.8)
    for y, amp, c, snow in ((170, 260, "#7a90a6", True), (225, 170, "#56707c", False), (285, 90, "#3e5a48", False)):
        l = ridge(rng, y, amp, 4)
        m = below(l)
        a = put(a, m, c)
        light = fbm(rng, PW, PH, 9, 5, 0.8)
        a = put(a, m * (light > 0.05), "#ffffff" if snow else "#8fa07a", 0.28)
        if snow:
            a = put(a, m * np.clip((l[None, :] + 46 + light * 70 - Y) / 6, 0, 1), "#f2f6f8", 0.95)
    return a


def conifer(a, x, base, h, c):
    for i in range(7):
        t = i / 7
        w = h * 0.24 * (0.25 + t)
        y0 = base - h + h * t * 0.92
        m = np.clip((w * (Y - y0) / (h * 0.24) - np.abs(X - x)) / 1.5, 0, 1) * (Y > y0) * (Y < y0 + h * 0.24)
        a = put(a, m, c)
    return a


def forest_mist(rng):
    a = grad([(0, "#c3ccc4"), (0.7, "#dfe2d6"), (1, "#8a957c")])
    for layer, (y, h, c, n) in enumerate(((230, 110, "#a6b4aa", 16), (290, 160, "#71877a", 12), (365, 250, "#33483e", 7))):
        for x in np.sort(rng.uniform(-20, PW + 20, n)):
            a = conifer(a, x, y + rng.uniform(-8, 8), h * rng.uniform(0.75, 1.15), c)
        a = put(a, np.clip((Y - y + 30) / 60, 0, 1), "#d9ddd0", 0.75 - layer * 0.25)
    return a


def lighthouse(rng):
    a = grad([(0, "#2f4560"), (0.5, "#8fa6ac"), (0.62, "#d6cdb0"), (1, "#d6cdb0")])
    a = put(a, np.clip(fbm(rng, PW, PH, 3, 5, 2.5) * 2.4, 0, 1) * (Y < 230), "#3c4c5e", 0.7)
    a = np.where((Y > 240)[..., None], grad([(0, "#5d7f88"), (0.62, "#5d7f88"), (1, "#1f3a48")]), a)
    a = put(a, (Y > 240) * (fbm(rng, PW, PH, 7, 5, 8.0) > 0.22), "#dfe8e4", 0.7)
    a = put(a, below(ridge(rng, 255, 50) + np.abs(np.arange(PW) - 370) * 0.62 - 20), "#3a3a36")
    w = 15 + (Y - 90) * 0.075
    t = (np.abs(X - 370) < w) * (Y > 96) * (Y < 248)
    a = put(a, t, "#ece6d6")
    a = put(a, t * (((Y - 96) // 30) % 2 == 1), "#a8483a")
    a = put(a, t * (X > 370 + w * 0.2), "#2a2c34", 0.3)
    a = put(a, (np.abs(X - 370) < 21) * (np.abs(Y - 94) < 3) + (np.abs(X - 370) < 12) * (Y > 88 - np.clip(12 - np.abs(X - 370), 0, 12)) * (Y < 74) * (Y > 60), "#2c2f34")
    a = put(a, (np.abs(X - 370) < 10) * (Y > 74) * (Y < 91), "#ffe9a6")
    beam = (X < 366) * (np.abs(Y - 82 + (366 - X) * 0.06) < 3 + (366 - X) * 0.085)
    return put(a, beam * np.exp(-(366 - X) / 240), "#ffeeb8", 0.55)


def night_field(rng):
    a = grad([(0, "#0d1530"), (0.6, "#2c4468"), (0.74, "#587088"), (1, "#587088")])
    for _ in range(150):
        a = put(a, np.hypot(X - rng.uniform(0, PW), Y - rng.uniform(0, 230)) < rng.uniform(0.6, 1.5), "#e8ecf4", rng.uniform(0.4, 1))
    a = put(a, glow(130, 90, 70), "#a9bcd6", 0.45)
    a = put(a, np.hypot(X - 130, Y - 90) < 27, "#f2eed8")
    a = put(a, (np.hypot(X - 122, Y - 84) < 6) + (np.hypot(X - 140, Y - 98) < 4), "#d3cfba", 0.8)
    a = put(a, below(ridge(rng, 262, 40)), "#1d2f3c")
    f = below(ridge(rng, 292, 20))
    a = put(a, f, "#2f4034")
    a = put(a, f * (fbm(rng, PW, PH, 40, 3, 0.3) > 0.14), "#5e6f4a", 0.6)
    a = put(a, (np.abs(X - 380) < 34) * (Y > 262) * (Y < 302) + (Y > 236 + np.abs(X - 380) * 0.62) * (Y < 264) * (np.abs(X - 380) < 42), "#14191e")
    a = put(a, (np.abs(X - 372) < 8) * (np.abs(Y - 280) < 8), "#ffc860")
    return put(a, glow(372, 280, 34), "#ffb040", 0.35)


def still_life(rng):
    a = grad([(0, "#4c4036"), (0.62, "#6d5a48"), (0.64, "#93683e"), (1, "#5a3a22")])
    a = put(a, glow(170, 130, 230), "#c0a27a", 0.45)

    def ball(a, x, y, r, c, ry=None):
        ry = ry or r
        d = np.hypot((X - x) / r, (Y - y) / ry)
        a = put(a, np.exp(-(((X - x - r * 0.4) / (r * 1.3)) ** 2 + ((Y - y - ry * 0.95) / (ry * 0.22)) ** 2)), "#24160e", 0.7)
        m = np.clip((1 - d) * r / 1.5, 0, 1)
        sh = np.clip(1.15 - 0.95 * np.hypot((X - x + r * 0.35) / r, (Y - y + ry * 0.4) / ry), 0.25, 1.1)
        a = a * (1 - m[..., None]) + (rgb(c)[None, None] * sh[..., None]) * m[..., None]
        return put(a, glow(x - r * 0.35, y - ry * 0.4, r * 0.18) * m, "#fff4dc", 0.6)
    a = ball(a, 330, 215, 62, "#7c9a94", 78)
    a = put(a, (np.abs(X - 330) < 24) * (Y > 108) * (Y < 148), "#6b8882")
    a = put(a, (np.hypot((X - 330) / 32, (Y - 108) / 8) < 1), "#3a4a48")
    for x, y, r, c in ((180, 262, 42, "#c8563a"), (245, 285, 36, "#d49a3c"), (122, 292, 33, "#9aa648")):
        a = ball(a, x, y, r, c)
        a = put(a, (np.abs(X - x - (y - r - Y) * 0.25) < 2) * (Y > y - r - 13) * (Y < y - r * 0.8), "#3a2a1a")
    return a


def river(rng):
    a = grad([(0, "#8fb4c4"), (0.42, "#e6e2c6"), (1, "#7e8c4a")])
    a = put(a, below(ridge(rng, 140, 90)), "#8ba39a")
    a = put(a, below(ridge(rng, 175, 40)), "#73874e")
    t = np.clip((Y - 176) / (PH - 176), 0, 1)
    c = 260 + 120 * np.sin(t * 5.2 + 0.4) * (0.25 + t)
    m = (np.abs(X - c) < 5 + t * 95) * (Y > 178)
    a = put(a, m, "#6e9aa8")
    a = put(a, m * (fbm(rng, PW, PH, 6, 5, 6.0) > 0.12), "#dcebe6", 0.6)
    spots = sorted((rng.uniform(192, 330), rng.uniform(0, PW)) for _ in range(30))  # 먼 나무부터
    for y, x in spots:
        k = (y - 176) / 208
        if abs(x - (260 + 120 * math.sin(k * 5.2 + 0.4) * (0.25 + k))) < 22 + k * 125:
            continue
        r = 9 + 30 * k
        c = ["#b8743a", "#b09a3c", "#56733a", "#4c6a3a"][rng.integers(4)]
        a = put(a, (np.abs(X - x) < r * 0.1) * (Y > y - r) * (Y < y + r * 0.35), "#4a3a28")
        for dx, dy, q in ((0, -1.3, 0.9), (-0.55, -0.85, 0.7), (0.55, -0.9, 0.7)):
            a = put(a, np.hypot(X - x - dx * r, Y - y - dy * r) < q * r, c)
            a = put(a, np.hypot(X - x - (dx - 0.2) * r, Y - y - (dy - 0.22) * r) < q * r * 0.5, "#e8d58a", 0.35)
    return a


def abstract(rng):
    a = grad([(0, "#e4dac2"), (1, "#d6c8aa")])
    a = put(a, np.hypot(X - 190, Y - 170) < 104, "#c25a3a", 0.92)
    a = put(a, (np.abs((X - 330) * 0.94 + (Y - 210) * 0.34) < 74) * (np.abs((Y - 210) * 0.94 - (X - 330) * 0.34) < 96), "#2f5b6a", 0.88)
    a = put(a, np.abs(np.hypot(X - 280, Y - 230) - 78) < 11, "#e0b040", 0.95)
    for i in range(5):
        a = put(a, (np.abs(Y - 60 - i * 13) < 2.5) * (X > 330) * (X < 470), "#2a2a2a")
    return put(a, np.abs(Y - 330 + X * 0.12) < 3, "#2a2a2a")


def canvas(a, rng):
    """붓 자국, 천 결, 바랜 색."""
    n = fbm(rng, PW, PH, 24, 4, 0.4)
    a = a * (1 + 0.1 * n[..., None]) + rng.normal(0, 3.0, a.shape)
    a *= (1 + 0.025 * np.sin(X * 1.57) * np.sin(Y * 1.57))[..., None]
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.ModeFilter(5)).filter(ImageFilter.GaussianBlur(0.5))
    b = np.asarray(im, np.float32)
    b = b * 0.9 + rgb("#8a7a5c") * 0.1
    edge = np.minimum(np.minimum(X, PW - 1 - X), np.minimum(Y, PH - 1 - Y))
    return b * (0.78 + 0.22 * np.clip(edge / 14, 0, 1))[..., None]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    marks(os.path.join(out, "marks.png"), np.random.default_rng(81))
    sheet = np.zeros((PH * 2, PW * 4, 3), np.uint8)
    for i, name in enumerate(PICTURES):
        rng = np.random.default_rng(8100 + i)
        r, c = divmod(i, 4)
        sheet[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW] = np.clip(canvas(globals()[name](rng), rng), 0, 255)
    Image.fromarray(sheet).save(os.path.join(out, "pictures.jpg"), quality=88)


if __name__ == "__main__":
    main()
