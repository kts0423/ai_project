"""벡터 그래픽 생성기 (SVG). 영웅 8종(대기/공격), 몬스터 3종, 보스 2종, UI 아이콘.
Godot이 SVG를 가져오면서 해상도에 맞게 매끄럽게(안티앨리어싱) 그린다.
사용: python3 make_vector_art.py <출력폴더>
"""
import sys, os, math

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(OUT, exist_ok=True)

INK = "#1d1530"
SW = 4.5  # 외곽선 두께


class Svg:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.defs = []
        self.body = []
        self.gid = 0

    def lin(self, c1, c2, x1=0, y1=0, x2=0, y2=1, stops=None):
        self.gid += 1
        gid = "g%d" % self.gid
        st = stops or [(0, c1), (1, c2)]
        s = "".join('<stop offset="%g" stop-color="%s"/>' % (o, c) for o, c in st)
        self.defs.append('<linearGradient id="%s" x1="%g" y1="%g" x2="%g" y2="%g">%s</linearGradient>' % (gid, x1, y1, x2, y2, s))
        return "url(#%s)" % gid

    def rad(self, c1, c2, cx=0.35, cy=0.3, r=0.8, stops=None):
        self.gid += 1
        gid = "g%d" % self.gid
        st = stops or [(0, c1), (1, c2)]
        s = "".join('<stop offset="%g" stop-color="%s" stop-opacity="%s"/>' % (o, c[0], c[1]) if isinstance(c, tuple)
                    else '<stop offset="%g" stop-color="%s"/>' % (o, c) for o, c in st)
        self.defs.append('<radialGradient id="%s" cx="%g" cy="%g" r="%g">%s</radialGradient>' % (gid, cx, cy, r, s))
        return "url(#%s)" % gid

    def add(self, el):
        self.body.append(el)

    def open(self, transform):
        self.body.append('<g transform="%s">' % transform)

    def close(self):
        self.body.append('</g>')

    def save(self, name):
        txt = '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d"><defs>%s</defs>%s</svg>' % (
            self.w, self.h, self.w, self.h, "".join(self.defs), "".join(self.body))
        with open(os.path.join(OUT, name + ".svg"), "w") as f:
            f.write(txt)


def st(fill, stroke=True, w=SW, extra=""):
    s = 'fill="%s"' % fill
    if stroke:
        s += ' stroke="%s" stroke-width="%g" stroke-linejoin="round" stroke-linecap="round"' % (INK, w)
    return s + (" " + extra if extra else "")


def path(svg, d, fill, stroke=True, w=SW, extra=""):
    svg.add('<path d="%s" %s/>' % (d, st(fill, stroke, w, extra)))


def circle(svg, cx, cy, r, fill, stroke=True, w=SW, extra=""):
    svg.add('<circle cx="%g" cy="%g" r="%g" %s/>' % (cx, cy, r, st(fill, stroke, w, extra)))


def ellipse(svg, cx, cy, rx, ry, fill, stroke=True, w=SW, extra=""):
    svg.add('<ellipse cx="%g" cy="%g" rx="%g" ry="%g" %s/>' % (cx, cy, rx, ry, st(fill, stroke, w, extra)))


def rect(svg, x, y, w_, h_, rx, fill, stroke=True, w=SW, extra=""):
    svg.add('<rect x="%g" y="%g" width="%g" height="%g" rx="%g" %s/>' % (x, y, w_, h_, rx, st(fill, stroke, w, extra)))


def shade(hexc, f):
    h = hexc.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    if f >= 1:
        r, g, b = [int(v + (255 - v) * (f - 1)) for v in (r, g, b)]
    else:
        r, g, b = [int(v * f) for v in (r, g, b)]
    return "#%02x%02x%02x" % (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))


def grad(svg, c, light=1.35, dark=0.68):
    return svg.lin(shade(c, light), shade(c, dark))


# ═══════════════════ 무기 ═══════════════════
def weapon(svg, kind, pal):
    """손 위치(0,0) 기준, 위쪽(-y)으로 뻗는 무기"""
    if kind == "sword":
        path(svg, "M-5,-8 L-6,-92 L0,-104 L6,-92 L5,-8 Z", svg.lin("#ffffff", "#9fb3cf", 0, 0, 1, 0, [(0, "#ffffff"), (0.5, "#dfe8f5"), (0.51, "#a9b9d2"), (1, "#8496b4")]))
        rect(svg, -18, -12, 36, 9, 4, grad(svg, "#e8b93a"))
        rect(svg, -5, -4, 10, 22, 4, grad(svg, "#7a4a2a"))
        circle(svg, 0, 20, 6, grad(svg, "#e8b93a"))
    elif kind == "katana":
        path(svg, "M-3,-6 C-6,-50 -2,-90 8,-112 C6,-88 5,-48 4,-6 Z", svg.lin("#ffffff", "#93a6c4", 0, 0, 1, 0))
        ellipse(svg, 0, -6, 12, 5, grad(svg, "#d8b048"))
        rect(svg, -4, -4, 8, 28, 3, grad(svg, "#30303e"))
    elif kind == "axe":
        rect(svg, -5, -100, 10, 122, 4, grad(svg, "#7a4a2a"))
        path(svg, "M2,-96 C40,-110 54,-74 40,-48 C30,-62 16,-64 2,-58 Z", svg.lin("#f4f7fc", "#8a98b0", 0, 0, 1, 1))
        path(svg, "M-2,-96 C-26,-104 -36,-80 -28,-62 C-20,-70 -10,-70 -2,-66 Z", svg.lin("#e0e6f0", "#7a88a0", 1, 0, 0, 1))
        circle(svg, 0, -100, 7, grad(svg, "#e8b93a"))
    elif kind == "bow":
        path(svg, "M-6,-74 C34,-56 34,56 -6,74", "none", True, 9)
        path(svg, "M-6,-74 C34,-56 34,56 -6,74", "none", False, 0, 'stroke="%s" stroke-width="5" stroke-linecap="round"' % "#b07a3a")
        path(svg, "M-6,-74 L-6,74", "none", False, 0, 'stroke="#f4ead0" stroke-width="2"')
        path(svg, "M-6,0 L48,0", "none", False, 0, 'stroke="%s" stroke-width="5" stroke-linecap="round"' % INK)
        path(svg, "M-6,0 L48,0", "none", False, 0, 'stroke="#e8d0a0" stroke-width="2.5" stroke-linecap="round"')
        path(svg, "M48,-6 L60,0 L48,6 Z", "#dfe8f5", True, 3)
    elif kind == "daggers":
        for ang in (-25, 20):
            svg.open("rotate(%d)" % ang)
            path(svg, "M-4,-6 L0,-58 L4,-6 Z", svg.lin("#ffffff", "#8e9fc0", 0, 0, 1, 0))
            rect(svg, -10, -8, 20, 6, 3, grad(svg, "#9a3a5a"))
            rect(svg, -3.5, -3, 7, 16, 3, grad(svg, "#2e2438"))
            svg.close()
    elif kind in ("staff_fire", "staff_nature", "staff_light"):
        orb = {"staff_fire": ("#fff2a0", "#ff7a1a", "#ff3a10"), "staff_nature": ("#f0ffb0", "#7ee03a", "#2a8a3a"),
               "staff_light": ("#ffffff", "#ffe27a", "#ffb020")}[kind]
        wood = "#f0e0b0" if kind == "staff_light" else ("#e8e0d0" if kind == "staff_nature" else "#7a4a2a")
        rect(svg, -5, -104, 10, 140, 5, grad(svg, wood))
        if kind == "staff_nature":
            path(svg, "M0,-104 C-24,-112 -30,-132 -18,-140 M0,-104 C24,-112 30,-132 18,-140", "none", True, 7)
        else:
            path(svg, "M-14,-100 C-18,-124 18,-124 14,-100", "none", True, 6)
        circle(svg, 0, -120, 30, svg.rad(orb[1], orb[1], 0.5, 0.5, 0.5, [(0, (orb[1], 0.55)), (1, (orb[1], 0))]), False)
        circle(svg, 0, -120, 15, svg.rad(orb[0], orb[2], 0.38, 0.35, 0.75), True, 3.5)
        ellipse(svg, -5, -126, 5, 3.5, "#ffffff", False, extra='opacity="0.85"')


def shield(svg, pal):
    path(svg, "M-34,-40 L34,-40 C36,4 24,30 0,46 C-24,30 -36,4 -34,-40 Z", svg.lin(shade(pal, 1.3), shade(pal, 0.6), 0, 0, 1, 1))
    path(svg, "M-24,-31 L24,-31 C25,0 16,20 0,33 C-16,20 -25,0 -24,-31 Z", "none", False, 0, 'stroke="#f0c850" stroke-width="5"')
    rect(svg, -5, -30, 10, 58, 2, "#f0c850", False)
    rect(svg, -22, -12, 44, 10, 2, "#f0c850", False)
    ellipse(svg, -14, -26, 9, 5, "#ffffff", False, extra='opacity="0.35"')


# ═══════════════════ 영웅 ═══════════════════
HEROES = {
    "guardian": dict(armor="#3f73d6", trim="#f0c850", boots="#5a4434", skin="#ffd8b8", hair="#8a5a30", weapon="sword", head="helm"),
    "berserker": dict(armor="#8a5434", trim="#d8d8e0", boots="#3a2a24", skin="#f6c8a0", hair="#e0482a", weapon="axe", head="horns"),
    "swordsman": dict(armor="#f4f4fa", trim="#3a5ab8", boots="#2a2a3a", skin="#ffdcc0", hair="#26263a", weapon="katana", head="topknot"),
    "archer": dict(armor="#4aa456", trim="#a07a40", boots="#6a4a2a", skin="#ffd8b8", hair="#c89050", weapon="bow", head="hood_green"),
    "rogue": dict(armor="#4a3a64", trim="#c03a5a", boots="#2a2030", skin="#f6d0b0", hair="#d8d8e8", weapon="daggers", head="hood_rogue"),
    "elementalist": dict(armor="#4a5ae0", trim="#f0c850", boots="#2a2a5a", skin="#ffdcc0", hair="#f4ecd8", weapon="staff_fire", head="wizard"),
    "shaman": dict(armor="#6a3a84", trim="#a8e040", boots="#3a2a3a", skin="#e8b890", hair="#1e1a24", weapon="staff_nature", head="feather"),
    "healer": dict(armor="#fbfbff", trim="#f0c850", boots="#b8a890", skin="#ffe0c8", hair="#f6d27a", weapon="staff_light", head="halo"),
}


def head(svg, k, p, attack):
    hx, hy, r = 100, 84, 50
    hair = p["hair"]
    kind = p["head"]
    # 뒷머리 / 뒤쪽 장식
    if kind in ("topknot",):
        circle(svg, 100, 30, 15, grad(svg, hair))
    if kind == "halo":
        ellipse(svg, 100, 26, 34, 10, "none", False, extra='stroke="#ffe27a" stroke-width="7" opacity="0.95"')
        ellipse(svg, 100, 26, 34, 10, "none", False, extra='stroke="#ffffff" stroke-width="2.5"')
    if kind in ("hood_green", "hood_rogue", "halo"):
        hc = {"hood_green": "#3d8a48", "hood_rogue": "#3a2e54", "halo": "#ffffff"}[kind]
        path(svg, "M44,96 C38,40 70,22 104,24 C140,26 166,52 158,104 C150,126 52,128 44,96 Z", grad(svg, hc, 1.25, 0.7))
    elif kind not in ("helm",):
        path(svg, "M50,90 C46,46 76,30 102,32 C134,32 156,54 152,94 L148,110 L54,110 Z", grad(svg, hair, 1.3, 0.7))
    # 얼굴
    circle(svg, hx, hy, r, svg.rad(shade(p["skin"], 1.08), shade(p["skin"], 0.86), 0.42, 0.35, 0.75))
    # 앞머리 / 투구
    if kind == "helm":
        path(svg, "M48,92 C44,36 76,24 100,24 C126,24 158,36 152,92 L140,92 L140,70 L60,70 L60,92 Z", svg.lin("#f4f8ff", "#8a9ab8", 0, 0, 1, 1))
        rect(svg, 94, 18, 12, 54, 4, svg.lin("#ffffff", "#9aa8c0"), True, 3.5)
        path(svg, "M100,20 C110,-4 140,-6 150,8 C132,6 116,12 104,24 Z", grad(svg, "#e8404a"))
    elif kind == "horns":
        path(svg, "M52,84 C50,50 74,34 100,34 C130,34 152,52 150,84 C138,64 120,58 100,58 C80,58 62,66 52,84 Z", svg.lin("#e8ecf4", "#8890a8"))
        path(svg, "M56,62 C34,52 28,28 38,10 C44,30 56,40 70,44 Z", grad(svg, "#f4ecd8"))
        path(svg, "M144,62 C166,52 172,28 162,10 C156,30 144,40 130,44 Z", grad(svg, "#f4ecd8"))
        path(svg, "M66,72 C70,60 80,54 90,58 C84,62 78,68 74,78 Z M120,58 C134,56 142,66 140,80 C134,70 128,64 120,62 Z", grad(svg, hair), True, 3)
    elif kind == "wizard":
        path(svg, "M40,70 C70,62 132,62 162,72 C150,84 54,84 40,70 Z", grad(svg, p["armor"]))
        path(svg, "M56,70 C70,40 92,8 120,-8 C128,-12 136,-6 130,0 C118,14 132,40 146,70 Z", svg.lin(shade(p["armor"], 1.3), shade(p["armor"], 0.62), 0, 0, 1, 1))
        path(svg, "M60,64 C90,56 120,56 144,64 L146,72 C118,66 88,66 58,72 Z", "#f0c850", True, 3)
        for sx, sy, sr in ((100, 30, 6), (118, 44, 4), (90, 52, 3.5)):
            path(svg, "M%g,%g l%g,%g l%g,%g l%g,%g l%g,%g Z" % (sx, sy - sr * 1.6, sr * 0.5, sr * 1.1, sr * 1.1, sr * 0.5, -sr * 1.1, sr * 0.5, -sr * 0.5, sr * 1.1), "#fff2a0", False)
    elif kind == "topknot":
        path(svg, "M52,80 C54,46 78,34 102,34 C128,34 150,48 150,84 C130,66 104,62 86,66 C74,68 62,74 52,80 Z", grad(svg, hair))
        rect(svg, 50, 62, 102, 12, 6, grad(svg, "#e03a4a"), True, 3.5)
        path(svg, "M52,66 C40,62 30,72 24,84 C36,80 44,76 52,74 Z", grad(svg, "#e03a4a"), True, 3)
    elif kind == "feather":
        path(svg, "M52,84 C50,50 74,34 100,34 C130,34 152,52 150,86 C138,66 118,60 100,60 C82,60 64,68 52,84 Z", grad(svg, hair))
        for i, (fx, ang, c) in enumerate(((70, -30, "#a8e040"), (84, -12, "#f0f0e0"), (62, -48, "#e05a3a"))):
            svg.open("translate(%g,40) rotate(%d)" % (fx, ang))
            path(svg, "M0,0 C-8,-16 -6,-36 0,-46 C6,-36 8,-16 0,0 Z", grad(svg, c), True, 3)
            svg.close()
        rect(svg, 52, 56, 98, 9, 4, grad(svg, p["trim"]), True, 3)
    elif kind in ("hood_green", "hood_rogue", "halo"):
        hc = {"hood_green": "#3d8a48", "hood_rogue": "#3a2e54", "halo": "#ffffff"}[kind]
        path(svg, "M54,84 C54,50 76,38 102,38 C130,38 150,54 148,88 C136,66 120,60 100,62 C80,62 64,70 54,84 Z", grad(svg, hair))
        path(svg, "M50,70 C56,40 80,30 104,30 C132,30 152,46 154,74 C140,52 122,46 102,46 C82,46 62,54 50,70 Z", grad(svg, hc, 1.3, 0.72), True, 3.5)
        if kind == "halo":
            path(svg, "M54,58 C80,40 124,40 150,58", "none", False, 0, 'stroke="#f0c850" stroke-width="4"')
    # 눈 (오른쪽을 보는 3/4 얼굴)
    blink = attack
    for ex, er in ((90, 1.0), (124, 0.92)):
        if blink:
            path(svg, "M%g,96 Q%g,%g %g,96" % (ex - 9 * er, ex, 88, ex + 9 * er), "none", True, 4.5)
        else:
            ellipse(svg, ex, 95, 8.5 * er, 12 * er, svg.lin("#3a2a5a", "#120c24"), False)
            ellipse(svg, ex + 2.5, 90, 3.5 * er, 4.5 * er, "#ffffff", False)
            circle(svg, ex - 2.5, 100, 1.8 * er, "#ffffff", False, extra='opacity="0.8"')
    ellipse(svg, 78, 110, 9, 5, "#ff8c8c", False, extra='opacity="0.45"')
    ellipse(svg, 136, 110, 8, 5, "#ff8c8c", False, extra='opacity="0.45"')
    if attack:
        path(svg, "M104,114 Q110,124 118,114 Z", "#7a2a3a", True, 3)
    else:
        path(svg, "M104,116 Q110,120 116,115", "none", True, 3.5)
    if kind == "hood_rogue":
        path(svg, "M66,112 C80,106 132,104 150,110 C150,126 130,136 106,136 C86,136 68,128 66,112 Z", grad(svg, "#c03a5a"), True, 3.5)
    if kind == "helm":
        path(svg, "M52,92 L60,92 L60,124 C56,118 52,106 52,92 Z M148,92 L140,92 L140,124 C144,118 148,106 148,92 Z", svg.lin("#e8eef8", "#8a9ab8"), True, 3.5)


def body(svg, p, attack):
    a, t = p["armor"], p["trim"]
    # 다리
    for lx in (84, 112):
        rect(svg, lx - 11, 176, 24, 34, 9, grad(svg, p["boots"]))
    # 뒤쪽 팔
    rect(svg, 56, 140, 22, 40, 10, grad(svg, a, 1.1, 0.55))
    # 몸통 (로브형/갑옷형)
    robe = p["head"] in ("wizard", "halo", "feather")
    if robe:
        path(svg, "M68,132 C70,126 130,126 134,132 L150,198 C130,206 72,206 52,198 Z", svg.lin(shade(a, 1.25), shade(a, 0.62)))
        path(svg, "M100,134 L100,200", "none", False, 0, 'stroke="%s" stroke-width="6"' % t)
    else:
        path(svg, "M66,134 C68,126 132,126 136,134 L140,186 C120,194 82,194 62,186 Z", svg.lin(shade(a, 1.3), shade(a, 0.6)))
        rect(svg, 62, 170, 78, 12, 5, grad(svg, t), True, 3.5)
        rect(svg, 94, 168, 14, 16, 3, grad(svg, "#f0c850"), True, 3)
    # 목 장식
    path(svg, "M76,132 C88,142 114,142 126,132", "none", False, 0, 'stroke="%s" stroke-width="7" stroke-linecap="round"' % t)
    # 몸통 하이라이트
    path(svg, "M74,138 C72,152 72,166 74,176", "none", False, 0, 'stroke="#ffffff" stroke-width="5" stroke-linecap="round" opacity="0.35"')


def make_hero(key, p, attack):
    svg = Svg(220, 220)
    svg.open("translate(%d,0)" % (6 if attack else 0))
    if p["weapon"] == "sword":   # 수호기사: 등 뒤 방패
        svg.open("translate(62,160)")
        shield(svg, "#3f73d6")
        svg.close()
    body(svg, p, attack)
    head(svg, key, p, attack)
    # 앞쪽 팔 + 무기
    ang = {False: -18, True: 68}[attack]
    if p["weapon"] == "bow":
        ang = 90 if attack else 70
    if p["weapon"].startswith("staff"):
        ang = 32 if attack else -6
    svg.open("translate(138,156) rotate(%g)" % ang)
    weapon(svg, p["weapon"], p)
    svg.close()
    circle(svg, 138, 156, 13, svg.rad(shade(p["skin"], 1.05), shade(p["skin"], 0.8)), True, 4)
    svg.close()
    svg.save("hero_%s_%d" % (key, 1 if attack else 0))


def make_hero_parts(key, p):
    """전투 리그용 분리 파츠: 몸통(대기/공격 표정) + 무기(손 위치가 캔버스 중심)"""
    for attack in (False, True):
        svg = Svg(220, 220)
        if p["weapon"] == "sword":
            svg.open("translate(62,160)")
            shield(svg, "#3f73d6")
            svg.close()
        body(svg, p, attack)
        head(svg, key, p, attack)
        svg.save("hero_%s_b%d" % (key, 1 if attack else 0))
    svg = Svg(320, 320)
    svg.open("translate(160,160)")
    weapon(svg, p["weapon"], p)
    circle(svg, 0, 0, 13, svg.rad(shade(p["skin"], 1.05), shade(p["skin"], 0.8)), True, 4)
    svg.close()
    svg.save("hero_%s_w" % key)


# ═══════════════════ 몬스터 ═══════════════════
def eyes(svg, xs, y, r, angry=False):
    for x in xs:
        ellipse(svg, x, y, r, r * 1.25, "#ffffff")
        circle(svg, x - r * 0.25, y + r * 0.15, r * 0.55, "#1d1530", False)
        circle(svg, x - r * 0.4, y - r * 0.15, r * 0.2, "#ffffff", False)
        if angry:
            path(svg, "M%g,%g L%g,%g" % (x - r * 1.2, y - r * 1.6, x + r * 1.1, y - r * 0.9), "none", True, 5)


def slime():
    svg = Svg(200, 200)
    path(svg, "M24,180 C14,120 52,46 100,46 C150,46 188,120 176,180 C150,194 50,194 24,180 Z",
         svg.rad("#b8ffb0", "#2fa83a", 0.38, 0.32, 0.85, [(0, "#d8ffd0"), (0.45, "#6ade62"), (1, "#238a30")]))
    ellipse(svg, 66, 88, 22, 13, "#ffffff", False, extra='opacity="0.6" transform="rotate(-30 66 88)"')
    circle(svg, 50, 110, 6, "#ffffff", False, extra='opacity="0.5"')
    eyes(svg, (80, 124), 128, 13)
    path(svg, "M90,156 Q102,166 114,156", "none", True, 4)
    svg.save("mon_slime")


def goblin():
    svg = Svg(200, 200)
    sk = "#7cc84a"
    for lx in (78, 112):
        rect(svg, lx - 10, 160, 22, 34, 8, grad(svg, "#5a3a24"))
    path(svg, "M58,120 C60,110 140,110 144,120 L148,170 C124,180 78,180 54,170 Z", svg.lin("#a0784a", "#5a3a24"))
    path(svg, "M40,70 C10,56 4,40 8,30 C26,40 44,48 58,58 Z", grad(svg, sk))
    path(svg, "M160,70 C190,56 196,40 192,30 C174,40 156,48 142,58 Z", grad(svg, sk))
    circle(svg, 100, 80, 50, svg.rad("#b8f080", "#3e8a2a", 0.4, 0.35, 0.8))
    eyes(svg, (82, 120), 80, 10, True)
    path(svg, "M80,108 Q100,120 122,106 L118,112 L112,106 L106,114 L100,108 L94,114 L88,107 Z", "#ffffff", True, 3)
    svg.open("translate(40,140) rotate(-30)")
    path(svg, "M-4,-4 L0,-56 L5,-4 Z", svg.lin("#ffffff", "#8e9fc0", 0, 0, 1, 0))
    rect(svg, -5, -4, 10, 22, 4, grad(svg, "#5a3a24"))
    svg.close()
    circle(svg, 40, 140, 11, grad(svg, sk))
    svg.save("mon_goblin")


def bat():
    svg = Svg(200, 200)
    w = svg.lin("#a070d8", "#4a2a7a")
    path(svg, "M96,96 C70,60 30,50 4,70 C20,76 26,90 22,102 C34,94 46,98 52,110 C60,100 76,102 84,112 Z", w)
    path(svg, "M104,96 C130,60 170,50 196,70 C180,76 174,90 178,102 C166,94 154,98 148,110 C140,100 124,102 116,112 Z", w)
    circle(svg, 100, 108, 40, svg.rad("#c8a0f0", "#5a2a8a", 0.4, 0.35, 0.8))
    path(svg, "M72,80 L66,50 L88,72 Z M128,80 L134,50 L112,72 Z", grad(svg, "#8a5ab8"))
    eyes(svg, (86, 114), 104, 9, True)
    path(svg, "M90,128 L94,138 L98,128 M102,128 L106,138 L110,128", "#ffffff", True, 2.5)
    svg.save("mon_bat")


def mushroom():
    svg = Svg(200, 200)
    rect(svg, 70, 110, 60, 76, 24, svg.lin("#fff4e0", "#d8c0a0"))
    for lx in (78, 112):
        ellipse(svg, lx, 186, 16, 9, grad(svg, "#8a5a3a"))
    path(svg, "M20,112 C20,50 60,24 100,24 C140,24 180,50 180,112 C150,126 50,126 20,112 Z",
         svg.rad("#ff8a8a", "#b8202a", 0.4, 0.3, 0.8))
    for cx, cy, r in ((62, 66, 12), (110, 46, 10), (146, 82, 13), (92, 94, 8)):
        circle(svg, cx, cy, r, "#fff4f0", False, extra='opacity="0.95"')
    eyes(svg, (86, 118), 140, 9)
    path(svg, "M92,162 Q102,170 112,162", "none", True, 3.5)
    svg.save("mon_mushroom")


def scorpion():
    svg = Svg(200, 200)
    c1, c2 = "#e0a050", "#8a4a1a"
    for i, lx in enumerate((52, 76, 124, 148)):
        path(svg, "M%g,160 L%g,186" % (lx, lx + (-10 if i < 2 else 10)), "none", False, 0, 'stroke="%s" stroke-width="9" stroke-linecap="round"' % INK)
        path(svg, "M%g,160 L%g,186" % (lx, lx + (-10 if i < 2 else 10)), "none", False, 0, 'stroke="%s" stroke-width="5" stroke-linecap="round"' % c2)
    # 꼬리 (등 위로 말림)
    path(svg, "M150,140 C184,130 190,84 170,56 C160,42 140,40 132,52", "none", False, 0, 'stroke="%s" stroke-width="26" stroke-linecap="round"' % INK)
    path(svg, "M150,140 C184,130 190,84 170,56 C160,42 140,40 132,52", "none", False, 0, 'stroke="%s" stroke-width="18" stroke-linecap="round"' % c1)
    path(svg, "M134,52 L114,40 L126,66 Z", "#f4f0e0", True, 3.5)
    ellipse(svg, 100, 146, 62, 30, svg.lin("#f8c070", c2))
    for cx in (34, 166):
        path(svg, "M%g,128 C%g,100 %g,100 %g,118 L%g,128 L%g,138 C%g,150 %g,148 %g,128 Z" % (
            cx, cx - 20, cx + 6, cx + 2, cx - 8, cx + 4, cx - 4, cx - 22, cx), grad(svg, c1))
    eyes(svg, (84, 114), 132, 9, True)
    svg.save("mon_scorpion")


def yeti():
    svg = Svg(200, 200)
    for lx in (76, 124):
        ellipse(svg, lx, 184, 22, 12, svg.lin("#e8f0ff", "#9ab0d0"))
    path(svg, "M30,120 C24,60 60,26 100,26 C140,26 176,60 170,120 C168,168 140,186 100,186 C60,186 32,168 30,120 Z",
         svg.rad("#ffffff", "#a8bede", 0.4, 0.3, 0.85))
    for sx in (-1, 1):
        path(svg, "M%g,104 C%g,110 %g,146 %g,156 C%g,160 %g,150 %g,130 Z" % (100 + sx * 66, 100 + sx * 88, 100 + sx * 90, 100 + sx * 80, 100 + sx * 70, 100 + sx * 66, 100 + sx * 64), svg.lin("#ffffff", "#a8bede"))
    ellipse(svg, 100, 96, 46, 34, svg.lin("#a8c8f0", "#6a8ac0"))
    eyes(svg, (84, 116), 90, 10, True)
    path(svg, "M80,114 Q100,128 120,114 L114,120 L108,114 L100,122 L92,114 L86,120 Z", "#ffffff", True, 3)
    svg.save("mon_yeti")


def imp():
    svg = Svg(200, 200)
    path(svg, "M100,8 C120,36 150,48 146,86 C160,70 162,56 158,44 C180,70 182,110 166,140 C150,176 50,176 34,140 C18,110 20,70 42,44 C38,56 40,70 54,86 C50,48 80,36 100,8 Z",
         svg.rad("#fff6b0", "#e8300c", 0.5, 0.7, 0.8, [(0, "#fff6b0"), (0.4, "#ffb030"), (1, "#d8280a")]))
    path(svg, "M66,150 C70,128 130,128 134,150 C130,168 70,168 66,150 Z", "#ffe890", False, extra='opacity="0.7"')
    for ex in (78, 122):
        ellipse(svg, ex, 112, 11, 13, "#2a0a08", False)
        circle(svg, ex - 2, 108, 4, "#fff6b0", False)
    path(svg, "M80,140 Q100,154 120,140", "none", False, 0, 'stroke="#2a0a08" stroke-width="5" stroke-linecap="round"')
    for lx in (80, 120):
        ellipse(svg, lx, 182, 14, 9, grad(svg, "#5a1a14"))
    svg.save("mon_imp")


def wisp():
    svg = Svg(200, 200)
    circle(svg, 100, 96, 90, svg.rad("#c890ff", "#c890ff", 0.5, 0.5, 0.5, [(0, ("#c890ff", 0.5)), (1, ("#c890ff", 0))]), False)
    path(svg, "M100,24 C146,24 168,60 164,100 C160,140 140,150 132,180 C120,166 112,170 100,186 C88,170 80,166 68,180 C60,150 40,140 36,100 C32,60 54,24 100,24 Z",
         svg.rad("#e0c8ff", "#3a1a7a", 0.45, 0.3, 0.85))
    ellipse(svg, 100, 92, 34, 30, "#ffffff")
    circle(svg, 104, 94, 18, svg.rad("#70f0ff", "#2a3a9a", 0.4, 0.4, 0.7), False)
    circle(svg, 106, 94, 8, INK, False)
    circle(svg, 98, 86, 5, "#ffffff", False)
    path(svg, "M66,70 L82,78 M134,70 L118,78", "none", True, 5)
    svg.save("mon_wisp")


def boss_stage():
    svg = Svg(300, 300)
    for lx in (112, 178):
        rect(svg, lx - 18, 236, 40, 56, 14, grad(svg, "#3a1a24"))
    path(svg, "M70,150 C60,110 240,110 230,150 L242,244 C200,262 100,262 58,244 Z", svg.lin("#c03848", "#5a1424"))
    path(svg, "M100,170 L150,200 L200,170 L200,236 L100,236 Z", svg.lin("#3a2a3a", "#1a1020"))
    circle(svg, 150, 214, 14, svg.rad("#fff2a0", "#ff7a1a", 0.4, 0.4, 0.7), True, 3.5)
    for sx in (-1, 1):
        path(svg, "M%g,150 C%g,120 %g,100 %g,112 C%g,124 %g,150 %g,170 Z" % (150 + sx * 70, 150 + sx * 120, 150 + sx * 134, 150 + sx * 118, 150 + sx * 104, 150 + sx * 100, 150 + sx * 84), svg.lin("#e8ecf4", "#7a8098"))
    circle(svg, 150, 100, 62, svg.rad("#e85060", "#6a1424", 0.4, 0.35, 0.8))
    path(svg, "M104,64 C80,40 76,10 92,-2 C96,26 108,40 124,48 Z", grad(svg, "#f4ecd8"))
    path(svg, "M196,64 C220,40 224,10 208,-2 C204,26 192,40 176,48 Z", grad(svg, "#f4ecd8"))
    for ex in (126, 174):
        ellipse(svg, ex, 98, 15, 11, svg.rad("#fffbd0", "#ffb020", 0.5, 0.5, 0.7))
        path(svg, "M%g,82 L%g,90" % (ex - 18, ex + 14) if ex < 150 else "M%g,90 L%g,82" % (ex - 14, ex + 18), "none", True, 6)
    path(svg, "M112,128 Q150,150 188,128 L182,138 L170,130 L162,142 L150,132 L138,142 L130,130 L118,138 Z", "#ffffff", True, 3.5)
    svg.save("boss_stage")


def boss_raid():
    svg = Svg(320, 320)
    path(svg, "M160,140 C110,70 40,50 6,90 C30,96 40,116 34,134 C56,124 76,132 84,150 C98,138 120,142 128,160 Z", svg.lin("#5a3a9a", "#1e1040"))
    path(svg, "M160,140 C210,70 280,50 314,90 C290,96 280,116 286,134 C264,124 244,132 236,150 C222,138 200,142 192,160 Z", svg.lin("#5a3a9a", "#1e1040"))
    path(svg, "M90,200 C80,150 240,150 230,200 L240,300 C200,316 120,316 80,300 Z", svg.lin("#4a3a8a", "#140a30"))
    for i in range(4):
        path(svg, "M%g,%g l14,-10 l14,10" % (124 + i * 18, 230 + (i % 2) * 20), "none", False, 0, 'stroke="#c890ff" stroke-width="4" stroke-linecap="round" opacity="0.7"')
    path(svg, "M100,150 C90,90 120,52 160,52 C200,52 230,90 220,150 C210,190 110,190 100,150 Z", svg.rad("#8a6ad8", "#241450", 0.42, 0.3, 0.85))
    for sx in (-1, 1):
        path(svg, "M%g,70 C%g,40 %g,10 %g,0 C%g,26 %g,48 %g,74 Z" % (160 + sx * 30, 160 + sx * 40, 160 + sx * 62, 160 + sx * 84, 160 + sx * 64, 160 + sx * 56, 160 + sx * 50), grad(svg, "#e0d0ff"))
    for ex in (132, 188):
        circle(svg, ex, 118, 26, svg.rad("#ff70d0", "#ff70d0", 0.5, 0.5, 0.5, [(0, ("#ff70d0", 0.7)), (1, ("#ff70d0", 0))]), False)
        path(svg, "M%g,118 C%g,104 %g,104 %g,118 C%g,128 %g,128 %g,118 Z" % (ex - 16, ex - 8, ex + 8, ex + 16, ex + 8, ex - 8, ex - 16), svg.rad("#ffffff", "#ff40b0", 0.5, 0.5, 0.6), True, 3.5)
    path(svg, "M124,156 Q160,176 196,156 L190,166 L178,158 L170,170 L160,160 L150,170 L142,158 L130,166 Z", "#f4f0ff", True, 3.5)
    circle(svg, 160, 34, 12, svg.rad("#ffffff", "#c890ff", 0.4, 0.4, 0.7), True, 3)
    svg.save("boss_raid")


# ═══════════════════ UI 아이콘 (64x64) ═══════════════════
def icon(name, fn):
    svg = Svg(64, 64)
    fn(svg)
    svg.save("icon_" + name)


def ic_gold(s):
    circle(s, 32, 33, 26, s.rad("#fff6b0", "#d18a12", 0.35, 0.3, 0.85), True, 4)
    circle(s, 32, 33, 18, "none", False, extra='stroke="#b8700a" stroke-width="3" opacity="0.6"')
    path(s, "M27,22 L37,22 M32,22 L32,44 M26,44 L38,44", "none", False, 0, 'stroke="#b8700a" stroke-width="5" stroke-linecap="round"')
    ellipse(s, 22, 22, 6, 3.5, "#ffffff", False, extra='opacity="0.7" transform="rotate(-35 22 22)"')


def ic_gem(s):
    path(s, "M14,24 L24,10 L40,10 L50,24 L32,56 Z", s.lin("#c8f0ff", "#2a6ae0", 0, 0, 1, 1))
    path(s, "M14,24 L50,24 M24,10 L28,24 L32,56 M40,10 L36,24 L32,56", "none", False, 0, 'stroke="#ffffff" stroke-width="2" opacity="0.7"')
    path(s, "M14,24 L24,10 L40,10 L50,24 L32,56 Z", "none", True, 4)


def ic_stone(s):
    path(s, "M32,6 L48,22 L44,52 L20,52 L16,22 Z", s.lin("#f0dcff", "#6a3ac0", 0, 0, 1, 1))
    path(s, "M32,6 L30,52 M16,22 L48,22", "none", False, 0, 'stroke="#ffffff" stroke-width="2" opacity="0.5"')
    path(s, "M32,6 L48,22 L44,52 L20,52 L16,22 Z", "none", True, 4)


def ic_sword(s):
    s.open("translate(32,34) rotate(45) scale(0.42)")
    weapon(s, "sword", {})
    s.close()


def ic_helmet(s):
    path(s, "M10,44 C8,16 22,6 32,6 C44,6 56,16 54,44 L46,44 L46,32 L18,32 L18,44 Z", s.lin("#f4f8ff", "#7a8aa8", 0, 0, 1, 1))
    rect(s, 29, 4, 6, 30, 3, s.lin("#ffffff", "#9aa8c0"), True, 3)
    path(s, "M32,6 C36,-2 50,0 54,6 C46,6 40,8 34,12 Z", grad(s, "#e8404a"), True, 2.5)
    rect(s, 14, 40, 36, 14, 5, s.lin("#d8e0f0", "#6a7a98"), True, 3.5)


def ic_armor(s):
    path(s, "M10,16 L22,8 L32,14 L42,8 L54,16 L50,30 L46,28 L46,56 L18,56 L18,28 L14,30 Z", s.lin("#7aa8f0", "#2a4a9a", 0, 0, 1, 1))
    path(s, "M22,8 L32,22 L42,8", "none", False, 0, 'stroke="#f0c850" stroke-width="4"')
    path(s, "M10,16 L22,8 L32,14 L42,8 L54,16 L50,30 L46,28 L46,56 L18,56 L18,28 L14,30 Z", "none", True, 4)


def ic_raid(s):
    path(s, "M14,22 C6,14 6,4 12,0 C14,10 20,14 26,16 Z M50,22 C58,14 58,4 52,0 C50,10 44,14 38,16 Z", grad(s, "#f4ecd8"), True, 3)
    circle(s, 32, 34, 22, s.rad("#c080ff", "#4a1a8a", 0.4, 0.35, 0.85), True, 4)
    for ex in (24, 40):
        ellipse(s, ex, 32, 5, 4, s.rad("#ffffff", "#ff40b0", 0.5, 0.5, 0.7), False)
    path(s, "M22,44 Q32,52 42,44", "none", True, 3.5)


def ic_gear(s):
    teeth = ""
    for i in range(8):
        a = i * math.pi / 4
        teeth += "M%g,%g L%g,%g " % (32 + math.cos(a) * 18, 32 + math.sin(a) * 18, 32 + math.cos(a) * 28, 32 + math.sin(a) * 28)
    path(s, teeth, "none", False, 0, 'stroke="%s" stroke-width="14" stroke-linecap="round"' % INK)
    path(s, teeth, "none", False, 0, 'stroke="#c8d0e0" stroke-width="8" stroke-linecap="round"')
    circle(s, 32, 32, 19, s.rad("#f0f4fa", "#7a86a0", 0.4, 0.35, 0.8), True, 4)
    circle(s, 32, 32, 7, "#3a3f58", True, 3)


def ic_scroll(s):
    rect(s, 12, 10, 40, 44, 6, s.lin("#fff4d8", "#d8b878"), True, 4)
    for y in (22, 30, 38):
        path(s, "M20,%d L44,%d" % (y, y), "none", False, 0, 'stroke="#9a7a48" stroke-width="3" stroke-linecap="round"')
    rect(s, 8, 6, 48, 10, 5, s.lin("#e0b870", "#9a6a30"), True, 3.5)
    circle(s, 44, 48, 7, grad(s, "#e04848"), True, 3)


def ic_star(s):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        r = 28 if i % 2 == 0 else 12.5
        pts.append("%g,%g" % (32 + math.cos(a) * r, 34 + math.sin(a) * r))
    path(s, "M" + " L".join(pts) + " Z", s.rad("#fff6c0", "#e0901a", 0.4, 0.3, 0.8), True, 4)


def ic_ticket(s):
    path(s, "M6,18 L58,18 L58,26 C52,26 52,38 58,38 L58,46 L6,46 L6,38 C12,38 12,26 6,26 Z", s.lin("#ffc0e0", "#c0508a"), True, 4)
    path(s, "M24,20 L24,44", "none", False, 0, 'stroke="#ffffff" stroke-width="2" stroke-dasharray="3 3"')
    ic_star_small(s, 41, 32)


def ic_star_small(s, cx, cy):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        r = 9 if i % 2 == 0 else 4
        pts.append("%g,%g" % (cx + math.cos(a) * r, cy + math.sin(a) * r))
    path(s, "M" + " L".join(pts) + " Z", "#ffffff", False)


def ic_power(s):
    path(s, "M36,4 L12,36 L28,36 L22,60 L52,24 L36,24 Z", s.lin("#fff2a0", "#ff9a20", 0, 0, 1, 1), True, 4)


def ic_clock(s):
    circle(s, 32, 32, 26, s.rad("#ffffff", "#c8c0b0", 0.4, 0.35, 0.8), True, 4)
    path(s, "M32,16 L32,32 L44,38", "none", True, 4.5)


def ic_chest(s):
    rect(s, 8, 28, 48, 28, 5, s.lin("#d88a3a", "#7a3e14"), True, 4)
    path(s, "M8,30 C8,10 56,10 56,30 Z", s.lin("#e8a050", "#8a4a1a"), True, 4)
    rect(s, 8, 28, 48, 7, 2, s.lin("#ffe080", "#c89020"), True, 3)
    rect(s, 27, 30, 10, 14, 3, s.lin("#ffe080", "#c89020"), True, 3)


def ic_book(s):
    rect(s, 10, 8, 44, 48, 6, s.lin("#6a8af0", "#2a3ab0"), True, 4)
    rect(s, 14, 46, 38, 8, 3, "#f8f0e0", True, 3)
    ic_star_small(s, 32, 26)


def ic_flame(s):
    path(s, "M32,4 C40,18 54,26 52,42 C50,54 42,60 32,60 C20,60 12,52 12,40 C12,30 20,24 22,14 C28,22 30,24 32,4 Z",
         s.rad("#fff6b0", "#ff3a10", 0.5, 0.75, 0.8, [(0, "#fff6b0"), (0.4, "#ffb030"), (1, "#e8300c")]), True, 4)
    path(s, "M32,30 C38,38 42,44 40,50 C38,56 26,56 24,50 C22,44 28,40 32,30 Z", "#fff6c0", False, extra='opacity="0.85"')


ICONS = dict(gold=ic_gold, gem=ic_gem, stone=ic_stone, sword=ic_sword, helmet=ic_helmet, armor=ic_armor, raid=ic_raid,
             gear=ic_gear, scroll=ic_scroll, star=ic_star, ticket=ic_ticket, power=ic_power, clock=ic_clock, chest=ic_chest,
             book=ic_book, flame=ic_flame)

if __name__ == "__main__":
    for k, p in HEROES.items():
        make_hero(k, p, False)
        make_hero(k, p, True)
        make_hero_parts(k, p)
    slime(); goblin(); bat(); mushroom(); scorpion(); yeti(); imp(); wisp(); boss_stage(); boss_raid()
    for n, fn in ICONS.items():
        icon(n, fn)
    print("vector art:", len([f for f in os.listdir(OUT) if f.endswith('.svg')]))
