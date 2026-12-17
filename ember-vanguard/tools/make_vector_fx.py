"""벡터 전투 이펙트 (SVG). viewBox = 화면 표시 크기(배율 1 기준), 래스터화는 2배.
사용: python3 make_vector_fx.py <출력폴더>
"""
import sys, os, math

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(OUT, exist_ok=True)
TAU = math.pi * 2


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.defs, self.body, self.gid = w, h, [], [], 0

    def rad(self, stops, cx=0.5, cy=0.5, r=0.5):
        self.gid += 1
        g = "g%d" % self.gid
        s = "".join('<stop offset="%g" stop-color="%s" stop-opacity="%g"/>' % (o, c, a) for o, c, a in stops)
        self.defs.append('<radialGradient id="%s" cx="%g" cy="%g" r="%g">%s</radialGradient>' % (g, cx, cy, r, s))
        return "url(#%s)" % g

    def lin(self, stops, x1=0, y1=0, x2=0, y2=1):
        self.gid += 1
        g = "g%d" % self.gid
        s = "".join('<stop offset="%g" stop-color="%s" stop-opacity="%g"/>' % (o, c, a) for o, c, a in stops)
        self.defs.append('<linearGradient id="%s" x1="%g" y1="%g" x2="%g" y2="%g">%s</linearGradient>' % (g, x1, y1, x2, y2, s))
        return "url(#%s)" % g

    def add(self, s):
        self.body.append(s)

    def save(self, name):
        txt = '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d"><defs>%s</defs>%s</svg>' % (
            self.w, self.h, self.w, self.h, "".join(self.defs), "".join(self.body))
        open(os.path.join(OUT, name + ".svg"), "w").write(txt)


def star_path(cx, cy, n, r1, r2, rot=0):
    pts = []
    for i in range(n * 2):
        a = rot + math.pi * i / n - math.pi / 2
        r = r1 if i % 2 == 0 else r2
        pts.append("%g,%g" % (cx + math.cos(a) * r, cy + math.sin(a) * r))
    return "M" + " L".join(pts) + " Z"


def glow(s, cx, cy, r, col, a=0.9):
    s.add('<circle cx="%g" cy="%g" r="%g" fill="%s"/>' % (cx, cy, r, s.rad([(0, col, a), (0.45, col, a * 0.4), (1, col, 0)])))


def fx_slash():
    s = Svg(96, 96)
    # 초승달 모양 참격 궤적 (두 원호 사이), 끝으로 갈수록 가늘어짐
    s.add('<path d="M14,70 C20,26 62,8 88,22 C64,20 34,36 22,74 Z" fill="%s"/>' % s.lin(
        [(0, '#ffffff', 0), (0.35, '#bfe6ff', 0.85), (0.75, '#ffffff', 1), (1, '#ffffff', 0.9)], 0, 1, 1, 0))
    s.add('<path d="M20,68 C28,34 60,18 84,24" fill="none" stroke="#ffffff" stroke-width="3" stroke-linecap="round" opacity="0.95"/>')
    s.add('<path d="M10,78 C14,40 50,6 92,16" fill="none" stroke="#9fd4ff" stroke-width="1.6" stroke-linecap="round" opacity="0.6"/>')
    s.save("fx_slash")


def fx_hit():
    s = Svg(60, 60)
    glow(s, 30, 30, 30, '#fff2b0', 0.85)
    s.add('<path d="%s" fill="#ffffff"/>' % star_path(30, 30, 4, 28, 5, 0.3))
    s.add('<path d="%s" fill="#fff6c8" opacity="0.8"/>' % star_path(30, 30, 4, 16, 4, 1.08))
    s.save("fx_hit")


def fx_crit():
    s = Svg(84, 84)
    glow(s, 42, 42, 42, '#ffb030', 0.9)
    s.add('<path d="%s" fill="%s"/>' % (star_path(42, 42, 8, 40, 14), s.rad([(0, '#ffffff', 1), (0.5, '#ffe060', 1), (1, '#ff7a10', 1)])))
    s.add('<path d="%s" fill="#ffffff"/>' % star_path(42, 42, 4, 30, 6, 0.4))
    s.add('<circle cx="42" cy="42" r="8" fill="#ffffff"/>')
    s.save("fx_crit")


def fx_explosion():
    s = Svg(128, 128)
    glow(s, 64, 64, 64, '#ff6a10', 0.95)
    s.add('<path d="%s" fill="%s"/>' % (star_path(64, 64, 11, 58, 34, 0.2),
                                        s.rad([(0, '#fffbe0', 1), (0.4, '#ffd040', 1), (0.8, '#ff6a10', 0.95), (1, '#c02a08', 0.8)])))
    for i in range(9):
        a = TAU * i / 9 + 0.3
        x, y = 64 + math.cos(a) * 40, 64 + math.sin(a) * 40
        s.add('<circle cx="%g" cy="%g" r="%g" fill="#ffe8a0" opacity="0.85"/>' % (x, y, 5 + (i % 3) * 2))
    s.add('<circle cx="64" cy="64" r="22" fill="%s"/>' % s.rad([(0, '#ffffff', 1), (1, '#fff0a0', 0)]))
    s.save("fx_explosion")


def fx_fireball():
    s = Svg(64, 64)
    # 오른쪽으로 날아가는 불덩이 + 꼬리
    s.add('<path d="M4,32 C16,18 34,16 46,22 C54,26 54,38 46,42 C34,48 16,46 4,32 Z" fill="%s"/>' % s.lin(
        [(0, '#ff4010', 0), (0.5, '#ff7a20', 0.8), (1, '#ffd040', 1)], 0, 0, 1, 0))
    glow(s, 44, 32, 20, '#ffb040', 0.95)
    s.add('<circle cx="44" cy="32" r="12" fill="%s"/>' % s.rad([(0, '#ffffff', 1), (0.5, '#fff0a0', 1), (1, '#ff9020', 1)], 0.6, 0.4, 0.6))
    s.save("fx_fireball")


def fx_curse():
    s = Svg(64, 64)
    glow(s, 32, 32, 32, '#7a3cff', 0.9)
    for i in range(3):
        a = i * TAU / 3
        s.add('<path d="M32,32 C%g,%g %g,%g %g,%g" fill="none" stroke="#d8a8ff" stroke-width="3.5" stroke-linecap="round"/>' % (
            32 + math.cos(a) * 20, 32 + math.sin(a) * 20, 32 + math.cos(a + 1.2) * 28, 32 + math.sin(a + 1.2) * 28,
            32 + math.cos(a + 1.9) * 24, 32 + math.sin(a + 1.9) * 24))
    s.add('<circle cx="32" cy="32" r="10" fill="%s"/>' % s.rad([(0, '#ffffff', 1), (0.5, '#e0c0ff', 1), (1, '#9a5cff', 1)]))
    s.save("fx_curse")


def fx_heal():
    s = Svg(28, 28)
    glow(s, 14, 14, 14, '#80ff90', 0.8)
    s.add('<path d="M11,5 h6 v6 h6 v6 h-6 v6 h-6 v-6 h-6 v-6 h6 Z" fill="%s" stroke="#ffffff" stroke-width="1.5" stroke-linejoin="round"/>' % s.lin(
        [(0, '#c8ffc8', 1), (1, '#38d050', 1)]))
    s.save("fx_heal")


def fx_coin():
    s = Svg(24, 24)
    s.add('<circle cx="12" cy="12" r="10.5" fill="%s" stroke="#8a5a10" stroke-width="1.6"/>' % s.rad(
        [(0, '#fff6b0', 1), (0.6, '#ffc830', 1), (1, '#d08a10', 1)], 0.35, 0.3, 0.8))
    s.add('<circle cx="12" cy="12" r="6.5" fill="none" stroke="#b07810" stroke-width="1.4" opacity="0.8"/>')
    s.add('<path d="M7,8 Q9,5 12,4.5" fill="none" stroke="#ffffff" stroke-width="1.6" stroke-linecap="round" opacity="0.9"/>')
    s.save("fx_coin")


def fx_arrow():
    s = Svg(48, 12)
    s.add('<rect x="0" y="4.2" width="36" height="3.6" rx="1.8" fill="%s"/>' % s.lin(
        [(0, '#fff6c0', 0), (0.5, '#fff6c0', 0.5), (1, '#c8925a', 1)], 0, 0, 1, 0))
    s.add('<path d="M6,1.5 L12,6 L6,10.5 L2,10.5 L7,6 L2,1.5 Z" fill="#7ad060" stroke="#2a4a20" stroke-width="0.8"/>')
    s.add('<path d="M34,1.5 L47,6 L34,10.5 L37,6 Z" fill="#e8f0ff" stroke="#3a4060" stroke-width="1" stroke-linejoin="round"/>')
    s.save("fx_arrow")


def fx_shadow():
    s = Svg(64, 20)
    s.add('<ellipse cx="32" cy="10" rx="32" ry="10" fill="%s"/>' % s.rad([(0, '#000000', 0.7), (0.6, '#000000', 0.45), (1, '#000000', 0)]))
    s.save("fx_shadow")


def fx_shield():
    s = Svg(128, 128)
    s.add('<circle cx="64" cy="64" r="60" fill="%s"/>' % s.rad(
        [(0, '#80c8ff', 0.05), (0.75, '#80c8ff', 0.18), (0.95, '#c8ecff', 0.7), (1, '#ffffff', 0)]))
    hexes = []
    for i in range(6):
        a = TAU * i / 6
        hexes.append("%g,%g" % (64 + math.cos(a) * 26, 64 + math.sin(a) * 26))
    s.add('<polygon points="%s" fill="none" stroke="#c8ecff" stroke-width="2" opacity="0.45"/>' % " ".join(hexes))
    s.add('<path d="M30,40 Q48,18 76,16" fill="none" stroke="#ffffff" stroke-width="4" stroke-linecap="round" opacity="0.75"/>')
    s.save("fx_shield")


def fx_magic_circle():
    s = Svg(128, 128)
    c = "#ffd27a"
    s.add('<circle cx="64" cy="64" r="60" fill="none" stroke="%s" stroke-width="3"/>' % c)
    s.add('<circle cx="64" cy="64" r="50" fill="none" stroke="%s" stroke-width="1.6" stroke-dasharray="6 4"/>' % c)
    s.add('<circle cx="64" cy="64" r="30" fill="none" stroke="%s" stroke-width="2"/>' % c)
    s.add('<path d="%s" fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round"/>' % (star_path(64, 64, 6, 50, 30), c))
    for i in range(12):
        a = TAU * i / 12
        s.add('<circle cx="%g" cy="%g" r="2.6" fill="#ffffff"/>' % (64 + math.cos(a) * 55, 64 + math.sin(a) * 55))
    glow(s, 64, 64, 64, c, 0.35)
    s.save("fx_magic_circle")


def fx_meteor():
    s = Svg(160, 80)   # 오른쪽 방향, 머리가 오른쪽 끝
    s.add('<path d="M0,40 C40,20 90,14 120,24 C140,30 140,50 120,56 C90,66 40,60 0,40 Z" fill="%s"/>' % s.lin(
        [(0, '#ff4010', 0), (0.55, '#ff7a20', 0.85), (1, '#ffe080', 1)], 0, 0, 1, 0))
    glow(s, 120, 40, 36, '#ffb040', 0.9)
    s.add('<circle cx="122" cy="40" r="20" fill="%s" stroke="#5a1a0a" stroke-width="3"/>' % s.rad(
        [(0, '#ffe8a0', 1), (0.5, '#c8501a', 1), (1, '#5a1a0a', 1)], 0.6, 0.4, 0.7))
    s.add('<path d="M112,32 l6,4 l-2,6 M126,46 l5,-2" stroke="#ffd060" stroke-width="2.5" fill="none" stroke-linecap="round"/>')
    s.save("fx_meteor")


def fx_thorn():
    s = Svg(48, 128)   # 아래쪽 끝이 땅, 위로 솟음
    s.add('<path d="M6,128 C10,90 18,40 24,0 C30,40 38,90 42,128 Z" fill="%s" stroke="#1d3a1a" stroke-width="3" stroke-linejoin="round"/>' % s.lin(
        [(0, '#d8ff90', 1), (0.5, '#5ac040', 1), (1, '#1e6a2a', 1)]))
    s.add('<path d="M24,10 C22,50 20,90 18,124" stroke="#f0ffc0" stroke-width="2.5" fill="none" opacity="0.8"/>')
    for y, sx in ((60, -1), (84, 1), (104, -1)):
        s.add('<path d="M%g,%g l%g,-10 l%g,12 Z" fill="#8ad060" stroke="#1d3a1a" stroke-width="2"/>' % (24 + sx * 8, y, sx * 12, -sx * 6))
    s.save("fx_thorn")


def fx_pillar():
    s = Svg(64, 256)
    s.add('<rect x="0" y="0" width="64" height="256" fill="%s"/>' % s.lin(
        [(0, '#ffffff', 0), (0.3, '#fff4b0', 0.35), (0.5, '#ffffff', 0.95), (0.7, '#fff4b0', 0.35), (1, '#ffffff', 0)], 0, 0, 1, 0))
    s.add('<rect x="0" y="0" width="64" height="256" fill="%s"/>' % s.lin(
        [(0, '#000000', 0), (0.15, '#000000', 0)], 0, 0, 0, 1))
    s.save("fx_pillar")


def fx_wave():
    s = Svg(200, 80)   # 가로로 날아가는 검기 (오른쪽 방향)
    s.add('<path d="M10,72 C60,70 150,56 196,8 C170,48 110,66 10,72 Z" fill="%s"/>' % s.lin(
        [(0, '#ffffff', 0), (0.6, '#bfe6ff', 0.9), (1, '#ffffff', 1)], 0, 0, 1, 0))
    s.add('<path d="M30,70 C80,66 150,52 192,14" fill="none" stroke="#ffffff" stroke-width="3" stroke-linecap="round"/>')
    s.save("fx_wave")


def fx_star4():
    s = Svg(48, 48)
    glow(s, 24, 24, 24, '#ffffff', 0.6)
    s.add('<path d="%s" fill="#ffffff"/>' % star_path(24, 24, 4, 22, 3.5))
    s.save("fx_star4")


for f in (fx_magic_circle, fx_meteor, fx_thorn, fx_pillar, fx_wave, fx_star4):
    f()
for f in (fx_slash, fx_hit, fx_crit, fx_explosion, fx_fireball, fx_curse, fx_heal, fx_coin, fx_arrow, fx_shadow, fx_shield):
    f()
print("vector fx: 11")
