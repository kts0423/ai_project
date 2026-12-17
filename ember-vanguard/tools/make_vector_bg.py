"""벡터 패럴랙스 배경 (SVG, 720x500). 레이어마다 가로 720px 주기로 이음매 없이 반복된다.
사용: python3 make_vector_bg.py <출력폴더>
출력: bg_<지역>_sky / _far / _mid / _ground .svg
"""
import sys, os, math, random

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(OUT, exist_ok=True)
W, H = 720, 500
TAU = math.pi * 2
GROUND_Y = 392   # 지면 시작선 (영웅 발 위치 400~445)


def hx(c):
    c = c.lstrip('#')
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def mix(a, b, t):
    a, b = hx(a), hx(b)
    return "#%02x%02x%02x" % tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def shade(c, f):
    r = hx(c)
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(v * f))) for v in r)


class Svg:
    def __init__(self):
        self.defs, self.body, self.gid = [], [], 0

    def grad(self, stops, x2=0, y2=1, kind="lin", cx=0.5, cy=0.5, r=0.5):
        self.gid += 1
        g = "g%d" % self.gid
        s = "".join('<stop offset="%g" stop-color="%s" stop-opacity="%g"/>' % (o, c, a) for o, c, a in
                    [(t[0], t[1], t[2] if len(t) > 2 else 1) for t in stops])
        if kind == "lin":
            self.defs.append('<linearGradient id="%s" x1="0" y1="0" x2="%g" y2="%g">%s</linearGradient>' % (g, x2, y2, s))
        else:
            self.defs.append('<radialGradient id="%s" cx="%g" cy="%g" r="%g">%s</radialGradient>' % (g, cx, cy, r, s))
        return "url(#%s)" % g

    def add(self, s):
        self.body.append(s)

    def save(self, name):
        txt = '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d"><defs>%s</defs>%s</svg>' % (
            W, H, W, H, "".join(self.defs), "".join(self.body))
        open(os.path.join(OUT, name + ".svg"), "w").write(txt)


def wrap(s, x, draw):
    """x 근처에 그린 오브젝트를 좌우 720px 복제 → 이음매 없음"""
    for off in (-W, 0, W):
        if -200 < x + off < W + 200:
            s.add('<g transform="translate(%g,0)">' % off)
            draw(x)
            s.add('</g>')


def periodic(x, terms):
    return sum(a * math.sin(TAU * k * x / W + p) for a, k, p in terms)


def ridge(s, base, terms, fill, sharp=False, stroke=None, opacity=1):
    pts = []
    for i in range(0, W + 1, 4):
        y = base + periodic(i, terms)
        if sharp:
            y -= abs(periodic(i, [(terms[0][0] * 0.6, terms[0][1] * 3, 0.7)]))
        pts.append("%g,%g" % (i, y))
    d = "M0,%d L%s L%d,%d Z" % (H, " L".join(pts), W, H)
    extra = (' stroke="%s" stroke-width="3" stroke-linejoin="round"' % stroke) if stroke else ""
    s.add('<path d="%s" fill="%s" opacity="%g"%s/>' % (d, fill, opacity, extra))


BIOMES = {
    'meadow': dict(sky=['#2f6fd6', '#6fb6ff', '#d6f0ff'], sun=('#fff6c8', 560, 90, 46), stars=0, cloud='#ffffff',
                   far=('#86aee0', '#b4d2f0'), snowcap=False, mid='meadow', mc=('#3f9a4c', '#236238', '#7fd066'),
                   ground=('#6cc054', '#3c8a36'), path=('#e2c690', '#b8956a'), deco=['#ffe066', '#ff8fb5', '#ffffff']),
    'desert': dict(sky=['#d8642c', '#f4ae58', '#ffe7aa'], sun=('#fffbe0', 160, 120, 56), stars=0, cloud='#fff0d4',
                   far=('#c4825a', '#e4aa7a'), snowcap=False, mid='desert', mc=('#58a04a', '#2f6a34', '#86c868'),
                   ground=('#f0c674', '#c8964c'), path=('#c89858', '#9a7040'), deco=['#a07040', '#6a9a4a', '#fff0c0']),
    'snow': dict(sky=['#18275e', '#5274bc', '#cfe0f6'], sun=('#f4f8ff', 520, 96, 40), stars=40, cloud='#eef4ff',
                 far=('#6a82b6', '#a6bae0'), snowcap=True, mid='snow', mc=('#2c6466', '#173c44', '#f4f8ff'),
                 ground=('#f2f7ff', '#b4c6e2'), path=('#c6d4ea', '#93a6c8'), deco=['#9ad0f0', '#ffffff', '#c8e0ff']),
    'volcano': dict(sky=['#16040c', '#5a1218', '#e0522c'], sun=('#ffb060', 480, 130, 50), stars=12, cloud='#7a3434',
                    far=('#3a1820', '#5e2a2a'), snowcap=False, mid='volcano', mc=('#3a2226', '#1c0e12', '#ff6a20'),
                    ground=('#523030', '#2a1818'), path=('#3e2626', '#2a1818'), deco=['#ff7a20', '#ffc040', '#ff4020']),
    'void': dict(sky=['#06031a', '#2c1056', '#7a2ea0'], sun=('#e8c8ff', 540, 100, 44), stars=80, cloud='#5a3490',
                 far=('#2a1a4e', '#42306e'), snowcap=False, mid='void', mc=('#4a3484', '#1e1444', '#c890ff'),
                 ground=('#30265a', '#18122e'), path=('#4e3e76', '#3a2c5a'), deco=['#c890ff', '#70e0ff', '#ffffff']),
    'raid': dict(sky=['#05030f', '#22093a', '#6a1a52'], sun=('#ff9ad0', 360, 110, 60), stars=100, cloud='#4a1650',
                 far=('#200f34', '#33184a'), snowcap=False, mid='raid', mc=('#3a1e50', '#180c28', '#ff70b0'),
                 ground=('#2e1a3e', '#160c22'), path=('#402c58', '#2c1e40'), deco=['#ff70b0', '#ffb0e0', '#ffffff']),
}


def cloud(s, x, y, w, col, a):
    def d(x):
        f = s.grad([(0, col, a), (0.6, col, a * 0.55), (1, col, 0)], kind="rad")
        for dx, dy, r in ((0, 0, 0.5), (-0.32, 0.1, 0.34), (0.3, 0.08, 0.38), (0.1, -0.12, 0.36)):
            s.add('<ellipse cx="%g" cy="%g" rx="%g" ry="%g" fill="%s"/>' % (x + dx * w, y + dy * w * 0.6, r * w, r * w * 0.55, f))
    wrap(s, x, d)


def make_sky(name, b, rng):
    s = Svg()
    c = b['sky']
    s.add('<rect width="%d" height="%d" fill="%s"/>' % (W, H, s.grad([(0, c[0]), (0.62, c[1]), (1, c[2])])))
    # 별
    for _ in range(b['stars']):
        x, y, r = rng.uniform(0, W), rng.uniform(0, 300), rng.uniform(0.8, 2.2)
        a = rng.uniform(0.35, 1)
        s.add('<circle cx="%g" cy="%g" r="%g" fill="#ffffff" opacity="%g"/>' % (x, y, r, a))
        if r > 1.9:
            s.add('<path d="M%g,%g l0,%g M%g,%g l%g,0" stroke="#ffffff" stroke-width="1" opacity="%g"/>' % (
                x, y - 6, 12, x - 6, y, 12, a * 0.7))
    # 태양/달 + 후광
    sc, sx, sy, sr = b['sun']
    s.add('<circle cx="%g" cy="%g" r="%g" fill="%s"/>' % (sx, sy, sr * 4, s.grad([(0, sc, 0.55), (0.35, sc, 0.18), (1, sc, 0)], kind="rad")))
    s.add('<circle cx="%g" cy="%g" r="%g" fill="%s"/>' % (sx, sy, sr, s.grad([(0, '#ffffff'), (0.7, sc), (1, sc)], kind="rad", cx=0.42, cy=0.4, r=0.6)))
    # 구름 (부드러운 방사형)
    for i in range(7):
        x = (i + rng.uniform(0, 0.6)) * W / 7
        cloud(s, x, rng.uniform(40, 230), rng.uniform(110, 200), b['cloud'], rng.uniform(0.35, 0.7))
    # 지평선 안개
    s.add('<rect y="250" width="%d" height="250" fill="%s"/>' % (W, s.grad([(0, c[2], 0), (1, c[2], 0.55)])))
    s.save("bg_%s_sky" % name)


def make_far(name, b, rng):
    s = Svg()
    c1, c2 = b['far']
    ridge(s, 250, [(36, 2, 0.3), (18, 5, 1.1), (8, 11, 2.0)], s.grad([(0, c2), (1, c1)]), sharp=True)
    if b['snowcap']:  # 눈 덮인 봉우리: 같은 능선을 밝게 겹치고 아래를 잘라낸 클립
        pts = " L".join("%g,%g" % (x, 232 + periodic(x, [(10, 4, 0.9), (6, 9, 2.4)])) for x in range(0, W + 1, 6))
        s.defs.append('<clipPath id="cap"><path d="M0,0 L%s L%d,0 Z"/></clipPath>' % (pts, W))
        s.add('<g clip-path="url(#cap)">')
        ridge(s, 250, [(36, 2, 0.3), (18, 5, 1.1), (8, 11, 2.0)], s.grad([(0, '#ffffff'), (1, '#d4e2f6')]), sharp=True)
        s.add('</g>')
    ridge(s, 300, [(22, 3, 2.2), (12, 7, 0.4), (5, 15, 1.3)], s.grad([(0, mix(c1, c2, 0.3)), (1, shade(c1, 0.85))]))
    if name == 'volcano':
        for x in (180, 540):
            s.add('<ellipse cx="%g" cy="220" rx="90" ry="60" fill="%s"/>' % (x, s.grad([(0, '#ff9040', 0.7), (1, '#ff4010', 0)], kind="rad")))
    # 공기 원근 안개
    s.add('<rect y="230" width="%d" height="270" fill="%s"/>' % (W, s.grad([(0, b['sky'][2], 0), (1, b['sky'][2], 0.35)])))
    s.save("bg_%s_far" % name)


def tree_round(s, x, y, sc, c):
    base, dark, light = c
    s.add('<rect x="%g" y="%g" width="%g" height="%g" rx="4" fill="#6a4630"/>' % (x - 6 * sc, y - 40 * sc, 12 * sc, 40 * sc))
    f = s.grad([(0, light), (0.55, base), (1, dark)], kind="rad", cx=0.38, cy=0.3, r=0.75)
    for dx, dy, r in ((0, -70, 34), (-26, -50, 26), (26, -50, 26), (0, -40, 28)):
        s.add('<circle cx="%g" cy="%g" r="%g" fill="%s" stroke="%s" stroke-width="2.5"/>' % (x + dx * sc, y + dy * sc, r * sc, f, shade(dark, 0.7)))


def pine(s, x, y, sc, c, snow):
    base, dark, light = c
    s.add('<rect x="%g" y="%g" width="%g" height="%g" fill="#4a3428"/>' % (x - 5 * sc, y - 22 * sc, 10 * sc, 22 * sc))
    for i, (w, top, bot) in enumerate(((46, -60, -16), (36, -92, -46), (24, -120, -78))):
        d = "M%g,%g L%g,%g L%g,%g Z" % (x, y + top * sc, x - w * sc, y + bot * sc, x + w * sc, y + bot * sc)
        s.add('<path d="%s" fill="%s" stroke="%s" stroke-width="2.5" stroke-linejoin="round"/>' % (
            d, s.grad([(0, base), (1, dark)], x2=1, y2=0.4), shade(dark, 0.7)))
        if snow:
            sd = "M%g,%g L%g,%g Q%g,%g %g,%g Q%g,%g %g,%g Z" % (
                x, y + top * sc, x - w * 0.55 * sc, y + (top + (bot - top) * 0.55) * sc,
                x - w * 0.2 * sc, y + (top + (bot - top) * 0.45) * sc, x, y + (top + (bot - top) * 0.6) * sc,
                x + w * 0.2 * sc, y + (top + (bot - top) * 0.45) * sc, x + w * 0.55 * sc, y + (top + (bot - top) * 0.55) * sc)
            s.add('<path d="%s" fill="#ffffff"/>' % sd)


def cactus(s, x, y, sc, c):
    base, dark, light = c
    f = s.grad([(0, light), (0.5, base), (1, dark)], x2=1, y2=0)
    st = 'fill="%s" stroke="%s" stroke-width="2.5"' % (f, shade(dark, 0.7))
    s.add('<rect x="%g" y="%g" width="%g" height="%g" rx="%g" %s/>' % (x - 10 * sc, y - 90 * sc, 20 * sc, 90 * sc, 10 * sc, st))
    s.add('<path d="M%g,%g q-22,0 -22,-24 l0,-14" fill="none" stroke="%s" stroke-width="%g" stroke-linecap="round"/>' % (
        x - 8 * sc, y - 40 * sc, base, 13 * sc))
    s.add('<path d="M%g,%g q20,0 20,-20 l0,-22" fill="none" stroke="%s" stroke-width="%g" stroke-linecap="round"/>' % (
        x + 8 * sc, y - 56 * sc, base, 12 * sc))


def rock(s, x, y, sc, top, bot, glow=None):
    d = "M%g,%g L%g,%g L%g,%g L%g,%g L%g,%g Z" % (x - 40 * sc, y, x - 30 * sc, y - 36 * sc, x - 4 * sc, y - 56 * sc,
                                               x + 28 * sc, y - 38 * sc, x + 42 * sc, y)
    s.add('<path d="%s" fill="%s" stroke="%s" stroke-width="2.5" stroke-linejoin="round"/>' % (
        d, s.grad([(0, top), (1, bot)]), shade(bot, 0.6)))
    if glow:
        s.add('<path d="M%g,%g L%g,%g L%g,%g" fill="none" stroke="%s" stroke-width="3" stroke-linecap="round"/>' % (
            x - 18 * sc, y - 10 * sc, x - 6 * sc, y - 30 * sc, x + 10 * sc, y - 22 * sc, glow))


def crystal(s, x, y, sc, c):
    base, dark, light = c
    for dx, h, w, rot in ((0, 90, 18, 0), (-18, 56, 13, -18), (18, 64, 13, 16)):
        d = "M%g,%g L%g,%g L%g,%g L%g,%g Z" % (-w, 0, -w * 0.8, -h * 0.75, 0, -h, w * 0.8, -h * 0.75)
        d2 = "M%g,%g L%g,%g L%g,%g Z" % (w, 0, w * 0.8, -h * 0.75, 0, -h)
        s.add('<g transform="translate(%g,%g) rotate(%g) scale(%g)">' % (x + dx * sc, y, rot, sc))
        s.add('<path d="%s L%g,0 Z" fill="%s" stroke="%s" stroke-width="2.5" stroke-linejoin="round"/>' % (
            d, w, s.grad([(0, light), (1, base)]), shade(dark, 0.6)))
        s.add('<path d="%s" fill="#ffffff" opacity="0.25"/>' % d2)
        s.add('</g>')
    s.add('<ellipse cx="%g" cy="%g" rx="%g" ry="%g" fill="%s"/>' % (
        x, y - 40 * sc, 70 * sc, 60 * sc, s.grad([(0, light, 0.35), (1, light, 0)], kind="rad")))


def make_mid(name, b, rng):
    s = Svg()
    base, dark, light = b['mc']
    # 뒤쪽 언덕 띠
    hill = mix(b['ground'][1], b['far'][0], 0.45)
    ridge(s, 360, [(10, 3, 0.5), (6, 7, 1.7)], s.grad([(0, mix(hill, b['sky'][2], 0.15)), (1, hill)]))
    n = 9
    for i in range(n):
        x = (i + rng.uniform(0.1, 0.9)) * W / n
        y = 372 + rng.uniform(-6, 10)
        sc = rng.uniform(0.75, 1.15)
        m = b['mid']
        if m == 'meadow':
            wrap(s, x, lambda X: tree_round(s, X, y, sc, b['mc']) if i % 3 else rock(s, X, y, sc * 0.7, '#9aa4b4', '#5a6478'))
        elif m == 'desert':
            wrap(s, x, lambda X: cactus(s, X, y, sc, b['mc']) if i % 2 else rock(s, X, y, sc, '#d89a5a', '#9a5a30'))
        elif m == 'snow':
            wrap(s, x, lambda X: pine(s, X, y, sc, b['mc'], True))
        elif m == 'volcano':
            wrap(s, x, lambda X: rock(s, X, y, sc * 1.1, '#5a3a3a', '#1c0e10', glow='#ff7a20'))
        else:
            wrap(s, x, lambda X: crystal(s, X, y, sc * 0.9, b['mc']) if i % 2 == 0 else rock(s, X, y, sc * 0.8, mix(base, '#ffffff', 0.1), dark))
    s.add('<rect y="300" width="%d" height="200" fill="%s"/>' % (W, s.grad([(0, b['sky'][2], 0), (1, b['sky'][2], 0.12)])))
    s.save("bg_%s_mid" % name)


def make_ground(name, b, rng):
    s = Svg()
    g1, g2 = b['ground']
    ridge(s, GROUND_Y, [(4, 3, 0.2), (2, 9, 1.0)], s.grad([(0, mix(g1, '#ffffff', 0.12)), (0.25, g1), (1, g2)]))
    # 길 (밝은 띠)
    p1, p2 = b['path']
    top = [(x, 418 + periodic(x, [(3, 2, 0.9), (2, 5, 0.1)])) for x in range(0, W + 1, 6)]
    bot = [(x, 466 + periodic(x, [(4, 3, 2.1), (2, 7, 0.6)])) for x in range(W, -1, -6)]
    d = "M" + " L".join("%g,%g" % p for p in top + bot) + " Z"
    s.add('<path d="%s" fill="%s"/>' % (d, s.grad([(0, p1), (1, p2)])))
    s.add('<path d="M%s" fill="none" stroke="%s" stroke-width="3" opacity="0.5"/>' % (
        " L".join("%g,%g" % p for p in top), mix(p1, '#ffffff', 0.4)))
    # 지면 하이라이트 라인
    s.add('<path d="M%s" fill="none" stroke="%s" stroke-width="3" opacity="0.55"/>' % (
        " L".join("%g,%g" % (x, GROUND_Y + periodic(x, [(4, 3, 0.2), (2, 9, 1.0)])) for x in range(0, W + 1, 6)),
        mix(g1, '#ffffff', 0.45)))
    # 장식: 풀, 꽃, 자갈, 빛 알갱이
    deco = b['deco']
    for i in range(46):
        x = rng.uniform(0, W)
        y = rng.choice([rng.uniform(400, 416), rng.uniform(470, 496)])
        kind = rng.random()
        def dr(X, y=y, kind=kind, i=i):
            if kind < 0.45 and name in ('meadow', 'desert', 'snow'):
                col = shade(g2, 0.85) if name != 'snow' else '#a6bcda'
                s.add('<path d="M%g,%g q-4,-10 -8,-14 M%g,%g q0,-12 0,-16 M%g,%g q4,-10 8,-14" stroke="%s" stroke-width="2.5" fill="none" stroke-linecap="round"/>' % (
                    X, y, X, y, X, y, col))
            elif kind < 0.7:
                c = deco[i % len(deco)]
                if name in ('volcano', 'void', 'raid'):
                    s.add('<circle cx="%g" cy="%g" r="9" fill="%s"/>' % (X, y, s.grad([(0, c, 0.9), (1, c, 0)], kind="rad")))
                    s.add('<circle cx="%g" cy="%g" r="2.2" fill="#ffffff"/>' % (X, y))
                else:
                    for k in range(5):
                        a = TAU * k / 5
                        s.add('<circle cx="%g" cy="%g" r="2.6" fill="%s"/>' % (X + math.cos(a) * 3.2, y - 4 + math.sin(a) * 3.2, c))
                    s.add('<circle cx="%g" cy="%g" r="2" fill="#fff4a0"/>' % (X, y - 4))
            else:
                s.add('<ellipse cx="%g" cy="%g" rx="7" ry="4" fill="%s" stroke="%s" stroke-width="1.5"/>' % (
                    X, y, mix(g2, '#ffffff', 0.25), shade(g2, 0.6)))
        wrap(s, x, dr)
    if name == 'volcano':  # 용암 균열
        for i in range(4):
            x = (i + 0.5) * W / 4
            wrap(s, x, lambda X: s.add('<path d="M%g,488 l18,-10 l14,6 l20,-12" fill="none" stroke="#ff8a20" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>' % (X - 26)))
    # 아래쪽 어둡게 (화면 하단 패널과 자연스럽게)
    s.add('<rect y="440" width="%d" height="60" fill="%s"/>' % (W, s.grad([(0, '#000000', 0), (1, '#000000', 0.28)])))
    s.save("bg_%s_ground" % name)


for name, b in BIOMES.items():
    rng = random.Random(hash(name) & 0xffff if False else sum(map(ord, name)))
    make_sky(name, b, rng)
    make_far(name, b, rng)
    make_mid(name, b, rng)
    make_ground(name, b, rng)
print("vector bg:", len(BIOMES) * 4)
