"""튀는 조각 그림(assets/textures/fx/bits.png, 4 x 4칸, 칸마다 128점)을 만든다(개발용, 모두 계산으로 그림).
줄: 0 = 튀는 물방울·피, 1 = 돌·쇠 조각, 2 = 나무 쪼가리, 3 = 잎. 색은 흰빛이라 게임에서 곱해 쓴다.
실행: python3 -I tools/art/make_bits.py assets/textures/fx/bits.png
"""
import math
import random
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

S, K = 128, 4  # 칸 크기, 크게 그려 줄이는 배수
R = random.Random(7)
N = np.random.default_rng(7)


def cell():
    a = Image.new("L", (S * K, S * K), 0)
    return a, ImageDraw.Draw(a)


def dot(d, x, y, r, fill=255):
    d.ellipse([(x - r) * K, (y - r) * K, (x + r) * K, (y + r) * K], fill=fill)


def grit(size, soft, low, high):
    """low~high 밝기의 거친 결"""
    n = Image.fromarray(N.integers(0, 256, (size, size), dtype=np.uint8)).filter(ImageFilter.GaussianBlur(soft))
    a = np.asarray(n).astype(np.float32)
    a = (a - a.min()) / max(float(np.ptp(a)), 1.0)
    return Image.fromarray((low + a * (high - low)).astype(np.uint8))


def splat():
    a, d = cell()
    lean = R.uniform(0, math.tau)  # 날아가는 쪽으로 길게 흩어진다
    for i in range(70):
        far, side = R.gauss(0, 24), R.gauss(0, 11)
        x = 64 + math.cos(lean) * far - math.sin(lean) * side
        y = 64 + math.sin(lean) * far + math.cos(lean) * side
        r = min(0.5 + R.expovariate(0.75), 6.5)
        for q in range(5):  # 방울마다 짧은 꼬리
            k = q / 4.0 * r * 1.4
            dot(d, x - math.cos(lean) * k, y - math.sin(lean) * k, r * (1.0 - 0.16 * q))
    shape = a.resize((S, S), Image.LANCZOS)
    mist = shape.filter(ImageFilter.GaussianBlur(7)).point(lambda v: v * 0.45)  # 방울 둘레의 옅은 안개
    edge = Image.new("L", (S, S), 0)
    ImageDraw.Draw(edge).ellipse([6, 6, S - 7, S - 7], fill=255)
    edge = edge.filter(ImageFilter.GaussianBlur(4))
    return grit(S, 5, 120, 255), ImageChops.multiply(ImageChops.lighter(shape, mist), edge)


def shard():
    a, d = cell()
    n = R.randint(5, 7)
    pts = [(64 + math.cos(math.tau * i / n + R.uniform(-0.3, 0.3)) * (r := R.uniform(26, 56)), 64 + math.sin(math.tau * i / n) * r * 0.75) for i in range(n)]
    d.polygon([(x * K, y * K) for x, y in pts], fill=255)
    tone, t = cell()
    mid = (64 + R.uniform(-14, 14), 64 + R.uniform(-10, 10))
    for i in range(n):  # 깨진 면마다 밝기가 다르다
        t.polygon([(x * K, y * K) for x, y in (pts[i], pts[(i + 1) % n], mid)], fill=R.randint(95, 255))
    return ImageChops.multiply(tone.resize((S, S), Image.LANCZOS), grit(S, 1.2, 150, 255)), a.resize((S, S), Image.LANCZOS)


def splinter():
    a, d = cell()
    w = R.uniform(7, 14)
    top = [(64 + (i / 6.0 - 0.5) * 2 * w, 10 + R.uniform(0, 26)) for i in range(7)]
    low = [(64 + (0.5 - i / 6.0) * 2 * w * 0.8, 118 - R.uniform(0, 30)) for i in range(7)]
    d.polygon([(x * K, y * K) for x, y in top + low], fill=255)
    lines = grit(S, 1.0, 110, 255).resize((S, S * 10), Image.BILINEAR).crop((0, 300, S, 300 + S))  # 세로 나뭇결
    return lines, a.resize((S, S), Image.LANCZOS)


def leaf():
    a, d = cell()
    w = R.uniform(17, 27)
    side = [(64 + math.sin(math.pi * i / 24) ** 0.8 * w * (1 + 0.1 * math.sin(i * 2.4)), 8 + 104 * i / 24) for i in range(25)]
    d.polygon([(x * K, y * K) for x, y in side + [(128 - x, y) for x, y in reversed(side)]], fill=255)
    d.line([64 * K, 100 * K, 66 * K, 126 * K], fill=255, width=3 * K)
    tone = grit(S, 3, 150, 235)
    t = ImageDraw.Draw(tone)
    t.line([64, 8, 64, 120], fill=255, width=2)
    for i in range(6):
        for s in (-1, 1):
            t.line([64, 28 + i * 14, 64 + s * w, 14 + i * 14], fill=250, width=1)
    return tone, a.resize((S, S), Image.LANCZOS)


out = Image.new("RGBA", (S * 4, S * 4), (255, 255, 255, 0))
for row, make in enumerate((splat, shard, splinter, leaf)):
    for col in range(4):
        tone, shape = make()
        # 가장자리 밖도 같은 색으로 채워 두어 멀리서 테두리가 어두워지지 않는다
        out.paste(Image.merge("RGBA", (tone, tone, tone, shape)), (col * S, row * S))
out.save(sys.argv[1])
