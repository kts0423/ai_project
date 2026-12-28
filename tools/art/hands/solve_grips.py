"""드는 물건마다 쥔 손의 모양을 계산해 data/grips.json과 손 그늘 그림을 만든다.

사용: python solve_grips.py <dump_held.tscn이 내보낸 폴더> [--only=id,…]   (numpy·scipy·numba·libigl·Pillow 필요, 모두 푸는 데 3분쯤)
새 물건은 아래 GRIPS에 쥐는 법을 적고 --only로 그것만 푼다. 나머지는 지금 있는 결과를 그대로 쓴다.
결과: data/grips.json {물건: {손: {at, turn, fingers, shade}}}  at·turn = 물건 기준 손목 자리와 방향(왼손은 좌우를 뒤집은 물건 기준),
      fingers = 손가락마다 [벌림, 굽힘 셋, 돌림](도), shade = 그늘 그림의 칸 번호
      assets/textures/hands/palm_shade.png·glove_shade.png  쥔 자세마다 정점에 드는 빛(가로 64칸에 정점 차례로, 자세마다 한 칸씩 아래로)

물건 좌표: 원점 = 오른손이 쥐는 곳, -Z = 머리·총구, -Y = 날. 손 좌표는 hand_model.py.
"""
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import igl
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from grasp import DEG, MIRROR, Grasp, Shape, along
from hand_model import HAND, INDEX, LITTLE, MIDDLE, RING, THUMB, Hand, bone, rot, unit

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
FOUR = (INDEX, MIDDLE, RING, LITTLE)
THREE = (MIDDLE, RING, LITTLE)
# 권총을 쥔 손의 방향(손잡이가 뒤로 PISTOL_LEAN도 누웠을 때)과, 그때 손잡이 위 뒤쪽 모서리가 닿는 손의 점
PISTOL_TURN = Rotation.from_quat([0.04117, 0.10589, -0.04581, 0.99247]).as_matrix()
PISTOL_LEAN = 6.5
PISTOL_WEB = PISTOL_TURN.T @ (np.array([0, 0.020, 0.004]) - [0.04802, -0.01278, 0.05087])
RAYS = 256  # 그늘을 재는 빛의 수
SHADE_COLUMNS = 64  # 그늘 그림의 너비. dress_arm.py의 UV2와 같은 값

hand, glove = Hand("Palm"), Hand("Glove")


# ---------------------------------------------------------------- 쥐는 법

def facing(back, thumb):
    """손등과 엄지가 향하는 쪽(물건 기준) → 회전."""
    y = unit(thumb)
    x = unit(np.asarray(back, float) - y * (np.asarray(back, float) @ y))
    return np.stack([x, y, np.cross(x, y)], 1)


def toward(a, b):
    """방향 a를 b로 돌리는 가장 작은 회전."""
    c = np.cross(a, b)
    s = np.linalg.norm(c)
    return rot(c / s, np.arctan2(s, a @ b)) if s > 1e-6 else np.eye(3)


def shaft(item, z, half=0.035, wide=0.045):
    """원점을 지나 Z로 뻗은 자루가 z 둘레에서 지나는 가운데와 머리 쪽 방향."""
    mid = []
    t = item[0][item[1]]
    t = t[(np.abs(t[:, :, :2]) < wide).all((1, 2))]
    for at in (z - half, z, z + half):
        s = t[:, :, 2] - at
        cut = (s.min(1) < 0) & (s.max(1) > 0)
        p = []
        for tri, d in zip(t[cut], s[cut]):
            for a in range(3):
                b = (a + 1) % 3
                if d[a] * d[b] < 0:
                    p.append(tri[a] + (tri[b] - tri[a]) * d[a] / (d[a] - d[b]))
        p = np.array(p)
        mid.append((p.min(0) + p.max(0)) / 2)
    return mid[1], unit(mid[0] - mid[2])


def handle(item, shape, other, z=0.0, mid=None, way=None, ob=26, roll=0, deep=0.080, wrap=0.06, thumb=None, near=0.6):
    """자루를 감아쥔다. mid·way = 자루의 가운데와 엄지 쪽 방향(없으면 z에서 잰다), ob = 자루가 손바닥을 비스듬히 지나는 각, roll = 자루를 축으로 손이 도는 각, deep = 손목에서 자루까지."""
    if mid is None:
        mid, way = shaft(item, z)
    g = Grasp(hand, shape, toward(np.array([0, 0, -1.0]), unit(way)) @ along(ob, roll), mid, (-0.035, -0.004, -deep))
    g.press()
    for f in FOUR:
        g.curl(f, wrap=wrap)
    g.refine()
    return g.thumb(aim=None if thumb is None else g.into(thumb), near=near)


def trigger(item, shape, other, web, lean, pull, thumb=None, near=1.0, yaw=0, free=(4, 5, 4)):
    """권총 손잡이: 물갈퀴를 손잡이 위 뒤쪽(web)에 대고 검지는 방아쇠(pull)에. lean = 손잡이가 뒤로 누운 각(도)."""
    turn = rot((1, 0, 0), (PISTOL_LEAN - lean) * DEG) @ PISTOL_TURN @ rot((0, 1, 0), yaw * DEG)
    g = Grasp(hand, shape, turn, web, PISTOL_WEB)
    g.seat(free=free, shift=0.004)
    for f in THREE:
        g.curl(f, wrap=0.05)
    g.refine(THREE)
    g.finger_to(INDEX, np.asarray(pull))
    return g.thumb(aim=None if thumb is None else g.into(thumb), near=near, seeds=((0, 10, 20, 30, 0), (-20, 30, 20, 20, -20), (20, 30, 10, 10, -10), (-20, 0, 30, 30, 20)))


def stock(item, shape, other, point, turn, pull, deep=0.070, thumb=None):
    """긴 총의 개머리 목: 위로 넘긴 엄지와 세 손가락으로 감싼다. turn = [손등 쪽, 엄지 쪽] (물건 기준)."""
    g = Grasp(hand, shape, facing(*turn), point, (-0.036, 0, -deep))
    g.press(0.0025)
    g.seat(free=(6, 6, 6), points=[((-0.036, 0, -deep), point, 0.25)])
    g.curl(MIDDLE)
    for f in (RING, LITTLE):
        g.curl(f, like=f - 1)
    g.refine(THREE)
    g.finger_to(INDEX, np.asarray(pull))
    return g.thumb(aim=None if thumb is None else g.into(thumb), seeds=((10, 10, 10, 10, 0), (30, 0, 20, 20, 0), (25, 20, 20, 30, -20)))


def cradle(item, shape, other, point, turn, deep=0.080, thick=0.047, thumb=None, wrap=0.0, straight=80):
    """총열 덮개를 밑에서 받쳐 든 손."""
    palm = (-thick, 0, -deep)
    g = Grasp(hand, shape, facing(*turn), point, palm)
    g.press(0.0025)
    g.seat(free=(10, 12, 10), points=[(palm, point, 0.25)])
    limits = ((-15, 90), (5, straight), (0, 70))
    g.curl(MIDDLE, wrap=wrap, limits=limits)
    for f, like in ((INDEX, MIDDLE), (RING, MIDDLE), (LITTLE, RING)):
        g.curl(f, wrap=wrap, like=like, liking=0.10, limits=limits)
    g.refine()
    return g.thumb(aim=None if thumb is None else g.into(thumb), near=0.5, seeds=((10, -10, 10, 10, 0), (-20, -20, 10, 10, 0), (20, 10, 10, 20, -10)))


def over(item, shape, other, turn, at, thumb):
    """권총을 쥔 오른손 위로 겹쳐 쥔 왼손: 손가락이 오른손 손가락을 앞에서 돌아 감싼다."""
    g = Grasp(hand, shape, turn, at, (0, 0, 0))
    g.seat(free=(3, 3, 3), shift=0.004)
    limits = ((-10, 75), (10, 75), (0, 50))
    for f in FOUR:
        g.curl(f, wrap=0.12, goal=(-0.080, None, -0.100), limits=limits)
    g.refine(cascade=0.6)
    return g.thumb(aim=g.into(thumb), near=1.4, seeds=((0, 0, 10, 10, 0), (-20, 0, 10, 10, 20), (20, 0, 10, 10, -10), (-10, 15, 10, 5, 0)))


def pinch(item, shape, other, turn, goals, rest, **how):
    """손끝으로 집는다. goals = {손가락: 지문이 닿을 물건의 점}."""
    g = Grasp(hand, shape, facing(*turn), np.mean(list(goals.values()), 0), (-0.045, 0.01, -0.135))
    return g.pads(goals, rest, **how)


def hook(item, shape, other, bends, thumb, gaps):
    """시위(원점을 지나는 Y축)를 세 손가락 끝마디에 건 손. gaps = 검지·중지·약지가 걸리는 높이."""
    g = Grasp(hand, shape, facing((1, 0, -0.25), (0, 1, 0)), (0, 0, 0), (-0.05, 0, -0.14))
    g.q[THUMB] = np.array(thumb) * DEG
    for f, b in zip(FOUR, bends):
        g.q[f] = np.array(b) * DEG
    r, o = hand.bend(g.q)
    crease = []
    for f in (INDEX, MIDDLE, RING):
        i = bone(f, 2)
        crease.append(o[i] + r[i] @ (hand.inner(f) * hand.thick[f, 2] + hand.axes[i][:, 1] * 0.004))
    to = np.array([(0, y, -0.0022) for y in gaps])
    a, b = np.array(crease), to
    turn, _ = Rotation.align_vectors(np.vstack([b - b.mean(0), 0.02 * g.turn.T]), np.vstack([a - a.mean(0), 0.02 * np.eye(3)]))
    g.turn = turn.as_matrix()
    g.at = b.mean(0) - g.turn @ a.mean(0)
    return g


def relaxed(item, shape, other, bends):
    """아무것도 하지 않는 손."""
    g = Grasp(hand, shape, np.eye(3), (0, 0, 0), (0, 0, 0))
    g.q = np.array(bends, float) * DEG
    return g


# ---------------------------------------------------------------- 물건마다

RIFLE_NECK = ((0.92, -0.37, -0.12), (0.4, 0.88, -0.17))
UNDER = ((-0.1, -1.0, 0.0), (0.8, 0.0, -0.6))
EASY = [[0, 5, 15, 20, 0], [0, 30, 35, 20, 0], [0, 35, 40, 22, 0], [0, 42, 45, 25, 0], [0, 48, 45, 25, 0]]  # 집을 때 편한 손가락
AXE = (handle, dict(ob=32))
BAR = (handle, dict(mid=(0, 0, 0), way=(0, 1, 0), ob=20))
PLAN = (handle, dict(mid=(0.185, -0.03, 0), way=(0, 1, 0), ob=30, roll=-10, thumb=(0.180, 0.005, 0.017)))
RIFLE = {
    "right": (stock, dict(point=(0, 0.026, 0.024), turn=RIFLE_NECK, pull=(0.003, 0.022, -0.068))),
    "left": (cradle, dict(point=(0, 0.074, -0.275), turn=UNDER)),
    "magazine": (pinch, dict(turn=((-0.2, -0.8, -0.5), (0.75, 0.1, -0.5)), rest=EASY, goals={THUMB: (0.010, 0.022, -0.146), INDEX: (-0.010, 0.030, -0.172), MIDDLE: (-0.010, 0.024, -0.150), RING: (-0.010, 0.018, -0.128)})),
    "knob": (pinch, dict(turn=((0.94, -0.30, 0.14), (0.27, 0.94, 0.21)), rest=EASY, goals={THUMB: (0.034, 0.066, -0.1205), INDEX: (0.034, 0.068, -0.1345), MIDDLE: (0.041, 0.056, -0.133)})),  # 노리쇠 손잡이를 뒤에서 엄지, 앞에서 두 손가락으로
}
GRIPS = {
    "stone_axe": {"right": AXE},
    "stone_pickaxe": {"right": AXE},
    "knife": {"right": (handle, dict(ob=34))},
    "pipe": {"right": AXE},
    "wood_club": {"right": AXE},
    "hammer": {"right": AXE},
    "broom": {"right": AXE},
    "paint_brush": {"right": (handle, dict(ob=32))},
    "pipe_bomb": {"right": (handle, dict(ob=18))},
    "signal_smoke": {"right": (handle, dict(ob=18, roll=-20))},
    "fishing_rod": {"right": (handle, dict(z=0.02, ob=60, roll=-15))},
    "iron_axe": {"right": AXE, "left": (handle, dict(z=0.105, ob=30))},
    "iron_pickaxe": {"right": AXE, "left": (handle, dict(z=0.13, ob=30))},
    "fire_axe": {"right": AXE, "left": (handle, dict(z=0.13, ob=30))},
    "barbed_bat": {"right": AXE, "left": (handle, dict(z=0.105, ob=30))},
    "saw_bat": {"right": AXE, "left": (handle, dict(z=0.105, ob=30))},
    "watering_can": {"right": (handle, dict(ob=20, roll=270))},
    "spear": {"right": (handle, dict(ob=60, roll=280)), "left": (handle, dict(z=-0.30, ob=50, roll=340)), "throw": (handle, dict(mid=(0, 0, 0), way=(0, 0.001, 1), ob=12))},  # throw = 어깨 위로 들어 던질 때(엄지가 뒤로)
    "building_plan": {"right": PLAN, "left": PLAN},
    "pistol": {
        "right": (trigger, dict(web=(0, 0.020, 0.004), lean=6.5, pull=(0.002, 0.018, -0.0815), thumb=(-0.017, 0.024, -0.040))),
        "left": (over, dict(turn=Rotation.from_quat([-0.0714, 0.0511, -0.13299, 0.98722]).as_matrix(), at=(0.045, -0.018, 0.046), thumb=(0.018, 0.026, -0.080))),
        "magazine": (pinch, dict(turn=((-0.1, -0.45, -0.88), (0.95, 0.1, -0.2)), rest=EASY, goals={THUMB: (0.0115, -0.054, -0.002), INDEX: (-0.0115, -0.053, -0.012), MIDDLE: (-0.0115, -0.055, 0.008)})),  # 탄창 바닥판
    },
    "smg": {
        "right": (trigger, dict(web=(0, 0.032, 0.016), lean=12.7, pull=(0.002, 0.034, -0.053), thumb=(-0.019, 0.026, -0.018))),
        "left": (cradle, dict(point=(0, 0.070, -0.265), turn=UNDER, thick=0.036, straight=95, wrap=0.04)),
        "magazine": (handle, dict(mid=(0, -0.050, -0.131), way=(0, 1, -0.107), ob=16, roll=-15)),
    },
    "crossbow": {
        "right": (trigger, dict(web=(0, 0.014, 0.036), lean=16, pull=(0.002, 0.012, -0.048), thumb=(-0.018, 0.012, -0.004))),
        "left": (cradle, dict(point=(0, 0.018, -0.26), turn=UNDER, thick=0.043)),
        "magazine": (pinch, dict(turn=((0.86, 0.49, -0.12), (-0.3, 0.68, 0.67)), rest=EASY, goals={THUMB: (-0.004, 0.077, -0.131), INDEX: (0.004, 0.077, -0.156), MIDDLE: (0.010, 0.075, -0.150)})),  # 시위와 볼트를 집는 손(왼쪽 위에서)
    },
    "rifle": RIFLE,
    "sniper_rifle": RIFLE,
    "shotgun": {
        "right": (stock, dict(point=(0, 0.022, 0.045), turn=RIFLE_NECK, pull=(0.003, 0.028, -0.072))),
        "left": (cradle, dict(point=(0, 0.046, -0.325), turn=UNDER, thick=0.040, straight=95, wrap=0.03)),
        "magazine": (pinch, dict(turn=((-0.2, -0.85, -0.45), (0.8, 0.05, -0.5)), rest=EASY, goals={THUMB: (0.010, 0.012, -0.098), INDEX: (-0.010, 0.014, -0.128), MIDDLE: (-0.010, 0.012, -0.106)})),
    },
    "bow": {
        "left": (handle, dict(mid=(0, -0.048, 0), way=(0, 1, 0), ob=20, roll=0)),
        "right": (hook, dict(bends=((0, 8, 72, 38, 0), (0, 12, 72, 38, 0), (0, 14, 70, 38, 0), (0, 40, 60, 35, 0)), thumb=(-10, 20, 25, 25, -20), gaps=(0.015, -0.013, -0.034))),
    },
    "rim": {"right": BAR},
    "pole": {"right": BAR},
    "bare": {
        "fist": (relaxed, dict(bends=((40, 5, 45, 12, -31), (1, 84, 100, 62, 0), (0, 86, 101, 62, 0), (-1, 87, 99, 60, 0), (-2, 88, 96, 58, 0)))),  # 엄지가 검지와 중지의 가운데 마디를 덮는다
        "loose": (relaxed, dict(bends=((8, 8, 15, 22, -5), (3, 28, 34, 18, 0), (0, 34, 40, 21, 0), (-2, 40, 44, 23, 0), (-5, 44, 44, 24, 0)))),
    },
}
BARS = {"rim": 0.0145, "pole": 0.021}  # 손잡이 막대의 반지름(m): 운전대, 노·조종간·레버


# ---------------------------------------------------------------- 풀기

def cylinder(radius, half=0.2, sides=24):
    a = np.arange(sides) * 2 * np.pi / sides
    ring = np.stack([np.cos(a) * radius, np.zeros(sides), -np.sin(a) * radius], 1)
    pos = np.concatenate([ring - [0, half, 0], ring + [0, half, 0], [[0, -half, 0], [0, half, 0]]])
    i = np.arange(sides)
    j = (i + 1) % sides
    n = sides * 2
    return pos, np.concatenate([np.stack([i, j, j + sides], 1), np.stack([i, j + sides, i + sides], 1), np.stack([j, i, np.full(sides, n)], 1), np.stack([i + sides, j + sides, np.full(sides, n + 1)], 1)])


def box(lo, hi):
    pos = np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    return pos, np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def load(folder, name):
    """물건의 메시. 막대와 맨손(손바닥만 남긴 손)은 여기서 만든다."""
    if name in BARS:
        return cylinder(BARS[name])
    if name == "bare":
        return hand.pos, hand.tri[(hand.wei[:, HAND][hand.tri] > 0.5).all(1)]
    if name == "building_plan":  # 종이는 얇아서 손가락이 뚫고 지나가므로 두루마리 앞면까지 메운 판으로 친다
        rolls = [cylinder(0.017, 0.15, 16) for _ in range(2)]
        return merged(merged((rolls[0][0] - [0.185, 0, 0], rolls[0][1]), (rolls[1][0] + [0.185, 0, 0], rolls[1][1])), box((-0.18, -0.125, -0.002), (0.18, 0.125, 0.015)))
    b = open(os.path.join(folder, name + ".bin"), "rb").read()
    n, m = struct.unpack("<II", b[:8])
    pos = np.frombuffer(b, "<f4", n * 3, 8).reshape(-1, 3).astype(float)
    return pos, np.frombuffer(b, "<i4", m, 8 + n * 12).reshape(-1, 3)[:, ::-1].astype(np.int64)


def string():
    """시위(원점을 지나는 Y축)와 거기 건 화살."""
    line, shaft_ = cylinder(0.0022, 0.3, 8), cylinder(0.0055, 0.35, 8)
    return merged(line, (shaft_[0] @ rot((1, 0, 0), -90 * DEG).T - [0, 0, 0.35], shaft_[1]))


def mirrored(item):
    return item[0] * MIRROR, item[1][:, ::-1]


def merged(a, b):
    return np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1] + len(a[0])])


def grip(folder, name, side, right=None):
    """물건 하나를 손 하나로 쥔다. right = 먼저 쥔 오른손(겹쳐 쥐는 왼손만)."""
    way, how = GRIPS[name][side]
    item = load(folder, name)
    if side in ("left", "magazine"):
        item = mirrored(item)
    near = how.get("point", how.get("web", how.get("mid", (0, 0, how.get("z", 0)))))
    if "goals" in how:
        near = np.mean(list(how["goals"].values()), 0)
    if way is hook:
        item = string()
    if way is over:
        item = merged(item, mirrored((right.out(right.skin()), hand.tri)))
    return way(item, Shape(*item, np.array(near, float)), right, **how)


def bake(mesh, q, others):
    """그 자세에서 정점마다 하늘이 열린 정도(0~1). others = 가리는 것들(손 좌표의 메시)."""
    posed = mesh.bend(q)
    pos, nor = mesh.skin(posed), mesh.skin_normals(posed)
    scene = (pos, mesh.tri)
    for o in others:
        scene = merged(scene, o)
    clear = 1 - igl.ambient_occlusion(np.asfortranarray(scene[0]), np.asfortranarray(scene[1]), np.asfortranarray(pos + nor * 0.0004), np.asfortranarray(nor), RAYS)
    key = np.unique((mesh.pos * 1e5).round().astype(np.int64), axis=0, return_inverse=True)[1].ravel()  # 이음매에서 갈라진 정점은 하나로
    edge = key[np.concatenate([mesh.tri[:, [0, 1]], mesh.tri[:, [1, 2]], mesh.tri[:, [2, 0]]])]
    n = key.max() + 1
    out = np.bincount(key, clear, n) / np.bincount(key, minlength=n)
    for _ in range(2):  # 빛줄기 수가 적어 생긴 얼룩을 고른다
        near = np.bincount(edge[:, 0], out[edge[:, 1]], n) + np.bincount(edge[:, 1], out[edge[:, 0]], n)
        out = (out + near / np.maximum(np.bincount(edge.ravel(), minlength=n), 1)) / 2
    return 1 - (1 - out[key]) * wrist_fade(mesh)


def wrist_fade(mesh):
    """그늘이 손목에서 옅어지는 정도: 아래팔에는 구운 그늘이 없어서, 이음매에 금이 보이지 않게 한다."""
    z = mesh.pos[:, 2]
    k = np.clip((z.max() - z) / 0.035, 0, 1)
    return k * k * (3 - 2 * k)


def solve(job):
    folder, name = job
    got = {}
    for side in GRIPS[name]:
        got[side] = grip(folder, name, side, got.get("right"))
    out = {}
    for side, g in got.items():
        others = [] if name == "bare" else [((g.shape.pos - g.at) @ g.turn, g.shape.tri)]
        if name == "pistol" and side == "right":  # 겹쳐 쥔 왼손도 가린다
            left = got["left"]
            p, t = mirrored((left.out(left.skin()), hand.tri))
            others.append(((p - g.at) @ g.turn, t))
        out[side] = dict(at=g.at, turn=g.turn, q=g.q, report=g.report(), shade=[bake(m, g.q, others) for m in (hand, glove)])
    return name, out


GRIP_FILE = os.path.join(REPO, "data/grips.json")
SHADE_FILES = [os.path.join(REPO, "assets/textures/hands/%s_shade.png" % n) for n in ("palm", "glove")]


def read():
    """지금 있는 결과 → {물건: {손: 값}}, {(물건, 손): [맨손 그늘, 장갑 그늘]}. 손 모델이 바뀌었으면 처음부터."""
    if not all(os.path.exists(f) for f in [GRIP_FILE, *SHADE_FILES]):
        return {}, {}
    table = json.load(open(GRIP_FILE))
    count = table.pop("_shades", 0)
    sheets = [np.asarray(Image.open(f)) for f in SHADE_FILES]
    if not count or any(len(p) != count * -(-len(m.pos) // SHADE_COLUMNS) for p, m in zip(sheets, (hand, glove))):
        return {}, {}
    rows = [p.reshape(count, -1) / 255 for p in sheets]
    return table, {(n, k): [r[v["shade"]] for r in rows] for n, h in table.items() for k, v in h.items()}


def write(table, shades):
    order = [(n, k) for n in GRIPS for k in GRIPS[n]]
    for i, (n, k) in enumerate(order):
        table[n][k]["shade"] = i
    with open(GRIP_FILE, "w") as f:
        rows = ["\t%s: {%s}" % (json.dumps(n), ", ".join("%s: %s" % (json.dumps(k), json.dumps(table[n][k])) for k in GRIPS[n])) for n in GRIPS]
        f.write('{\n\t"_shades": %d,\n%s\n}\n' % (len(order), ",\n".join(rows)))
    for i, m in enumerate((hand, glove)):
        sheet = np.ones((len(order), -(-len(m.pos) // SHADE_COLUMNS) * SHADE_COLUMNS))
        for j, key in enumerate(order):
            t = shades[key][i]
            sheet[j, :len(t)] = t
        Image.fromarray((sheet.reshape(-1, SHADE_COLUMNS) * 255).round().clip(0, 255).astype(np.uint8), "L").save(SHADE_FILES[i])


def main():
    folder = sys.argv[1]
    only = [a[7:].split(",") for a in sys.argv[2:] if a.startswith("--only=")]
    table, shades = read()
    with ProcessPoolExecutor(4) as pool:
        for name, hands in pool.map(solve, [(folder, n) for n in (only[0] if only else GRIPS)]):
            table[name] = {}
            for side, g in hands.items():
                near, deep, area = g["report"]
                print(f"{name:14} {side:8} 틈(엄지~새끼 mm) {near} 가장 깊이 {deep} 닿은 넓이 {area}cm²", flush=True)
                table[name][side] = {"at": g["at"].round(5).tolist(), "turn": Rotation.from_matrix(g["turn"]).as_quat().round(5).tolist(), "fingers": np.degrees(g["q"]).round(1).tolist()}
                shades[name, side] = g["shade"]
    missing = [n for n in GRIPS if n not in table]
    if missing:
        print("아직 풀지 않은 물건:", ",".join(missing))
        return
    write(table, shades)


if __name__ == "__main__":
    main()
