"""기지에서 일하는 사람의 동작(work_*)을 anims.glb에 덧붙인다. 원본 동작 파일 없이, 이미 들어 있는 걷기·서기·웅크리기에서 다리를 가져오고 팔은 직접 그린다.

사용: python -I make_work_anims.py anims.glb   (같은 이름이 이미 있으면 새로 바꾼다. make_anims.py를 다시 돌린 뒤에도 한 번 돌릴 것)
"""
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rig import BONES, INDEX, PAR, frame, quat, rot, unit, write_glb

FPS = 30
PATH = sys.argv[1]
I = INDEX
N = len(BONES)
FWD, UP, LEFT = np.array([0.0, 0, 1]), np.array([0.0, 1, 0]), np.array([1.0, 0, 0])
KIND = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}
DTYPE = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}


def read(path):
    data = open(path, "rb").read()
    n = struct.unpack_from("<I", data, 12)[0]
    g = json.loads(data[20:20 + n])
    body = data[28 + n:]
    blobs = []
    for a in g["accessors"]:
        v = g["bufferViews"][a["bufferView"]]
        k = KIND[a["type"]]
        x = np.frombuffer(body, DTYPE[a["componentType"]], a["count"] * k, v.get("byteOffset", 0))
        blobs.append((x if k == 1 else x.reshape(-1, k), a["type"], v.get("target")))
    return g, blobs


def matrices(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_matrix()


G, BLOBS = read(PATH)
REST = np.tile(np.eye(4), (N, 1, 1))
for _i in range(N):
    _l = np.eye(4)
    _l[:3, :3] = matrices(np.array(G["nodes"][_i]["rotation"]))
    _l[:3, 3] = G["nodes"][_i]["translation"]
    REST[_i] = _l if PAR[_i] < 0 else REST[PAR[_i]] @ _l


class Clip:
    """rot: 프레임 × 뼈 × 3 × 3(몸 공간 회전), hip: 프레임 × 3."""

    def __init__(self, r, hip):
        self.rot, self.hip = r, hip

    def __len__(self):
        return len(self.hip)

    def positions(self):
        p = np.zeros((len(self), N, 3))
        p[:, 0] = self.hip
        for i in range(1, N):
            off = np.linalg.inv(REST[PAR[i]]) @ REST[i]
            p[:, i] = p[:, PAR[i]] + self.rot[:, PAR[i]] @ off[:3, 3]
        return p

    def turn(self, bone, r):
        r = np.broadcast_to(r, (len(self), 3, 3))
        for b in below(I[bone]):
            self.rot[:, b] = r @ self.rot[:, b]
        return self


def below(i):
    out = [i]
    for k in range(i + 1, N):
        if PAR[k] in out:
            out.append(k)
    return out


def clip(name):
    a = next(x for x in G["animations"] if x["name"] == name)
    hip, local = None, [None] * N
    for c in a["channels"]:
        x = BLOBS[a["samplers"][c["sampler"]]["output"]][0].astype(float)
        if c["target"]["path"] == "translation":
            hip = x
        else:
            local[c["target"]["node"]] = matrices(x)
    out = np.zeros((len(hip), N, 3, 3))
    for i in range(N):
        out[:, i] = local[i] if PAR[i] < 0 else out[:, PAR[i]] @ local[i]
    return Clip(out, hip.copy())


def held(name, count):
    """한 동작의 첫 자세로 count 프레임."""
    c = clip(name)
    return Clip(np.repeat(c.rot[:1], count, 0), np.repeat(c.hip[:1], count, 0))


def reach(c, side, target, pole, hand=None):
    """손목을 target(프레임 × 3, 몸 공간)에 둔다. pole = 팔꿈치가 향할 쪽, hand = 손 축(3×3 또는 프레임 × 3 × 3)."""
    ua, la, ha = (I[f"{b}.{side}"] for b in ("UpperArm", "LowerArm", "Hand"))
    root = c.positions()[:, ua]
    l1, l2 = (np.linalg.norm(REST[b][:3, 3] - REST[a][:3, 3]) for a, b in ((ua, la), (la, ha)))
    d = np.broadcast_to(target, root.shape) - root
    dist = np.clip(np.linalg.norm(d, axis=1), 0.12, (l1 + l2) * 0.985)
    d = unit(d)
    cos = np.clip((l1 ** 2 + dist ** 2 - l2 ** 2) / (2 * l1 * dist), -1, 1)
    pole = np.broadcast_to(np.asarray(pole, float), root.shape)
    away = unit(pole - d * np.sum(d * pole, -1, keepdims=True))
    elbow = root + d * (l1 * cos)[:, None] + away * (l1 * np.sqrt(1 - cos ** 2))[:, None]
    wrist = root + d * dist[:, None]
    hinge = np.cross(unit(elbow - root), unit(wrist - elbow))
    fingers = {b: np.linalg.inv(c.rot[:, ha]) @ c.rot[:, b] for b in below(ha)}
    c.rot[:, ua] = frame(elbow - root, hinge)
    c.rot[:, la] = frame(wrist - elbow, hinge)
    if hand is None:
        base = np.linalg.inv(REST[la][:3, :3]) @ REST[ha][:3, :3]
        h = c.rot[:, la] @ base
    else:
        h = np.broadcast_to(hand, (len(c), 3, 3))
    for b, r in fingers.items():
        c.rot[:, b] = h @ r
    return c


def curl(c, side, amount):
    ha = I[f"Hand.{side}"]
    sign = -1.0 if side == "R" else 1.0
    base = np.linalg.inv(REST[ha][:3, :3])
    for b, k in (("Middle1", 1.0), ("Middle2", 2.0)):
        b = I[f"{b}.{side}"]
        c.rot[:, b] = c.rot[:, ha] @ rot([sign, 0, 0], amount * k) @ (base @ REST[b][:3, :3])
    for b in ("Thumb1", "Thumb2"):
        i = I[f"{b}.{side}"]
        c.rot[:, i] = c.rot[:, ha] @ (base @ REST[i][:3, :3])
    return c


def lean(c, deg, twist=0.0, lift=0.0):
    """허리를 deg만큼 숙이고 twist만큼 튼다(프레임마다 다르게도). lift = 고개를 드는 각도."""
    n = len(c)
    deg, twist, lift = (np.broadcast_to(np.asarray(x, float), n) for x in (deg, twist, lift))
    for b in ("Abdomen", "Chest", "Torso"):
        c.turn(b, np.stack([rot(UP, twist[k] / 3) @ rot(LEFT, deg[k] / 3) for k in range(n)]))
    c.turn("Neck", np.stack([rot(LEFT, -lift[k]) for k in range(n)]))
    return c


def keys(n, points):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(np.array([p[0] for p in points], float), np.array([np.asarray(p[1], float) for p in points]))(np.linspace(0, 1, n))


def shoulder(c, side):
    return c.positions()[:, I[f"UpperArm.{side}"]]


def out(side):
    return LEFT * (1.0 if side == "L" else -1.0)


def hang(c, swing=None):
    """팔을 옆으로 편히 내린다. swing = 다리와 엇갈려 흔들 거리(m)."""
    foot = c.positions()
    for s, o in (("L", "R"), ("R", "L")):
        t = shoulder(c, s) + UP * -0.5 + out(s) * 0.09 + FWD * 0.05
        if swing is not None:
            ahead = foot[:, I[f"Foot.{o}"], 2] - foot[:, I[f"Foot.{s}"], 2]
            ahead = ahead / max(np.abs(ahead).max(), 1e-6) * swing
            t = t + FWD * ahead[:, None] + UP * (np.abs(ahead) * 0.18)[:, None]
        reach(c, s, t, out(s) * 0.5 - FWD, None)
        curl(c, s, 20)
    return c


# ---------------------------------------------------------------- 동작

def straight(c, k=0.8):
    """허리 위를 쉬는 자세 쪽으로 편다(총을 겨누던 기울기를 없앤다)."""
    from scipy.spatial.transform import Rotation
    for b in ("Abdomen", "Chest", "Torso", "Neck", "Head"):
        r = c.rot[:, I[b]]
        d = REST[I[b]][:3, :3] @ np.swapaxes(r, 1, 2)
        c.turn(b, Rotation.from_rotvec(Rotation.from_matrix(d).as_rotvec() * k).as_matrix())
    return c


def idle():
    return hang(clip("stand"))


def walk():
    return hang(straight(clip("pistol_walk")), 0.2)


def run():
    c = lean(straight(clip("pistol_run")), 8, 0, 4)
    p = c.positions()
    for s, o in (("L", "R"), ("R", "L")):
        ahead = p[:, I[f"Foot.{o}"], 2] - p[:, I[f"Foot.{s}"], 2]
        ahead = (ahead / np.abs(ahead).max())[:, None]
        reach(c, s, shoulder(c, s) + out(s) * 0.04 + UP * (-0.24 + 0.1 * ahead) + FWD * (0.14 + 0.2 * ahead), out(s) * 0.4 - FWD - UP * 0.3)
        curl(c, s, 42)
    return c


BOX_HALF = 0.19


def carry():
    """상자를 두 손으로 안고 걷는다(상자는 게임이 붙인다)."""
    c = lean(straight(clip("pistol_walk")), -5)
    mid = c.positions()[:, I["Torso"]] + FWD * 0.36 + UP * -0.26
    for s in "LR":
        hand = frame(FWD * 0.9 - out(s) * 0.15 + UP * 0.1, UP * -1.0)
        reach(c, s, mid + out(s) * (BOX_HALF + 0.03) - FWD * 0.09 - UP * 0.08, out(s) * 0.7 - UP - FWD * 0.4, hand)
        curl(c, s, 14)
    return c


def grip(shaft):
    """막대(shaft = 머리 쪽 방향, 프레임 × 3)를 쥔 오른손 축: 권총 쥔 자리와 같은 규칙(물건의 위 = 막대)."""
    y = np.cross(shaft, np.broadcast_to(LEFT, shaft.shape))
    return frame(y, -shaft)


def chop():
    """도끼·곡괭이를 두 손으로 어깨 위에서 내리친다. 45%쯤에 닿는다."""
    n = 43
    c = held("stand", n)
    c.hip = c.hip + UP * keys(n, [(0, 0), (0.3, 0.01), (0.47, -0.07), (0.62, -0.06), (1, 0)])[:, None]
    legs(c, "stand", 0.2)
    lean(c, keys(n, [(0, 4), (0.3, -10), (0.47, 26), (0.62, 24), (1, 4)]), keys(n, [(0, -8), (0.3, -28), (0.47, 14), (0.62, 12), (1, -8)]), keys(n, [(0, 0), (0.47, 8), (1, 0)]))
    mid = (shoulder(c, "L") + shoulder(c, "R")) / 2
    path = keys(n, [(0, [-0.06, -0.38, 0.34]), (0.3, [-0.2, 0.1, 0.12]), (0.4, [-0.08, 0.1, 0.42]), (0.47, [0.02, -0.34, 0.5]), (0.62, [0.02, -0.36, 0.48]), (1, [-0.06, -0.38, 0.34])])
    angle = keys(n, [(0, 45), (0.3, -50), (0.4, 35), (0.47, 98), (0.62, 100), (1, 45)])
    shaft = np.stack([rot(LEFT, a) @ UP for a in angle])
    at = mid + path
    hand = grip(shaft)
    reach(c, "R", at - hand[:, :, 1] * 0.085, -LEFT * 0.8 - UP * 0.5, hand)
    left = frame(np.cross(shaft, np.broadcast_to(LEFT, shaft.shape)) - LEFT * 0.4, -shaft)
    reach(c, "L", at - shaft * 0.17 - left[:, :, 1] * 0.085, LEFT * 0.8 - UP * 0.5, left)
    curl(c, "R", 50)
    return curl(c, "L", 50)


def legs(c, _name, apart):
    """골반을 낮춘 만큼 무릎을 굽혀 발을 제자리에 둔다. apart = 앞뒤로 벌리는 폭."""
    base = clip("stand").positions()[0]
    for s, z in (("L", apart), ("R", -apart * 0.6)):
        ul, ll, ft = (I[f"{b}.{s}"] for b in ("UpperLeg", "LowerLeg", "Foot"))
        root = c.positions()[:, ul]
        goal = base[ft] + FWD * z + out(s) * 0.03
        l1, l2 = (np.linalg.norm(REST[b][:3, 3] - REST[a][:3, 3]) for a, b in ((ul, ll), (ll, ft)))
        d = goal - root
        dist = np.clip(np.linalg.norm(d, axis=1), 0.2, (l1 + l2) * 0.998)
        d = unit(d)
        cos = np.clip((l1 ** 2 + dist ** 2 - l2 ** 2) / (2 * l1 * dist), -1, 1)
        fwd = FWD + out(s) * 0.15
        away = unit(fwd - d * np.sum(d * fwd, -1, keepdims=True))
        knee = root + d * (l1 * cos)[:, None] + away * (l1 * np.sqrt(1 - cos ** 2))[:, None]
        foot = c.rot[:, ft].copy()
        c.rot[:, ul] = frame(knee - root, np.broadcast_to(LEFT, root.shape))
        c.rot[:, ll] = frame(root + d * dist[:, None] - knee, np.broadcast_to(LEFT, root.shape))
        c.rot[:, ft] = foot
    return c


def hands_at(c, points, pole_down=1.0):
    """두 손을 [(시각, 왼손, 오른손)] 점을 따라 움직인다(어깨 가운데 기준)."""
    n = len(c)
    mid = (shoulder(c, "L") + shoulder(c, "R")) / 2
    for s, k in (("L", 1), ("R", 2)):
        reach(c, s, mid + keys(n, [(p[0], p[k]) for p in points]), out(s) * 0.8 - UP * pole_down - FWD * 0.2)
        curl(c, s, 30)
    return c


def low():
    """쪼그려 앉아 손으로 흙이나 낮은 곳을 만진다."""
    n = 61
    c = held("pistol_crouch", n)
    straight(c, 1.0)
    lean(c, keys(n, [(0, 34), (0.5, 40), (1, 34)]), keys(n, [(0, -8), (0.5, 8), (1, -8)]), 4)
    return hands_at(c, [(0, [0.16, -0.42, 0.28], [-0.12, -0.46, 0.36]), (0.25, [0.12, -0.48, 0.34], [-0.16, -0.38, 0.3]), (0.5, [0.14, -0.44, 0.38], [-0.18, -0.47, 0.32]),
                        (0.75, [0.18, -0.37, 0.3], [-0.12, -0.48, 0.38]), (1, [0.16, -0.42, 0.28], [-0.12, -0.46, 0.36])])


def busy():
    """허리 높이의 것(불 위의 냄비, 기계, 상자)을 두 손으로 만진다."""
    n = 73
    c = held("stand", n)
    lean(c, keys(n, [(0, 15), (0.5, 19), (1, 15)]), keys(n, [(0, -5), (0.5, 6), (1, -5)]), -4)
    return hands_at(c, [(0, [0.15, -0.36, 0.36], [-0.13, -0.32, 0.4]), (0.25, [0.13, -0.33, 0.4], [-0.05, -0.36, 0.42]), (0.5, [0.17, -0.37, 0.36], [-0.16, -0.36, 0.44]),
                        (0.75, [0.1, -0.33, 0.42], [-0.18, -0.31, 0.36]), (1, [0.15, -0.36, 0.36], [-0.13, -0.32, 0.4])])


def hammer():
    """벽을 망치로 두드린다: 오른손이 망치, 왼손은 짚는다. 0.7초에 한 번."""
    n = 22
    c = held("stand", n)
    lean(c, keys(n, [(0, 6), (0.35, 1), (0.6, 10), (1, 6)]), keys(n, [(0, -4), (0.35, -14), (0.6, 6), (1, -4)]), 0)
    mid = (shoulder(c, "L") + shoulder(c, "R")) / 2
    angle = keys(n, [(0, 30), (0.35, -30), (0.6, 78), (0.7, 74), (1, 30)])
    shaft = np.stack([rot(LEFT, a) @ UP for a in angle])
    hand = grip(shaft)
    at = mid + keys(n, [(0, [-0.16, -0.08, 0.36]), (0.35, [-0.22, 0.06, 0.24]), (0.6, [-0.1, -0.06, 0.46]), (0.7, [-0.1, -0.06, 0.45]), (1, [-0.16, -0.08, 0.36])])
    reach(c, "R", at - hand[:, :, 1] * 0.085, -LEFT * 0.7 - UP * 0.8, hand)
    reach(c, "L", mid + [0.17, -0.12, 0.5], LEFT * 0.7 - UP, frame(UP * 0.9 + FWD * 0.3, LEFT))
    curl(c, "L", 6)
    return curl(c, "R", 50)


def lie():
    """반듯이 누운 자세(누이는 것은 게임이 몸을 돌려서 한다). 숨만 쉰다."""
    n = 121
    c = straight(held("stand", n), 1.0)
    p = c.positions()
    breath = np.sin(np.linspace(0, 2 * np.pi, n))
    c.turn("Chest", np.stack([rot(LEFT, -0.7 * b) for b in breath]))
    mid = p[:, I["Torso"]]
    for s, up in (("L", 0.0), ("R", 0.04)):
        reach(c, s, mid + UP * (-0.26 + up) + out(s) * 0.05 + FWD * (0.17 + 0.006 * breath)[:, None], out(s) - FWD * 0.3, frame(-out(s) + UP * -0.15, FWD * 0.1 - UP))
        curl(c, s, 12)
    return c


# ---------------------------------------------------------------- 함께 지내는 사람: 비질·물주기·장전·앉기·쓰러져 버티기

BROOM = 1.12  # 오른손이 쥔 곳에서 빗자루 끝까지(tools/art/build_crew.gd와 같은 값)


def sweep():
    """두 손으로 빗자루를 쥐고 오른쪽에서 왼쪽으로 쓸고, 살짝 들어 되돌아온다."""
    n = 61
    c = held("stand", n)
    c.hip = c.hip + UP * keys(n, [(0, -0.03), (0.5, -0.05), (1, -0.03)])[:, None]
    legs(c, "stand", 0.12)
    lean(c, keys(n, [(0, 15), (0.45, 20), (0.6, 19), (1, 15)]), keys(n, [(0, -16), (0.5, 15), (0.62, 15), (1, -16)]), 2)
    mid = (shoulder(c, "L") + shoulder(c, "R")) / 2
    tip = keys(n, [(0, [-0.4, 0.03, 0.78]), (0.25, [-0.05, 0.02, 0.9]), (0.5, [0.38, 0.03, 0.8]), (0.62, [0.36, 0.13, 0.76]), (0.8, [-0.05, 0.15, 0.84]), (0.93, [-0.38, 0.1, 0.78]), (1, [-0.4, 0.03, 0.78])])
    top = mid + keys(n, [(0, [-0.13, -0.27, 0.3]), (0.5, [-0.03, -0.26, 0.32]), (0.8, [-0.08, -0.2, 0.32]), (1, [-0.13, -0.27, 0.3])])
    shaft = unit(tip - top)
    at = tip - shaft * BROOM
    hand = grip(shaft)
    reach(c, "R", at - hand[:, :, 1] * 0.085, -LEFT * 0.8 - UP * 0.6, hand)
    left = frame(np.cross(shaft, np.broadcast_to(LEFT, shaft.shape)) - LEFT * 0.4, -shaft)
    reach(c, "L", at + shaft * 0.34 - left[:, :, 1] * 0.085, LEFT * 0.8 - UP * 0.5, left)
    curl(c, "R", 50)
    return curl(c, "L", 50)


def water():
    """물뿌리개를 앞으로 기울여 좌우로 물을 준다."""
    n = 73
    c = held("stand", n)
    lean(c, keys(n, [(0, 13), (0.5, 17), (1, 13)]), keys(n, [(0, -10), (0.5, 9), (1, -10)]), 0)
    mid = (shoulder(c, "L") + shoulder(c, "R")) / 2
    at = mid + keys(n, [(0, [-0.2, -0.36, 0.36]), (0.5, [-0.04, -0.34, 0.42]), (1, [-0.2, -0.36, 0.36])])
    dip = keys(n, [(0, 24), (0.25, 31), (0.5, 25), (0.75, 32), (1, 24)])
    aim = keys(n, [(0, -14), (0.5, 16), (1, -14)])
    spout = np.stack([rot(UP, a) @ rot(LEFT, d) @ FWD for a, d in zip(aim, dip)])
    down = np.cross(spout, np.broadcast_to(LEFT, spout.shape)) * -1.0  # 손가락이 손잡이를 위에서 감싸 아래로
    hand = frame(down, -spout)
    reach(c, "R", at - hand[:, :, 1] * 0.085, -LEFT * 0.7 - FWD * 0.6 - UP * 0.2, hand)
    reach(c, "L", shoulder(c, "L") + UP * -0.42 + LEFT * 0.16 + FWD * 0.16, LEFT * 0.6 - FWD, None)
    curl(c, "R", 55)
    return curl(c, "L", 20)


def reload_gun(base, mag, n):
    """총을 겨눈 자세에서 왼손이 탄창을 빼 허리에 넣고 새것을 꽂은 뒤 제자리로. mag = 탄창 자리(오른손목 기준: 왼쪽, 위, 앞)."""
    c = held(base, n)
    lean(c, keys(n, [(0, 0), (0.2, 5), (0.8, 5), (1, 0)]), 0, keys(n, [(0, 0), (0.2, -9), (0.8, -9), (1, 0)]))
    p = c.positions()
    right = p[:, I["Hand.R"]]
    was = p[:, I["Hand.L"]].copy()
    hand = c.rot[:, I["Hand.L"]].copy()
    at_mag = right + np.asarray(mag, float)
    belt = p[:, 0] + LEFT * 0.2 + UP * 0.04 + FWD * 0.1
    way = keys(n, [(0, 0), (0.12, 1), (0.2, 1), (0.42, 2), (0.52, 2), (0.72, 3), (0.8, 3), (0.95, 4), (1, 4)])
    drop = keys(n, [(0, 0), (0.15, 0), (0.24, 1), (0.6, 1), (0.72, 0.0), (1, 0)])[:, None] * UP * -0.1
    spots = np.stack([was, at_mag, belt, at_mag, was])
    k = np.clip(way.astype(int), 0, 3)
    f = (way - k)[:, None]
    i = np.arange(n)
    reach(c, "L", spots[k, i] * (1 - f) + spots[k + 1, i] * f + drop, LEFT * 0.7 - UP - FWD * 0.3, hand)
    return curl(c, "L", 45)


def reload_rifle():
    return reload_gun("rifle_idle", [0.03, -0.08, 0.14], 67)


def reload_pistol():
    return reload_gun("pistol_idle", [0.02, -0.13, 0.02], 49)


def bend(c, ankle, pole):
    """두 발목을 ankle[왼·오른]에 두고 무릎을 pole 쪽으로 굽힌다(앉기). 발바닥은 바닥에 붙는다."""
    foot0 = clip("stand").rot[0][[I["Foot.L"], I["Foot.R"]]]
    for j, s in enumerate("LR"):
        ul, ll, ft = (I[f"{b}.{s}"] for b in ("UpperLeg", "LowerLeg", "Foot"))
        root = c.positions()[:, ul]
        l1, l2 = (np.linalg.norm(REST[b][:3, 3] - REST[a][:3, 3]) for a, b in ((ul, ll), (ll, ft)))
        d = np.asarray(ankle[j], float) - root
        dist = np.clip(np.linalg.norm(d, axis=1), 0.2, (l1 + l2) * 0.995)
        d = unit(d)
        cos = np.clip((l1 ** 2 + dist ** 2 - l2 ** 2) / (2 * l1 * dist), -1, 1)
        want = np.asarray(pole, float) + out(s) * 0.12
        away = unit(want - d * np.sum(d * want, -1, keepdims=True))
        knee = root + d * (l1 * cos)[:, None] + away * (l1 * np.sqrt(1 - cos ** 2))[:, None]
        side = np.broadcast_to(LEFT, root.shape)
        c.rot[:, ul] = frame(knee - root, side)
        c.rot[:, ll] = frame(root + d * dist[:, None] - knee, side)
        c.rot[:, ft] = foot0[j]
    return c


SEAT = 0.44  # 앉은 자리의 높이


def sit():
    """의자·차 좌석에 앉아 손을 무릎에 둔다. 원점은 발이 닿는 바닥, 엉덩이는 원점에서 0.44m 위."""
    n = 91
    c = straight(held("stand", n), 1.0)
    breath = np.sin(np.linspace(0, 2 * np.pi, n))
    c.hip = np.zeros((n, 3)) + UP * (SEAT + 0.09)
    bend(c, [np.array([0.12, 0.09, 0.46]), np.array([-0.12, 0.09, 0.44])], UP + FWD * 0.4)
    lean(c, -4 + 0.6 * breath, 0, -3 + 0.8 * breath)
    p = c.positions()
    for s in "LR":
        knee = p[:, I[f"LowerLeg.{s}"]]
        reach(c, s, knee + UP * 0.09 - FWD * 0.13, out(s) * 0.7 - UP - FWD * 0.4, frame(FWD - UP * 0.25, UP * -1.0 if s == "R" else UP))
        curl(c, s, 18)
    return c


def downed():
    """쓰러졌지만 버티는 중: 바닥에 앉아 왼손으로 배를 누르고 오른손으로 땅을 짚고 숨을 몰아쉰다."""
    n = 91
    c = straight(held("stand", n), 1.0)
    breath = np.sin(np.linspace(0, 6 * np.pi, n))
    c.hip = np.zeros((n, 3)) + UP * 0.13
    bend(c, [np.array([0.17, 0.09, 0.52]), np.array([-0.16, 0.09, 0.7])], UP + FWD * 0.1)
    lean(c, 16 + 2.0 * breath, keys(n, [(0, -8), (0.5, -5), (1, -8)]), keys(n, [(0, -16), (0.5, -8), (1, -16)]))
    p = c.positions()
    reach(c, "R", p[:, 0] * [1, 0, 1] - LEFT * 0.36 + UP * 0.1 + FWD * 0.02, -LEFT - FWD * 0.6, frame(-LEFT * 0.7 + FWD * 0.5 - UP * 0.12, UP * -1.0))
    curl(c, "R", 6)
    belly = (p[:, I["Abdomen"]] + p[:, I["Chest"]]) / 2
    reach(c, "L", belly + LEFT * 0.11 + FWD * 0.16, LEFT - UP * 0.4, frame(-LEFT + FWD * 0.15, UP))
    return curl(c, "L", 22)


CLIPS = {"work_idle": idle, "work_walk": walk, "work_run": run, "work_carry": carry, "work_chop": chop, "work_low": low, "work_busy": busy, "work_hammer": hammer, "work_lie": lie,
         "work_sweep": sweep, "work_water": water, "work_sit": sit, "work_downed": downed, "rifle_reload": reload_rifle, "pistol_reload": reload_pistol}


def main():
    blobs = list(BLOBS)
    anims = [a for a in G["animations"] if a["name"] not in CLIPS]
    for name, fn in CLIPS.items():
        c = fn()
        n = len(c)
        blobs.append((np.arange(n, dtype=np.float32) / FPS, "SCALAR", None))
        time = len(blobs) - 1
        samplers, channels = [], []
        for i in range(N):
            r = c.rot[:, i] if PAR[i] < 0 else np.swapaxes(c.rot[:, PAR[i]], 1, 2) @ c.rot[:, i]
            q = quat(r)
            for k in range(1, n):
                if np.dot(q[k], q[k - 1]) < 0:
                    q[k] = -q[k]
            blobs.append((q.astype(np.float32), "VEC4", None))
            samplers.append({"input": time, "output": len(blobs) - 1})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": i, "path": "rotation"}})
        blobs.append((c.hip.astype(np.float32), "VEC3", None))
        samplers.append({"input": time, "output": len(blobs) - 1})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": 0, "path": "translation"}})
        anims.append({"name": name, "samplers": samplers, "channels": channels})
        print(f"{name} {(n - 1) / FPS:.2f}s")
    # 바꾼 동작의 옛 자료는 버리고 번호를 다시 매긴다
    used = sorted({s[k] for a in anims for s in a["samplers"] for k in ("input", "output")} | {G["skins"][0]["inverseBindMatrices"]}
                  | {v for m in G["meshes"] for p in m["primitives"] for v in [p["indices"], *p["attributes"].values()]})
    new = {old: k for k, old in enumerate(used)}
    for a in anims:
        for s in a["samplers"]:
            s["input"], s["output"] = new[s["input"]], new[s["output"]]
    G["skins"][0]["inverseBindMatrices"] = new[G["skins"][0]["inverseBindMatrices"]]
    for m in G["meshes"]:
        for p in m["primitives"]:
            p["indices"] = new[p["indices"]]
            p["attributes"] = {k: new[v] for k, v in p["attributes"].items()}
    write_glb(PATH, {"scenes": G["scenes"], "nodes": G["nodes"], "animations": anims, "skins": G["skins"], "meshes": G["meshes"]}, [blobs[k] for k in used])


if __name__ == "__main__":
    main()
