"""좀비가 때리는 동작(z_*)과 사람이 무기를 휘두르는 동작(hit_*)을 anims.glb에 덧붙인다. 원본 동작 파일 없이 이미 든 서기에서 몸을 가져와 직접 그린다.

사용: python make_fight_anims.py anims.glb   (같은 이름이 이미 있으면 새로 바꾼다. make_anims.py·make_work_anims.py를 다시 돌린 뒤에도 한 번 돌릴 것)
좀비 동작(z_*)은 모두 HIT초에 닿는다(game/zombies/zombie.gd의 STRIKE_AT과 같은 값). 사람 동작(hit_*)은 0.25초에 닿는다.
"""
import numpy as np

import make_work_anims as w
from make_work_anims import FWD, I, LEFT, REST, UP, Clip, below, clip, curl, frame, keys, lean, out, reach, shoulder, unit
from rig import rot

HIT = 0.36
N, H, FAST = 28, HIT * w.FPS / 27, 1.0  # 프레임 수, 닿는 진행도, 좀비보다 몇 배 빠르게 때리나


def beat(n, hit):
    """지금부터 만드는 동작의 길이와 닿는 순간(초)."""
    global N, H, FAST
    N, H, FAST = n, hit * w.FPS / (n - 1), HIT / hit


def at(sec):
    return sec / FAST * w.FPS / (N - 1)


def stance(name="z_idle"):
    """서 있는 첫 자세로 N 프레임. 끝나면 서 있는 동작으로 이어진다."""
    c = clip(name)
    return Clip(np.repeat(c.rot[:1], N, 0), np.repeat(c.hip[:1], N, 0))


def step(c, side, stride, hip):
    """side 발을 stride만큼 내디뎠다가 거두고, 엉덩이는 hip[(시각, [옆, 위, 앞])]대로 옮긴다. 두 발은 땅에 붙어 있고 무릎이 굽는다."""
    base = c.positions()[0]
    foot0 = c.rot[0].copy()
    c.hip = c.hip + keys(N, hip)
    move = keys(N, [(0, 0), (at(0.12), 0.1), (at(0.3), 1), (0.62, 1), (0.9, 0), (1, 0)])
    rise = keys(N, [(0, 0), (at(0.12), 0.05), (at(0.21), 0.11), (at(0.3), 0), (0.62, 0), (0.76, 0.06), (0.9, 0), (1, 0)])
    for s in "LR":
        ul, ll, ft = (I[f"{b}.{s}"] for b in ("UpperLeg", "LowerLeg", "Foot"))
        root = c.positions()[:, ul]
        goal = np.repeat(base[ft][None], N, 0)
        if s == side:
            goal = goal + FWD * (stride * move)[:, None] + UP * rise[:, None] + out(s) * 0.03
        l1, l2 = (np.linalg.norm(REST[b][:3, 3] - REST[a][:3, 3]) for a, b in ((ul, ll), (ll, ft)))
        d = goal - root
        dist = np.clip(np.linalg.norm(d, axis=1), 0.2, (l1 + l2) * 0.995)
        d = unit(d)
        cos = np.clip((l1 ** 2 + dist ** 2 - l2 ** 2) / (2 * l1 * dist), -1, 1)
        fwd = FWD + out(s) * 0.2
        away = unit(fwd - d * np.sum(d * fwd, -1, keepdims=True))
        knee = root + d * (l1 * cos)[:, None] + away * (l1 * np.sqrt(1 - cos ** 2))[:, None]
        side_axis = np.broadcast_to(LEFT, root.shape)
        c.rot[:, ul] = frame(knee - root, side_axis)
        c.rot[:, ll] = frame(root + d * dist[:, None] - knee, side_axis)
        pitch = keys(N, [(0, 0), (at(0.2), -14), (at(0.31), 0), (0.7, 0), (0.78, 16), (0.9, 0), (1, 0)]) if s == side else keys(N, [(0, 0), (at(0.3), 24), (0.62, 20), (0.9, 0), (1, 0)])
        for b in below(ft):
            c.rot[:, b] = np.stack([rot(LEFT, p) for p in pitch]) @ foot0[b]
    return c


def hands(c, left, right, start):
    """두 손목이 어깨에서 본 점들을 따라간다. 처음과 끝은 서 있던 자리(start)."""
    for s, pts in (("L", left), ("R", right)):
        if pts is None:
            continue
        path = keys(N, [(0, start[s]), *pts, (1, start[s])])
        reach(c, s, shoulder(c, s) + path, out(s) * 0.8 - UP * 0.55 - FWD * 0.3)
        curl(c, s, 26)
    return c


def rest_hands(c):
    p = c.positions()[0]
    return {s: p[I[f"Hand.{s}"]] - p[I[f"UpperArm.{s}"]] for s in "LR"}


def head(c, turn, nod=0.0):
    turn, nod = (np.broadcast_to(np.asarray(x, float), N) for x in (turn, nod))
    return c.turn("Head", np.stack([rot(UP, turn[k]) @ rot(LEFT, nod[k]) for k in range(N)]))


def claw(lead):
    """앞손을 어깨 뒤로 치켜들며 몸을 틀었다가, 한 발 내디디며 몸무게를 실어 내리긋는다."""
    other = "L" if lead == "R" else "R"
    k = 1.0 if lead == "R" else -1.0
    c = stance()
    start = rest_hands(c)
    step(c, other, 0.34, [(0, [0, 0, 0]), (at(0.17), [-0.03 * k, -0.01, -0.05]), (H, [0.03 * k, -0.08, 0.24]), (0.62, [0.03 * k, -0.07, 0.22]), (1, [0, 0, 0])])
    twist = keys(N, [(0, 0), (at(0.2), -38), (H, 24), (0.58, 38), (1, 0)]) * k
    lean(c, keys(N, [(0, 0), (at(0.2), -10), (H, 20), (0.58, 26), (1, 0)]), twist, keys(N, [(0, 0), (at(0.2), -4), (H, 14), (0.6, 14), (1, 0)]))
    head(c, -twist * 0.65)
    o, i = out(lead), out(other)
    strike = [(at(0.2), o * 0.24 + UP * 0.3 - FWD * 0.12), (at(0.29), o * 0.14 + UP * 0.3 + FWD * 0.34), (H, i * 0.1 + UP * 0.0 + FWD * 0.56), (0.52, i * 0.3 - UP * 0.36 + FWD * 0.3), (0.7, i * 0.16 - UP * 0.44 + FWD * 0.16)]
    guard = [(at(0.2), i * 0.04 - UP * 0.06 + FWD * 0.46), (H, i * 0.12 - UP * 0.26 + FWD * 0.2), (0.6, i * 0.16 - UP * 0.34 + FWD * 0.05)]
    return hands(c, strike if lead == "L" else guard, strike if lead == "R" else guard, start)


def grab():
    """몸을 낮췄다가 두 팔을 벌려 덮치고, 붙잡아 끌어당기며 문다."""
    c = stance()
    start = rest_hands(c)
    step(c, "R", 0.42, [(0, [0, 0, 0]), (at(0.18), [0, -0.09, -0.07]), (H, [0, -0.07, 0.34]), (0.6, [0, -0.08, 0.3]), (1, [0, 0, 0])])
    shake = keys(N, [(0, 0), (H, 0), (0.48, 9), (0.57, -9), (0.66, 6), (0.78, 0), (1, 0)])
    lean(c, keys(N, [(0, 0), (at(0.18), 16), (H, 26), (0.55, 20), (1, 0)]), shake, keys(N, [(0, 0), (at(0.18), 16), (H, 18), (1, 0)]))
    head(c, shake * 1.2, keys(N, [(0, 0), (at(0.18), -14), (H, -20), (0.52, 14), (0.7, 6), (1, 0)]))
    pts = {}
    for s in "LR":
        o = out(s)
        pts[s] = [(at(0.18), o * 0.26 - UP * 0.12 - FWD * 0.02), (at(0.28), o * 0.2 + UP * 0.06 + FWD * 0.38), (H, o * -0.02 + UP * 0.02 + FWD * 0.56), (0.55, o * -0.04 - UP * 0.1 + FWD * 0.36), (0.74, o * 0.0 - UP * 0.2 + FWD * 0.32)]
    return hands(c, pts["L"], pts["R"], start)


def smash():
    """두 팔을 머리 위로 들어 올렸다가 온몸으로 내리찍는다(큰 좀비, 건축물 부수기)."""
    c = stance()
    start = rest_hands(c)
    step(c, "L", 0.3, [(0, [0, 0, 0]), (at(0.22), [0, 0.03, -0.08]), (H, [0, -0.14, 0.2]), (0.6, [0, -0.13, 0.18]), (1, [0, 0, 0])])
    lean(c, keys(N, [(0, 0), (at(0.22), -20), (H, 34), (0.6, 36), (1, 0)]), keys(N, [(0, 0), (at(0.22), 8), (H, -4), (1, 0)]), keys(N, [(0, 0), (at(0.22), -8), (H, 26), (0.6, 22), (1, 0)]))
    pts = {}
    for s in "LR":
        o = out(s)
        pts[s] = [(at(0.12), o * 0.12 + UP * 0.1 + FWD * 0.4), (at(0.23), o * -0.02 + UP * 0.46 + FWD * 0.04), (at(0.3), o * -0.05 + UP * 0.34 + FWD * 0.4), (H, o * -0.06 - UP * 0.1 + FWD * 0.54), (0.6, o * -0.04 - UP * 0.26 + FWD * 0.44)]
    return hands(c, pts["L"], pts["R"], start)


def over_legs(name, top):
    """달리는 다리(name) 위에 때리는 몸(top)을 얹는다."""
    a, b = clip(name), top()
    k = np.arange(N) % (len(a) - 1)
    c = Clip(a.rot[k].copy(), a.hip[k].copy())
    on = keys(N, [(0, 0), (at(0.1), 1), (0.8, 1), (1, 0)])
    from scipy.spatial.transform import Rotation
    for bone in ("Abdomen", "Chest", "Torso", "Neck", "Head", "Shoulder.L", "Shoulder.R", "UpperArm.L", "LowerArm.L", "Hand.L", "UpperArm.R", "LowerArm.R", "Hand.R"):
        turn = b.rot[:, I[bone]] @ np.swapaxes(c.rot[:, I[bone]], 1, 2)
        part = Rotation.from_rotvec(Rotation.from_matrix(turn).as_rotvec() * on[:, None]).as_matrix()
        c.turn(bone, part)
    return c


# ---------------------------------------------------------------- 사람: 도끼·방망이·찌르기와 주먹

def shaft_hands(c, points, both):
    """막대를 쥔 손이 [(시각, 손 자리(어깨 가운데 기준), 옆으로 돈 각도, 앞으로 누운 각도)]를 따라간다. both = 왼손도 자루를 쥔다."""
    mid = (shoulder(c, "L") + shoulder(c, "R")) / 2
    path, yaw, tilt = (keys(N, [(p[0], p[k]) for p in points]) for k in (1, 2, 3))
    turn = np.stack([rot(UP, a) for a in yaw])
    shaft = np.stack([t @ rot(LEFT, b) @ UP for t, b in zip(turn, tilt)])
    side = turn @ LEFT
    grip_at = mid + path
    back = np.cross(shaft, side)
    hand = frame(back, -shaft)
    reach(c, "R", grip_at - hand[:, :, 1] * 0.085, -LEFT * 0.8 - UP * 0.5, hand)
    curl(c, "R", 50)
    if both:
        left = frame(back - side * 0.4, -shaft)
        reach(c, "L", grip_at - shaft * 0.15 - left[:, :, 1] * 0.085, LEFT * 0.8 - UP * 0.5, left)
        curl(c, "L", 50)
    return c


def hit_chop():
    """어깨 위로 들었다가 한 발 내디디며 내리찍는다."""
    beat(25, 0.25)
    c = step(stance("work_idle"), "L", 0.3, [(0, [0, 0, 0]), (at(0.2), [-0.02, 0.0, -0.05]), (H, [0.02, -0.08, 0.18]), (0.6, [0.02, -0.07, 0.16]), (1, [0, 0, 0])])
    lean(c, keys(N, [(0, 0), (at(0.2), -10), (H, 24), (0.55, 26), (1, 0)]), keys(N, [(0, 0), (at(0.2), -30), (H, 16), (0.55, 20), (1, 0)]), keys(N, [(0, 0), (H, 12), (1, 0)]))
    return shaft_hands(c, [(0, [-0.1, -0.3, 0.3], 0, 30), (at(0.2), [-0.2, 0.12, 0.08], -10, -60), (at(0.29), [-0.08, 0.12, 0.4], 0, 30), (H, [0.02, -0.26, 0.52], 6, 96), (0.55, [0.06, -0.36, 0.44], 12, 116), (1, [-0.1, -0.3, 0.3], 0, 30)], True)


def hit_bash():
    """방망이·파이프를 옆에서 크게 돌려 친다."""
    beat(25, 0.25)
    c = step(stance("work_idle"), "L", 0.32, [(0, [0, 0, 0]), (at(0.2), [-0.05, -0.02, -0.06]), (H, [0.03, -0.08, 0.18]), (0.6, [0.05, -0.07, 0.16]), (1, [0, 0, 0])])
    twist = keys(N, [(0, 0), (at(0.2), -48), (H, 14), (0.55, 52), (1, 0)])
    lean(c, keys(N, [(0, 0), (at(0.2), 0), (H, 12), (0.55, 14), (1, 0)]), twist, 0)
    head(c, -twist * 0.7)
    return shaft_hands(c, [(0, [-0.1, -0.28, 0.3], 0, 30), (at(0.2), [-0.3, -0.02, 0.02], -80, 35), (at(0.29), [-0.2, -0.1, 0.32], -60, 84), (H, [0.02, -0.18, 0.46], 4, 92), (0.5, [0.26, -0.2, 0.28], 88, 92), (0.62, [0.26, -0.22, 0.22], 104, 80), (1, [-0.1, -0.28, 0.3], 0, 30)], True)


def hit_jab():
    """칼·창으로 찌르거나 주먹을 내지른다."""
    beat(22, 0.2)
    c = step(stance("work_idle"), "L", 0.28, [(0, [0, 0, 0]), (at(0.18), [-0.02, -0.03, -0.04]), (H, [0.03, -0.09, 0.2]), (0.5, [0.03, -0.08, 0.18]), (1, [0, 0, 0])])
    twist = keys(N, [(0, 0), (at(0.18), -26), (H, 34), (0.5, 30), (1, 0)])
    lean(c, keys(N, [(0, 0), (at(0.18), 4), (H, 15), (0.5, 14), (1, 0)]), twist, 4)
    head(c, -twist * 0.75)
    shaft_hands(c, [(0, [-0.16, -0.28, 0.26], 0, 60), (at(0.18), [-0.24, -0.16, 0.02], 0, 84), (H, [-0.02, -0.06, 0.68], 0, 88), (0.5, [-0.03, -0.08, 0.62], 0, 86), (1, [-0.16, -0.28, 0.26], 0, 60)], False)
    path = keys(N, [(0, [0.05, -0.3, 0.2]), (at(0.18), [-0.02, -0.08, 0.36]), (H, [0.04, -0.2, 0.14]), (1, [0.05, -0.3, 0.2])])
    reach(c, "L", shoulder(c, "L") + path, LEFT * 0.7 - UP - FWD * 0.3)
    return curl(c, "L", 45)


w.CLIPS = {"z_claw_l": lambda: claw("L"), "z_grab": grab, "z_smash": smash,
           "z_attack": lambda: claw("R"), "z_attack_move": lambda: over_legs("z_run", lambda: claw("L")),
           "hit_chop": hit_chop, "hit_bash": hit_bash, "hit_jab": hit_jab}

if __name__ == "__main__":
    w.main()
