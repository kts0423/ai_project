"""네발짐승과 닭의 동작을 식으로 만든다: 발이 땅을 딛는 자리를 정하고 다리를 거꾸로 푼다(IK).

뼈의 쉬는 회전은 모두 0이라 회전 하나가 곧 부모 기준 회전이다. 앞 = +Z, 위 = +Y, 왼쪽 = +X. X축 양의 회전 = 앞이 숙여진다(발은 뒤로).
"""
import numpy as np
from scipy.spatial.transform import Rotation

FPS = 30
TAU = 2 * np.pi


def smooth(x, a=0.0, b=1.0):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def keys(n, points):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator([p[0] for p in points], [p[1] for p in points])(np.linspace(0, 1, n))


class Clip:
    def __init__(self, rig, seconds, loop=True):
        self.bones, self.par, self.rest = rig
        self.i = {b: k for k, b in enumerate(self.bones)}
        self.n = int(round(seconds * FPS)) + 1
        self.t = np.linspace(0, 1, self.n)  # 0~1(반복 동작은 끝 = 처음)
        self.e = np.zeros((self.n, len(self.bones), 3))  # 부모 기준 회전(라디안, XYZ)
        self.move = np.zeros((self.n, 3))

    def turn(self, bone, x=0.0, y=0.0, z=0.0):
        if bone in self.i:
            k = self.i[bone]
            for a, v in enumerate((x, y, z)):
                self.e[:, k, a] += np.radians(v)
        return self

    def rot(self):
        return Rotation.from_euler("YXZ", self.e[:, :, [1, 0, 2]].reshape(-1, 3)).as_matrix().reshape(self.n, -1, 3, 3)

    def world(self):
        r = self.rot()
        g, p = np.zeros_like(r), np.zeros((self.n, len(self.bones), 3))
        for k, b in enumerate(self.bones):
            if self.par[b] is None:
                g[:, k], p[:, k] = r[:, k], self.rest[k] + self.move
            else:
                q = self.i[self.par[b]]
                g[:, k] = g[:, q] @ r[:, k]
                p[:, k] = p[:, q] + (g[:, q] @ (self.rest[k] - self.rest[q]))
        return g, p

    def leg(self, kind, side, dz, dy, cannon, toe):
        """발목 아래 관절(발끝 뼈)을 쉬는 자리에서 (dy, dz)만큼 옮긴 곳에 둔다. cannon·toe = 그 마디의 몸 공간 기울기(도)."""
        names = [f"{kind}{x}.{side}" for x in "ULCT"]
        a, b, c, d = (self.i[x] for x in names)
        g, p = self.world()
        q = self.i[self.par[names[0]]]
        pitch = np.arctan2(g[:, q, 2, 1], g[:, q, 1, 1])  # 부모의 숙임
        R = self.rest
        flat = lambda v: v[..., [1, 2]]
        ang = lambda v: np.arctan2(v[..., 1], v[..., 0])
        U, L, C = flat(R[b] - R[a]), flat(R[c] - R[b]), flat(R[d] - R[c])
        foot = flat(R[d]) + np.stack([np.broadcast_to(dy, self.n), np.broadcast_to(dz, self.n)], 1)
        ca = np.radians(np.broadcast_to(cannon, self.n))
        cr = ang(C) + ca
        ankle = foot - np.linalg.norm(C) * np.stack([np.cos(cr), np.sin(cr)], 1)
        hip = flat(p[:, a])
        v = ankle - hip
        lu, ll = np.linalg.norm(U), np.linalg.norm(L)
        dist = np.clip(np.linalg.norm(v, axis=1), abs(lu - ll) * 1.05 + 1e-4, (lu + ll) * 0.998)
        side_ = np.sign(U[0] * L[1] - U[1] * L[0])  # 무릎이 접히는 쪽(쉬는 자세와 같게)
        k = np.arccos(np.clip((lu * lu + dist ** 2 - ll * ll) / (2 * lu * dist), -1, 1))
        ua = ang(v) - side_ * k
        knee = hip + lu * np.stack([np.cos(ua), np.sin(ua)], 1)
        reach = hip + v / np.linalg.norm(v, axis=1, keepdims=True) * dist[:, None]
        la = ang(reach - knee)
        wrap = lambda x: (x + np.pi) % TAU - np.pi
        gu, gl = wrap(ua - ang(U)), wrap(la - ang(L))
        gt = np.radians(np.broadcast_to(toe, self.n))
        self.e[:, a, 0], self.e[:, b, 0] = wrap(gu - pitch), wrap(gl - gu)
        self.e[:, c, 0], self.e[:, d, 0] = wrap(ca - gl), wrap(gt - ca)
        return self

    def step(self, kind, side, phase, speed, seconds, duty, lift, fold, shift=0.0, sweep=22.0):
        """걸음 하나: 딛는 동안 뒤로 밀려나고(speed), 드는 동안 앞으로 나온다. fold = 들 때 발목을 접는 각도."""
        p = (self.t + phase) % 1.0
        reach = speed * seconds * duty / 2
        s = np.clip((p - duty) / (1 - duty), 0, 1)
        on = p < duty
        z = np.where(on, reach * (1 - 2 * p / duty), reach * (2 * smooth(s, 0.02, 0.98) - 1))
        y = np.where(on, 0, lift * np.sin(np.pi * s ** 0.85) ** 1.3)
        lean = z / max(reach, 1e-6)  # 앞에 있으면 마디가 앞으로 뻗는다
        c = -sweep * lean * np.where(on, 1, 0.6) + np.where(on, 0, fold * np.sin(np.pi * s ** 0.75) ** 1.5)
        heel = np.where(on, smooth(p / duty, 0.72, 1.0) * 26, 0) + np.where(on, 0, fold * 1.25 * np.sin(np.pi * np.clip(s, 0, 1) ** 0.6) + 26 * (1 - smooth(s, 0, 0.3)))
        y = y + np.where(on, smooth(p / duty, 0.72, 1.0), 1 - smooth(s, 0, 0.35)) * lift * 0.12
        return self.leg(kind, side, z + shift, y, c, heel)

    def stand(self, kinds="FH"):
        for k in kinds:
            for s in "LR":
                self.leg(k, s, 0, 0, 0, 0)
        return self


def wave(t, k=1, at=0.0):
    return np.sin(TAU * (t * k + at))


# ---------------------------------------------------------------- 네발짐승

QUADS = {
    # 걷기·속보·뛰기: 속도(m/s), 한 걸음 시간, 딛는 비율, 발 드는 높이, 접는 각도
    "wolf": {"walk": (1.05, 0.95, 0.62, 0.07, 48), "trot": (2.7, 0.56, 0.46, 0.1, 62), "run": (7.6, 0.44, 0.24, 0.14, 80), "neck": -8.0, "graze": 0, "sway": 1.0, "tail": 1.0},
    "bear": {"walk": (1.0, 1.25, 0.66, 0.09, 30), "trot": (2.6, 0.8, 0.52, 0.12, 40), "run": (6.8, 0.6, 0.28, 0.17, 55), "neck": 4.0, "graze": 0, "sway": 2.2, "tail": 0.0},
    "horse": {"walk": (1.5, 1.15, 0.62, 0.13, 45), "trot": (3.7, 0.74, 0.46, 0.22, 65), "run": (10.5, 0.52, 0.22, 0.3, 80), "neck": 0.0, "graze": 0, "sway": 0.8, "tail": 0.6},
}


def neck(c, total, head=0.0):
    """목을 숙인다(+)·든다(-). head = 머리만 더."""
    for b, k in (("Neck", 0.38), ("Neck1", 0.34), ("Neck2", 0.28)):
        c.turn(b, total * k)
    return c.turn("Head", head)


def tail(c, kind, rest, swing=0.0, k=1):
    """꼬리: 늘어뜨림(rest, 도 = 뿌리·마디) + 흔들림."""
    for j, b in enumerate(("Tail", "Tail1", "Tail2", "Tail3")):
        c.turn(b, rest[j], swing * wave(c.t, k, -0.12 * j), 0)
    return c


TAIL = {"wolf": (0, -6, 0, 6), "bear": (0, 0, 0, 0), "horse": (-8, -38, -26, -8)}  # 말: 원본 꼬리는 뒤로 뻗어 있다


def lower_tail(c, kind, swing=3.0, up=0.0, k=1):
    r = [x * (1 - up) for x in TAIL[kind]]
    if kind == "wolf":
        r[0] += 52 * up
    return tail(c, kind, r, swing, k)


def breathing(c, kind, k=1):
    b = wave(c.t, k)
    big = {"wolf": 0.5, "bear": 0.9, "horse": 0.5}[kind]
    c.move[:, 1] += 0.004 * big * b
    c.turn("Chest", 0.6 * big * b)
    return c


def q_idle(rig, kind, look=1.0):
    c = Clip(rig, 5.0)
    breathing(c, kind, 2)
    neck(c, QUADS[kind]["neck"] * 0.5 + 2.5 * wave(c.t), 1.5 * wave(c.t, 2, 0.2))
    turn = keys(c.n, [(0, 0), (0.12, 0), (0.24, 22), (0.42, 20), (0.56, -16), (0.72, -18), (0.86, 0), (1, 0)]) * look
    for b, k in (("Neck1", 0.3), ("Neck2", 0.35), ("Head", 0.35)):
        c.turn(b, 0, turn * k)
    lower_tail(c, kind, 9 if kind == "horse" else 4, 0, 2)
    return c.stand()


def q_walk(rig, kind, gait="walk"):
    q = QUADS[kind]
    v, sec, duty, lift, fold = q[gait]
    v = v / 1.0
    c = Clip(rig, sec)
    trot = gait == "trot"
    k = 2
    c.move[:, 1] = (0.02 if trot else 0.01) * abs(rig[2][0][1]) * wave(c.t, k, 0.1) - 0.015 * rig[2][0][1]
    s = q["sway"]
    c.turn("Body", 0, 2.0 * s * wave(c.t, 1, 0.2), 1.6 * s * wave(c.t, 1, 0.05))
    c.turn("Loin", 0, -1.8 * s * wave(c.t, 1, 0.2), -0.8 * s * wave(c.t, 1, 0.05))
    c.turn("Chest", 0, -1.8 * s * wave(c.t, 1, 0.2), -1.2 * s * wave(c.t, 1, 0.05))
    neck(c, q["neck"] * (0.6 if trot else -1.0 if kind == "wolf" else 1.0) + (1.5 if trot else 3.5) * wave(c.t, 2, 0.3), 1.0 * wave(c.t, 2, 0.6))
    c.turn("Neck1", 0, 1.6 * s * wave(c.t, 1, 0.2))
    lower_tail(c, kind, 5, 0.25 if trot else 0.0)
    order = {"HL": 0.0, "FR": 0.02, "HR": 0.5, "FL": 0.52} if trot else {"HL": 0.0, "FL": 0.75, "HR": 0.5, "FR": 0.25}
    for leg, ph in order.items():
        c.step(leg[0], leg[1], ph, v, sec, duty, lift, fold * (1.0 if leg[0] == "F" else 0.7))
    return c


def q_run(rig, kind):
    """습보(갤럽): 뒷발 둘 → 앞발 둘 → 공중. 등이 접혔다 펴진다."""
    q = QUADS[kind]
    v, sec, duty, lift, fold = q["run"]
    c = Clip(rig, sec)
    h = rig[2][0][1]
    big = {"wolf": 1.25, "bear": 1.15, "horse": 0.6}[kind]
    c.move[:, 1] = h * (0.045 * big * wave(c.t, 1, 0.38) - 0.05)
    c.turn("Body", 6.5 * big * wave(c.t, 1, 0.12))
    c.turn("Loin", 7.0 * (big - 0.35) * wave(c.t, 1, 0.55))
    c.turn("Chest", 5.0 * (big - 0.35) * wave(c.t, 1, 0.55) - 2 * wave(c.t, 1, 0.12))
    neck(c, {"wolf": 10, "bear": 2, "horse": 16}[kind] - 9 * big * wave(c.t, 1, 0.12), (-6 if kind != "horse" else -4) + 3 * wave(c.t, 1, 0.3))
    lower_tail(c, kind, 3, 0.6)
    for leg, ph in {"HL": 0.0, "HR": 0.9, "FL": 0.55, "FR": 0.43}.items():
        c.step(leg[0], leg[1], ph, v, sec, duty, lift, fold * (1.0 if leg[0] == "F" else 0.75), 0.04 * h if leg[0] == "F" else 0.08 * h, 32)
    return c


def q_graze(rig, kind):
    """고개를 땅까지 숙이고 뜯는다(말은 풀, 늑대·곰은 먹이·냄새)."""
    c = Clip(rig, 4.0)
    breathing(c, kind)
    nib = wave(c.t, 6) * keys(c.n, [(0, 1), (0.4, 1), (0.5, 0.2), (0.6, 1), (1, 1)])
    if kind == "horse":
        c.turn("Neck", 34); c.turn("Neck1", 44); c.turn("Neck2", 36); c.turn("Head", -26 + 2 * nib)
        c.turn("Chest", 3)
    else:
        c.turn("Chest", 7)
        c.turn("Neck", 24); c.turn("Neck1", 28); c.turn("Neck2", 24); c.turn("Head", -26 + 3 * nib)
    side = 9 * wave(c.t, 1)
    c.turn("Neck1", 0, side)
    c.turn("Mouth", 5 + 5 * nib)
    lower_tail(c, kind, 10, 0, 2)
    return c.stand()


def q_attack(rig, kind):
    if kind == "bear":  # 앞몸을 들며 오른앞발을 내리친다
        c = Clip(rig, 1.0, False)
        up = keys(c.n, [(0, 0), (0.2, -20), (0.42, -16), (0.6, 3), (1, 0)])
        c.turn("Body", up); c.turn("Loin", up * 0.4)
        neck(c, -up * 0.8, 0)
        c.turn("Mouth", keys(c.n, [(0, 0), (0.2, 24), (0.6, 24), (1, 0)]))
        c.turn("Chest", 0, keys(c.n, [(0, 0), (0.22, -14), (0.45, 16), (1, 0)]))
        for s in "LR":
            c.leg("H", s, 0, 0, 0, 0)
        c.leg("F", "L", 0.05, keys(c.n, [(0, 0), (0.22, 0.16), (0.6, 0), (1, 0)]), 0, 0)
        z = keys(c.n, [(0, 0), (0.2, 0.12), (0.36, 0.55), (0.55, 0.3), (0.75, 0.02), (1, 0)])
        y = keys(c.n, [(0, 0), (0.2, 0.55), (0.36, 0.5), (0.55, 0.1), (0.75, 0.0), (1, 0)])
        c.leg("F", "R", z, y, keys(c.n, [(0, 0), (0.2, -30), (0.36, -85), (0.55, -30), (0.8, 0), (1, 0)]), keys(c.n, [(0, 0), (0.2, 10), (0.36, -50), (0.55, 0), (1, 0)]))
        return c
    c = Clip(rig, 0.7, False)  # 물기: 웅크렸다 앞으로 튀며 고개를 턴다
    c.move[:, 2] = keys(c.n, [(0, 0), (0.18, -0.06), (0.42, 0.2), (0.7, 0.1), (1, 0)])
    c.move[:, 1] = keys(c.n, [(0, 0), (0.18, -0.06), (0.42, 0.03), (1, 0)])
    c.turn("Body", keys(c.n, [(0, 0), (0.18, 5), (0.42, -8), (1, 0)]))
    neck(c, keys(c.n, [(0, 0), (0.18, -22), (0.42, 14), (0.7, 6), (1, 0)]), keys(c.n, [(0, 0), (0.2, -16), (0.45, 4), (1, 0)]))
    c.turn("Mouth", keys(c.n, [(0, 0), (0.2, 34), (0.38, 32), (0.46, 3), (1, 0)]))
    c.turn("Neck2", 0, keys(c.n, [(0, 0), (0.45, 0), (0.55, 16), (0.68, -14), (0.8, 6), (1, 0)]))
    lower_tail(c, kind, 0, 0.5)
    return c.stand()


def q_roar(rig, kind):
    """곰: 뒷다리로 일어서서 포효한다."""
    c = Clip(rig, 2.8, False)
    k = keys(c.n, [(0, 0), (0.22, 1), (0.74, 1), (1, 0)])
    h = rig[2][0][1]
    c.turn("Body", -62 * k)
    c.turn("Loin", -4 * k)
    c.move[:, 1] = h * 0.02 * k
    c.move[:, 2] = -0.05 * h * k
    neck(c, 44 * k, 12 * k)
    shake = wave(c.t, 9) * keys(c.n, [(0, 0), (0.25, 0), (0.32, 1), (0.66, 1), (0.75, 0), (1, 0)])
    c.turn("Mouth", keys(c.n, [(0, 0), (0.24, 0), (0.32, 32), (0.66, 30), (0.75, 0), (1, 0)]))
    c.turn("Head", 0, 5 * shake)
    for s in "LR":
        c.leg("H", s, 0, 0, 0, 0)
    c.stand("F")
    for s in "LR":  # 앞발은 가슴 앞에 늘어뜨린다
        for b, a in (("FU", 50), ("FL", -58), ("FC", 30), ("FT", 25)):
            i = c.i[f"{b}.{s}"]
            c.e[:, i, 0] = c.e[:, i, 0] * (1 - k) + np.radians(a + 4 * wave(c.t, 3, 0.3 if s == "L" else 0)) * k
    return c


def q_howl(rig, kind):
    """늑대: 고개를 젖히고 길게 운다."""
    c = Clip(rig, 4.0, False)
    k = keys(c.n, [(0, 0), (0.2, 1), (0.82, 1), (1, 0)])
    neck(c, -26 * k, -34 * k)
    c.turn("Mouth", keys(c.n, [(0, 0), (0.2, 0), (0.28, 16), (0.75, 14), (0.84, 0), (1, 0)]))
    c.turn("Body", -4 * k)
    lower_tail(c, kind, 2)
    return c.stand()


def q_rear(rig, kind):
    """말: 놀라 앞발을 든다."""
    c = Clip(rig, 1.4, False)
    k = keys(c.n, [(0, 0), (0.3, 1), (0.55, 0.9), (0.85, 0), (1, 0)])
    c.turn("Body", -36 * k)
    neck(c, 18 * k, 10 * k)
    c.turn("Mouth", 14 * k)
    lower_tail(c, kind, 6, 0.4)
    c.stand("H")
    for s, o in (("L", 0.0), ("R", 0.35)):
        paw = 0.5 + 0.5 * wave(c.t, 2, o)
        c.leg("F", s, 0, 0, 0, 0)
        for b, a in (("FU", -28 - 14 * paw), ("FL", 62 - 20 * paw), ("FC", 66), ("FT", 30)):
            i = c.i[f"{b}.{s}"]
            c.e[:, i, 0] = c.e[:, i, 0] * (1 - k) + np.radians(a) * k
    return c


def q_hit(rig, kind):
    c = Clip(rig, 0.45, False)
    k = keys(c.n, [(0, 0), (0.25, 1), (1, 0)])
    c.move[:, 1] = -0.05 * rig[2][0][1] * k
    c.turn("Chest", 4 * k, 7 * k)
    neck(c, -12 * k, 8 * k)
    c.turn("Mouth", 16 * k)
    lower_tail(c, kind, 0)
    return c.stand()


def q_death(rig, kind):
    """무릎이 꺾이며 옆으로 쓰러진다."""
    c = Clip(rig, 1.5, False)
    r = rig[2]
    h = r[0][1]
    half = {"wolf": 0.13, "bear": 0.36, "horse": 0.27}[kind]
    k = keys(c.n, [(0, 0), (0.18, 0.05), (0.55, 0.92), (0.65, 1.0), (0.75, 0.97), (1, 1.0)])
    sag = keys(c.n, [(0, 0), (0.3, 0.35), (0.6, 0), (1, 0)])
    c.turn("Body", 6 * sag, 0, 88 * k)
    c.move[:, 1] = -(h - half) * keys(c.n, [(0, 0), (0.25, 0.22), (0.58, 0.97), (0.7, 1.0), (1, 1.0)])
    c.move[:, 0] = -h * 0.35 * k
    neck(c, 14 * k - 20 * sag, 8 * k)
    c.turn("Neck", 0, 0, {"wolf": 4, "bear": 2, "horse": 10}[kind] * k)
    c.turn("Mouth", 12 * k)
    lower_tail(c, kind, 0)
    for s, o in (("L", 1.0), ("R", 0.55)):
        for b, a in (("FU", -14), ("FL", 26), ("FC", 22), ("FT", 14), ("HU", -10), ("HL", 16), ("HC", -6), ("HT", 16)):
            c.turn(f"{b}.{s}", a * o * k)
        c.turn(f"FU.{s}", 0, 0, (4 if s == "L" else -6) * k)
        c.turn(f"HU.{s}", 0, 0, (4 if s == "L" else -6) * k)
    return c


# ---------------------------------------------------------------- 닭

def b_legs(c, speed, sec, duty, lift, fold):
    for s, ph in (("L", 0.0), ("R", 0.5)):
        c.step("H", s, ph, speed, sec, duty, lift, fold, 0.0, 12)
    return c


def b_idle(rig, kind):
    c = Clip(rig, 4.0)
    turn = keys(c.n, [(0, 0), (0.1, 0), (0.13, 32), (0.3, 32), (0.33, -26), (0.52, -26), (0.55, 12), (0.8, 12), (0.83, 0), (1, 0)])
    c.turn("Neck2", 0, turn * 0.4).turn("Head", 0, turn * 0.6)
    c.turn("Body", 1.5 * wave(c.t, 2)).turn("Neck", -1.5 * wave(c.t, 2))
    c.turn("Tail", 3 * wave(c.t, 2, 0.2))
    return c.stand("H")


def b_walk(rig, kind):
    c = Clip(rig, 0.62)
    # 고개는 걸음마다 멈췄다 앞으로 튄다
    p = (c.t * 2) % 1.0
    jerk = np.where(p < 0.7, 1 - p / 0.7 * 2, -1 + smooth(p, 0.7, 1.0) * 2)
    c.turn("Neck", 9 * jerk).turn("Neck1", 3 * jerk).turn("Head", -12 * jerk)
    c.move[:, 1] = 0.004 * wave(c.t, 2)
    c.turn("Body", 0, 0, 2.5 * wave(c.t))
    return b_legs(c, 0.4, 0.62, 0.6, 0.03, 45)


def b_run(rig, kind):
    c = Clip(rig, 0.32)
    c.turn("Body", 10).turn("Neck", 16).turn("Neck1", 6).turn("Head", -30)
    c.move[:, 1] = 0.008 * wave(c.t, 2) - 0.008
    c.turn("Body", 0, 0, 4 * wave(c.t))
    flap = 28 + 22 * wave(c.t, 1)
    for s, k in (("L", 1), ("R", -1)):
        c.turn(f"Wing.{s}", 0, 0, k * flap).turn(f"WingTip.{s}", 0, -k * 18, k * 14)
    return b_legs(c, 2.2, 0.32, 0.42, 0.05, 65)


def b_peck(rig, kind):
    c = Clip(rig, 2.4)
    d = keys(c.n, [(0, 0), (0.08, 0), (0.18, 1), (0.24, 0.8), (0.3, 1), (0.36, 0.8), (0.42, 1), (0.55, 0.2), (0.64, 1), (0.7, 0.8), (0.76, 1), (0.9, 0), (1, 0)])
    c.turn("Body", 32 * d).turn("Neck", 34 * d).turn("Neck1", 28 * d).turn("Neck2", 12 * d).turn("Head", -18 * d)
    return c.stand("H")


def b_hit(rig, kind):
    c = Clip(rig, 0.4, False)
    k = keys(c.n, [(0, 0), (0.3, 1), (1, 0)])
    c.turn("Body", -10 * k)
    for s, q in (("L", 1), ("R", -1)):
        c.turn(f"Wing.{s}", 0, 0, q * 60 * k)
    return c.stand("H")


def b_death(rig, kind):
    c = Clip(rig, 1.0, False)
    h = rig[2][0][1]
    k = keys(c.n, [(0, 0), (0.45, 0.95), (0.6, 1.0), (1, 1)])
    c.turn("Body", 0, 0, 86 * k)
    c.move[:, 1] = -(h - 0.075) * k
    c.turn("Neck", 20 * k).turn("Neck1", 0, 0, 14 * k).turn("Head", 14 * k)
    flap = 50 * wave(c.t, 4) * keys(c.n, [(0, 1), (0.6, 0.5), (0.8, 0), (1, 0)]) + 14 * k
    c.turn("Wing.L", 0, 0, np.abs(flap)).turn("Wing.R", 0, 0, -6 * k)
    for s in "LR":
        c.turn(f"HU.{s}", 24 * k).turn(f"HL.{s}", -16 * k).turn(f"HT.{s}", 30 * k)
    return c


def clips_for(kind, bones, par, rest):
    rig = (bones, par, rest)
    if kind == "bird":
        table = {"idle": b_idle, "walk": b_walk, "run": b_run, "eat": b_peck, "hit": b_hit, "death": b_death}
    else:
        table = {"idle": q_idle, "walk": q_walk, "trot": lambda r, k: q_walk(r, k, "trot"), "run": q_run, "eat": q_graze, "hit": q_hit, "death": q_death}
        table |= {"wolf": {"attack": q_attack, "call": q_howl}, "bear": {"attack": q_attack, "call": q_roar}, "horse": {"call": q_rear}}[kind]
    for name, fn in table.items():
        c = fn(rig, kind)
        yield name, c.rot(), rest[0] + c.move
