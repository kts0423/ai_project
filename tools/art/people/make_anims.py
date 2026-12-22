"""사람·좀비가 함께 쓰는 동작 파일을 만든다: 원본 동작을 게임 뼈대로 옮기고, 총 쥔 팔·할퀴기 등은 직접 얹는다.

사용: python -I make_anims.py 읽은원본폴더 기준사람.npz 결과.glb
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rig import BONES, INDEX, PAR, frame, quat, rest_frames, rot, skeleton_nodes, source_map, unit, write_glb

FPS = 30
SRC, BASE, OUT = sys.argv[1:4]
_d = np.load(BASE)
REST = rest_frames(_d["bones"], _d["rest"])
HIP = REST[0][1, 3]
I = INDEX


class Clip:
    """rot: 프레임 × 뼈 × 3 × 3(몸 공간 회전), hip: 프레임 × 3."""

    def __init__(self, rot_, hip):
        self.rot, self.hip = rot_, hip

    def __len__(self):
        return len(self.hip)

    def copy(self):
        return Clip(self.rot.copy(), self.hip.copy())

    def positions(self):
        p = np.zeros((len(self), len(BONES), 3))
        p[:, 0] = self.hip
        for i in range(1, len(BONES)):
            off = np.linalg.inv(REST[PAR[i]]) @ REST[i]
            p[:, i] = p[:, PAR[i]] + self.rot[:, PAR[i]] @ off[:3, 3]
        return p

    def turn(self, bone, r):
        """뼈와 그 아래를 몸 공간에서 r(3×3 또는 프레임 × 3 × 3)만큼 돌린다."""
        r = np.broadcast_to(r, (len(self), 3, 3))
        for b in below(I[bone]):
            self.rot[:, b] = r @ self.rot[:, b]
        return self


def below(i):
    out = [i]
    for k in range(i + 1, len(BONES)):
        if PAR[k] in out:
            out.append(k)
    return out


def slerp(a, b, t):
    from scipy.spatial.transform import Rotation
    sh = a.shape
    a, b = np.broadcast_to(a, sh).reshape(-1, 3, 3), np.broadcast_to(b, sh).reshape(-1, 3, 3)
    t = np.broadcast_to(np.asarray(t, float), sh[:-2]).reshape(-1, 1)
    ra = Rotation.from_matrix(a)
    return (Rotation.from_rotvec((Rotation.from_matrix(b) * ra.inv()).as_rotvec() * t) * ra).as_matrix().reshape(sh)


def load(name, key="clip", a=0, b=None, travel=True):
    d = np.load(f"{SRC}/{name}.npz")
    m = source_map(d["bones"])
    pose = d["a:" + key][a:b].astype(float)
    order = [str(x) for x in d["pose_bones"]]
    names = [str(x) for x in d["bones"]]
    src = rest_frames(d["bones"], d["rest"])
    n = len(pose)
    out = np.zeros((n, len(BONES), 3, 3))
    for bi, bone in enumerate(BONES):
        r0 = d["rest"][m[bone]][:3, :3]
        p = pose[:, order.index(names[m[bone]])][:, :3, :3]
        p = p / np.linalg.norm(p, axis=1, keepdims=True)
        r0 = r0 / np.linalg.norm(r0, axis=0, keepdims=True)
        out[:, bi] = p @ r0.T @ src[bi][:3, :3]
    hip = pose[:, order.index(names[m["Body"]])][:, :3, 3] - src[0][:3, 3]
    if travel:  # 앞으로 나아간 만큼을 뺀다(움직임은 게임이 한다)
        hip = hip - np.linspace(0, 1, n)[:, None] * (hip[-1] - hip[0]) * [1, 0, 1]
    hip = hip * HIP / src[0][1, 3] + REST[0][:3, 3]
    fps = float(d["fps"])
    if fps != FPS:
        out, hip = resample(out, hip, max(2, round((n - 1) * FPS / fps) + 1))
    return Clip(out, hip)


def resample(r, h, count):
    n = len(h)
    t = np.linspace(0, n - 1, count)
    i = np.minimum(t.astype(int), n - 2)
    f = t - i
    return slerp(r[i], r[i + 1], f[:, None]), h[i] + (h[i + 1] - h[i]) * f[:, None]


def looped(c, blend=8):
    """끝을 처음에 이어 붙인다(마지막 blend 프레임을 처음으로 끌어당김)."""
    n = len(c)
    t = np.clip((np.arange(n) - (n - 1 - blend)) / blend, 0, 1)
    t = t * t * (3 - 2 * t)
    c.rot = slerp(c.rot, np.broadcast_to(c.rot[:1], c.rot.shape), t[:, None])
    c.hip = c.hip + (c.hip[:1] - c.hip) * t[:, None]
    return c


def best_loop(c, lo, hi, first=0):
    """처음 자세와 가장 비슷한 프레임에서 자른다."""
    e = [np.abs(c.rot[k] - c.rot[first]).sum() for k in range(first + lo, min(first + hi, len(c)))]
    k = first + lo + int(np.argmin(e))
    return looped(Clip(c.rot[first:k + 1], c.hip[first:k + 1]), 14)


ARM_L = [f"{b}.%s" for b in ("UpperArm", "LowerArm", "Hand", "Middle1", "Middle2", "Thumb1", "Thumb2")]


def reach(c, side, target, pole, hand=None, weight=1.0):
    """팔을 뻗어 손목을 target(프레임 × 3, 몸 공간)에 둔다. pole = 팔꿈치가 향할 쪽, hand = 손 축(3×3)."""
    ua, la, ha = (I[f"{b}.{side}"] for b in ("UpperArm", "LowerArm", "Hand"))
    keep = c.rot[:, below(ua)].copy()
    root = c.positions()[:, ua]
    l1, l2 = (np.linalg.norm(REST[b][:3, 3] - REST[a][:3, 3]) for a, b in ((ua, la), (la, ha)))
    d = np.broadcast_to(target, root.shape) - root
    dist = np.clip(np.linalg.norm(d, axis=1), 0.12, (l1 + l2) * 0.995)
    d = unit(d)
    cos = np.clip((l1 ** 2 + dist ** 2 - l2 ** 2) / (2 * l1 * dist), -1, 1)
    side_dir = unit(np.asarray(pole, float) - d * np.sum(d * pole, -1, keepdims=True))
    elbow = root + d * (l1 * cos)[:, None] + side_dir * (l1 * np.sqrt(1 - cos ** 2))[:, None]
    wrist = root + d * dist[:, None]
    hinge = np.cross(unit(elbow - root), unit(wrist - elbow))
    old_hand = np.linalg.inv(c.rot[:, la]) @ c.rot[:, ha]
    fingers = {b: np.linalg.inv(c.rot[:, ha]) @ c.rot[:, b] for b in below(ha)}
    c.rot[:, ua] = frame(elbow - root, hinge)
    c.rot[:, la] = frame(wrist - elbow, hinge)
    h = c.rot[:, la] @ old_hand if hand is None else np.broadcast_to(hand, (len(c), 3, 3))
    for b, r in fingers.items():
        c.rot[:, b] = h @ r
    c.rot[:, below(ua)] = slerp(keep, c.rot[:, below(ua)], np.reshape(weight, (-1, 1)) if np.ndim(weight) else weight)
    return c


def curl(c, side, amount, thumb=None):
    """손가락을 접는다(도). 손 축 기준 X(집게→새끼)를 축으로."""
    ha = I[f"Hand.{side}"]
    sign = -1.0 if side == "R" else 1.0
    base = np.linalg.inv(REST[ha][:3, :3])
    for b, k in (("Middle1", 1.0), ("Middle2", 2.0)):
        b = I[f"{b}.{side}"]
        c.rot[:, b] = c.rot[:, ha] @ rot([sign, 0, 0], amount * k) @ (base @ REST[b][:3, :3])
    for b in ("Thumb1", "Thumb2"):
        i = I[f"{b}.{side}"]
        c.rot[:, i] = c.rot[:, ha] @ (base @ REST[i][:3, :3])
        if thumb is not None:
            c.rot[:, i] = c.rot[:, ha] @ rot(thumb[0], thumb[1] * (1.0 if b == "Thumb1" else 1.6)) @ (base @ REST[i][:3, :3])
    return c


def bend(c, deg, tilt=0.0, lift=0.0):
    """허리를 숙인다(가슴까지 나눠서). lift = 고개를 다시 드는 각도."""
    for b in ("Abdomen", "Chest", "Torso"):
        c.turn(b, rot([1, 0, 0], deg / 3) @ rot([0, 0, 1], tilt / 3))
    for b in ("Neck", "Head"):
        c.turn(b, rot([1, 0, 0], -lift / 2))
    return c


def upper_from(legs, upper):
    """다리는 legs, 허리 위는 upper(길이에 맞춰 늘림)."""
    c = legs.copy()
    r, _ = resample(upper.rot, upper.hip, len(c))
    b = below(I["Abdomen"])
    c.rot[:, b] = r[:, b]
    return c


def keys(n, points):
    """[(시각 0~1, 값), …]을 부드럽게 잇는다."""
    from scipy.interpolate import PchipInterpolator
    t = np.array([p[0] for p in points], float)
    v = np.array([np.asarray(p[1], float) for p in points])
    return PchipInterpolator(t, v)(np.linspace(0, 1, n))


UAL = "AnimationLibrary_Godot_Standard"
FWD, UP, LEFT = np.array([0.0, 0, 1]), np.array([0.0, 1, 0]), np.array([1.0, 0, 0])


def shoulder(c, side):
    return c.positions()[:, I[f"UpperArm.{side}"]]


# ---------------------------------------------------------------- 좀비

def claw(c):
    return curl(curl(c, "L", 22), "R", 22)


def zombie_reach(c, w=(0.55, 0.35), drop=0.0, wide=0.0):
    """두 팔을 앞으로 반쯤 뻗는다(w = 왼·오른쪽이 따르는 정도, 걸음의 흔들림은 남는다)."""
    for s, k, sx in (("L", w[0], 1.0), ("R", w[1], -1.0)):
        t = shoulder(c, s) + FWD * 0.4 + UP * (-0.12 - drop - (0.06 if s == "R" else 0)) + LEFT * sx * (0.02 + wide)
        reach(c, s, t, np.array([sx * 0.6, -0.7, -0.2]), None, k)
    return c


def z_walk():
    return zombie_reach(bend(claw(looped(load("m_walk_drunk"), 6)), 13, 4, 6))


def z_walk_b():
    return zombie_reach(bend(claw(looped(load("m_walk_bruised"), 6)), 9, -5, 2), (0.2, 0.3), 0.1)


def z_run():
    return zombie_reach(bend(claw(looped(load("m_run_injured"), 4)), 14, 0, 16), (0.75, 0.75), 0.0)


def z_idle():
    c = load("m_idle_drunk_01", travel=False)
    return zombie_reach(bend(claw(best_loop(c, 110, 170, 20)), 10, 5, 10), (0.12, 0.2), 0.12)


def swipe(c, lead="R"):
    """앞손을 치켜들었다가 내리긋는다. 앞쪽 25%에서 이미 닿는다(피해가 바로 들어가므로)."""
    n = len(c)
    other = "L" if lead == "R" else "R"
    lean = keys(n, [(0, 0), (0.14, -8), (0.34, 24), (0.6, 20), (1, 0)])
    twist = keys(n, [(0, 0), (0.14, 22), (0.36, -24), (0.6, -16), (1, 0)]) * (1 if lead == "R" else -1)
    for b in ("Abdomen", "Chest", "Torso"):
        c.turn(b, np.stack([rot([0, 1, 0], -twist[k] / 3) @ rot([1, 0, 0], lean[k] / 3) for k in range(n)]))
    c.turn("Head", np.stack([rot([1, 0, 0], -lean[k] * 0.7) for k in range(n)]))
    on = keys(n, [(0, 0), (0.12, 1), (0.7, 1), (1, 0)])
    for s, amp in ((lead, 1.0), (other, 0.7)):
        sx = 1.0 if s == "L" else -1.0
        path = keys(n, [(0, [sx * 0.05, -0.15, 0.3]), (0.14, [sx * 0.16, 0.3 * amp, 0.22]), (0.34, [-sx * 0.1, -0.02, 0.56]),
                        (0.5, [-sx * 0.16, -0.32, 0.42]), (1, [sx * 0.05, -0.25, 0.25])])
        reach(c, s, shoulder(c, s) + path, np.array([sx * 0.8, -0.2, -0.3]), None, on)
    return c


def z_attack():
    c = z_idle()
    c = Clip(c.rot[:27], c.hip[:27])
    lunge = keys(len(c), [(0, 0), (0.34, 0.07), (0.6, 0.06), (1, 0)])
    c.hip = c.hip + FWD * lunge[:, None]
    return swipe(c)


def z_attack_move():
    c = z_run()
    return swipe(Clip(np.concatenate([c.rot[:-1], c.rot]), np.concatenate([c.hip[:-1], c.hip])), "L")


def hit():
    return load(UAL, "Hit_Chest", travel=False)


def death():
    c = load(UAL, "Death01", travel=False)
    return c


# ---------------------------------------------------------------- 총 쏘는 사람

GUN_AT = np.array([-0.075, 1.36, 0.2])  # 총 손잡이(몸 공간): 오른쪽 가슴 앞


def hold_rifle(c, drop=0.0, sway=True):
    """두 손으로 긴 총을 겨눈다: 총은 앞을 보고, 오른손은 손잡이, 왼손은 총열 덮개."""
    chest = c.positions()[:, I["Torso"]]
    grip = GUN_AT + [0, -drop, 0]
    base = REST[I["Torso"]][:3, 3]
    move = (chest - base) * ([0.6, 1.0, 1.0] if sway else 1.0)
    grip = grip + move
    # 손 축: Y = 손가락 쪽, X = 집게→새끼(아래)
    right = RIFLE_HAND
    reach(c, "R", grip - right[:, 1] * 0.085 - UP * 0.01, np.array([-0.75, -0.75, -0.1]), right)
    left = frame(-LEFT * 0.75 + FWD * 0.55 + UP * 0.2, FWD * -0.6 - LEFT * 0.6)
    reach(c, "L", grip + FWD * 0.32 + UP * -0.045 + LEFT * 0.06, np.array([0.5, -0.9, 0.0]), left)
    curl(c, "R", 48, ([0, 1, 0], -30))
    curl(c, "L", 42)
    c.turn("Head", rot([0, 0, 1], -6))
    return c


def hold_pistol(c):
    """권총: 두 손을 앞으로 뻗어 겨눈다."""
    chest = c.positions()[:, I["Torso"]] - REST[I["Torso"]][:3, 3]
    grip = np.array([-0.02, 1.42, 0.46]) + chest * [0.6, 1.0, 1.0]
    right = PISTOL_HAND
    reach(c, "R", grip - right[:, 1] * 0.085, np.array([-0.6, -0.8, 0]), right)
    left = frame(FWD * 0.75 - LEFT * 0.65 + UP * 0.05, -UP + FWD * -0.2)
    reach(c, "L", grip + LEFT * 0.055 - left[:, 1] * 0.06 - UP * 0.03, np.array([0.6, -0.8, 0]), left)
    curl(c, "R", 48, ([0, 1, 0], -30))
    return curl(c, "L", 48)


def steady(c, k=0.6):
    """총을 든 사람은 상체가 덜 흔들린다."""
    for b in ("Abdomen", "Chest", "Torso", "Neck", "Head"):
        i = I[b]
        r = slerp(c.rot[:, i], np.broadcast_to(np.eye(3), (len(c), 3, 3)), k)
        c.turn(b, r @ np.swapaxes(c.rot[:, i], 1, 2))
    return c


def stand():
    return best_loop(load("m_idle_neutral_01", travel=False), 80, 140, 5)


def g_walk():
    return looped(load("m_walk_neutral"), 4)


def g_run():
    return looped(load("m_run_neutral"), 4)


def crouch():
    return looped(load(UAL, "Crouch_Idle_Loop", travel=False), 6)


def relaxed(c):
    return curl(curl(c, "L", 18), "R", 18)


def mirrored(c):
    """왼쪽과 오른쪽을 바꾼다(오른손은 총을 들고 있다)."""
    m = np.diag([-1.0, 1, 1])
    r0 = REST[:, :3, :3]
    delta = m @ c.rot @ np.swapaxes(r0, 1, 2) @ m
    swap = [I[b[:-1] + ("R" if b[-1] == "L" else "L")] if b[-2:] in (".L", ".R") else I[b] for b in BONES]
    return Clip(delta[:, swap] @ r0, (c.hip - REST[0][:3, 3]) * [-1, 1, 1] + REST[0][:3, 3])


def carry_pistol(c):
    """한 손에 권총을 내려 들고 선다."""
    s = shoulder(c, "R")
    hand = frame(-UP * 0.75 + FWD * 0.65, -UP * 0.6 - FWD * 0.75)
    reach(c, "R", s + [-0.03, -0.42, 0.2], np.array([-0.5, -0.2, -0.9]), hand)
    return curl(c, "R", 48, ([0, 1, 0], -30))


CLIPS = {
    "z_idle": z_idle, "z_walk": z_walk, "z_walk_b": z_walk_b, "z_run": z_run, "z_attack": z_attack, "z_attack_move": z_attack_move,
    "hit": hit, "death": death,
    "rifle_idle": lambda: hold_rifle(steady(stand())), "rifle_walk": lambda: hold_rifle(steady(g_walk(), 0.4)),
    "rifle_run": lambda: hold_rifle(steady(g_run(), 0.3), 0.08), "rifle_crouch": lambda: hold_rifle(steady(crouch(), 0.75)),
    "pistol_idle": lambda: hold_pistol(steady(stand())), "pistol_walk": lambda: hold_pistol(steady(g_walk(), 0.4)),
    "pistol_run": lambda: hold_pistol(steady(g_run(), 0.3)), "pistol_crouch": lambda: hold_pistol(steady(crouch(), 0.75)),
    "stand": lambda: carry_pistol(relaxed(stand())), "wave": lambda: carry_pistol(relaxed(mirrored(load("m_wave_01", travel=False)))),
    "yes": lambda: carry_pistol(relaxed(load("m_gestic_listen_accept_01", travel=False))), "no": lambda: carry_pistol(relaxed(load("m_gestic_listen_deny_01", travel=False))),
}


RIFLE_HAND = frame(FWD * 0.86 + LEFT * 0.32 + UP * -0.1, -UP + FWD * -0.25)
PISTOL_HAND = frame(FWD * 0.95 + LEFT * 0.2 + UP * -0.05, -UP + FWD * -0.2)


def grips():
    """오른손 뼈에서 본 총의 자리(열 우선 12개 값): 총의 원점 = 손잡이, -Z = 총구, +Y = 위."""
    import json
    gun = np.stack([-LEFT, UP, -FWD], -1)
    out = {}
    for name, h, up in (("rifle", RIFLE_HAND, 0.01), ("pistol", PISTOL_HAND, 0.0)):
        at = h.T @ (h[:, 1] * 0.085 + UP * up)
        out[name] = [round(float(x), 5) for x in np.concatenate([(h.T @ gun).T.reshape(-1), at])]
    json.dump(out, open(os.path.join(os.path.dirname(OUT), "grips.json"), "w"))


def main():
    grips()
    nodes, _ = skeleton_nodes(REST)
    blobs, anims = [], []
    for name, fn in CLIPS.items():
        c = fn()
        n = len(c)
        blobs.append((np.arange(n, dtype=np.float32) / FPS, "SCALAR", None))
        time = len(blobs) - 1
        samplers, channels = [], []
        for i in range(len(BONES)):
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
        print(f"{name} {n / FPS:.2f}s")
    inv = np.linalg.inv(REST)
    blobs.append((np.swapaxes(inv, 1, 2).reshape(-1, 16).astype(np.float32), "MAT4", None))
    ibm = len(blobs) - 1
    # 뼈대만 있는 파일은 엔진이 뼈대로 읽지 않으므로 점 같은 삼각형 하나를 붙인다
    k = len(blobs)
    blobs += [(np.zeros((3, 3), np.float32) + np.eye(3, dtype=np.float32) * 0.001, "VEC3", 34962), (np.zeros((3, 4), np.uint8), "VEC4", 34962),
              (np.tile(np.array([1, 0, 0, 0], np.float32), (3, 1)), "VEC4", 34962), (np.arange(3, dtype=np.uint16), "SCALAR", 34963)]
    nb = len(BONES)
    nodes += [{"name": "Dot", "mesh": 0, "skin": 0}, {"name": "Armature", "children": [0, nb]}]
    write_glb(OUT, {"scenes": [{"nodes": [nb + 1]}], "nodes": nodes, "animations": anims,
                    "skins": [{"joints": list(range(nb)), "inverseBindMatrices": ibm, "skeleton": 0}],
                    "meshes": [{"name": "Dot", "primitives": [{"attributes": {"POSITION": k, "JOINTS_0": k + 1, "WEIGHTS_0": k + 2}, "indices": k + 3}]}]}, blobs)


if __name__ == "__main__":
    main()
