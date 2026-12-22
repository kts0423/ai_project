"""동물 모델을 만든다: 원본(Microsoft Rocketbox, MIT)의 몸을 다듬고(개 → 늑대·곰), 털을 다시 칠하고, 동작을 얹는다.

사용: python -I build_animals.py 읽은원본폴더 원본그림폴더 결과폴더 [이름…]   (읽은 원본은 ../people/read_source.py mesh)
결과: <이름>.glb(몸 "Skin"과 동작) + <이름>.webp(색) + <이름>_n.webp(요철)
"""
import glob
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "people")]
from gaits import clips_for
from rig import quat, unit, write_glb

NPZ, SRC, OUT = sys.argv[1:4]
FPS = 30

# 게임 뼈: 이름 → (부모, 합쳐지는 원본 뼈들). 첫 원본 뼈의 자리가 관절이다. 쉬는 자세의 회전은 모두 0.
QUAD = {
    "Body": (None, ["Pelvis", "Spine"]), "Loin": ("Body", ["Spine1"]), "Chest": ("Loin", ["Spine2", "L Clavicle", "R Clavicle"]),
    "Neck": ("Chest", ["Neck"]), "Neck1": ("Neck", ["Neck1"]), "Neck2": ("Neck1", ["Neck2"]),
    "Head": ("Neck2", ["Head", "Ear L", "Ear R", "Xtra Eye L", "Xtra Eye R"]), "Mouth": ("Head", ["Xtra Mouth"]),
    "Tail": ("Body", ["Tail"]), "Tail1": ("Tail", ["Tail1"]), "Tail2": ("Tail1", ["Tail2"]), "Tail3": ("Tail2", ["Tail3"]),
}
BIRD = {
    "Body": (None, ["Pelvis", "Spine"]), "Neck": ("Body", ["Neck"]), "Neck1": ("Neck", ["Neck1"]), "Neck2": ("Neck1", ["Neck2"]),
    "Head": ("Neck2", ["Head", "Helper"]), "Mouth": ("Head", ["Mouth"]), "Tail": ("Body", ["Tail"]),
}
for s in "LR":
    QUAD |= {f"FU.{s}": ("Chest", [f"{s} UpperArm"]), f"FL.{s}": (f"FU.{s}", [f"{s} Forearm"]), f"FC.{s}": (f"FL.{s}", [f"{s} Hand"]),
             f"FT.{s}": (f"FC.{s}", [f"{s} Finger0", f"{s} Finger01"]),
             f"HU.{s}": ("Body", [f"{s} Thigh"]), f"HL.{s}": (f"HU.{s}", [f"{s} Calf"]), f"HC.{s}": (f"HL.{s}", [f"{s} Foot"]),
             f"HT.{s}": (f"HC.{s}", [f"{s} Toe0", f"{s} Toe01"])}
    BIRD |= {f"Wing.{s}": ("Body", [f"{s} UpperArm", f"{s} Clavicle"]), f"WingTip.{s}": (f"Wing.{s}", [f"{s} Forearm", f"{s} Hand", f"{s} Finger0"]),
             f"HU.{s}": ("Body", [f"{s} Thigh"]), f"HL.{s}": (f"HU.{s}", [f"{s} Calf"]), f"HC.{s}": (f"HL.{s}", [f"{s} Foot"]),
             f"HT.{s}": (f"HC.{s}", [f"{s} Toe0", f"{s} Toe1"])}

CAST = {
    "wolf": {"from": "Dog_GermanShepard_01", "rig": QUAD, "size": 1.12, "gaits": "wolf", "split": 1, "image": 2048},
    "bear": {"from": "Dog_GermanShepard_01", "rig": QUAD, "size": 1.6, "gaits": "bear", "split": 1, "image": 2048},
    "horse_a": {"from": "Horse_Brown_01", "rig": QUAD, "size": 0.92, "gaits": "horse", "split": 1, "image": 2048},
    "horse_b": {"from": "Horse_LightBrown_01", "rig": QUAD, "size": 0.92, "gaits": "horse", "split": 1, "image": 2048},
    "horse_a_saddle": {"from": "Horse_Brown_Saddle_01", "rig": QUAD, "size": 0.92, "gaits": "horse", "split": 1, "image": 2048},
    "horse_b_saddle": {"from": "Horse_LightBrown_Saddle_01", "rig": QUAD, "size": 0.92, "gaits": "horse", "split": 1, "image": 2048},
    "hen_white": {"from": "Bird_Chicken_White_01", "rig": BIRD, "size": 1.0, "gaits": "bird", "split": 0, "image": 1024},
    "hen_brown": {"from": "Bird_Chicken_Brown_01", "rig": BIRD, "size": 1.0, "gaits": "bird", "split": 0, "image": 1024},
    "rooster": {"from": "Bird_Rooster_Brown_01", "rig": BIRD, "size": 1.0, "gaits": "bird", "split": 0, "image": 1024},
}


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (np.asarray(b, np.float64) - a) * np.asarray(t)[..., None]


def color(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


class Noise:
    def __init__(self, seed):
        self.g = np.random.default_rng(seed).random((48, 48, 48)).astype(np.float32)

    def fbm(self, p, scale, octaves=4, stretch=(1, 1, 1)):
        s, a, t = 0, 1.0, 0
        for o in range(octaves):
            q = ((p + o * 3.7) * np.asarray(stretch) * scale * 2 ** o + 20.0).T
            s = s + a * ndimage.map_coordinates(self.g, q, order=1, mode="grid-wrap")
            t += a
            a *= 0.55
        return s / t


class Animal:
    def __init__(self, name, spec):
        self.name, self.spec = name, spec
        d = np.load(f"{NPZ}/{spec['from']}.npz")
        self.names = [str(b).split(" ", 1)[1] for b in d["bones"]]
        self.at = {n: d["rest"][i][:3, 3].copy() for i, n in enumerate(self.names)}
        self.mat = d["mat"]
        self.mats = [str(m) for m in d["mats"]]
        self.pos, self.nor = d["pos"].astype(float), d["nor"].astype(float)
        self.uv = d["uv"].astype(float) * [1, -1] + [0, 1]
        self.wei = d["wei"].astype(float)
        self.wei /= np.maximum(self.wei.sum(1, keepdims=True), 1e-9)
        self.noise = Noise(sum(map(ord, name)))
        if name in ("wolf", "bear"):
            self.src_pos = self.pos.copy()
            getattr(self, "shape_" + name)()
            self.renormal()
        for _ in range(spec["split"]):
            self.divide()
        self.rig = spec["rig"]
        self.bones = list(self.rig)
        # 부모가 먼저 오게
        done = []
        while len(done) < len(self.bones):
            done += [b for b in self.bones if b not in done and (self.rig[b][0] is None or self.rig[b][0] in done)]
        self.bones = done
        k = spec["size"]
        self.pos *= k
        self.rest = np.array([self.at[self.rig[b][1][0]] * k for b in self.bones])
        w = np.zeros((len(self.pos), len(self.bones)))
        for i, b in enumerate(self.bones):
            for s in self.rig[b][1]:
                if s in self.names:
                    w[:, i] += self.wei[:, self.names.index(s)]
        self.gw = w / np.maximum(w.sum(1, keepdims=True), 1e-9)

    # -------------------------------- 몸 모양

    def w(self, *names):
        return self.wei[:, [i for i, n in enumerate(self.names) if n in names or any(n == f"{s} {x}" for s in "LR" for x in names)]].sum(1)

    def warp(self, fn):
        """점과 관절을 같은 규칙으로 옮긴다. fn(점, 무게를 주는 함수) → 새 점."""
        p = fn(self.pos, self.w)
        eye = np.eye(len(self.names))
        keep, self.wei = self.wei, eye
        j = fn(np.array([self.at[n] for n in self.names]), self.w)
        self.wei = keep
        self.pos = p
        self.at = {n: j[i] for i, n in enumerate(self.names)}

    def shared(self):
        key = np.round(self.src_pos * 4000).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        return inv.reshape(-1)

    def renormal(self):
        t = self.pos.reshape(-1, 3, 3)
        fn = np.repeat(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), 3, axis=0)
        inv = self.shared()
        s = np.zeros((inv.max() + 1, 3))
        np.add.at(s, inv, fn)
        n = unit(s)[inv]
        self.nor = np.where(np.sum(n * unit(fn), 1, keepdims=True) > -0.2, n, unit(fn))

    def puff(self, amount):
        """법선 쪽으로 부풀린다(점마다 다른 양)."""
        self.renormal()
        inv = self.shared()
        a = np.zeros(inv.max() + 1)
        np.maximum.at(a, inv, amount)
        s = np.zeros((inv.max() + 1, 3))
        np.add.at(s, inv, self.nor)
        self.pos = self.pos + unit(s)[inv] * a[inv][:, None]

    LEGS = [("UpperArm", "Forearm"), ("Forearm", "Hand"), ("Hand", "Finger0"), ("Finger0", None), ("Thigh", "Calf"), ("Calf", "Foot"), ("Foot", "Toe0"), ("Toe0", None)]

    def thicken(self, table):
        """다리를 뼈 둘레로 굵게. table: 뼈 → 배율."""
        at = dict(self.at)
        out = self.pos.copy()
        for a, b in self.LEGS:
            k = table.get(a, 1.0)
            for s in "LR":
                i = self.names.index(f"{s} {a}")
                o = at[f"{s} {a}"]
                axis = unit(at[f"{s} {b}"] - o) if b else np.array([0, 0, 1.0])
                off = self.pos - o
                off = off - axis * (off @ axis)[:, None]
                if not b:
                    off[:, 1] = 0  # 발은 바닥에 그대로
                out += off * ((k - 1) * self.wei[:, i])[:, None]
        self.pos = out

    def shape_wolf(self):
        head = self.at["Head"].copy()
        ears = {s: self.at[f"Ear {s}"].copy() for s in "LR"}

        def f(p, w):
            p = p.copy()
            for s in "LR":  # 귀: 조금 짧고 넓게
                e = w(f"Ear {s}")[:, None]
                p += (p - ears[s]) * ([0.1, -0.2, 0.0]) * e
            h = (w("Head", "Ear L", "Ear R", "Xtra Eye L", "Xtra Eye R", "Xtra Mouth"))[:, None]
            p += (p - head) * [0.12, 0.0, 0.06] * h
            # 다리는 길고 가슴은 좁다, 고개는 낮게
            up = smooth(p[:, 1], 0.0, 0.35)[:, None]
            p += [0, 0.045, 0] * up
            p += np.array([0, -0.075, 0.03]) * h + np.array([0, -0.04, 0.015]) * w("Neck2")[:, None]
            return p
        self.warp(f)
        ruff = self.w("Neck", "Neck1", "Neck2") * 0.03 + self.w("Spine2", "Clavicle") * 0.012
        cheek = self.w("Head") * 0.016 * np.exp(-((self.pos[:, 2] - self.at["Head"][2] + 0.03) / 0.045) ** 2)
        tail = self.w("Tail1") * 0.016 + self.w("Tail2") * 0.013 + self.w("Tail3") * 0.002
        self.puff(ruff + cheek + tail)
        self.thicken({"Finger0": 1.15, "Toe0": 1.15})

    def shape_bear(self):
        at = {k: v.copy() for k, v in self.at.items()}
        head = at["Head"]
        ear_axis = {}
        for s in "LR":
            w = self.w(f"Ear {s}") > 0.9
            ear_axis[s] = unit(self.pos[w].mean(0) - at[f"Ear {s}"])
        self.thicken({"UpperArm": 1.45, "Forearm": 1.95, "Hand": 2.0, "Finger0": 1.75, "Thigh": 1.35, "Calf": 1.85, "Foot": 1.95, "Toe0": 1.75})

        def f(p, w):
            p = p.copy()
            for s in "LR":  # 귀: 작고 둥글게, 옆으로
                e = w(f"Ear {s}")[:, None]
                b = at[f"Ear {s}"]
                q = p - b
                t = q @ ear_axis[s]
                off = q - t[:, None] * ear_axis[s]
                side = np.linalg.norm(off, axis=1) * 1.35
                top = 0.06 * np.sqrt(np.clip(1 - (side / 0.06) ** 2, 0.06, 1))  # 반달 모양 윗가장자리
                blunt = top * (1 - np.exp(-np.clip(t, 0, 1) / top)) + np.minimum(t, 0)
                q = blunt[:, None] * unit(ear_axis[s] * [0.5, 1, 0.6]) + off * 1.35
                p += (b + (b - head) * [0.5, 0.28, 0] + [0, 0.03, -0.012] + q - p) * e  # 넓어진 머리에 맞춰 자리도 옮긴다
            for i, n in enumerate(("Tail", "Tail1", "Tail2", "Tail3")):  # 꼬리: 뭉툭한 토막
                p += (at["Tail"] + [0, -0.02 * i, -0.008 * i] - p) * (0.45 if i == 0 else 0.86) * w(n)[:, None]
            headw = w("Head", "Xtra Eye L", "Xtra Eye R", "Xtra Mouth")
            back = 1 - smooth(p[:, 2], head[2] + 0.02, head[2] + 0.12)  # 주둥이는 덜 넓힌다
            p += (p - head) * np.stack([0.24 + 0.62 * back, 0.08 + 0.2 * back, -0.05 + 0 * back], 1) * headw[:, None]
            trunk = w("Pelvis", "Spine", "Spine1", "Spine2", "Neck", "Clavicle") + 0.55 * w("Thigh", "UpperArm") + 0.8 * w("Neck1") + 0.6 * w("Neck2")
            p[:, 0] *= 1 + 0.72 * trunk
            limb = w("UpperArm", "Forearm", "Hand", "Finger0", "Thigh", "Calf", "Foot", "Toe0")
            sx = np.sign(p[:, 0])
            p[:, 0] += sx * 0.05 * np.clip(limb, 0, 1)
            mid = 0.56
            belly = np.clip(mid - p[:, 1], 0, 1) * w("Pelvis", "Spine", "Spine1", "Spine2", "Neck")
            p[:, 1] -= belly * 0.3 * smooth(p[:, 1], 0.2, 0.35)
            hump = np.exp(-((p[:, 2] - 0.2) / 0.13) ** 2) * smooth(p[:, 1], 0.5, 0.68) * (1 - headw)
            rump = np.exp(-((p[:, 2] + 0.2) / 0.16) ** 2) * smooth(p[:, 1], 0.5, 0.65)
            p[:, 1] += 0.075 * hump + 0.03 * rump
            # 목은 짧고 굵게, 머리는 낮게
            down = np.array([0, -0.165, -0.03])
            p += down * (headw + w("Ear L", "Ear R") + 0.85 * w("Neck2") + 0.45 * w("Neck1"))[:, None]
            # 다리는 짧게
            low = np.clip(p[:, 1], 0, 0.4)
            p[:, 1] -= low * 0.07
            p[:, 2] *= 1.07
            return p
        self.warp(f)
        fur = self.w("Neck", "Neck1", "Neck2") * 0.035 + self.w("Spine1", "Spine2", "Spine", "Pelvis", "Clavicle") * 0.016 + self.w("UpperArm", "Thigh") * 0.012
        n = self.noise.fbm(self.src_pos, 14, 3)
        self.puff(fur * (0.7 + 0.6 * n) + self.w("Head") * 0.01 * (1 - smooth(self.pos[:, 2], self.at["Head"][2] - 0.02, self.at["Head"][2] + 0.05)))

    def divide(self):
        """삼각형을 넷으로 나누며 법선을 따라 둥글린다(Phong tessellation)."""
        def cut(a):
            t = a.reshape(-1, 3, a.shape[1])
            m = (t + np.roll(t, -1, 1)) / 2  # 01, 12, 20
            return np.stack([t[:, 0], m[:, 0], m[:, 2], m[:, 0], t[:, 1], m[:, 1], m[:, 2], m[:, 1], t[:, 2], m[:, 0], m[:, 1], m[:, 2]], 1).reshape(-1, a.shape[1])

        t, n = self.pos.reshape(-1, 3, 3), self.nor.reshape(-1, 3, 3)
        a, b, na, nb = t, np.roll(t, -1, 1), n, np.roll(n, -1, 1)
        m = (a + b) / 2
        pa = m - na * np.sum((m - a) * na, -1, keepdims=True)
        pb = m - nb * np.sum((m - b) * nb, -1, keepdims=True)
        soft = np.sum(na * nb, -1, keepdims=True) > 0.2
        bulge = np.where(soft, (pa + pb) / 2 - m, 0) * 0.7
        z = np.zeros_like(t)
        extra = np.stack([z[:, 0], bulge[:, 0], bulge[:, 2], bulge[:, 0], z[:, 1], bulge[:, 1], bulge[:, 2], bulge[:, 1], z[:, 2], bulge[:, 0], bulge[:, 1], bulge[:, 2]], 1).reshape(-1, 3)
        self.pos = cut(self.pos) + extra
        self.nor = unit(cut(self.nor))
        self.uv, self.wei = cut(self.uv), cut(self.wei)
        if hasattr(self, "src_pos"):
            self.src_pos = cut(self.src_pos)
        self.mat = np.repeat(self.mat, 4)

    # -------------------------------- 칠

    def bake(self, size, values):
        """그림의 점마다 몸 위의 값(자리 등)."""
        out = np.zeros((size, size, values.shape[1]), np.float32)
        on = np.zeros((size, size), bool)
        px = self.uv * size
        for t in range(len(self.mat)):
            a, b, c = px[t * 3:t * 3 + 3]
            lo = np.maximum(np.floor(np.min([a, b, c], 0) - 1).astype(int), 0)
            hi = np.minimum(np.ceil(np.max([a, b, c], 0) + 1).astype(int), size)
            det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(det) < 1e-9 or (hi <= lo).any():
                continue
            xs, ys = np.meshgrid(np.arange(lo[0], hi[0]) + 0.5, np.arange(lo[1], hi[1]) + 0.5)
            u = ((xs - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (ys - a[1])) / det
            v = ((b[0] - a[0]) * (ys - a[1]) - (xs - a[0]) * (b[1] - a[1])) / det
            pad = 1.2 / max(abs(det) ** 0.5, 1.0)
            m = (u >= -pad) & (v >= -pad) & (u + v <= 1 + pad)
            q = values[t * 3:t * 3 + 3]
            sl = (slice(lo[1], hi[1]), slice(lo[0], hi[0]))
            out[sl][m] = q[0] + u[m][:, None] * (q[1] - q[0]) + v[m][:, None] * (q[2] - q[0])
            on[sl] |= m
        return out, on

    def source(self, kind, tag=""):
        f = [p for p in glob.glob(f"{SRC}/{self.spec['from']}/*_{kind}.tga") if ("reins" in p) == (tag == "reins")]
        return Image.open(f[0]).convert("RGB")

    def paint(self):
        n = self.spec["image"]
        img = np.asarray(self.source("color").resize((n, n), Image.LANCZOS), np.float64) / 255
        nrm = np.asarray(self.source("bump").resize((n, n), Image.LANCZOS), np.float64) / 255
        if self.name in ("wolf", "bear"):
            head = self.w("Head", "Ear L", "Ear R", "Xtra Eye L", "Xtra Eye R", "Xtra Mouth", "Neck2")
            ear = self.w("Ear L", "Ear R")
            leg = self.w("Forearm", "Hand", "Finger0", "Calf", "Foot", "Toe0")
            val, on = self.bake(n, np.concatenate([self.src_pos, np.stack([head, ear, leg], 1), self.nor], 1))
            lum = img @ [0.3, 0.59, 0.11]
            w = ndimage.gaussian_filter(on.astype(float), 14)
            low = ndimage.gaussian_filter(np.where(on, lum, 0), 14) / np.maximum(w, 1e-3)
            detail = np.clip((lum + 0.05) / (low + 0.05), 0.35, 2.2)
            c = getattr(self, "fur_" + self.name)(val[on].astype(float), detail[on], img[on], lum[on])
            ys, xs = np.nonzero(on)
            inside = (xs < n * 0.375) & ((ys < n * 0.09) | (ys > n * 0.905))  # 입안과 이빨
            c[inside] = img[on][inside]
            img[on] = c
            near = ndimage.distance_transform_edt(~on, return_distances=False, return_indices=True)
            img = img[near[0], near[1]]
        elif "horse" in self.name:
            blue = np.clip((img[..., 2] - img[..., 0]) * 8, 0, 1)[..., None]  # 푸른 갈기는 검은 갈색으로
            img = img + ((img @ [0.3, 0.59, 0.11])[..., None] * [1.05, 0.98, 0.92] - img) * blue
            img = np.clip(img * (1.5 if self.name.startswith("horse_a") else 1.0), 0, 1) ** (0.88 if self.name.startswith("horse_a") else 1.0)
        return np.clip(img, 0, 1), nrm

    EYE = {"wolf": "#c08a2c", "bear": "#4a2a12"}

    def face(self, p, c, img, lum, nose_z):
        """눈과 코는 원본 그대로."""
        for e in SRC_EYES:
            d = np.linalg.norm(p - e, axis=1)
            iris = smooth(lum, 0.07, 0.2) * (1 - smooth(lum, 0.5, 0.65)) * (1 - smooth(d, 0.007, 0.009))
            c = mix(c, mix(img, color(self.EYE[self.name]) * (0.35 + 2.2 * lum)[:, None], iris), 1 - smooth(d, *((0.009, 0.014) if self.name == "bear" else (0.011, 0.017))))
        nose = smooth(p[:, 2], nose_z - 0.03, nose_z - 0.018) * (1 - smooth(lum, 0.16, 0.3))
        return mix(c, img * 0.9, nose)

    def fur_wolf(self, v, detail, img, lum):
        p, head, ear, leg, nor = v[:, :3], v[:, 3], v[:, 4], v[:, 5], v[:, 6:9]
        n = self.noise
        big, mid = n.fbm(p, 9), n.fbm(p + 4, 30, 4, (1, 1, 0.45))
        back = smooth(p[:, 1] + (big - 0.5) * 0.12 + nor[:, 1] * 0.05, 0.5, 0.64) * (1 - leg)
        c = mix(np.broadcast_to(color("#7f7464"), p.shape), color("#57534d"), back)  # 옆구리는 누런 회색, 등은 짙은 회색
        c = mix(c, color("#2b2926"), back * smooth(mid, 0.42, 0.6) * 0.8)
        c = mix(c, color("#2a2826"), smooth(-p[:, 2], 0.49, 0.56) * 0.7)  # 꼬리 끝
        c = mix(c, color("#a89f90"), smooth(-nor[:, 1], 0.15, 0.7) * (1 - head) * 0.75)  # 배
        c = mix(c, color("#948571"), leg * 0.75)
        # 얼굴: 주둥이 옆과 뺨은 희고, 콧등과 이마는 회갈색
        z = p[:, 2]
        cheek = head * smooth(0.735 - p[:, 1] + (mid - 0.5) * 0.03, 0.0, 0.03)
        c = mix(c, color("#645c52"), head * 0.8)
        c = mix(c, color("#b0a797"), cheek * 0.75)
        c = mix(c, color("#453f39"), head * smooth(z, 0.6, 0.66) * smooth(p[:, 1], 0.70, 0.72) * 0.6)
        c = mix(c, color("#5d5046"), ear * 0.7)
        c = c * (detail ** (1.0 - 0.45 * head))[:, None] * (0.86 + 0.3 * mid)[:, None]
        return self.face(p, c, img, lum, 0.71)

    def fur_bear(self, v, detail, img, lum):
        p, head, ear, leg, nor = v[:, :3], v[:, 3], v[:, 4], v[:, 5], v[:, 6:9]
        n = self.noise
        big, mid, fine = n.fbm(p, 7), n.fbm(p + 4, 34, 4, (1, 0.45, 0.7)), n.fbm(p + 9, 120, 2, (1, 0.3, 0.5))
        c = mix(np.broadcast_to(color("#4a3222"), p.shape), color("#664830"), smooth(big + 0.15 * nor[:, 1], 0.42, 0.66))
        c = mix(c, color("#33231a"), np.clip(leg * 0.75 + 0.25 * smooth(-nor[:, 1], 0.1, 0.8), 0, 1))
        c = mix(c, color("#7a5c40"), smooth(p[:, 1], 0.6, 0.72) * smooth(mid, 0.45, 0.7) * (1 - head) * 0.6)  # 등의 바랜 털끝
        c = mix(c, color("#573c28"), head * 0.8)
        c = mix(c, color("#86684a"), head * smooth(p[:, 2], 0.6, 0.66) * 0.75)  # 주둥이
        c = mix(c, color("#3a2819"), ear * 0.6)
        c = c * (detail ** (1.1 - 0.75 * head))[:, None] * (0.62 + 0.5 * mid + 0.26 * fine)[:, None]
        return self.face(p, c, img, lum, 0.71)

    # -------------------------------- 저장

    def save(self):
        img, nrm = self.paint()
        reins = np.repeat(self.mat == next((i for i, m in enumerate(self.mats) if m == "reins"), -1), 3)
        blobs = []
        n = self.spec["image"]
        if reins.any():  # 고삐 그림은 몸 그림에서 안 쓰는 구석으로 옮긴다
            r = np.asarray(self.source("color", "reins").resize((128, 128), Image.LANCZOS), np.float64) / 255
            x, y = self.free_corner(128 / n)
            px, py = int(x * n), int(y * n)
            img[py:py + 128, px:px + 128] = r
            nrm[py:py + 128, px:px + 128] = [0.5, 0.5, 1.0]
            self.uv[reins] = np.clip(self.uv[reins] % 1.0001, 0.02, 0.98) * 128 / n + [x, y]
        meshes = [{"name": "Skin", "primitives": [primitive(blobs, self.pos, self.nor, self.uv, self.gw, self.fur())]}]
        par = {b: self.rig[b][0] for b in self.bones}
        index = {b: i for i, b in enumerate(self.bones)}
        nodes = []
        for i, b in enumerate(self.bones):
            o = self.rest[i] - (self.rest[index[par[b]]] if par[b] else 0)
            nodes.append({"name": b, "translation": o.tolist()})
            kids = [index[x] for x in self.bones if par[x] == b]
            if kids:
                nodes[-1]["children"] = kids
        inv = np.tile(np.eye(4), (len(nodes), 1, 1))
        inv[:, :3, 3] = -self.rest
        blobs.append((np.swapaxes(inv, 1, 2).reshape(-1, 16).astype(np.float32), "MAT4", None))
        ibm, nb = len(blobs) - 1, len(nodes)
        anims = []
        for name, rot, move in clips_for(self.spec["gaits"], self.bones, par, self.rest):
            k = len(move)
            blobs.append((np.arange(k, dtype=np.float32) / FPS, "SCALAR", None))
            time, samplers, channels = len(blobs) - 1, [], []
            for i in range(nb):
                q = quat(rot[:, i])
                for f in range(1, k):
                    if np.dot(q[f], q[f - 1]) < 0:
                        q[f] = -q[f]
                blobs.append((q.astype(np.float32), "VEC4", None))
                samplers.append({"input": time, "output": len(blobs) - 1})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": i, "path": "rotation"}})
            blobs.append((move.astype(np.float32), "VEC3", None))
            samplers.append({"input": time, "output": len(blobs) - 1})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": 0, "path": "translation"}})
            anims.append({"name": name, "samplers": samplers, "channels": channels})
        for i, m in enumerate(meshes):
            nodes.append({"name": m["name"], "mesh": i, "skin": 0})
        write_glb(f"{OUT}/{self.name}.glb", {
            "scenes": [{"nodes": [0] + list(range(nb, len(nodes)))}], "nodes": nodes, "meshes": meshes, "animations": anims,
            "skins": [{"joints": list(range(nb)), "inverseBindMatrices": ibm, "skeleton": 0}]}, blobs)
        Image.fromarray((img * 255).astype(np.uint8)).save(f"{OUT}/{self.name}.webp", quality=88)
        Image.fromarray((np.clip(nrm, 0, 1) * 255).astype(np.uint8)).save(f"{OUT}/{self.name}_n.webp", quality=90)
        lo, hi = self.pos.min(0), self.pos.max(0)
        print(self.name, len(self.mat), "tris", "size", (hi - lo).round(2))

    def fur(self):
        """점마다 털 길이 0~1(꼭짓점 색의 빨강, fur.gdshader가 읽는다). 털을 겹쳐 그리지 않는 동물은 None."""
        if self.name not in ("wolf", "bear"):
            return None
        long = self.w("Neck", "Neck1", "Neck2", "Spine", "Spine1", "Spine2", "Clavicle", "Tail", "Tail1", "Tail2", "Tail3", "Pelvis")
        a = long + 0.8 * self.w("UpperArm", "Thigh") + 0.35 * self.w("Forearm", "Calf") + 0.15 * self.w("Hand", "Foot", "Finger0", "Toe0")
        a += self.w("Head") * 0.7 * (1 - smooth(self.src_pos[:, 2], 0.5, 0.59)) + 0.25 * self.w("Ear L", "Ear R")
        return np.repeat(np.clip(a, 0, 1)[:, None], 3, 1)

    def free_corner(self, s):
        used = np.zeros((64, 64), bool)
        c = np.clip((self.uv * 64).astype(int), 0, 63)
        t = c.reshape(-1, 3, 2)
        for a, b in zip(t.min(1), t.max(1)):
            used[a[1]:b[1] + 1, a[0]:b[0] + 1] = True
        k = int(np.ceil(s * 64))
        for y in range(64 - k + 1):
            for x in range(64 - k + 1):
                if not used[y:y + k, x:x + k].any():
                    return x / 64, y / 64
        raise SystemExit("고삐 그림을 둘 빈 곳이 없음")


def primitive(blobs, pos, nor, uv, wei, tone=None):
    order = np.argsort(-wei, axis=1)[:, :4]
    w = np.take_along_axis(wei, order, 1)
    w /= w.sum(1, keepdims=True)
    order = np.where(w > 0, order, 0)
    key = np.round(np.concatenate([pos * 1e5, nor * 200, uv * 8192], 1)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    k = len(blobs)
    blobs += [(pos[first].astype(np.float32), "VEC3", 34962), (nor[first].astype(np.float32), "VEC3", 34962), (uv[first].astype(np.float32), "VEC2", 34962),
              (order[first].astype(np.uint8), "VEC4", 34962), (w[first].astype(np.float32), "VEC4", 34962), (inv.reshape(-1).astype(np.uint32), "SCALAR", 34963)]
    at = {"POSITION": k, "NORMAL": k + 1, "TEXCOORD_0": k + 2, "JOINTS_0": k + 3, "WEIGHTS_0": k + 4}
    if tone is not None:
        blobs.append((tone[first].astype(np.float32), "VEC3", 34962))
        at["COLOR_0"] = k + 6
    return {"attributes": at, "indices": k + 5}


SRC_EYES = np.array([[0.0425, 0.7125, 0.6005], [-0.0425, 0.7125, 0.6005]])  # 원본 개의 눈알 자리

if __name__ == "__main__":
    for nm in sys.argv[4:] or CAST:
        Animal(nm, CAST[nm]).save()
