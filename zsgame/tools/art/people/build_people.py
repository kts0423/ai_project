"""사람·좀비 모델을 만든다: 원본(Microsoft Rocketbox, MIT)을 게임 뼈대로 줄이고, 그림을 한 장으로 모으고, 좀비로 바꾼다.

사용: python -I build_people.py 읽은원본폴더 원본그림폴더 결과폴더 [이름…]
결과: <이름>.glb(몸, 있으면 머리카락·방어판 메시) + <이름>.webp(색) + <이름>_n.webp(요철)
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rig import BONES, INDEX, PAR, rest_frames, rot, skeleton_nodes, unit, write_glb

NPZ, SRC, OUT = sys.argv[1:4]
CAST = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cast.json"), encoding="utf-8"))
CELL = 1024
STRIP = 32  # 맨 아래 단색 띠(덧붙인 뿔·방독면 등의 색)
HIP = 0.9  # 모든 사람의 골반 높이를 맞춰 동작을 함께 쓴다


# ---------------------------------------------------------------- 뼈

def bone_groups(names):
    """원본 뼈 → 게임 뼈."""
    out = []
    for n in (str(x)[6:] for x in names):
        side = n[0] if n[:2] in ("L ", "R ") else ""
        b = n[2:] if side else n
        if side:
            if b == "Clavicle": t = "Shoulder"
            elif b == "Forearm": t = "LowerArm"
            elif b == "Thigh": t = "UpperLeg"
            elif b == "Calf": t = "LowerLeg"
            elif b.startswith("Toe"): t = "Foot"
            elif b.startswith("Finger0"): t = "Thumb1" if b == "Finger0" else "Thumb2"
            elif b.startswith("Finger"): t = "Middle1" if len(b) == 7 else "Middle2"
            else: t = b
            out.append(f"{t}.{side}")
        else:
            out.append({"Pelvis": "Body", "Spine": "Abdomen", "Spine1": "Chest", "Spine2": "Torso", "Neck": "Neck"}.get(b, "Head"))
    return [INDEX[t] for t in out]


# ---------------------------------------------------------------- 무늬

class Noise:
    """3차원 부드러운 잡음(몸 위의 자리로 읽어 이음새가 없다)."""

    def __init__(self, seed):
        self.g = np.random.default_rng(seed).random((48, 48, 48)).astype(np.float32)

    def at(self, p, scale, stretch=(1, 1, 1)):
        q = (p * np.asarray(stretch) * scale + 20.0).T
        return ndimage.map_coordinates(self.g, q, order=1, mode="grid-wrap")

    def fbm(self, p, scale, octaves=4, stretch=(1, 1, 1)):
        s, a, t = 0, 1.0, 0
        for o in range(octaves):
            s = s + a * self.at(p + o * 3.7, scale * 2 ** o, stretch)
            t += a
            a *= 0.55
        return s / t


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (np.asarray(b, np.float32) - a) * t[..., None]


def color(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)


# ---------------------------------------------------------------- 사람 하나

class Person:
    def __init__(self, name, spec):
        self.name, self.spec = name, spec
        d = np.load(f"{NPZ}/{spec['from']}.npz")
        self.src = f"{SRC}/{spec['from']}"
        self.mats = [str(m) for m in d["mats"]]
        keep = np.ones(len(d["mat"]), bool)
        for i, m in enumerate(self.mats):
            if any(m.endswith(x) for x in spec.get("drop", [])):
                keep &= d["mat"] != i
        k3 = np.repeat(keep, 3)
        self.mat = d["mat"][keep]
        self.pos, self.nor, self.uv = (d[k][k3].astype(np.float64) for k in ("pos", "nor", "uv"))
        self.rest = rest_frames(d["bones"], d["rest"])
        names = [str(x) for x in d["bones"]]
        self.face = {n[6:]: d["rest"][i][:3, 3].copy() for i, n in enumerate(names)}
        s = HIP / self.rest[0][1, 3]
        self.pos *= s
        self.rest[:, :3, 3] *= s
        self.face = {k: v * s for k, v in self.face.items()}
        full = d["wei"][k3].astype(np.float64)
        self.jaw(full, names)
        grp = bone_groups(d["bones"])
        self.wei = np.zeros((len(self.pos), len(BONES)))
        for i, g in enumerate(grp):
            self.wei[:, g] += full[:, i]
        self.wei /= self.wei.sum(1, keepdims=True)
        self.noise = Noise(sum(map(ord, name)) * 7)
        self.shape()
        self.layout()
        self.extra_tris = []
        self.armor = None

    # -------------------------------- 몸 모양

    def jaw(self, w, names):
        """좀비는 입을 벌리고 있다."""
        deg = self.spec.get("jaw", 0)
        if not deg:
            return
        low = [i for i, n in enumerate(names) if any(n.endswith(k) for k in ("MJaw", "MBottomLip", "MTongue", "LMouthBottom", "RMouthBottom"))]
        t = w[:, low].sum(1) + 0.4 * w[:, [i for i, n in enumerate(names) if n.endswith("MouthCorner")]].sum(1)
        at = self.face["MJaw"]
        r = rot([1, 0, 0], deg)
        self.pos += t[:, None] * ((self.pos - at) @ r.T + at - self.pos)
        self.nor = unit(self.nor + t[:, None] * (self.nor @ r.T - self.nor))

    def push(self, center, radius, amount, stretch=(1, 1, 1)):
        """한 곳을 부풀리거나(+) 꺼뜨린다(-)."""
        d = np.linalg.norm((self.pos - center) * np.asarray(stretch), axis=1) / radius
        self.pos += self.flat_normals() * (amount * np.exp(-d * d * 2))[:, None]

    def flat_normals(self):
        """자리가 같은 점끼리 평균 낸 법선(이음새가 벌어지지 않게)."""
        key = np.round(self.pos * 4000).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        s = np.zeros((inv.max() + 1, 3))
        np.add.at(s, inv, self.nor)
        return unit(s)[inv]

    def shape(self):
        sp = self.spec
        before = self.pos.copy()
        for bone, k in sp.get("bulk", {}).items():  # 뼈를 축으로 굵게
            for b in ([bone] if bone in INDEX else [bone + ".L", bone + ".R"]):
                i = INDEX[b]
                axis = self.rest[i][:3, 1]
                off = self.pos - self.rest[i][:3, 3]
                off -= axis * (off @ axis)[:, None]
                self.pos += off * ((k - 1) * self.wei[:, i])[:, None]
        out = sp.get("shoulders_out", 0.0)
        if out:
            for s, sx in (("L", 1), ("R", -1)):
                chain = [INDEX[f"{b}.{s}"] for b in ("UpperArm", "LowerArm", "Hand", "Middle1", "Middle2", "Thumb1", "Thumb2")]
                t = self.wei[:, chain].sum(1) + 0.5 * self.wei[:, INDEX[f"Shoulder.{s}"]]
                self.pos[:, 0] += sx * out * t
                self.rest[chain, 0, 3] += sx * out
        for p in sp.get("push", []):
            self.push(np.array(p["at"]), p["r"], p["by"], p.get("stretch", (1, 1, 1)))
        if "zombie" in sp:  # 볼과 관자놀이가 꺼짐
            for k, by in (("LCheek", -0.007), ("RCheek", -0.007), ("LMasseter", -0.008), ("RMasseter", -0.008)):
                self.push(self.face[k], 0.026, by)
        if np.abs(self.pos - before).max() > 0.012:
            self.renormal(np.linalg.norm(self.pos - before, axis=1))

    def renormal(self, moved):
        """많이 바뀐 곳의 법선을 새로 구한다."""
        t = self.pos.reshape(-1, 3, 3)
        fn = np.repeat(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), 3, axis=0)
        key = np.round(self.pos * 4000).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        s = np.zeros((inv.max() + 1, 3))
        np.add.at(s, inv, fn)
        n = unit(s)[inv]
        n *= np.sign(np.sum(n * self.nor, 1, keepdims=True) + 1e-9)
        self.nor = unit(self.nor + (n - self.nor) * smooth(moved, 0.002, 0.012)[:, None])

    # -------------------------------- 그림 자리

    def layout(self):
        self.cells, extra = {}, []
        for i in np.unique(self.mat):
            m = self.mats[i]
            if m.endswith("_opacity"):
                continue
            if m.endswith("_body"): self.cells[i] = (0, 0, CELL)
            elif m.endswith("_head"): self.cells[i] = (CELL, 0, CELL)
            else: extra.append(i)
        for k, i in enumerate(extra):
            self.cells[i] = (k * CELL // 2, CELL, CELL // 2)
        self.w, self.h = CELL * 2, CELL + (CELL // 2 if extra else 0) + STRIP
        self.hair = np.isin(self.mat, [i for i in range(len(self.mats)) if self.mats[i].endswith("_opacity")])
        self.auv = self.uv.copy()
        self.auv[:, 1] = 1 - self.auv[:, 1]
        for i, (x, y, s) in self.cells.items():
            m = np.repeat(self.mat == i, 3)
            u = np.clip(self.auv[m], 0.0005, 0.9995)
            self.auv[m] = (u * s + [x, y]) / [self.w, self.h]

    def picture(self, i, kind):
        base = self.mats[i]
        f = [p for p in glob.glob(f"{self.src}/{base}_{kind}*.tga")]
        return Image.open(sorted(f, key=len)[0]) if f else None

    def bake(self):
        """그림의 점마다 몸 위의 자리."""
        pm = np.zeros((self.h, self.w, 3), np.float32)
        cover = np.zeros((self.h, self.w), np.int16) - 1
        px = self.auv * [self.w, self.h]
        for t in np.nonzero(~self.hair)[0]:
            a, b, c = px[t * 3:t * 3 + 3]
            lo = np.floor(np.minimum(np.minimum(a, b), c) - 1).astype(int)
            hi = np.ceil(np.maximum(np.maximum(a, b), c) + 1).astype(int)
            lo, hi = np.maximum(lo, 0), np.minimum(hi, [self.w, self.h])
            det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(det) < 1e-9 or (hi <= lo).any():
                continue
            xs, ys = np.meshgrid(np.arange(lo[0], hi[0]) + 0.5, np.arange(lo[1], hi[1]) + 0.5)
            u = ((xs - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (ys - a[1])) / det
            v = ((b[0] - a[0]) * (ys - a[1]) - (xs - a[0]) * (b[1] - a[1])) / det
            pad = 1.5 / max(abs(det) ** 0.5, 1.0)
            m = (u >= -pad) & (v >= -pad) & (u + v <= 1 + pad)
            p = self.pos[t * 3:t * 3 + 3]
            q = p[0] + u[m][:, None] * (p[1] - p[0]) + v[m][:, None] * (p[2] - p[0])
            sl = (slice(lo[1], hi[1]), slice(lo[0], hi[0]))
            pm[sl][m] = q
            cover[sl][m] = self.mat[t]
        return pm, cover

    # -------------------------------- 칠하기

    def paint(self):
        img = np.zeros((self.h, self.w, 3), np.float32)
        nrm = np.zeros((self.h, self.w, 3), np.float32) + [0.5, 0.5, 1.0]
        for i, (x, y, s) in self.cells.items():
            c = self.picture(i, "color")
            img[y:y + s, x:x + s] = np.asarray(c.convert("RGB").resize((s, s), Image.LANCZOS), np.float32) / 255
            n = self.picture(i, "normal")
            if n is not None:
                nrm[y:y + s, x:x + s] = np.asarray(n.convert("RGB").resize((s, s), Image.LANCZOS), np.float32) / 255
        pm, cover = self.bake()
        on = cover >= 0
        p, c, mat = pm[on].astype(np.float64), img[on], cover[on]
        head = np.isin(mat, [i for i in self.cells if self.mats[i].endswith("_head")])
        body = np.isin(mat, [i for i in self.cells if self.mats[i].endswith("_body")])
        c = self.dress(p, c, head, body)
        if "zombie" in self.spec:
            c = self.rot_skin(p, c, head, body)
        img[on] = c
        # 빈 곳은 가까운 색으로 채워 줄여도 이음새에 검은 줄이 안 생기게
        near = ndimage.distance_transform_edt(~on, return_distances=False, return_indices=True)
        img = img[near[0], near[1]]
        self.swatches(img)
        return np.clip(img, 0, 1), nrm

    def skin(self, p, c, head, body):
        """살갗인 정도(0~1): 살색이면서, 옷에 비슷한 색이 있어도 헷갈리지 않는 자리."""
        r, g, b = c[:, 0], c[:, 1], c[:, 2]
        v = c.max(1)
        sat = (v - c.min(1)) / np.maximum(v, 1e-3)
        tone = smooth(r - b, 0.05, 0.13) * smooth(r - g, 0.01, 0.05) * smooth(v, 0.12, 0.25) * (1 - smooth(sat, 0.72, 0.85))
        where = self.spec.get("skin", "arms")
        sh = self.rest[INDEX["UpperArm.L"]][0, 3]
        hand = self.rest[INDEX["Hand.L"]][0, 3]
        ax = np.abs(p[:, 0])
        if where == "all": area = body.astype(float)
        elif where == "hands": area = body * smooth(ax, hand - 0.05, hand - 0.01)
        else: area = body * smooth(ax, sh + 0.02, sh + 0.06)
        neck = self.rest[INDEX["Neck"]][1, 3]
        area = np.maximum(area, body * smooth(p[:, 1], neck - 0.05, neck))
        return tone * np.maximum(area, head)

    def dress(self, p, c, head, body):
        """옷 색 바꾸기: tint = [색, 세기], 밝기는 남긴다."""
        t = self.spec.get("tint")
        lum = (c @ np.array([0.3, 0.59, 0.11], np.float32))[:, None]
        if t:
            cloth = (1 - self.skin(p, c, head, body)) * (~head if not t.get("head") else 1.0)
            goal = lum * color(t["color"]) * t.get("gain", 2.0) + t.get("lift", 0.0)
            c = mix(c, goal, cloth * t.get("amount", 1.0))
        for b in self.spec.get("paint", []):  # 상표 지우기
            d = np.max(np.abs((p - b["at"]) / b["half"]), axis=1)
            c = mix(c, color(b["color"]) * (0.7 + 0.6 * self.noise.fbm(p, 60)[:, None]), (1 - smooth(d, 0.8, 1.0)))
        return c

    def rot_skin(self, p, c, head, body):
        z = self.spec["zombie"]
        n = self.noise
        skin = self.skin(p, c, head, body)
        gray = np.array([0.3, 0.59, 0.11], np.float32)
        lum = c @ gray
        big, mid, fine = n.fbm(p, 7), n.fbm(p + 5, 24), n.fbm(p + 9, 90, 3)
        # 살갗: 핏기 없는 색 + 얼룩 + 핏줄
        pale, dark = color(z.get("pale", "#a3a48c")), color(z.get("dark", "#5d5f4c"))
        tone = mix(np.broadcast_to(pale, c.shape), dark, smooth(big * 0.6 + mid * 0.4, 0.42, 0.62))
        dead = tone * np.minimum(lum / 0.68, 1.12)[:, None] ** 1.2
        c = mix(c, dead, skin * z.get("death", 0.82))
        bruise = smooth(n.fbm(p + 13, 11), 0.55, 0.68) * skin
        c = mix(c, color("#4c3340") * (0.6 + lum[:, None]), bruise * 0.35)
        vein = np.abs(n.fbm(p + 21, 22, 3) - 0.5)
        c = mix(c, color(z.get("vein", "#3b3a40")), (1 - smooth(vein, 0.0, 0.014)) * skin * smooth(big, 0.4, 0.6) * 0.6)
        # 옷: 때와 얼룩, 아래로 갈수록 흙
        cloth = (1 - skin) * body
        c = mix(c, lum[:, None] * color("#a89f8c") * 1.25, (1 - skin) * z.get("fade", 0.35))
        c = c * (1 - (0.55 * smooth(big, 0.42, 0.68) * (1 - skin) * z.get("dirt", 1.0))[:, None])
        mud = smooth(0.75 - p[:, 1] + (mid - 0.5) * 0.8, 0.1, 0.8) * cloth
        c = mix(c, color("#4a3d2c") * (0.5 + 0.8 * fine[:, None]), mud * 0.65)
        # 상처: 옷과 살이 찢어져 속이 보인다
        tear = n.fbm(p + 31, 13, 3, (1.0, 0.45, 1.0))
        cut = z.get("tears", 0.69)
        wound = smooth(tear, cut, cut + 0.02) * np.maximum(body, 0.0)
        rim = smooth(tear, cut - 0.05, cut) * (1 - wound) * body
        flesh = mix(np.broadcast_to(color("#5a1512"), c.shape), color("#2a0a0a"), smooth(fine, 0.35, 0.65))
        c = mix(c, color("#2a1a16"), rim * 0.6)
        c = mix(c, flesh, wound)
        # 피: 입에서 흘러내린 것, 손, 튄 자국
        mouth = (self.face["MUpperLip"] + self.face["MBottomLip"]) / 2
        q = p - mouth
        side = np.abs(q[:, 0]) / (0.028 + 0.18 * np.clip(-q[:, 1], 0, 1))
        front = smooth(p[:, 2], mouth[2] - 0.1, mouth[2] - 0.05)
        run = (1 - smooth(side, 0.5, 1.1)) * smooth(-q[:, 1], -0.02, 0.0) * (1 - smooth(-q[:, 1], 0.05, 0.45)) * front
        drip = n.fbm(p + 41, 45, 3, (1.0, 0.12, 1.0))
        b = run * smooth(drip + run * 0.35, 0.5, 0.62)
        near = 1 - smooth(np.linalg.norm(q * [0.8, 1.2, 1.0], axis=1), 0.02, 0.05)
        b = np.maximum(b, near * smooth(mid, 0.3, 0.5) * 0.9)
        hx = self.rest[INDEX["Hand.L"]][0, 3]
        b = np.maximum(b, smooth(np.abs(p[:, 0]), hx - 0.12, hx + 0.05) * smooth(drip * 0.5 + mid * 0.5, 0.5, 0.6))
        spat = n.fbm(p + 51, 16, 4)
        b = np.maximum(b, smooth(spat, z.get("splat", 0.64), z.get("splat", 0.64) + 0.05) * 0.85)
        amount = np.clip(b * z.get("blood", 0.9), 0, 1)
        c = mix(c, color("#340807") * (0.45 + 0.8 * fine[:, None] + 0.35 * lum[:, None]), amount)
        # 눈두덩과 입술이 검게 꺼진다
        for e in ("LEye", "REye"):
            d = np.linalg.norm(p - self.face[e], axis=1)
            sock = (1 - smooth(d, 0.018, 0.042)) * head * smooth(p[:, 2], self.face[e][2] - 0.005, self.face[e][2] + 0.01)
            c = c * (1 - 0.72 * sock[:, None])
            ball = (d < 0.0145) * head
            eye = color(z.get("eye", "#c9c3a4")) * (0.35 + 1.0 * lum[:, None])
            c = mix(c, eye * [1.0, 0.93, 0.85], ball * 0.8)
        for b in z.get("sores", []):  # 고름 주머니 등 부푼 자리
            d = np.linalg.norm((p - b["at"]) * b.get("stretch", [1, 1, 1]), axis=1) / b["r"]
            c = mix(c, color(b["color"]) * (0.55 + 0.9 * mid[:, None]), 1 - smooth(d + (mid - 0.5) * 0.5, 0.55, 0.95))
            c = mix(c, color("#3a1512"), (1 - smooth(np.abs(d - 1.0 + (mid - 0.5) * 0.5), 0.02, 0.2)) * 0.5)
        return c

    SWATCH = ["#c9bb98", "#1c1e20", "#3a4044", "#6e767b", "#8a5a2e", "#2f5a66", "#4a4030", "#8fae3c"]

    def swatches(self, img):
        rng = np.random.default_rng(3)
        y0 = self.h - STRIP
        w = self.w // len(self.SWATCH)
        for i, h in enumerate(self.SWATCH):
            g = ndimage.gaussian_filter(rng.random((STRIP, w)), 1.2, mode="wrap")
            g = (g - g.min()) / (g.max() - g.min())
            img[y0:, i * w:(i + 1) * w] = color(h) * (0.65 + 0.6 * g)[..., None]

    # -------------------------------- 덧붙이기

    def add(self, tris, bone, swatch, uv=None):
        """삼각형(n × 3 × 3)을 뼈 하나에 붙인다. 색은 아래 띠의 swatch번."""
        tris = np.asarray(tris, float)
        flat = tris.reshape(-1, 3)
        key = np.round(flat * 5000).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        fn = unit(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]))
        nor = np.repeat(fn, 3, 0)
        s = np.zeros((inv.max() + 1, 3))
        np.add.at(s, inv.reshape(-1), nor)
        soft = unit(s)[inv.reshape(-1)]
        nor = np.where((np.sum(soft * nor, 1) > 0.6)[:, None], soft, nor)  # 완만한 모서리만 부드럽게
        w = self.w // len(self.SWATCH)
        k = np.abs(flat @ np.array([[13.0, 3.0], [7.0, 17.0], [5.0, 11.0]])) % 1.0
        auv = np.stack([(swatch * w + 6 + k[:, 0] * (w - 12)) / self.w, (self.h - STRIP + 6 + k[:, 1] * (STRIP - 12)) / self.h], 1)
        auv = np.repeat(auv.reshape(-1, 3, 2).mean(1), 3, 0) + (auv - np.repeat(auv.reshape(-1, 3, 2).mean(1), 3, 0)) * 0.3
        wei = np.zeros((len(flat), len(BONES)))
        wei[:, INDEX[bone]] = 1
        self.pos = np.concatenate([self.pos, flat]); self.nor = np.concatenate([self.nor, nor])
        self.auv = np.concatenate([self.auv, auv]); self.wei = np.concatenate([self.wei, wei])
        self.hair = np.concatenate([self.hair, np.zeros(len(tris), bool)])

    def extras(self):
        for e in self.spec.get("add", []):
            at = np.array(e.get("at", [0, 0, 0]), float)
            if e.get("from"):  # 얼굴 자리 기준
                f = e["from"]
                at = at + (self.face[f] if f in self.face else self.rest[INDEX[f]][:3, 3])
            r = np.eye(3)
            for axis, deg in zip(np.eye(3), e.get("rot", [0, 0, 0])):
                r = rot(axis, deg) @ r
            t = {"spike": spike, "tube": tube, "blob": blob, "box": box}[e["shape"]](*e["size"])
            self.add(t @ r.T + at, e["bone"], e.get("swatch", 0))

    def plates(self):
        """방어판(따로 된 메시, 부서지면 숨긴다): 몸 앞면에서 조금 띄운 휜 철판과 어깨 덮개."""
        out = []
        for pl in self.spec.get("armor", []):
            at = np.array(pl["at"], float)
            if pl.get("cap"):
                t = blob(*pl["cap"])
                r = rot([0, 0, 1], pl.get("roll", 0))
                out.append(np.maximum(t, [-9, -0.01, -9]) @ r.T + at)
                continue
            w, h = pl["half"]
            m = (np.abs(self.pos[:, 0] - at[0]) < w) & (np.abs(self.pos[:, 1] - at[1]) < h) & (self.pos[:, 2] > 0)
            at[2] = self.pos[m, 2].max() + 0.012
            out.append(plate(w, h, pl.get("bend", 2.2), pl.get("cut", 0.25)) + at)
        return out


def grid(rings):
    """고리(같은 수의 점) 목록 → 삼각형."""
    out = []
    for a, b in zip(rings[:-1], rings[1:]):
        k = len(a)
        for i in range(k):
            j = (i + 1) % k
            out += [[a[i], b[i], b[j]], [a[i], b[j], a[j]]]
    return np.array(out)


def ring(r, y, n, rz=None):
    a = -np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([np.cos(a) * r, np.full(n, y), np.sin(a) * (rz or r)], 1)


def outward(t):
    c = t.reshape(-1, 3).mean(0)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    if np.sum(n * (t.mean(1) - c)) < 0:
        t = t[:, ::-1]
    return t


def spike(r, length, curve=0.0):
    """+Y로 자라며 +Z로 휘는 뿔."""
    k = np.linspace(0, 1, 6)
    rings = [ring(max(r * (1 - s) ** 0.8, 0.001), 0, 8) + [0, s * length, curve * s * s] for s in k]
    return outward(grid(rings))


def tube(r, length, r2=None, n=14):
    r2 = r2 or r
    return outward(grid([ring(0.0005, 0, n), ring(r * 0.9, 0, n), ring(r, 0.1 * length, n), ring(r2, length * 0.9, n), ring(r2 * 0.9, length, n), ring(0.0005, length, n)]))


def blob(rx, ry, rz, n=14):
    a = np.linspace(-np.pi / 2, np.pi / 2, 8)
    return outward(grid([ring(max(np.cos(x), 0.01) * rx, np.sin(x) * ry, n, max(np.cos(x), 0.01) * rz) for x in a]))


def box(x, y, z):
    b = min(x, y, z) * 0.18
    r = lambda s, y_: np.array([[s * (x / 2 - (1 - s) * 0), y_, s * z / 2], [s * x / 2, y_, -s * z / 2], [-s * x / 2, y_, -s * z / 2], [-s * x / 2, y_, s * z / 2]])
    k = 1 - 2 * b / max(x, z)
    return outward(grid([r(0.001, -y / 2), r(k, -y / 2), r(1, -y / 2 + b), r(1, y / 2 - b), r(k, y / 2), r(0.001, y / 2)]))


def plate(w, h, bend, cut, thick=0.01, n=10):
    """옆으로 휘고 모서리를 자른 철판. 가운데가 원점, 앞이 +Z. 징을 박는다."""
    u = np.linspace(-1, 1, n)
    def at(x, y, z):
        k = 1 - cut * max(0.0, abs(x) - (1 - cut)) / cut if cut else 1.0
        px, py = x * w, y * h * k
        return [px, py, z - bend * px * px - 0.35 * py * py]
    out = []
    for z, flip in ((thick, 1), (0.0, -1)):
        for i in range(n - 1):
            for j in range(n - 1):
                q = [at(u[i], u[j], z), at(u[i + 1], u[j], z), at(u[i + 1], u[j + 1], z), at(u[i], u[j + 1], z)]
                out += [q[0:3][::flip], [q[0], q[2], q[3]][::flip]]
    edge = [(x, -1) for x in u] + [(1, y) for y in u[1:]] + [(x, 1) for x in u[::-1][1:]] + [(-1, y) for y in u[::-1][1:]]
    for (a, b), (c, d) in zip(edge, edge[1:]):
        out += [[at(a, b, 0), at(c, d, 0), at(c, d, thick)], [at(a, b, 0), at(c, d, thick), at(a, b, thick)]]
    for x, y in ((-0.72, -0.7), (0.72, -0.7), (-0.72, 0.7), (0.72, 0.7)):
        out += (blob(0.009, 0.009, 0.007, 6) + at(x, y, thick)).tolist()
    return np.array(out)


# ---------------------------------------------------------------- 저장

def primitive(blobs, pos, nor, uv, wei):
    """겹치는 꼭짓점을 합쳐 조각 하나로."""
    order = np.argsort(-wei, axis=1)[:, :4]
    w = np.take_along_axis(wei, order, 1)
    w /= w.sum(1, keepdims=True)
    order = np.where(w > 0, order, 0)
    key = np.round(np.concatenate([pos * 1e5, nor * 200, uv * 8192], 1)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    k = len(blobs)
    blobs += [(pos[first].astype(np.float32), "VEC3", 34962), (nor[first].astype(np.float32), "VEC3", 34962), (uv[first].astype(np.float32), "VEC2", 34962),
              (order[first].astype(np.uint8), "VEC4", 34962), (w[first].astype(np.float32), "VEC4", 34962), (inv.reshape(-1).astype(np.uint32), "SCALAR", 34963)]
    return {"attributes": {"POSITION": k, "NORMAL": k + 1, "TEXCOORD_0": k + 2, "JOINTS_0": k + 3, "WEIGHTS_0": k + 4}, "indices": k + 5}


def build(name, spec):
    p = Person(name, spec)
    img, nrm = p.paint()
    plates = p.plates()
    p.extras()
    n_body = len(p.hair)
    for t in plates:
        p.add(t, "Torso", spec.get("armor_swatch", 3))
    part = np.zeros(len(p.hair), int)
    part[p.hair] = 1
    part[n_body:] = 2
    blobs, meshes = [], []
    for k, label in enumerate(("Skin", "Hair", "Armor")):
        m = np.repeat(part == k, 3)
        if m.any():
            uv = p.auv if k != 1 else np.concatenate([p.uv * [1, -1] + [0, 1], np.zeros((len(p.pos) - len(p.uv), 2))])
            meshes.append({"name": label, "primitives": [primitive(blobs, p.pos[m], p.nor[m], uv[m], p.wei[m])]})
    # 몸 둘레 전체가 발이 바닥(0)에 닿게
    nodes, inv = skeleton_nodes(p.rest)
    blobs.append((np.swapaxes(inv, 1, 2).reshape(-1, 16).astype(np.float32), "MAT4", None))
    nb = len(nodes)
    nodes += [{"name": m["name"], "mesh": i, "skin": 0} for i, m in enumerate(meshes)]
    nodes.append({"name": "Armature", "children": [0] + list(range(nb, nb + len(meshes)))})
    write_glb(f"{OUT}/{name}.glb", {"scenes": [{"nodes": [len(nodes) - 1]}], "nodes": nodes, "meshes": meshes,
                                     "skins": [{"joints": list(range(nb)), "inverseBindMatrices": len(blobs) - 1, "skeleton": 0}]}, blobs)
    Image.fromarray((img * 255).astype(np.uint8)).save(f"{OUT}/{name}.webp", quality=90, method=4)
    Image.fromarray((nrm * 255).astype(np.uint8)).resize((p.w // 2, p.h // 2), Image.LANCZOS).save(f"{OUT}/{name}_n.webp", quality=92, method=4)
    if p.hair.any():
        i = next(i for i, m in enumerate(p.mats) if m.endswith("_opacity"))
        h = p.picture(i, "color").convert("RGBA").resize((512, 512), Image.LANCZOS)
        a = np.asarray(h).astype(np.float32)
        if "zombie" in spec:
            a[..., :3] = a[..., :3] * 0.55 + a[..., :3].mean(-1, keepdims=True) * 0.15
        if "hair_solid" in spec:  # 방독면 유리
            a[..., :3] = color(spec["hair_solid"]) * 255
            a[..., 3] = 255
        Image.fromarray(a.astype(np.uint8)).save(f"{OUT}/{name}_hair.webp", quality=90, method=4, exact=True)
    top = p.pos[:, 1].max()
    print(f"{name}: 삼각형 {[int((part == k).sum()) for k in range(3)]} 키 {top:.2f} 폭 {np.ptp(p.pos[:, 0]):.2f}")


if __name__ == "__main__":
    only = sys.argv[4:]
    for n, s in CAST.items():
        if not n.startswith("_") and (not only or n in only):
            build(n, s)
