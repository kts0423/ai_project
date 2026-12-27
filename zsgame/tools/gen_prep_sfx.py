#!/usr/bin/env python3
"""보급품 투하·출입 카드·외곽 담에 쓸 소리를 미리 만든다(개발용). gen_sfx.py의 합성 함수를 쓰며 외부 녹음은 없다.
실행: python3 tools/gen_prep_sfx.py [이름 …]  →  assets/prep/sfx/*.wav (고정 시드라 항상 같은 파일)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_sfx as g  # noqa: E402
from gen_sfx import SR, decaying_partials, env_ar, env_exp, fft_filter, saw, sine, sweep_filter, t_axis  # noqa: E402

g.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "prep", "sfx")


def noise(d):
    return g.noise(d)


def lay(d, *parts):
    """[(시작 초, 소리, 크기), …]를 한 줄에 놓는다."""
    out = np.zeros(int(SR * d))
    for at, x, gain in parts:
        k = int(SR * at)
        n = min(len(x), len(out) - k)
        if n > 0:
            out[k:k + n] += np.asarray(x[:n]) * gain
    return out


def norm(x):
    return x / max(np.max(np.abs(x)), 1e-9)


def creak(d, f0, f1, rate0, rate1, lo, hi):
    """경첩 삐걱: 걸렸다 미끄러지는 짧은 튕김이 촘촘해졌다 성겨진다. 튕김마다 몸통 울림이 붙는다."""
    n = int(SR * d)
    out = np.zeros(n + SR)
    at = 0.02
    while at < d - 0.05:
        p = at / d
        rate = rate0 + (rate1 - rate0) * np.sin(np.pi * p)
        f = f0 + (f1 - f0) * np.sin(np.pi * p * 0.9) + g.rng.uniform(-6, 6)
        ping = decaying_partials([f, f * 2.02, f * 3.1, f * 4.3], [0.02, 0.014, 0.01, 0.006], 0.07, [1, 0.8, 0.5, 0.3])
        k = int(SR * at)
        out[k:k + len(ping)] += ping * g.rng.uniform(0.55, 1.0) * np.sin(np.pi * min(1.0, p * 1.15)) ** 0.5
        at += (1.0 + g.rng.uniform(-0.16, 0.16)) / rate
    return norm(fft_filter(out[:n], lo, hi))


def thud(d, f, tau, body):
    return norm(sine(f * (1 + 0.5 * np.exp(-t_axis(d) / 0.02)), d) * env_exp(d, tau) + body * fft_filter(noise(d), 80, 900) * env_exp(d, tau * 0.6))


# --- 보급품 투하 ---

def plane():
    """쌍발 프로펠러기: 날개깃이 지나는 소리(68Hz와 69Hz가 맥놀이)와 엔진, 바람. 6초 고리."""
    n = SR * 6
    t = np.arange(n) / SR
    x = np.zeros(n)
    for f, amp in ((68.0, 1.0), (69.0, 0.9)):
        for h in range(1, 13):
            x += amp / h ** 0.85 * np.sin(2 * np.pi * f * h * t + g.rng.uniform(0, 6.28)) * (1 + 0.1 * np.sin(2 * np.pi * (h % 3 + 1) / 6 * t))
    x = norm(x) + 0.35 * norm(sum(np.sin(2 * np.pi * f * t + f) for f in (34, 102, 170, 238)))
    air = g.ring_noise(n, 150, 1400) * g.ring_swell(n, [1, 2, 5], 0.6)
    return x + 0.11 * air


def smoke_hiss():
    """연막이 뿜어 나오는 소리. 4초 고리."""
    n = SR * 4
    x = g.ring_noise(n, 1400, 7000) * g.ring_swell(n, [3, 7, 11], 0.7) + 0.5 * g.ring_noise(n, 250, 900) * g.ring_swell(n, [2, 5], 0.5)
    for k in g.rng.integers(0, n, 60):
        g.ring_add(x, int(k), fft_filter(noise(0.02), 1500, 6000) * env_exp(0.02, 0.004) * g.rng.uniform(1, 4))
    return x


def parachute_open():
    """천이 풀려 나가고, 바람을 받아 크게 펴지고, 잠깐 펄럭인다."""
    d = 1.5
    rush = sweep_filter(noise(0.5), 700, 2600, 1500) * np.linspace(0.1, 1, int(SR * 0.5)) ** 2
    pop = thud(0.5, 62, 0.11, 1.2) + 0.8 * fft_filter(noise(0.5), 300, 2600) * env_exp(0.5, 0.05)
    t = t_axis(0.9)
    flap = fft_filter(noise(0.9), 200, 1500) * np.maximum(0, np.sin(2 * np.pi * (13 - 5 * t) * t)) ** 3 * np.exp(-t / 0.3)
    return lay(d, (0.0, norm(rush), 0.45), (0.45, norm(pop), 1.0), (0.58, norm(flap), 0.4))


def crate_land():
    """무거운 상자가 땅에 떨어짐: 쿵, 나무 받침이 삐걱, 안의 짐과 쇠가 덜컹."""
    d = 1.3
    parts = [(0.0, thud(0.8, 46, 0.16, 1.4), 1.0), (0.0, norm(fft_filter(noise(0.5), 150, 1800) * env_exp(0.5, 0.07)), 0.5),
             (0.02, norm(decaying_partials([173, 291, 402, 655], [0.09, 0.07, 0.05, 0.03], 0.4)), 0.45), (0.2, thud(0.4, 64, 0.07, 1.2), 0.4)]
    for at, gain in ((0.07, 0.22), (0.24, 0.16), (0.33, 0.1), (0.47, 0.05)):
        parts.append((at, norm(decaying_partials([612, 1130, 1790, 2510], [0.07, 0.05, 0.03, 0.02], 0.25)), gain))
    return lay(d, *parts)


def smoke_pop():
    """신호탄 점화: 고리를 뽑는 딸깍, 뇌관, 뿜기 시작."""
    d = 1.1
    jet = fft_filter(noise(0.75), 1200, 7000) * env_ar(0.75, 0.03, 0.45)
    return lay(d, (0.0, norm(g.click(0.05, 2200, 8000, 0.006)), 0.4), (0.06, norm(decaying_partials([3100, 4700], [0.05, 0.03], 0.15)), 0.18),
               (0.3, thud(0.2, 130, 0.03, 2.0), 0.9), (0.33, norm(jet), 0.5))


# --- 출입 카드와 보안문 ---

def tone(freqs, d, tau=0.0):
    x = sum(sine(f, d) + 0.25 * sine(f * 3, d) for f in freqs)
    return norm(x * (env_exp(d, tau) if tau else env_ar(d, 0.004, 0.02)))


def card_ok():
    swipe = norm(sweep_filter(noise(0.16), 1800, 4200, 1600) * env_ar(0.16, 0.03, 0.05))
    return lay(0.85, (0.0, swipe, 0.35), (0.22, tone([1046], 0.09), 0.5), (0.34, tone([1568], 0.16), 0.5),
               (0.56, thud(0.2, 150, 0.03, 1.0), 0.8), (0.56, norm(decaying_partials([820, 1530, 2270], [0.05, 0.035, 0.02], 0.2)), 0.35))


def card_deny():
    swipe = norm(sweep_filter(noise(0.16), 1800, 4200, 1600) * env_ar(0.16, 0.03, 0.05))
    buzz = norm(fft_filter(saw(196, 0.17) + 0.7 * saw(207, 0.17), 150, 2600) * env_ar(0.17, 0.004, 0.02))
    return lay(0.8, (0.0, swipe, 0.35), (0.22, buzz, 0.6), (0.46, buzz, 0.6))


def secure_door():
    """전동 보안문이 옆으로 미끄러져 멈춤(여닫기 공용)."""
    d = 1.5
    t = t_axis(1.1)
    f = 95 + 70 * np.clip(t / 0.25, 0, 1) - 60 * np.clip((t - 0.85) / 0.25, 0, 1)
    motor = fft_filter(saw(f, 1.1) + 0.5 * saw(f * 2.51, 1.1), 90, 1500) * env_ar(1.1, 0.06, 0.12)
    roll = fft_filter(noise(1.1), 300, 2200) * (0.6 + 0.4 * np.sin(2 * np.pi * 19 * t)) * env_ar(1.1, 0.1, 0.1)
    stop = norm(decaying_partials([148, 332, 587, 910, 1423], [0.12, 0.1, 0.08, 0.05, 0.03], 0.45))
    return lay(d, (0.0, thud(0.15, 170, 0.025, 1.5), 0.5), (0.05, norm(motor), 0.32), (0.05, norm(roll), 0.24), (1.06, stop, 0.7), (1.06, thud(0.4, 72, 0.06, 1.0), 0.8))


def klaxon():
    """시설 경보 한 번(약 1.1초). 되풀이해 쓴다. 습격 나팔·사이렌과 음높이와 리듬이 다르다."""
    d = 1.1
    t = t_axis(0.42)
    out = []
    for at, f in ((0.0, 392.0), (0.48, 311.0)):
        x = np.tanh(2.2 * norm(saw(f, 0.42) + 0.8 * saw(f * 1.006, 0.42) + 0.5 * saw(f * 0.5, 0.42)))
        out.append((at, norm(fft_filter(x, 260, 2600) * env_ar(0.42, 0.012, 0.05) * (1 + 0.15 * np.sin(2 * np.pi * 31 * t))), 0.8))
    return lay(d, *out)


# --- 가방 ---

def bag_open():
    """지퍼를 열고 천을 젖힘."""
    n = int(SR * 0.42)
    zipper = np.zeros(n + 400)
    at = 0.0
    while at < 0.4:
        k = int(SR * at)
        zipper[k:k + 120] += fft_filter(noise(120 / SR + 1e-6)[:120], 1800, 7000) * np.exp(-np.arange(120) / 22.0) * g.rng.uniform(0.7, 1.0)
        at += 1.0 / (70 + 130 * np.sin(np.pi * at / 0.42))
    return lay(0.75, (0.0, norm(zipper), 0.7), (0.4, norm(fft_filter(noise(0.3), 350, 2600) * env_ar(0.3, 0.06, 0.2)), 0.35))


def bag_drop():
    rustle = fft_filter(noise(0.35), 400, 3000) * env_exp(0.35, 0.07)
    return lay(0.6, (0.0, thud(0.4, 78, 0.05, 1.6), 0.9), (0.0, norm(rustle), 0.45), (0.05, norm(decaying_partials([1900, 2950], [0.03, 0.02], 0.12)), 0.1))


# --- 대문과 철조망 ---

def gate_wood_open():
    return lay(1.9, (0.0, norm(g.hit_wood()), 0.5), (0.0, thud(0.25, 120, 0.04, 1.0), 0.4), (0.16, creak(1.6, 118, 176, 14, 46, 90, 2200), 0.6),
               (0.16, norm(fft_filter(noise(1.6), 90, 500) * env_ar(1.6, 0.3, 0.6)), 0.14))


def gate_wood_close():
    wood = decaying_partials([92, 171, 263, 418], [0.16, 0.12, 0.08, 0.05], 0.6)
    return lay(1.7, (0.0, creak(0.75, 168, 122, 26, 44, 90, 2200), 0.45), (0.74, thud(0.6, 54, 0.12, 1.2), 1.0), (0.74, norm(wood), 0.6),
               (1.08, norm(g.hit_wood()), 0.4), (1.1, norm(decaying_partials([540, 1210], [0.05, 0.03], 0.2)), 0.16))


def gate_metal_open():
    return lay(1.9, (0.0, norm(decaying_partials([610, 1350, 2240], [0.08, 0.05, 0.03], 0.3)), 0.45), (0.02, thud(0.2, 140, 0.03, 1.0), 0.45),
               (0.16, creak(1.6, 262, 421, 18, 60, 180, 4200), 0.5), (0.16, norm(fft_filter(noise(1.6), 150, 900) * env_ar(1.6, 0.3, 0.6)), 0.12))


def gate_metal_close():
    ring = decaying_partials([87, 196, 341, 523, 868, 1290], [0.4, 0.36, 0.28, 0.2, 0.12, 0.08], 1.1, [1, 0.9, 0.7, 0.5, 0.3, 0.2])
    return lay(2.0, (0.0, creak(0.65, 392, 270, 30, 58, 180, 4200), 0.36), (0.64, thud(0.5, 60, 0.09, 1.5), 1.0), (0.64, norm(ring), 0.75),
               (1.0, norm(decaying_partials([720, 1580, 2410], [0.06, 0.04, 0.02], 0.25)), 0.3))


def wire_rattle():
    """철조망이 흔들려 찰랑임."""
    parts = []
    for i in range(11):
        f = g.rng.uniform(1300, 3600)
        parts.append((0.01 + 0.42 * (i / 11.0) ** 1.4 + g.rng.uniform(0, 0.02), norm(decaying_partials([f, f * 1.52, f * 2.31], [0.06, 0.04, 0.02], 0.25)), 0.55 * 0.83 ** i))
    parts.append((0.0, norm(decaying_partials([212, 334], [0.16, 0.12], 0.6)), 0.4))
    return lay(0.8, *parts)


def wire_snag():
    """가시에 옷이 걸려 찢김."""
    tear = np.zeros(int(SR * 0.34) + 300)
    for i in range(46):
        k = int(SR * 0.32 * (i / 46.0) ** 0.9)
        tear[k:k + 200] += fft_filter(noise(200 / SR + 1e-6)[:200], 900, 5500) * np.exp(-np.arange(200) / 40.0) * g.rng.uniform(0.4, 1.0)
    return lay(0.6, (0.0, norm(wire_rattle()), 0.35), (0.05, norm(tear), 0.75))


LOOPS = {"plane": plane, "smoke_hiss": smoke_hiss}
SOUNDS = {f.__name__: f for f in (parachute_open, crate_land, smoke_pop, card_ok, card_deny, secure_door, klaxon, bag_open, bag_drop,
                                  gate_wood_open, gate_wood_close, gate_metal_open, gate_metal_close, wire_rattle, wire_snag)}


def main():
    os.makedirs(g.OUT, exist_ok=True)
    only = sys.argv[1:]
    for k, (name, fn) in enumerate(LOOPS.items()):
        if not only or name in only:
            g.write_bed(name + "_loop", g.seeded(81000 + k, fn)())
    for k, (name, fn) in enumerate(SOUNDS.items()):
        if not only or name in only:
            g.write(name, g.seeded(81100 + k, fn)())


if __name__ == "__main__":
    main()
