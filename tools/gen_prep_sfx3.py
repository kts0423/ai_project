#!/usr/bin/env python3
"""기지 식구에게 쓸 소리를 미리 만든다(개발용): 부르는 휘파람 둘, 비질, 붕대 감기. 외부 녹음 없이 수식으로만 만든다.
실행: python3 tools/gen_prep_sfx3.py [이름 …]  →  assets/prep/sfx/*.wav (고정 시드라 항상 같은 파일)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_prep_sfx import SR, env_ar, env_exp, fft_filter, g, lay, noise, norm, sweep_filter, t_axis, thud  # noqa: E402


def whistle(d, points):
    """입으로 부는 휘파람. points = [(시각 0~1, 높이 Hz), …]. 거의 한 음이고 숨소리가 얇게 섞이며 조금씩 떨린다."""
    t = t_axis(d)
    x, y = zip(*points)
    f = np.interp(t / d, x, y)
    k = int(SR * 0.02)
    f = np.convolve(np.pad(f, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")[:len(t)]
    wander = np.convolve(g.rng.standard_normal(len(t) + 2000), np.hanning(2001) / 700.0, "valid")[:len(t)]
    f = f * (1 + 0.004 * np.sin(2 * np.pi * 5.6 * t) * np.minimum(1, t / 0.12) + 0.003 * wander)
    phase = 2 * np.pi * np.cumsum(f) / SR
    tone = np.sin(phase) + 0.09 * np.sin(2 * phase + 0.4) + 0.025 * np.sin(3 * phase)
    breath = fft_filter(noise(d), 1200, 5200)
    level = env_ar(d, 0.022, 0.055)
    return (tone * (0.9 + 0.07 * wander) + 0.05 * norm(breath)) * level


def outdoors(x, d):
    """트인 곳: 두세 번 옅게 되돌아온다."""
    far = fft_filter(x, 500, 2600)
    return lay(d, (0.0, x, 0.85), (0.071, far, 0.10), (0.163, far, 0.055), (0.29, far, 0.028))


def whistle_follow():
    """"이리 와": 짧게 올렸다가 길게 끌어 올림."""
    return outdoors(lay(0.95, (0.0, whistle(0.2, [(0, 1500), (1, 1980)]), 0.9), (0.27, whistle(0.46, [(0, 1560), (0.3, 2060), (0.75, 2120), (1, 2320)]), 1.0)), 1.3)


def whistle_stay():
    """"거기 있어": 높은 데서 한 번 떨어뜨림."""
    return outdoors(whistle(0.42, [(0, 2150), (0.25, 2080), (0.7, 1520), (1, 1470)]), 0.8)


def sweep(i):
    """마당을 한 번 쓰는 소리: 수많은 가닥이 거친 바닥을 긁는다. 마지막에 흙알이 튄다."""
    d = 0.62 + 0.05 * i
    body = sweep_filter(noise(d), 1500 + 150 * i, 3600 + 200 * i, 2600) * env_ar(d, 0.12, 0.26)
    ticks = np.zeros(int(SR * d) + 200)
    for k in g.rng.integers(int(SR * 0.05), int(SR * (d - 0.12)), 170):
        ticks[k:k + 60] += np.exp(-np.arange(60) / 9.0) * g.rng.uniform(-1, 1)
    ticks = fft_filter(ticks[:int(SR * d)], 1400, 8000) * env_ar(d, 0.1, 0.24)
    grit = np.zeros(int(SR * 0.22) + 200)
    for k in g.rng.integers(0, int(SR * 0.2), 14):
        grit[k:k + 90] += np.exp(-np.arange(90) / 14.0) * g.rng.uniform(0.2, 1.0) * np.sin(np.arange(90) * g.rng.uniform(0.5, 1.1))
    return lay(d + 0.15, (0.0, norm(body), 0.5), (0.0, norm(ticks), 0.42), (d - 0.12, norm(grit), 0.12))


def wrap_bandage():
    """붕대를 감아 당겨 매고 찢는 소리."""
    parts = []
    for k, at in enumerate((0.0, 0.42, 0.8)):
        rub = sweep_filter(noise(0.3), 700, 2300, 1500) * env_ar(0.3, 0.09, 0.12)
        parts.append((at, norm(rub), 0.34 + 0.05 * k))
        parts.append((at + 0.24, thud(0.12, 170, 0.014, 2.4), 0.16))
    tear = np.zeros(int(SR * 0.24) + 200)
    for i in range(70):
        k = int(SR * 0.22 * i / 70)
        tear[k:k + 110] += fft_filter(noise(110 / SR + 1e-6)[:110], 1500, 7500) * np.exp(-np.arange(110) / 22.0) * g.rng.uniform(0.3, 1.0)
    parts += [(1.2, norm(tear), 0.55), (1.46, norm(fft_filter(noise(0.16), 500, 2600) * env_exp(0.16, 0.04, 0.01)), 0.3)]
    return lay(1.75, *parts)


SOUNDS = {"whistle_follow": whistle_follow, "whistle_stay": whistle_stay, "wrap_bandage": wrap_bandage, "sweep_1": lambda: sweep(0), "sweep_2": lambda: sweep(1), "sweep_3": lambda: sweep(2)}


def main():
    os.makedirs(g.OUT, exist_ok=True)
    only = sys.argv[1:]
    for k, (name, fn) in enumerate(SOUNDS.items()):
        if not only or name in only:
            g.write(name, g.seeded(98100 + k, fn)())


if __name__ == "__main__":
    main()
