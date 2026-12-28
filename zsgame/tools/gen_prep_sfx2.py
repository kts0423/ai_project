#!/usr/bin/env python3
"""전기 장치·농사와 요리·총 부착물과 석궁에 쓸 소리를 미리 만든다(개발용). 외부 녹음 없이 수식으로만 만든다.
실행: python3 tools/gen_prep_sfx2.py [이름 …]  →  assets/prep/sfx/*.wav (고정 시드라 항상 같은 파일)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_prep_sfx import SR, decaying_partials, env_ar, env_exp, fft_filter, g, lay, noise, norm, sine, sweep_filter, t_axis, thud  # noqa: E402


def tick(freqs, tau, d=0.12):
    """작은 쇠·플라스틱이 부딪는 딸깍."""
    return norm(decaying_partials(freqs, [tau / (i + 1) ** 0.5 for i in range(len(freqs))], d) + 0.5 * fft_filter(noise(d), 1500, 7000) * env_exp(d, tau * 0.25, 0.0005))


# --- 전기 장치 ---

def switch_on():
    """큰 레버를 올림: 용수철이 버티다 철컥, 전기가 웅 하고 붙음."""
    hum = (sine(120, 0.5) + 0.5 * sine(240, 0.5) + 0.25 * sine(360, 0.5)) * env_ar(0.5, 0.02, 0.42)
    return lay(0.7, (0.0, tick([740, 1310], 0.012), 0.22), (0.07, thud(0.2, 165, 0.025, 1.6), 0.8), (0.07, tick([980, 1720, 2890, 4100], 0.03, 0.25), 0.7), (0.12, norm(hum), 0.16))


def switch_off():
    """레버를 내림: 더 낮고 짧은 철컥, 웅 소리가 잦아듦."""
    t = t_axis(0.35)
    hum = np.sin(2 * np.pi * (118 * t - 70 * t * t)) * np.exp(-t / 0.09) * env_ar(0.35, 0.0005, 0.2)
    return lay(0.55, (0.0, norm(hum), 0.14), (0.03, thud(0.2, 128, 0.03, 1.6), 0.85), (0.03, tick([690, 1240, 2050, 3100], 0.026, 0.25), 0.6), (0.085, tick([1500, 2600], 0.008), 0.18))


def relay_click():
    """상자 속 계전기: 짧은 딸깍 둘(배터리 조건·분배기·타이머가 켜고 끌 때)."""
    return lay(0.16, (0.0, tick([1850, 3150, 5200], 0.007, 0.08), 0.8), (0.0, thud(0.08, 260, 0.008, 1.0), 0.45), (0.021, tick([2300, 3900], 0.005, 0.06), 0.35))


def timer_dial():
    """타이머 손잡이를 한 칸 돌림."""
    return lay(0.1, (0.0, tick([2700, 4300], 0.006, 0.07), 0.7), (0.012, tick([1650, 2500], 0.008, 0.07), 0.45))


def timer_ding():
    """맞춘 때가 됨: 작은 종 한 번."""
    bell = decaying_partials([2093, 4210, 5820, 8300], [0.26, 0.16, 0.1, 0.05], 0.95, [1, 0.45, 0.25, 0.12]) * env_ar(0.95, 0.0005, 0.4)
    return lay(1.0, (0.0, norm(bell), 0.7), (0.0, tick([3300, 5100], 0.006, 0.05), 0.3))


# --- 농사와 요리 ---

def sprinkler():
    """물뿌리개: 고른 물줄기에 회전 머리의 칙칙칙. 4초에 20번이라 고리가 이어진다."""
    n = SR * 4
    x = 0.13 * g.ring_noise(n, 1800, 8000) * g.ring_swell(n, [2, 3, 5], 0.35)
    x += 0.06 * g.ring_noise(n, 400, 1500) * g.ring_swell(n, [1, 4], 0.4)
    for i in range(20):
        burst = fft_filter(noise(0.13), 2200, 8500) * env_exp(0.13, 0.028, 0.004)
        g.ring_add(x, int(i * n / 20), burst * g.rng.uniform(0.9, 1.1) * 2.6)
        g.ring_add(x, int(i * n / 20), tick([2100, 3600], 0.006, 0.05) * 0.16)
    for k in g.rng.integers(0, n, 70):  # 잎과 흙에 떨어지는 물방울
        f = g.rng.uniform(700, 1900)
        g.ring_add(x, int(k), decaying_partials([f], [0.012], 0.05) * g.rng.uniform(0.05, 0.16))
    return x


def pot_boil():
    """국이 끓음: 크고 작은 거품과 낮은 웅성거림. 4초 고리."""
    n = SR * 4
    x = 0.1 * g.ring_noise(n, 120, 700) * g.ring_swell(n, [2, 3, 7], 0.5) + 0.03 * g.ring_noise(n, 2500, 7000)
    for k in g.rng.integers(0, n, 150):
        d = g.rng.uniform(0.03, 0.09)
        t = t_axis(d)
        f0 = g.rng.uniform(170, 620)
        blub = np.sin(2 * np.pi * (f0 * t + f0 * 0.9 * t * t / d)) * np.sin(np.pi * t / d) ** 1.5
        g.ring_add(x, int(k), blub * g.rng.uniform(0.08, 0.5) * (300 / f0) ** 0.5)
    return x


def dig_soil():
    """흙을 파고 씨앗을 덮음(심기·거름 주기)."""
    dig = sweep_filter(noise(0.26), 500, 1500, 1500) * env_ar(0.26, 0.03, 0.14)
    grit = np.zeros(int(SR * 0.5))
    for k in g.rng.integers(0, int(SR * 0.42), 60):
        grit[k:k + 90] += fft_filter(noise(90 / SR + 1e-6)[:90], 900, 5000) * np.exp(-np.arange(90) / 18.0) * g.rng.uniform(0.2, 1.0)
    return lay(0.8, (0.0, norm(dig), 0.55), (0.0, thud(0.2, 95, 0.03, 2.2), 0.6), (0.08, norm(grit), 0.4), (0.44, thud(0.2, 80, 0.035, 2.0), 0.5), (0.45, norm(fft_filter(noise(0.2), 300, 1800) * env_exp(0.2, 0.05)), 0.3))


def harvest_crop():
    """잎을 헤치고 줄기를 꺾음."""
    rustle = fft_filter(noise(0.4), 2000, 8000) * env_ar(0.4, 0.05, 0.2) * (0.6 + 0.4 * np.sin(2 * np.pi * 17 * t_axis(0.4)))
    snap = tick([620, 1350, 2700], 0.012, 0.1) + 0.8 * norm(fft_filter(noise(0.1), 700, 4500) * env_exp(0.1, 0.012, 0.0005))
    return lay(0.7, (0.0, norm(rustle), 0.35), (0.27, norm(snap), 0.8), (0.31, thud(0.15, 150, 0.02, 1.8), 0.35), (0.38, norm(rustle), 0.2))


def pour_water():
    """물을 부음(물통 채우기·물 주기)."""
    d = 1.3
    x = 0.35 * norm(fft_filter(noise(d), 700, 5000)) * env_ar(d, 0.08, 0.35)
    for k in np.sort(g.rng.integers(0, int(SR * (d - 0.2)), 90)):
        bd = g.rng.uniform(0.02, 0.06)
        t = t_axis(bd)
        f0 = (420 + 700 * k / (SR * d)) * g.rng.uniform(0.7, 1.4)  # 차오를수록 높아짐
        b = np.sin(2 * np.pi * (f0 * t + f0 * 0.6 * t * t / bd)) * np.sin(np.pi * t / bd)
        x[k:k + len(b)] += b * g.rng.uniform(0.1, 0.4)
    return x * env_ar(d, 0.05, 0.3)


def chop():
    """도마에 채소를 써는 칼 세 번."""
    parts = []
    for i, at in enumerate((0.0, 0.17, 0.33)):
        parts += [(at, thud(0.14, 210 + 12 * i, 0.02, 1.2), 0.75), (at, norm(decaying_partials([540, 1130, 1980], [0.03, 0.02, 0.01], 0.12)), 0.4),
                  (max(0.0, at - 0.018), norm(fft_filter(noise(0.03), 1800, 6500) * env_ar(0.03, 0.004, 0.02)), 0.3)]
    return lay(0.6, *parts)


def stir_pot():
    """국자로 냄비를 젓고 가장자리를 톡 침."""
    d = 1.1
    t = t_axis(d)
    swirl = fft_filter(noise(d), 350, 1900) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.2 * t - 1.2)) ** 2 * env_ar(d, 0.1, 0.35)
    ring = norm(decaying_partials([1180, 2460, 3920], [0.09, 0.06, 0.03], 0.35))
    return lay(1.2, (0.0, norm(swirl), 0.5), (0.31, ring, 0.14), (0.86, ring, 0.32))


# --- 총 부착물과 석궁 ---

def quiet_shot(d, body_f, body_tau, puff_hi, action):
    """소음기 총성: 터지는 앞머리가 깎인 '퓻'과 노리쇠 소리. 초음속 '딱'은 넣지 않는다."""
    puff = fft_filter(noise(0.22), 250, puff_hi) * env_exp(0.22, 0.03, 0.002)
    tail = fft_filter(noise(d), 180, 1400) * env_exp(d, 0.09, 0.01)
    return lay(d, (0.0, norm(puff), 0.85), (0.0, thud(0.2, body_f, body_tau, 0.8), 0.6), (0.0, norm(tail), 0.16), *action)


def pistol_suppressed():
    return quiet_shot(0.45, 118, 0.026, 3400, [(0.045, tick([1650, 2800, 4400], 0.012), 0.3), (0.095, tick([1250, 2350, 3700], 0.014), 0.34)])


def smg_suppressed():
    return quiet_shot(0.32, 132, 0.02, 3800, [(0.035, tick([1400, 2500, 3900], 0.01), 0.36)])


def rifle_suppressed():
    return quiet_shot(0.75, 84, 0.05, 2800, [(0.0, norm(fft_filter(noise(0.35), 120, 700) * env_exp(0.35, 0.07)), 0.35)])


def attach_part():
    """부착물을 밀어 끼우고 조임(붙이기·떼기 공용)."""
    slide = sweep_filter(noise(0.14), 1500, 3300, 1800) * env_ar(0.14, 0.03, 0.03)
    parts = [(0.0, norm(slide), 0.3), (0.13, tick([1150, 2380, 3850], 0.02, 0.2), 0.8), (0.13, thud(0.1, 230, 0.012, 1.0), 0.45)]
    for i in range(4):
        parts.append((0.27 + 0.045 * i, tick([2900 + 120 * i, 4700], 0.005, 0.05), 0.28))
    return lay(0.55, *parts)


def crossbow_cock():
    """발걸이를 딛고 시위를 당겨 걸쇠에 걺: 줄이 팽팽해지고 도르래가 돌다 철컥."""
    d = 1.15
    n = int(SR * 0.85)
    creak = np.zeros(n + SR)
    at = 0.03
    while at < 0.83:
        p = at / 0.85
        f = 170 + 190 * p
        ping = decaying_partials([f, f * 2.3, f * 3.9], [0.018, 0.012, 0.008], 0.06, [1, 0.7, 0.4])
        k = int(SR * at)
        creak[k:k + len(ping)] += ping * g.rng.uniform(0.5, 1.0) * (0.4 + 0.6 * p)
        at += (1.0 + g.rng.uniform(-0.2, 0.2)) / (22 + 34 * p)
    parts = [(0.0, norm(fft_filter(creak[:n], 120, 3000)), 0.5), (0.0, norm(fft_filter(noise(0.85), 300, 1600) * env_ar(0.85, 0.3, 0.2)), 0.1),
             (0.87, tick([880, 1640, 2750, 4000], 0.024, 0.2), 0.8), (0.87, thud(0.15, 190, 0.02, 1.2), 0.6)]
    for i in range(9):
        parts.append((0.08 + 0.085 * i, tick([2400, 3700], 0.005, 0.04), 0.13))
    return lay(d, *parts)


def crossbow_shot():
    """시위가 놓임: 활보다 굵고 짧은 '텅', 활대가 떨고 볼트가 바람을 가름."""
    t = t_axis(0.4)
    twang = norm(env_ar(0.4, 0.0005, 0.2) * sum(np.sin(2 * np.pi * f * t * (1 - 0.05 * t)) * np.exp(-t / tau) * a for f, tau, a in ((92, 0.1, 1.0), (186, 0.07, 0.8), (281, 0.05, 0.5), (470, 0.03, 0.3))))
    whoosh = sweep_filter(noise(0.28), 2600, 900, 1400) * env_ar(0.28, 0.01, 0.22)
    return lay(0.6, (0.0, tick([1300, 2500], 0.008), 0.4), (0.008, thud(0.2, 105, 0.03, 1.5), 0.9), (0.01, twang, 0.7), (0.02, norm(whoosh), 0.25))


def spear_throw():
    """창을 힘껏 던짐: 옷 스침 뒤에 굵은 휙."""
    whoosh = sweep_filter(noise(0.42), 420, 1500, 700) * np.sin(np.pi * np.linspace(0, 1, int(SR * 0.42))) ** 1.6
    cloth = fft_filter(noise(0.18), 700, 3200) * env_ar(0.18, 0.04, 0.1)
    return lay(0.62, (0.0, norm(cloth), 0.18), (0.08, norm(whoosh), 0.8), (0.17, norm(fft_filter(noise(0.3), 1600, 4200) * env_ar(0.3, 0.06, 0.2)), 0.16))


def bolt_open():
    """볼트액션 노리쇠: 손잡이를 젖혀 풀고 뒤로 당겨 멈춤쇠에 닿음."""
    slide = sweep_filter(noise(0.13), 1300, 2900, 1500) * env_ar(0.13, 0.04, 0.03)
    return lay(0.42, (0.0, tick([1420, 2650, 4300], 0.012, 0.12), 0.5), (0.05, norm(slide), 0.28), (0.17, tick([960, 1880, 3150], 0.022, 0.2), 0.8), (0.17, thud(0.1, 210, 0.012, 1.0), 0.4))


def bolt_close():
    """노리쇠를 밀어 탄을 넣고 손잡이를 내려 잠금."""
    slide = sweep_filter(noise(0.12), 2700, 1200, 1500) * env_ar(0.12, 0.03, 0.04)
    return lay(0.42, (0.0, norm(slide), 0.26), (0.1, tick([820, 1610, 2700, 4100], 0.02, 0.2), 0.75), (0.1, thud(0.1, 180, 0.015, 1.1), 0.5), (0.2, tick([1250, 2300], 0.012, 0.1), 0.5))


def pump_back():
    """산탄총 손잡이를 뒤로 당김: 굵고 헐거운 철컥."""
    slide = sweep_filter(noise(0.1), 700, 1900, 1300) * env_ar(0.1, 0.03, 0.02)
    return lay(0.4, (0.0, norm(slide), 0.35), (0.08, tick([610, 1180, 2050, 3300], 0.026, 0.22), 0.8), (0.08, thud(0.14, 140, 0.02, 1.3), 0.6))


def pump_home():
    """손잡이를 앞으로 밀어 잠금: 앞의 것보다 높고 단단함."""
    slide = sweep_filter(noise(0.09), 1900, 800, 1300) * env_ar(0.09, 0.02, 0.03)
    return lay(0.4, (0.0, norm(slide), 0.3), (0.075, tick([760, 1490, 2600, 3900], 0.022, 0.2), 0.85), (0.075, thud(0.12, 175, 0.018, 1.2), 0.6))


LOOPS = {"sprinkler": sprinkler, "pot_boil": pot_boil}
SOUNDS = {f.__name__: f for f in (switch_on, switch_off, relay_click, timer_dial, timer_ding, dig_soil, harvest_crop, pour_water, chop, stir_pot,
                                  pistol_suppressed, smg_suppressed, rifle_suppressed, attach_part, crossbow_cock, crossbow_shot, spear_throw,
                                  bolt_open, bolt_close, pump_back, pump_home)}


def main():
    os.makedirs(g.OUT, exist_ok=True)
    only = sys.argv[1:]
    for k, (name, fn) in enumerate(LOOPS.items()):
        if not only or name in only:
            g.write_bed(name + "_loop", g.seeded(83000 + k, fn)())
    for k, (name, fn) in enumerate(SOUNDS.items()):
        if not only or name in only:
            g.write(name, g.seeded(83100 + k, fn)())


if __name__ == "__main__":
    main()
