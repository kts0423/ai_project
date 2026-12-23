#!/usr/bin/env python3
"""효과음 합성기(개발용). 모든 소리를 수식으로 직접 만든다(외부 녹음·샘플 없음 → 라이선스 문제 없음).
실행: python3 tools/gen_sfx.py  →  assets/sfx/*.wav (22050Hz, 16비트, 모노)
같은 시드로 항상 같은 파일이 나온다.
"""
import os
import sys
import wave

import numpy as np

SR = 22050
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "sfx")
rng = np.random.default_rng(20261217)


def t_axis(dur):
    return np.arange(int(SR * dur)) / SR


def noise(dur):
    return rng.uniform(-1.0, 1.0, int(SR * dur))


def fft_filter(x, lo=0.0, hi=None):
    """주파수 영역에서 lo~hi Hz만 남긴다(부드러운 경계)."""
    n = len(x)
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    g = np.ones_like(f)
    if lo > 0:
        g *= 1.0 / (1.0 + (lo / np.maximum(f, 1e-3)) ** 4)
    if hi is not None:
        g *= 1.0 / (1.0 + (f / hi) ** 4)
    return np.fft.irfft(spec * g, n)


def sweep_filter(x, lo_start, lo_end, width, steps=24):
    """시간에 따라 통과 대역이 움직이는 필터(구간별로 나눠 처리 후 겹쳐 잇기)."""
    n = len(x)
    out = np.zeros(n)
    seg = n // steps
    win = np.hanning(seg * 2)
    for i in range(steps):
        a = max(0, i * seg - seg // 2)
        b = min(n, a + seg * 2)
        c = lo_start + (lo_end - lo_start) * (i / max(1, steps - 1))
        part = fft_filter(x[a:b], c, c + width)
        out[a:b] += part * win[: b - a]
    return out


def env_exp(dur, tau, attack=0.002):
    t = t_axis(dur)
    e = np.exp(-t / tau)
    a = int(SR * attack)
    if a > 0:
        e[:a] *= np.linspace(0, 1, a)
    return e


def env_ar(dur, attack, release):
    n = int(SR * dur)
    e = np.ones(n)
    a = max(1, int(SR * attack))
    r = max(1, int(SR * release))
    e[:a] = np.linspace(0, 1, a)
    e[-r:] *= np.linspace(1, 0, r)
    return e


def sine(freq, dur, phase=0.0):
    t = t_axis(dur)
    if np.isscalar(freq):
        return np.sin(2 * np.pi * freq * t + phase)
    return np.sin(2 * np.pi * np.cumsum(freq) / SR + phase)


def saw(freq, dur):
    """주파수 배열(또는 값)을 따라가는 톱니파(대역 제한 없이, 뒤에서 저역 통과)."""
    n = int(SR * dur)
    f = np.full(n, freq) if np.isscalar(freq) else freq[:n]
    ph = np.cumsum(f) / SR
    return 2.0 * (ph - np.floor(ph + 0.5))


def decaying_partials(freqs, taus, dur, amps=None):
    t = t_axis(dur)
    out = np.zeros_like(t)
    amps = amps or [1.0] * len(freqs)
    for f, tau, a in zip(freqs, taus, amps):
        out += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * np.exp(-t / tau)
    return out


def normalize(x, peak=0.8):
    m = np.max(np.abs(x))
    return x * (peak / m) if m > 0 else x


def fade_edges(x, ms=4):
    k = int(SR * ms / 1000)
    if k > 0 and len(x) > 2 * k:
        x[:k] *= np.linspace(0, 1, k)
        x[-k:] *= np.linspace(1, 0, k)
    return x


def make_loop(x, xfade=0.25):
    """끝부분을 앞부분에 겹쳐 이음매 없는 반복 소리로."""
    k = int(SR * xfade)
    body = x[:-k].copy()
    tail = x[-k:]
    ramp = np.linspace(0, 1, k)
    body[:k] = body[:k] * ramp + tail * (1 - ramp)
    return body


def write(name, x, peak=0.8, loop=False):
    x = normalize(np.asarray(x, dtype=np.float64), peak)
    if not loop:
        x = fade_edges(x)
    data = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    path = os.path.join(OUT, name + ".wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data)
    return path


# --- 소리 정의 ---

def step(i):
    d = 0.14
    thump = sine(70 + 12 * i, d) * env_exp(d, 0.025)
    grit = fft_filter(noise(d), 200, 1400 + 150 * i) * env_exp(d, 0.035)
    return 0.7 * thump + grit


def swing():
    d = 0.26
    x = sweep_filter(noise(d), 500, 2200, 900)
    return x * np.sin(np.linspace(0, np.pi, len(x))) ** 2


def hit_flesh():
    d = 0.22
    return 0.9 * sine(105, d) * env_exp(d, 0.04) + fft_filter(noise(d), 300, 1800) * env_exp(d, 0.03)


def hit_wood():
    d = 0.3
    return decaying_partials([210, 455, 760, 1180], [0.07, 0.05, 0.035, 0.02], d) + 0.4 * fft_filter(noise(d), 1500, 6000) * env_exp(d, 0.006)


def hit_stone():
    d = 0.24
    return decaying_partials([880, 1650, 2580, 3400], [0.03, 0.025, 0.018, 0.012], d) + 0.6 * fft_filter(noise(d), 2000, 8000) * env_exp(d, 0.008)


def hit_metal():
    d = 0.6
    return decaying_partials([523, 1172, 1838, 2697, 3410], [0.22, 0.15, 0.11, 0.07, 0.05], d, [1, 0.7, 0.5, 0.35, 0.2]) + 0.3 * fft_filter(noise(d), 3000, 9000) * env_exp(d, 0.005)


def formant(x, centers, width=180):
    return sum(fft_filter(x, c - width / 2, c + width / 2) * g for c, g in centers)


def groan(i):
    d = 1.2 + 0.2 * i
    n = int(SR * d)
    t = np.arange(n) / SR
    f0 = (90 + 10 * i) * (1.0 - 0.18 * t / d) * (1 + 0.03 * np.sin(2 * np.pi * (5 + i) * t)) * (1 + 0.02 * rng.standard_normal(n).cumsum() / np.sqrt(n))
    src = saw(f0, d) + 0.25 * noise(d)
    x = formant(src, [(480 + 40 * i, 1.0), (1050, 0.6), (2400, 0.15)], 220)
    return x * env_ar(d, 0.25, 0.45)


def zombie_attack():
    d = 0.5
    t = t_axis(d)
    src = saw(150 * (1 + 0.1 * np.sin(2 * np.pi * 3 * t)), d) * (0.6 + 0.4 * np.sign(np.sin(2 * np.pi * 32 * t))) + 0.5 * noise(d)
    return formant(src, [(650, 1.0), (1300, 0.7)], 300) * env_ar(d, 0.03, 0.2)


def zombie_death():
    d = 1.0
    t = t_axis(d)
    src = saw(120 * np.exp(-t * 0.8), d) + 0.3 * noise(d)
    return formant(src, [(420, 1.0), (900, 0.5)], 200) * env_ar(d, 0.05, 0.6)


def scream():
    d = 1.3
    n = int(SR * d)
    t = np.arange(n) / SR
    f0 = 720 * (1 + 0.12 * np.sin(2 * np.pi * 0.7 * t)) * (1 + 0.04 * np.sin(2 * np.pi * 11 * t))
    src = saw(f0, d) + 0.6 * noise(d)
    x = formant(src, [(1100, 0.7), (2600, 1.0), (3600, 0.5)], 500)
    return x * env_ar(d, 0.06, 0.5)


def fuse():
    d = 0.8
    hiss = fft_filter(noise(d), 3000, 9000) * 0.5
    crackle = np.zeros(int(SR * d))
    for k in rng.integers(0, len(crackle) - 50, 40):
        crackle[k:k + 30] += rng.uniform(-1, 1) * np.exp(-np.arange(30) / 6.0)
    return (hiss + crackle) * env_ar(d, 0.02, 0.1)


def explosion():
    d = 1.9
    t = t_axis(d)
    rumble = fft_filter(noise(d), 20, 1500) * np.exp(-t / 0.45)
    crack = fft_filter(noise(d), 800, 7000) * np.exp(-t / 0.06)
    sub = sine(42 * np.exp(-t * 0.6), d) * np.exp(-t / 0.5)
    return 1.0 * rumble + 0.6 * crack + 1.2 * sub


def turret_shot():
    d = 0.4
    t = t_axis(d)
    crack = fft_filter(noise(d), 1200, 9000) * np.exp(-t / 0.012)
    body = sine(160 * np.exp(-t * 3), d) * np.exp(-t / 0.05)
    tail = fft_filter(noise(d), 200, 2500) * np.exp(-t / 0.12) * 0.35
    return crack + 0.8 * body + tail


def build_place():
    d = 0.35
    return decaying_partials([140, 310, 520], [0.08, 0.05, 0.03], d) + 0.5 * fft_filter(noise(d), 400, 3000) * env_exp(d, 0.05)


def break_crunch():
    d = 0.7
    out = np.zeros(int(SR * d))
    for k in sorted(rng.integers(0, int(SR * 0.4), 14)):
        seg = fft_filter(noise(0.08), 300, 5000) * env_exp(0.08, 0.02)
        out[k:k + len(seg)] += seg[: len(out) - k] * rng.uniform(0.4, 1.0)
    return out + 0.6 * decaying_partials([180, 390], [0.1, 0.06], d)


def pickup():
    d = 0.13
    t = t_axis(d)
    return sine(660 + 2600 * t, d) * env_ar(d, 0.005, 0.06)


def ui_click():
    d = 0.045
    return fft_filter(noise(d), 1500, 6000) * env_exp(d, 0.006) + 0.5 * sine(1800, d) * env_exp(d, 0.01)


def craft_done():
    d = 0.45
    a = sine(660, d) * env_exp(d, 0.12)
    b = np.zeros_like(a)
    k = int(SR * 0.12)
    b[k:] = sine(990, d - 0.12)[: len(b) - k] * env_exp(d - 0.12, 0.15)[: len(b) - k]
    return a + b


def raid_horn():
    d = 2.6
    t = t_axis(d)
    vib = 1 + 0.006 * np.sin(2 * np.pi * 5 * t)
    src = saw(110 * vib, d) + 0.7 * saw(165 * vib, d)
    return fft_filter(src, 60, 900) * env_ar(d, 0.35, 0.9)


def player_hurt():
    d = 0.3
    t = t_axis(d)
    return 0.8 * sine(90, d) * env_exp(d, 0.05) + formant(noise(d), [(700, 1.0), (1500, 0.4)], 300) * np.exp(-t / 0.08)


def player_death():
    d = 1.3
    t = t_axis(d)
    return sine(70, d) * np.exp(-t / 0.15) + 0.6 * sine(220 * np.exp(-t * 1.2), d) * env_ar(d, 0.05, 0.8)


def door():
    # 삐걱(톱니파 음높이 흔들림) 뒤에 나무 닫힘 소리
    d = 0.55
    n = int(SR * d)
    t = np.arange(n) / SR
    f0 = 230 + 60 * np.sin(2 * np.pi * 1.3 * t) + 8 * rng.standard_normal(n)
    creak = fft_filter(saw(f0, d) * (0.5 + 0.5 * (np.sin(2 * np.pi * 37 * t) > 0)), 150, 2500) * env_ar(d, 0.05, 0.2)
    knock = hit_wood()
    out = 0.6 * creak
    k = n - len(knock) if len(knock) < n else 0
    out[k:] += knock[: n - k]
    return out


def generator_loop():
    # 25Hz 엔진 박동의 배음(정수 주기라 이어 붙여도 이음매가 없다)
    d = 2.0
    t = t_axis(d)
    x = np.zeros_like(t)
    for h, a in [(1, 1.0), (2, 0.8), (3, 0.5), (4, 0.4), (6, 0.25), (8, 0.15)]:
        x += a * np.sin(2 * np.pi * 25 * h * t + h)
    x *= 0.75 + 0.25 * np.sin(2 * np.pi * 12.5 * t)
    return x + 0.25 * fft_filter(noise(d), 100, 1200)


def rain_loop():
    d = 4.5
    bed = fft_filter(noise(d), 400, 6000)
    drops = np.zeros(int(SR * d))
    for k in rng.integers(0, len(drops) - 200, 260):
        seg = fft_filter(noise(0.01), 2500, 9000) * np.exp(-np.arange(int(SR * 0.01)) / 25.0)
        drops[k:k + len(seg)] += seg * rng.uniform(0.2, 1.0)
    return make_loop(bed * 0.6 + drops)


def wind_loop():
    d = 6.5
    t = t_axis(d)
    low = fft_filter(noise(d), 60, 500)
    mid = fft_filter(noise(d), 300, 1200)
    lfo = 0.6 + 0.4 * np.sin(2 * np.pi * 0.23 * t) * np.sin(2 * np.pi * 0.09 * t + 1.0)
    return make_loop(low * lfo + 0.4 * mid * (1 - lfo))


SOUNDS = {
    "step_1": lambda: step(0), "step_2": lambda: step(1), "step_3": lambda: step(2), "step_4": lambda: step(3),
    "swing": swing, "hit_flesh": hit_flesh, "hit_wood": hit_wood, "hit_stone": hit_stone, "hit_metal": hit_metal,
    "groan_1": lambda: groan(0), "groan_2": lambda: groan(1), "groan_3": lambda: groan(2),
    "zombie_attack": zombie_attack, "zombie_death": zombie_death, "scream": scream, "fuse": fuse,
    "explosion": explosion, "turret_shot": turret_shot, "build_place": build_place, "break": break_crunch,
    "pickup": pickup, "ui_click": ui_click, "craft_done": craft_done, "raid_horn": raid_horn,
    "player_hurt": player_hurt, "player_death": player_death, "door": door,
}
LOOPS = {"generator_loop": generator_loop, "rain_loop": rain_loop, "wind_loop": wind_loop}


# --- 플레이어 총(v0.10). 난수를 이어 쓰므로 위 소리들 뒤에 만든다(기존 파일이 바뀌지 않게). ---

def pistol_shot():
    d = 0.45
    t = t_axis(d)
    crack = fft_filter(noise(d), 1500, 10000) * np.exp(-t / 0.008)
    body = sine(210 * np.exp(-t * 4), d) * np.exp(-t / 0.04)
    tail = fft_filter(noise(d), 150, 2000) * np.exp(-t / 0.14) * 0.4
    return crack + 0.9 * body + tail


def shotgun_shot():
    d = 0.8
    t = t_axis(d)
    crack = fft_filter(noise(d), 900, 8000) * np.exp(-t / 0.014)
    boom = fft_filter(noise(d), 40, 900) * np.exp(-t / 0.12)
    sub = sine(85 * np.exp(-t * 2.5), d) * np.exp(-t / 0.09)
    return 0.9 * crack + 1.1 * boom + 0.9 * sub


def click(d, f_lo, f_hi, tau):
    return fft_filter(noise(d), f_lo, f_hi) * env_exp(d, tau, attack=0.0005)


def reload_sound():
    d = 0.9
    out = np.zeros(int(SR * d))
    for start, f_lo, f_hi, tau, amp in [(0.05, 1200, 6000, 0.012, 0.8), (0.32, 700, 4000, 0.02, 0.6), (0.62, 1500, 7000, 0.008, 1.0), (0.7, 900, 5000, 0.015, 0.7)]:
        c = click(0.08, f_lo, f_hi, tau) * amp
        k = int(SR * start)
        out[k:k + len(c)] += c[: len(out) - k]
    return out


def dry_fire():
    d = 0.12
    return click(d, 2000, 8000, 0.006) + 0.4 * sine(1800, d) * env_exp(d, 0.004)


WEAPON_SOUNDS = {"pistol_shot": pistol_shot, "shotgun_shot": shotgun_shot, "reload": reload_sound, "dry_fire": dry_fire}


# --- v0.24 소총·기관단총. 위 소리들 뒤에 만든다(기존 파일이 바뀌지 않게). ---

def rifle_shot():
    d = 1.1
    t = t_axis(d)
    crack = fft_filter(noise(d), 2000, 10500) * np.exp(-t / 0.006)
    body = fft_filter(noise(d), 120, 1800) * np.exp(-t / 0.05)
    thump = sine(120 * np.exp(-t * 3), d) * np.exp(-t / 0.06)
    echo = fft_filter(noise(d), 200, 1500) * np.exp(-np.maximum(t - 0.12, 0) / 0.3) * (t > 0.12) * 0.35
    return 1.1 * crack + 0.8 * body + 0.8 * thump + echo


def smg_shot():
    d = 0.22
    t = t_axis(d)
    crack = fft_filter(noise(d), 1800, 9000) * np.exp(-t / 0.006)
    body = sine(260 * np.exp(-t * 6), d) * np.exp(-t / 0.025)
    tail = fft_filter(noise(d), 250, 2500) * np.exp(-t / 0.06) * 0.35
    return crack + 0.8 * body + tail


WEAPON2_SOUNDS = {"rifle_shot": rifle_shot, "smg_shot": smg_shot}


# --- v0.31 특수 좀비(산성꾼·철갑꾼·폭군). 위 소리들 뒤에 만든다(기존 파일이 바뀌지 않게). ---

def bubbles(d, count, f_lo, f_hi):
    """끓는 거품: 짧게 올라가는 사인음을 흩뿌린다."""
    out = np.zeros(int(SR * d))
    for start in rng.uniform(0, d - 0.08, count):
        n = int(SR * 0.06)
        f = np.linspace(1.0, 1.8, n) * rng.uniform(f_lo, f_hi)
        k = int(SR * start)
        out[k:k + n] += np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-np.arange(n) / (SR * 0.02))
    return out


def spit_windup():
    d = 0.75
    t = t_axis(d)
    throat = formant(saw(95 + 60 * t / d, d) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 26 * t))), [(420, 1.0), (980, 0.6)], 240)
    return normalize(throat) * np.linspace(0.3, 1.0, len(t)) + 0.35 * bubbles(d, 16, 180, 420)


def spit():
    d = 0.38
    burst = fft_filter(noise(d), 700, 5000) * env_exp(d, 0.05)
    return burst + 0.7 * sine(np.linspace(420, 140, int(SR * d)), d) * env_exp(d, 0.07)


def acid_splash():
    d = 1.1
    t = t_axis(d)
    splash = fft_filter(noise(d), 500, 4500) * np.exp(-t / 0.05)
    sizzle = fft_filter(noise(d), 3500, 9500) * np.exp(-t / 0.4) * 0.4
    return splash + sizzle + 0.25 * bubbles(d, 26, 260, 700)


def armor_break():
    d = 0.9
    clang = decaying_partials([310, 742, 1180, 1905, 2760], [0.3, 0.2, 0.15, 0.1, 0.06], d, [1, 0.8, 0.6, 0.4, 0.25])
    out = clang + 0.6 * fft_filter(noise(d), 1500, 8000) * env_exp(d, 0.03)
    for start, amp in [(0.22, 0.5), (0.37, 0.35), (0.48, 0.2)]:  # 떨어진 판이 땅에 튀는 소리
        c = decaying_partials([880, 1460, 2310], [0.09, 0.06, 0.04], 0.3) * amp
        k = int(SR * start)
        out[k:k + len(c)] += c[: len(out) - k]
    return out


def boss_voice(d, f_start, f_end, rough):
    t = t_axis(d)
    f0 = np.linspace(f_start, f_end, len(t)) * (1 + 0.05 * np.sin(2 * np.pi * 6.5 * t))
    src = saw(f0, d) + 0.7 * saw(f0 * 0.5, d) + rough * noise(d)
    src *= 0.7 + 0.3 * np.sign(np.sin(2 * np.pi * 21 * t))
    return formant(src, [(230, 1.0), (520, 0.9), (1250, 0.4)], 260)


def boss_windup():
    d = 0.8
    return boss_voice(d, 62, 96, 0.4) * env_ar(d, 0.15, 0.15)


def boss_roar():
    d = 2.4
    n = int(SR * d)
    return boss_voice(d, 105, 58, 0.7) * env_ar(d, 0.12, 1.1) + 0.35 * fft_filter(noise(d), 30, 160)[:n] * env_ar(d, 0.3, 1.2)


def boss_slam():
    d = 1.2
    t = t_axis(d)
    thud = sine(58 * np.exp(-t * 1.2), d) * np.exp(-t / 0.22)
    crack = fft_filter(noise(d), 300, 4000) * np.exp(-t / 0.05)
    rubble = fft_filter(noise(d), 150, 1800) * np.exp(-t / 0.3) * (0.6 + 0.4 * np.abs(fft_filter(noise(d), 0, 30)) * 8).clip(0, 1.4) * 0.45
    return 1.3 * thud + 0.8 * crack + rubble


SPECIAL_SOUNDS = {"spit_windup": spit_windup, "spit": spit, "acid_splash": acid_splash, "armor_break": armor_break,
                  "boss_windup": boss_windup, "boss_roar": boss_roar, "boss_slam": boss_slam}


def hit_weak():
    # 약점을 맞혔을 때: 또렷한 울림이 얹힌 타격
    d = 0.42
    ring = decaying_partials([990, 1485, 2475], [0.14, 0.09, 0.05], d, [1, 0.6, 0.3])
    knock = decaying_partials([260, 540], [0.06, 0.035], d)
    return 0.55 * ring + knock + 0.35 * fft_filter(noise(d), 1800, 7000) * env_exp(d, 0.007)


def tree_creak():
    # 나무가 기울며 갈라지는 소리: 점점 잦아지는 짧은 파열음 + 낮은 삐걱임
    d = 2.2
    out = np.zeros(int(SR * d))
    at = 0.05
    gap = 0.3
    while at < d - 0.15:
        seg = decaying_partials([rng.uniform(240, 420), rng.uniform(700, 1100)], [0.03, 0.015], 0.12) + 0.8 * fft_filter(noise(0.12), 900, 6000) * env_exp(0.12, 0.008)
        k = int(SR * at)
        out[k:k + len(seg)] += seg[: len(out) - k] * rng.uniform(0.35, 1.0)
        at += gap * rng.uniform(0.6, 1.3)
        gap = max(0.045, gap * 0.82)
    t = t_axis(d)
    groan = saw(70 + 26 * np.sin(2 * np.pi * 0.7 * t) + 30 * t / d, d)
    return out + 0.35 * fft_filter(groan, 90, 900) * env_ar(d, 0.5, 0.7)


def tree_thud():
    # 나무가 땅에 떨어짐: 묵직한 저음 + 잔가지 부러지는 소리
    d = 1.5
    t = t_axis(d)
    boom = sine(58 * np.exp(-t * 0.9), d) * np.exp(-t / 0.28)
    dirt = fft_filter(noise(d), 40, 900) * np.exp(-t / 0.16)
    twigs = np.zeros(len(t))
    for k in sorted(rng.integers(0, int(SR * 0.7), 26)):
        seg = fft_filter(noise(0.06), 1200, 7500) * env_exp(0.06, 0.01)
        twigs[k:k + len(seg)] += seg[: len(twigs) - k] * rng.uniform(0.15, 0.6)
    return 1.3 * boom + 0.9 * dirt + 0.5 * twigs


def ore_break():
    # 바위가 쪼개져 흩어짐
    d = 0.95
    out = np.zeros(int(SR * d))
    for k in sorted(np.concatenate([[0], rng.integers(int(SR * 0.03), int(SR * 0.55), 12)])):
        f = rng.uniform(500, 1500)
        seg = decaying_partials([f, f * 1.9, f * 2.9], [0.03, 0.02, 0.012], 0.14) + 0.7 * fft_filter(noise(0.14), 900, 7000) * env_exp(0.14, 0.012)
        out[k:k + len(seg)] += seg[: len(out) - k] * (1.0 if k == 0 else rng.uniform(0.15, 0.55))
    return out + 0.7 * fft_filter(noise(d), 60, 700) * env_exp(d, 0.09)


def splash():
    # 물에 뛰어듦: 낮은 충격 + 물보라
    d = 0.9
    body = fft_filter(noise(d), 120, 900) * env_exp(d, 0.09)
    spray = fft_filter(noise(d), 1400, 8000) * env_ar(d, 0.03, 0.75) * 0.5
    drops = np.zeros(int(SR * d))
    for k in rng.integers(int(SR * 0.12), int(SR * 0.75), 16):
        f = rng.uniform(700, 1900)
        t = t_axis(0.05)
        seg = np.sin(2 * np.pi * (f * t + 9000 * t * t)) * env_exp(0.05, 0.012)
        drops[k:k + len(seg)] += seg[: len(drops) - k] * rng.uniform(0.05, 0.2)
    return body + spray + drops


def wade(i):
    # 얕은 물을 걷는 발소리
    d = 0.34
    w = fft_filter(noise(d), 300 + 90 * i, 3200 + 500 * i) * env_ar(d, 0.03, 0.27)
    return w + 0.6 * fft_filter(noise(d), 90, 500) * env_exp(d, 0.05)


def swim():
    # 팔로 물을 젓는 소리
    d = 0.75
    return sweep_filter(noise(d), 250, 1300, 900) * env_ar(d, 0.28, 0.42)


def drink():
    # 물을 떠서 삼킴
    d = 0.85
    out = 0.25 * fft_filter(noise(d), 800, 5000) * env_ar(d, 0.02, 0.4)
    for at, f in ((0.2, 260), (0.42, 235), (0.64, 250)):
        t = t_axis(0.12)
        seg = np.sin(2 * np.pi * (f * t + 700 * t * t)) * env_exp(0.12, 0.03, 0.01)
        k = int(SR * at)
        out[k:k + len(seg)] += 0.9 * seg[: len(out) - k]
    return out


def waves_loop():
    # 해변 파도: 밀려왔다 빠지는 잡음 두 겹(8초 반복)
    d = 8.25
    t = t_axis(d)
    a = (0.5 - 0.5 * np.cos(2 * np.pi * t / 4.0)) ** 2
    b = (0.5 - 0.5 * np.cos(2 * np.pi * (t / 8.0 + 0.3))) ** 3
    return fft_filter(noise(d), 200, 1800) * (0.15 + 0.7 * a) + fft_filter(noise(d), 1500, 7000) * 0.45 * b + fft_filter(noise(d), 40, 250) * 0.35 * a


def river_loop():
    # 흐르는 강물: 고른 물소리 + 잔잔한 보글거림
    d = 4.25
    out = fft_filter(noise(d), 350, 2600) * 0.6 + fft_filter(noise(d), 2500, 7000) * 0.18
    for k in rng.integers(0, int(SR * (d - 0.1)), 60):
        f = rng.uniform(350, 900)
        t = t_axis(0.09)
        seg = np.sin(2 * np.pi * (f * t + 2500 * t * t)) * env_exp(0.09, 0.02, 0.006)
        out[k:k + len(seg)] += seg * rng.uniform(0.1, 0.35)
    return out


WATER_SOUNDS = {"splash": splash, "wade_1": lambda: wade(0), "wade_2": lambda: wade(1), "wade_3": lambda: wade(2), "swim": swim, "drink": drink}
WATER_LOOPS = {"waves_loop": waves_loop, "river_loop": river_loop}

HARVEST_SOUNDS = {"hit_weak": hit_weak, "tree_creak": tree_creak, "tree_thud": tree_thud, "ore_break": ore_break}


# --- 방어구(v0.37). 이것도 뒤에 이어 만든다. ---

def gear_cloth():
    """천이 스치는 소리 두 번."""
    d = 0.42
    out = np.zeros(int(SR * d))
    for at, amp in ((0.0, 1.0), (0.17, 0.75)):
        seg = fft_filter(noise(0.22), 900, 5200) * env_ar(0.22, 0.05, 0.15) * amp
        k = int(SR * at)
        out[k:k + len(seg)] += seg[:len(out) - k]
    return out


def gear_metal():
    """철판이 자리를 잡는 소리: 스침 + 버클 두 번."""
    d = 0.5
    out = np.zeros(int(SR * d))
    rub = fft_filter(noise(0.25), 700, 4200) * env_ar(0.25, 0.05, 0.18) * 0.5
    out[:len(rub)] += rub
    for at, f in ((0.12, 1450.0), (0.27, 1900.0)):
        clink = decaying_partials([f, f * 1.51, f * 2.37], [0.05, 0.035, 0.02], 0.18, [1.0, 0.6, 0.35])
        k = int(SR * at)
        out[k:k + len(clink)] += clink[:len(out) - k] * 0.7
    return out


def armor_hit():
    """철판·나무판이 막는 둔탁한 소리."""
    d = 0.32
    thud = fft_filter(noise(d), 70, 420) * env_exp(d, 0.05)
    ring = decaying_partials([410.0, 655.0, 1130.0], [0.09, 0.06, 0.03], d, [0.7, 0.45, 0.3])
    return normalize(thud) + 0.55 * normalize(ring)


def cloth_hit():
    """두꺼운 천이 막는 소리."""
    d = 0.2
    return fft_filter(noise(d), 60, 900) * env_exp(d, 0.035)


GEAR_SOUNDS = {"gear_cloth": gear_cloth, "gear_metal": gear_metal, "armor_hit": armor_hit, "cloth_hit": cloth_hit}


# --- 전력 기계(v0.38) ---

def turbine_loop():
    """바람개비가 바람을 가르는 소리: 날개 셋이 1초에 두 번쯤 스치고, 낮은 기계음이 깔린다."""
    d = 3.0
    t = t_axis(d)
    swish = fft_filter(noise(d), 180, 1100) * np.maximum(0.0, np.sin(2 * np.pi * 2.0 * t)) ** 2
    hum = 0.12 * np.sin(2 * np.pi * 60 * t) + 0.06 * np.sin(2 * np.pi * 120 * t)
    return make_loop(normalize(swish) + hum)


POWER_LOOPS = {"turbine_loop": turbine_loop}


# --- 활(v0.39) ---

def bow_draw():
    """활대가 휘며 나는 나무 삐걱임과 시위가 조여드는 소리."""
    d = 0.7
    t = t_axis(d)
    out = fft_filter(noise(d), 250, 1500) * np.linspace(0.15, 0.5, len(t)) * env_ar(d, 0.08, 0.2) * 0.4
    at = 0.04
    step = 0.085
    while at < d - 0.08:  # 점점 촘촘해지는 작은 삐걱임
        tick = decaying_partials([310.0 + 260.0 * at, 720.0 + 300.0 * at], [0.018, 0.01], 0.06, [1.0, 0.5])
        k = int(SR * at)
        out[k:k + len(tick)] += tick[:len(out) - k] * (0.35 + 0.5 * at)
        at += step
        step *= 0.88
        step = max(step, 0.03)
    return out


def bow_shot():
    """시위가 튕기는 낮은 울림과 화살이 떠나는 바람 소리."""
    d = 0.45
    twang = decaying_partials([118.0, 236.0, 357.0, 590.0], [0.09, 0.06, 0.04, 0.02], d, [1.0, 0.6, 0.4, 0.2])
    snap = fft_filter(noise(d), 700, 5200) * env_exp(d, 0.012)
    whoosh = fft_filter(noise(d), 900, 3800) * env_exp(d, 0.09, 0.02)
    return normalize(twang) + 0.7 * normalize(snap) + 0.35 * normalize(whoosh)


def arrow_hit():
    """화살이 박히는 소리: 짧은 둔탁함 뒤에 화살대가 떤다."""
    d = 0.4
    t = t_axis(d)
    thud = fft_filter(noise(d), 90, 900) * env_exp(d, 0.02)
    shaft = decaying_partials([205.0, 540.0], [0.07, 0.03], d, [1.0, 0.4]) * (0.6 + 0.4 * np.sin(2 * np.pi * 31 * t))
    return normalize(thud) + 0.4 * normalize(shaft)


BOW_SOUNDS = {"bow_draw": bow_draw, "bow_shot": bow_shot, "arrow_hit": arrow_hit}


# --- 전기 방어(v0.41) ---

def zap(seed):
    """전기가 튀는 소리: 불규칙한 짧은 불꽃들과 60Hz 웅웅거림."""
    d = 0.34
    rng = np.random.default_rng(4100 + seed)
    t = t_axis(d)
    out = np.zeros(int(SR * d))
    at = 0.0
    while at < d - 0.04:
        n = int(SR * rng.uniform(0.004, 0.014))
        k = int(SR * at)
        seg = rng.standard_normal(n) * np.exp(-np.linspace(0, 5, n)) * rng.uniform(0.4, 1.0)
        out[k:k + n] += seg[:len(out) - k]
        at += rng.uniform(0.008, 0.035)
    crackle = fft_filter(out, 1200, 9000)
    buzz = np.sign(np.sin(2 * np.pi * 120 * t)) * 0.5 + np.sin(2 * np.pi * 60 * t) * 0.5
    return (normalize(crackle) + 0.35 * normalize(fft_filter(buzz, 80, 2600))) * env_ar(d, 0.002, 0.12)


def siren():
    """경보기: 높낮이가 두 번 오르내리는 나팔 소리."""
    d = 2.6
    t = t_axis(d)
    f = 520.0 + 260.0 * 0.5 * (1.0 - np.cos(2 * np.pi * t / 1.3))
    ph = 2 * np.pi * np.cumsum(f) / SR
    tone = sum(np.sin(ph * k) / k ** 1.25 for k in (1, 2, 3, 4, 5, 6))
    return fft_filter(tone, 380, 4200) * env_ar(d, 0.05, 0.25)


GUARD_SOUNDS = {"zap_1": lambda: zap(1), "zap_2": lambda: zap(2), "siren": siren}


# --- v0.43 저격총·골절·야행꾼 ---

def sniper_shot():
    d = 1.8
    t = t_axis(d)
    crack = fft_filter(noise(d), 1500, 11000) * np.exp(-t / 0.008)
    body = fft_filter(noise(d), 80, 1400) * np.exp(-t / 0.08)
    thump = sine(85 * np.exp(-t * 2.5), d) * np.exp(-t / 0.11)
    out = 1.2 * crack + 0.9 * body + 1.1 * thump
    for start, amp, low in [(0.16, 0.4, 1600), (0.42, 0.22, 1000), (0.75, 0.12, 700)]:  # 멀리서 되돌아오는 메아리
        out += fft_filter(noise(d), 120, low) * np.exp(-np.maximum(t - start, 0) / 0.28) * smooth_on(t, start) * amp
    return out


def smooth_on(t, start):
    return np.clip((t - start) / 0.04, 0, 1)


def bone_crack():
    d = 0.5
    t = t_axis(d)
    out = 0.5 * sine(70 * np.exp(-t * 5), d) * np.exp(-t / 0.05)
    for start, amp in [(0.0, 1.0), (0.018, 0.7), (0.05, 0.45), (0.085, 0.25)]:  # 마른 가지가 이어 부러지는 소리
        k = int(SR * start)
        snap = fft_filter(noise(0.12), 900, 6500) * env_exp(0.12, 0.007) * amp
        out[k:k + len(snap)] += snap
    return out


def stalker_lunge():
    d = 0.7
    t = t_axis(d)
    f0 = 260 * np.exp(-t * 1.2) * (1 + 0.08 * np.sin(2 * np.pi * 27 * t))
    src = 0.5 * saw(f0, d) + 1.1 * noise(d)
    return formant(src, [(900, 0.6), (2400, 1.0), (4200, 0.6)], 600) * env_ar(d, 0.05, 0.35)


V43_SOUNDS = {"sniper_shot": sniper_shot, "bone_crack": bone_crack, "stalker_lunge": stalker_lunge}


def train_loop():
    """작업 열차: 낮은 엔진 떨림 위로 바퀴가 레일 이음매를 두 번씩 친다."""
    d = 2.4
    t = t_axis(d)
    rumble = normalize(fft_filter(noise(d), 40, 260)) * (0.75 + 0.25 * np.sin(2 * np.pi * 7.5 * t))
    engine = sum(np.sin(2 * np.pi * 45 * k * t) / k for k in (1, 2, 3, 5)) * 0.28
    clack = np.zeros_like(t)
    knock = normalize(fft_filter(noise(d), 500, 2600))
    for k in range(3):
        for off in (0.0, 0.17):
            c = 0.1 + k * 0.8 + off
            clack += knock * np.exp(-np.clip(t - c, 0, None) * 45) * (t >= c)
    return make_loop(rumble * 0.7 + engine + clack * 0.5)


def train_bell():
    """열차 종: 쇠 종을 두 번 친다."""
    d = 1.6
    t = t_axis(d)
    out = np.zeros_like(t)
    for c, amp in ((0.02, 1.0), (0.36, 0.85)):
        s = np.clip(t - c, 0, None)
        for f, a, decay in ((880, 1.0, 4.0), (1410, 0.6, 5.5), (2230, 0.4, 8.0), (3160, 0.2, 12.0)):
            out += amp * a * np.sin(2 * np.pi * f * s) * np.exp(-s * decay) * (t >= c)
    return out


TRAIN_SOUNDS = {"train_bell": train_bell}
TRAIN_LOOPS = {"train_loop": train_loop}


# --- v0.48 무장 과학자. 위 소리들 뒤에 만든다(기존 파일이 바뀌지 않게). ---

def radio(d, syllables, f_lo=450, f_hi=2600):
    """무전기 너머 말소리 흉내(알아들을 수 없음): 딸깍 + 좁은 대역의 웅얼거림 + 잡음 + 딸깍."""
    t = t_axis(d)
    voice = np.zeros_like(t)
    for start, dur, f0, c1, c2 in syllables:
        env = np.clip((t - start) / 0.02, 0, 1) * np.clip((start + dur - t) / 0.04, 0, 1)
        buzz = saw(f0 * (1 + 0.05 * np.sin(2 * np.pi * 5 * t)), d)
        voice += formant(buzz, [(c1, 1.0), (c2, 0.6)]) * env
    voice = np.tanh(normalize(fft_filter(voice, f_lo, f_hi), 2.5))
    hiss = fft_filter(noise(d), 900, 5000) * 0.12
    out = 0.7 * voice + hiss * np.clip(t / 0.02, 0, 1)
    k = click(0.05, 1500, 7000, 0.006)
    out[: len(k)] += k
    out[-len(k):] += k * 0.8
    return out


def radio_alert():
    return radio(0.95, [(0.08, 0.12, 165, 700, 1700), (0.22, 0.16, 190, 500, 2100), (0.44, 0.1, 185, 750, 1500), (0.56, 0.24, 150, 600, 1900)])


def radio_calm():
    return radio(1.1, [(0.1, 0.2, 120, 500, 1200), (0.36, 0.16, 112, 650, 1500), (0.62, 0.3, 100, 450, 1100)])


def guard_down():
    """방독면 속 짧은 신음과 끊기는 무전."""
    d = 0.8
    t = t_axis(d)
    grunt = formant(saw(170 * np.exp(-t * 1.6), d), [(520, 1.0), (1100, 0.5)]) * env_ar(d, 0.02, 0.35) * (t < 0.42)
    cut = fft_filter(noise(d), 800, 5000) * (t > 0.4) * np.exp(-np.maximum(t - 0.4, 0) / 0.12)
    return fft_filter(normalize(grunt), 150, 1800) + 0.5 * cut


def bullet_whiz():
    """총알이 귓가를 스치는 소리."""
    d = 0.22
    t = t_axis(d)
    return sweep_filter(noise(d), 5200, 1500, 1300) * np.exp(-((t - 0.05) / 0.045) ** 2)


V48_SOUNDS = {"radio_alert": radio_alert, "radio_calm": radio_calm, "guard_down": guard_down, "bullet_whiz": bullet_whiz}


# --- v0.54 자판기: 고철이 들어가고, 기계가 돌고, 물건이 떨어진다 ---

def vend_drop():
    d = 1.05
    t = t_axis(d)
    out = np.zeros_like(t)
    for at, f in ((0.02, 2900), (0.11, 3300), (0.17, 2600)):
        k = np.maximum(t - at, 0)
        out += (t >= at) * np.exp(-k / 0.05) * (np.sin(2 * np.pi * f * k) + 0.5 * np.sin(2 * np.pi * f * 1.53 * k)) * 0.35
    motor = np.clip((t - 0.26) / 0.03, 0, 1) * np.clip((0.68 - t) / 0.04, 0, 1)
    out += fft_filter(saw(95 * (1 + 0.02 * np.sin(2 * np.pi * 9 * t)), d), 90, 1500) * motor * 0.4
    k = np.maximum(t - 0.74, 0)
    out += (t >= 0.74) * (np.exp(-k / 0.06) * np.sin(2 * np.pi * 120 * k) * 1.2 + fft_filter(noise(d), 200, 2600) * np.exp(-k / 0.03) * 0.8)
    return out


V54_SOUNDS = {"vend_drop": vend_drop}


# --- v0.58 재활용기: 모터가 돌고, 쇠가 씹혀 부서지고, 조각이 통에 떨어진다 ---

def recycler():
    d = 1.7
    t = t_axis(d)
    env = np.clip(t / 0.12, 0, 1) * np.clip((d - 0.25 - t) / 0.3, 0, 1)
    out = fft_filter(saw(62 * (1 + 0.03 * np.sin(2 * np.pi * 7 * t)), d), 40, 900) * env * 0.7
    for i in range(11):
        at = 0.14 + i * 0.105
        k = np.maximum(t - at, 0)
        f = 380 + 170 * ((i * 5) % 7)
        ring = sum(np.sin(2 * np.pi * f * m * k) / m for m in (1, 1.47, 2.09, 3.3))
        out += (t >= at) * np.exp(-k / 0.045) * ring * 0.35
        out += (t >= at) * np.exp(-k / 0.03) * fft_filter(noise(d), 500, 5000) * 0.6
    for at, f in ((1.32, 900), (1.42, 1240), (1.5, 760)):
        k = np.maximum(t - at, 0)
        out += (t >= at) * np.exp(-k / 0.05) * np.sin(2 * np.pi * f * k) * 0.5
    return out


V58_SOUNDS = {"recycler": recycler}


# --- 동물 (v0.56) ---

def voice(points, d, bands, width, breath, rough=0.0, rough_hz=30):
    """높이가 points[(초, Hz)]를 따라 움직이는 목소리."""
    t = t_axis(d)
    f0 = np.interp(t, [p[0] for p in points], [p[1] for p in points])
    src = saw(f0, d) + 0.5 * np.sin(2 * np.pi * np.cumsum(f0) / SR) + breath * noise(d)
    if rough > 0:
        src *= 1 - rough * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * rough_hz * t)))
    return formant(src, bands, width)


def hen_cluck(i):
    d = 0.75
    t = t_axis(d)
    out = np.zeros_like(t)
    for at, f, g in ((0.02, 520, 0.7), (0.24, 560, 0.8), (0.46, 640, 1.0))[: 3 - i]:
        k = np.clip(t - at, 0, None)
        pitch = f * (1 + 0.35 * np.exp(-k / 0.03))
        out += g * (t >= at) * np.exp(-k / 0.045) * np.clip(k / 0.006, 0, 1) * saw(pitch, d)
    return formant(out, [(900, 1.0), (1900, 0.8), (3100, 0.3)], 700)


def hen_squawk():
    d = 0.95
    x = voice([(0, 620), (0.12, 1150), (0.5, 980), (0.95, 520)], d, [(1200, 1.0), (2400, 0.9), (3700, 0.4)], 900, 0.5, 0.5, 38)
    t = t_axis(d)
    flap = fft_filter(noise(d), 200, 1500) * (np.sin(2 * np.pi * 11 * t) > 0.2) * 0.35
    return x * env_ar(d, 0.02, 0.5) + flap * env_ar(d, 0.05, 0.3)


def wolf_howl():
    d = 3.8
    t = t_axis(d)
    f0 = np.interp(t, [0, 0.5, 0.9, 2.4, 3.8], [290, 470, 520, 500, 330]) * (1 + 0.012 * np.sin(2 * np.pi * 5.2 * t) * np.clip(t - 0.8, 0, 1))
    ph = 2 * np.pi * np.cumsum(f0) / SR
    x = np.sin(ph) + 0.42 * np.sin(2 * ph) + 0.16 * np.sin(3 * ph) + 0.05 * np.sin(4 * ph)
    x += 0.05 * fft_filter(noise(d), 400, 2200)
    x *= env_ar(d, 0.35, 1.3)
    out = x.copy()
    for delay, g in ((0.19, 0.22), (0.37, 0.14), (0.61, 0.08)):  # 숲에 울리는 소리
        k = int(SR * delay)
        out[k:] += x[:-k] * g
    return out


def wolf_growl():
    d = 1.5
    return voice([(0, 78), (0.7, 96), (1.5, 72)], d, [(260, 1.0), (620, 0.8), (1500, 0.35)], 300, 0.6, 0.55, 27) * env_ar(d, 0.2, 0.5)


def wolf_bite():
    d = 0.42
    snarl = voice([(0, 170), (0.15, 240), (0.42, 130)], d, [(600, 1.0), (1400, 0.8), (2600, 0.4)], 420, 0.9, 0.5, 44) * env_ar(d, 0.02, 0.2)
    t = t_axis(d)
    k = np.clip(t - 0.27, 0, None)
    return snarl + (t >= 0.27) * np.exp(-k / 0.008) * fft_filter(noise(d), 900, 5200) * 1.6


def wolf_yelp():
    d = 0.5
    return voice([(0, 640), (0.07, 1060), (0.25, 760), (0.5, 420)], d, [(900, 1.0), (1800, 0.6), (3000, 0.25)], 500, 0.15) * env_ar(d, 0.015, 0.3)


def bear_roar():
    d = 2.3
    low = voice([(0, 62), (0.5, 108), (1.4, 96), (2.3, 54)], d, [(300, 1.0), (680, 0.9), (1300, 0.4)], 320, 1.1, 0.4, 24)
    return low * env_ar(d, 0.18, 0.9) + 0.4 * fft_filter(noise(d), 40, 220) * env_ar(d, 0.3, 1.0)


def bear_growl():
    d = 1.2
    return voice([(0, 56), (0.4, 74), (1.2, 48)], d, [(210, 1.0), (480, 0.8), (1000, 0.3)], 240, 0.8, 0.5, 19) * env_ar(d, 0.12, 0.5)


def bear_attack():
    d = 0.9
    t = t_axis(d)
    k = np.clip(t - 0.36, 0, None)
    swipe = sweep_filter(noise(d), 500, 1500, 900) * np.exp(-((t - 0.34) / 0.08) ** 2)
    return voice([(0, 80), (0.3, 128), (0.9, 66)], d, [(360, 1.0), (800, 0.8)], 340, 1.0, 0.45, 25) * env_ar(d, 0.05, 0.4) + 0.8 * swipe + 0.5 * (t >= 0.36) * np.exp(-k / 0.05) * np.sin(2 * np.pi * 85 * k)


def horse_snort():
    d = 0.8
    t = t_axis(d)
    flutter = 0.55 + 0.45 * np.sin(2 * np.pi * 23 * t * (1 - 0.25 * t))
    return fft_filter(noise(d), 150, 2600) * flutter * env_ar(d, 0.04, 0.5)


def horse_whinny():
    d = 1.9
    t = t_axis(d)
    f0 = np.interp(t, [0, 0.18, 0.6, 1.3, 1.9], [620, 1080, 940, 620, 330]) * (1 + 0.11 * np.sin(2 * np.pi * 11.5 * t) * np.clip(t / 0.3, 0, 1))
    src = saw(f0, d) + 0.35 * noise(d)
    return formant(src, [(950, 1.0), (1900, 0.75), (3000, 0.4)], 620) * env_ar(d, 0.05, 0.8) * (0.8 + 0.2 * np.sin(2 * np.pi * 11.5 * t))


def hoof_hit(d, at, f, g):
    t = t_axis(d)
    k = np.clip(t - at, 0, None)
    return g * (t >= at) * (np.exp(-k / 0.028) * np.sin(2 * np.pi * f * k) + 0.5 * np.exp(-k / 0.012) * fft_filter(noise(d), 300, 2400))


def hoof(i):
    d = 0.2
    return hoof_hit(d, 0.004, 96 + 14 * i, 1.0)


def hoof_gallop():
    d = 0.42
    return hoof_hit(d, 0.004, 92, 0.8) + hoof_hit(d, 0.09, 104, 0.9) + hoof_hit(d, 0.18, 84, 1.0)


def butcher():
    d = 0.45
    t = t_axis(d)
    rip = sweep_filter(noise(d), 700, 2600, 1300) * (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 26 * t))) * env_ar(d, 0.03, 0.2)
    wet = fft_filter(noise(d), 120, 700) * np.exp(-np.abs(t - 0.1) / 0.06)
    return rip * 0.8 + wet


V56_SOUNDS = {"hen_cluck_1": lambda: hen_cluck(0), "hen_cluck_2": lambda: hen_cluck(1), "hen_squawk": hen_squawk,
              "wolf_howl": wolf_howl, "wolf_growl": wolf_growl, "wolf_bite": wolf_bite, "wolf_yelp": wolf_yelp,
              "bear_roar": bear_roar, "bear_growl": bear_growl, "bear_attack": bear_attack,
              "horse_snort": horse_snort, "horse_whinny": horse_whinny, "hoof_1": lambda: hoof(0), "hoof_2": lambda: hoof(1),
              "hoof_gallop": hoof_gallop, "butcher": butcher}



def discover():
    """새 곳을 찾음: 낮은 음에서 밝은 음으로 천천히 올라가는 세 음과 옅은 바람."""
    d = 1.5
    out = np.zeros_like(t_axis(d))
    for at, f, a in ((0.0, 392.0, 0.7), (0.17, 587.3, 0.8), (0.34, 784.0, 1.0)):
        k = np.maximum(t_axis(d) - at, 0)
        body = np.sin(2 * np.pi * f * k) + 0.35 * np.sin(2 * np.pi * f * 2.0 * k) + 0.12 * np.sin(2 * np.pi * f * 3.01 * k)
        out += a * body * np.exp(-k / 0.42) * np.clip(k / 0.012, 0, 1)
    return out + fft_filter(noise(d), 600, 2400) * np.exp(-t_axis(d) / 0.5) * 0.08


V62_SOUNDS = {"discover": discover}


def brush():
    """붓질: 젖은 털이 벽을 두 번 쓸고 지나가는 소리."""
    d = 0.55
    t = t_axis(d)
    out = np.zeros_like(t)
    for at, dur, a in ((0.0, 0.24, 1.0), (0.27, 0.24, 0.8)):
        k = np.clip((t - at) / dur, 0, 1)
        out += np.sin(np.pi * k) ** 1.4 * a * (1.0 + 0.35 * np.sin(2 * np.pi * 43 * t))
    return fft_filter(noise(d), 900, 5200) * out + fft_filter(noise(d), 180, 700) * out * 0.5


V67_SOUNDS = {"brush": brush}


def car_engine():
    """자동차 엔진(반복): 초당 폭발 수를 기본음으로 한 배음들에 거친 숨과 흡기 소리. 음높이는 게임에서 속도에 맞춘다."""
    d = 2.25
    t = t_axis(d)
    out = np.zeros_like(t)
    for k, a in ((1, 0.55), (2, 1.0), (3, 0.42), (4, 0.6), (5, 0.2), (6, 0.32), (8, 0.18), (11, 0.08)):
        out += a * np.sin(2 * np.pi * 34 * k * t + k * 1.7) * (1.0 + 0.12 * np.sin(2 * np.pi * 8.5 * t + k))
    pulse = 0.5 + 0.5 * np.sin(2 * np.pi * 68 * t)
    breath = normalize(fft_filter(noise(d), 120, 900)) * pulse ** 2
    hiss = normalize(fft_filter(noise(d), 1500, 4200))
    return make_loop(np.tanh(normalize(out) * 1.6) * 0.8 + breath * 0.4 + hiss * 0.05)


def car_start():
    """시동: 시동 모터가 세 번 힘겹게 돌다가 엔진이 붙는다."""
    d = 1.5
    t = t_axis(d)
    crank = (0.6 + 0.4 * np.sin(2 * np.pi * 6.5 * t)) * (t < 0.72)
    motor = (saw(118 + 26 * np.sin(2 * np.pi * 6.5 * t), d) * 0.5 + fft_filter(noise(d), 500, 2500) * 0.6) * crank
    k = np.clip(t - 0.7, 0, None)
    f = 34 + 52 * np.exp(-k * 3.2)
    catch = np.tanh(sum(sine(f * h, d) / h ** 0.6 for h in (1, 2, 3, 4, 6)) * 0.9) * (1 - np.exp(-k * 30)) * np.exp(-k * 1.6)
    return fft_filter(motor, 90, 3200) * 0.7 + catch + fft_filter(noise(d), 100, 700) * catch ** 2


def car_stop():
    """연료가 떨어져 엔진이 푸드덕거리며 꺼짐."""
    d = 1.1
    t = t_axis(d)
    f = 60 * np.exp(-t * 1.9) + 8
    beat = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * np.cumsum(f * 0.28) / SR))
    return np.tanh(sum(sine(f * h, d) / h for h in (1, 2, 3, 4)) * 1.2) * beat * np.exp(-t * 1.8) + fft_filter(noise(d), 80, 500) * beat * np.exp(-t * 2.5) * 0.5


def car_horn():
    """경적: 두 음을 함께 울리는 나팔."""
    d = 0.75
    tone = np.tanh(saw(392.0, d) * 1.4) + np.tanh(saw(494.0, d) * 1.4)
    return fft_filter(tone, 300, 3000) * env_ar(d, 0.015, 0.1)


def car_crash():
    """차가 부딪힘: 둔한 충격, 찌그러지는 철판, 흩어지는 유리."""
    d = 1.2
    t = t_axis(d)
    thud = sine(70 * np.exp(-t * 9) + 32, d) * env_exp(d, 0.12)
    sheet = fft_filter(noise(d), 250, 2600) * env_exp(d, 0.16)
    ring = decaying_partials([310, 523, 887, 1340, 2110], [0.2, 0.16, 0.12, 0.09, 0.07], d, [1, 0.8, 0.7, 0.5, 0.4]) * 0.25
    glass = np.zeros_like(t)
    for i in range(16):
        at = 0.06 + rng.uniform(0, 0.55)
        k = np.clip(t - at, 0, None)
        glass += np.sin(2 * np.pi * rng.uniform(3200, 7200) * k) * np.exp(-k * 55) * (t >= at) * rng.uniform(0.2, 1.0)
    return thud * 1.3 + sheet + ring + glass * 0.22


def car_hit():
    """차 앞이 몸을 받음."""
    d = 0.45
    t = t_axis(d)
    return sine(95 * np.exp(-t * 14) + 40, d) * env_exp(d, 0.09) * 1.4 + fft_filter(noise(d), 200, 1400) * env_exp(d, 0.05) + decaying_partials([260, 430], [0.08, 0.06], d) * 0.2


V71_LOOPS = {"car_engine": car_engine}
V71_SOUNDS = {"car_start": car_start, "car_stop": car_stop, "car_horn": car_horn, "car_crash": car_crash, "car_hit": car_hit}


def _drops(d, n, lo, hi, start, end, amp=0.2):
    # 방울이 튀는 짧은 높은 음들
    out = np.zeros(int(SR * d))
    for k in rng.integers(int(SR * start), int(SR * end), n):
        t = t_axis(0.05)
        seg = np.sin(2 * np.pi * (rng.uniform(lo, hi) * t + 9000 * t * t)) * env_exp(0.05, 0.012)
        out[k:k + len(seg)] += seg[: len(out) - k] * rng.uniform(0.3, 1.0) * amp
    return out


def row(i):
    # 노가 물을 가르고(낮은 물소리) 나오며 떨어지는 물방울
    d = 0.95
    t = t_axis(d)
    pull = fft_filter(noise(d), 160, 1100) * np.exp(-((t - 0.24) / 0.13) ** 2)
    hiss = fft_filter(noise(d), 1200, 5200) * np.exp(-((t - 0.3) / 0.16) ** 2) * 0.28
    creak = decaying_partials([210 + 24 * i, 430 + 31 * i], [0.05, 0.03], d) * 0.12
    return pull + hiss + creak + _drops(d, 9 + 3 * i, 700, 1700, 0.42, 0.85, 0.16)


def float_drop():
    d = 0.4
    t = t_axis(d)
    plop = np.sin(2 * np.pi * (380 * t + 1500 * t * t)) * env_exp(d, 0.04)
    return plop + 0.35 * fft_filter(noise(d), 900, 5000) * env_exp(d, 0.03) + _drops(d, 4, 900, 1800, 0.08, 0.3, 0.2)


def fish_bite():
    # 찌가 쑥 잠기며 물이 튐: 두 번 잇따라
    d = 0.75
    out = np.zeros(int(SR * d))
    for start, amp in ((0.0, 1.0), (0.24, 0.7)):
        n = 0.36
        t = t_axis(n)
        s = np.sin(2 * np.pi * (520 * t - 420 * t * t)) * env_exp(n, 0.05) + 0.7 * fft_filter(noise(n), 500, 6000) * env_exp(n, 0.06)
        k = int(SR * start)
        out[k:k + len(s)] += s[: len(out) - k] * amp
    return out + _drops(d, 10, 800, 2000, 0.1, 0.65, 0.22)


def reel():
    # 릴이 돌며 나는 딸깍임
    d = 0.42
    out = np.zeros(int(SR * d))
    for j in range(11):
        c = decaying_partials([2300, 3650, 5200], [0.006, 0.004, 0.003], 0.03) * (0.8 + 0.2 * (j % 2))
        k = int(SR * j * 0.037)
        out[k:k + len(c)] += c[: len(out) - k]
    return out + 0.05 * fft_filter(noise(d), 600, 2600)


def line_snap():
    d = 0.5
    t = t_axis(d)
    crack = fft_filter(noise(d), 1500, 11000) * env_exp(d, 0.012)
    twang = np.sin(2 * np.pi * (640 * t - 500 * t * t)) * env_exp(d, 0.11) * 0.45
    return crack + twang


def fish_land():
    # 물에서 건져 올림: 물이 쏟아지고 퍼덕임
    d = 1.0
    out = 0.7 * fft_filter(noise(d), 500, 5200) * env_exp(d, 0.13)
    for start, amp in ((0.28, 0.9), (0.42, 0.7), (0.58, 0.5), (0.8, 0.35)):
        n = 0.12
        s = (fft_filter(noise(n), 140, 1700) * env_exp(n, 0.02) + 0.6 * decaying_partials([150, 240], [0.03, 0.02], n)) * amp
        k = int(SR * start)
        out[k:k + len(s)] += s[: len(out) - k]
    return out + _drops(d, 10, 700, 1800, 0.05, 0.5, 0.15)


V72_SOUNDS = {"row_1": lambda: row(0), "row_2": lambda: row(1), "float_drop": float_drop, "fish_bite": fish_bite, "reel": reel, "line_snap": line_snap, "fish_land": fish_land}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, fn in SOUNDS.items():
        write(name, fn())
    for name, fn in LOOPS.items():
        write(name, fn(), peak=0.7, loop=True)
    for name, fn in WEAPON_SOUNDS.items():
        write(name, fn())
    for name, fn in WEAPON2_SOUNDS.items():
        write(name, fn())
    for name, fn in SPECIAL_SOUNDS.items():
        write(name, fn())
    for name, fn in HARVEST_SOUNDS.items():
        write(name, fn())
    for name, fn in WATER_SOUNDS.items():
        write(name, fn())
    for name, fn in WATER_LOOPS.items():
        write(name, fn(), peak=0.6, loop=True)
    for name, fn in GEAR_SOUNDS.items():
        write(name, fn())
    for name, fn in POWER_LOOPS.items():
        write(name, fn(), peak=0.6, loop=True)
    for name, fn in BOW_SOUNDS.items():
        write(name, fn())
    for name, fn in GUARD_SOUNDS.items():
        write(name, fn())
    for name, fn in V43_SOUNDS.items():
        write(name, fn())
    for name, fn in TRAIN_SOUNDS.items():
        write(name, fn())
    for name, fn in TRAIN_LOOPS.items():
        write(name, fn(), peak=0.6, loop=True)
    for name, fn in V48_SOUNDS.items():
        write(name, fn())
    for name, fn in V54_SOUNDS.items():
        write(name, fn())
    for name, fn in V56_SOUNDS.items():
        write(name, fn())
    for name, fn in V58_SOUNDS.items():
        write(name, fn())
    for name, fn in V62_SOUNDS.items():
        write(name, fn())
    for name, fn in V67_SOUNDS.items():
        write(name, fn())
    for name, fn in V71_LOOPS.items():
        write(name, fn(), peak=0.6, loop=True)
    for name, fn in V71_SOUNDS.items():
        write(name, fn())
    for name, fn in V72_SOUNDS.items():
        write(name, fn())
    total = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT) if f.endswith(".wav"))
    print("wrote %d sounds, %.1f KB" % (len(SOUNDS) + len(LOOPS) + len(WEAPON_SOUNDS) + len(WEAPON2_SOUNDS) + len(SPECIAL_SOUNDS), total / 1024))


if __name__ == "__main__":
    sys.exit(main())
