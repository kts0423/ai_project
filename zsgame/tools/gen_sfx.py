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


def heli_rotor():
    """헬기(반복): 날개가 공기를 치는 낮은 소리가 초당 13번, 그 밑에 엔진과 바람. 음높이는 게임에서 회전에 맞춘다."""
    d = 2.25  # 이음매로 0.25초를 쓰고 2초가 남는다
    t = t_axis(d)
    beat = 13.0
    out = np.zeros_like(t)
    for k in range(int(beat * d)):  # 날개 한 장이 지날 때마다: 둔한 퍽 소리와 갈라지는 바람
        p = t - k / beat
        amp = 1.0 if k % 2 else 0.86
        out += amp * np.sin(2 * np.pi * (62 * p - 90 * np.clip(p, 0, 0.2) ** 2)) * np.exp(-np.clip(p, 0, None) * 34) * (p >= 0)
    swish = (0.5 + 0.5 * np.cos(2 * np.pi * beat * t)) ** 3
    air = normalize(fft_filter(noise(d), 140, 1300)) * (0.18 + 0.82 * swish)
    motor = sum(a * np.sin(2 * np.pi * 47 * k * t + k * 1.3) for k, a in ((1, 0.6), (2, 1.0), (3, 0.5), (4, 0.45), (6, 0.25), (9, 0.12)))
    whine = np.sin(2 * np.pi * 611 * t + 0.6 * np.sin(2 * np.pi * beat * t)) * 0.05
    return make_loop(np.tanh(normalize(out) * 1.5) * 0.85 + air * 0.4 + np.tanh(normalize(motor) * 1.3) * 0.28 + whine)


def heli_start():
    """헬기 시동: 시동 모터가 돌고 엔진이 붙은 뒤 날개가 점점 빨라진다."""
    d = 3.2
    t = t_axis(d)
    crank = (0.65 + 0.35 * np.sin(2 * np.pi * 7.5 * t)) * (t < 0.8)
    out = fft_filter((saw(146 + 30 * np.sin(2 * np.pi * 7.5 * t), d) * 0.45 + fft_filter(noise(d), 600, 2600) * 0.5) * crank, 90, 3200) * 0.6
    k = np.clip(t - 0.75, 0, None)
    f = 38 + 30 * np.exp(-k * 4) + 6 * k
    out += np.tanh(sum(np.sin(2 * np.pi * h * np.cumsum(f) / SR) / h ** 0.6 for h in (1, 2, 3, 4, 6)) * 0.9) * (1 - np.exp(-k * 25)) * np.exp(-k * 0.9) * 0.7
    at = 1.0
    gap = 0.42
    while at < d - 0.1:
        p = np.clip(t - at, 0, None)
        out += np.sin(2 * np.pi * 58 * p) * np.exp(-p * 26) * (t >= at) * 0.7 * (d - at) / d
        at += gap
        gap = max(0.1, gap * 0.84)
    return out * np.clip((d - t) / 0.7, 0, 1)


V100_LOOPS = {"heli_rotor": heli_rotor}
V100_SOUNDS = {"heli_start": heli_start}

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


# --- 거대 굴착기(v0.88). 고정 시드 ---

def excavator_engine():
    """큰 디젤 기관 둘: 낮은 폭발음이 조금 어긋나 겹치고 과급기 휘파람이 얹힌다."""
    g = np.random.default_rng(8801)
    d = 4.0
    t = t_axis(d)
    out = np.zeros_like(t)
    for rate, amp in ((11.0, 1.0), (11.75, 0.8)):
        phase = (t * rate) % 1.0
        out += amp * np.exp(-phase * 5.0) * np.sin(2 * np.pi * 42 * phase / rate * 3.0) * 1.2
    n = g.standard_normal(len(t))
    out += fft_filter(n, 25, 130) * 0.16 + fft_filter(n, 300, 1100) * 0.035
    whine = np.sin(2 * np.pi * 940 * t + 2.0 * np.sin(2 * np.pi * 0.5 * t)) * 0.022
    return make_loop(np.tanh(out * 1.4) + whine)


def excavator_dig():
    """버킷이 흙을 긁고 쏟는 소리: 1초쯤마다 철컹하고 자갈이 구른다."""
    g = np.random.default_rng(8802)
    d = 4.2
    t = t_axis(d)
    n = g.standard_normal(len(t))
    out = fft_filter(n, 60, 420) * 0.16
    for k in range(5):  # 버킷 다섯이 차례로 물린다
        at = 0.05 + k * d / 5.0
        q = np.clip(t - at, 0, None)
        on = t >= at
        scrape = fft_filter(g.standard_normal(len(t)), 180, 1500) * np.exp(-((q - 0.32) / 0.2) ** 2) * on
        clank = sum(a * np.sin(2 * np.pi * f * q) * np.exp(-q * r) for f, a, r in ((86, 1.0, 14), (173, 0.6, 17), (412, 0.28, 24), (930, 0.12, 34))) * on
        fall = fft_filter(g.standard_normal(len(t)), 700, 4200) * (g.random(len(t)) < 0.02) * np.exp(-((q - 0.6) / 0.22) ** 2) * on
        out += scrape * 0.42 + clank * g.uniform(0.34, 0.46) + fft_filter(fall, 500, 5000) * 1.6
    return make_loop(out)


V88_LOOPS = {"excavator_engine": excavator_engine, "excavator_dig": excavator_dig}


# --- 오염 지대(v0.89). 고정 시드 ---

def mask_breath(i):
    """방독면 속 숨: 필터로 빨아들이는 쉭 소리 뒤에 밸브가 딸깍 열리며 내쉰다."""
    g = np.random.default_rng(8910 + i)
    d = 2.5
    t = t_axis(d)
    n = g.standard_normal(len(t))
    def swell(at, up, down):
        return np.where(t < at, np.exp(-((t - at) / up) ** 2), np.exp(-((t - at) / down) ** 2))
    inhale = (fft_filter(n, 900, 3600) * 0.5 + fft_filter(n, 260, 700) * 0.35) * swell(0.5, 0.24, 0.17)
    exhale = (fft_filter(n, 180, 950) * 0.9 + fft_filter(n, 1500, 2600) * 0.12) * swell(1.4 + 0.05 * i, 0.12, 0.34)
    out = inhale + exhale
    for at, amp in ((0.84, 0.16), (1.17, 0.24)):
        q = np.clip(t - at, 0, None)
        out += (t >= at) * amp * np.sin(2 * np.pi * 1650 * q) * np.exp(-q * 170)
    return out


def cough(i):
    """마른기침: 목이 터지며 낸 거친 바람에 짧은 목소리가 섞인다. 번호마다 횟수와 높이가 다르다."""
    g = np.random.default_rng(8920 + i)
    hits = [(0.02, 1.0), (0.34, 0.8)] if i == 0 else [(0.02, 0.9), (0.29, 1.0), (0.6, 0.6)] if i == 1 else [(0.02, 1.0)]
    d = hits[-1][0] + 0.5
    t = t_axis(d)
    out = np.zeros_like(t)
    for at, amp in hits:
        q = np.clip(t - at, 0, None)
        env = (t >= at) * np.clip(q / 0.012, 0, 1) * (np.exp(-q / 0.055) + 0.32 * np.exp(-((q - 0.16) / 0.07) ** 2))
        n = g.standard_normal(len(t))
        f0 = (148 - 9 * i) * (1.0 - 0.35 * np.clip(q / 0.2, 0, 1))
        cord = np.sin(2 * np.pi * np.cumsum(f0) / SR)
        throat = np.tanh(2.2 * cord + 0.9 * fft_filter(n, 40, 220))
        out += amp * env * (formant(0.55 * n + 0.5 * throat, [(620, 1.0), (1250, 0.75), (2700, 0.35)], 420) + 0.06 * n)
    return out


def filter_low():
    """필터 경고: 낮은 삑 소리 둘."""
    d = 0.6
    t = t_axis(d)
    out = np.zeros_like(t)
    for at, f in ((0.0, 880), (0.24, 740)):
        q = np.clip(t - at, 0, None)
        gate = (t >= at) * (q < 0.17) * np.clip(q / 0.006, 0, 1) * np.clip((0.17 - q) / 0.02, 0, 1)
        out += gate * (np.sin(2 * np.pi * f * q) + 0.25 * np.sin(2 * np.pi * 2 * f * q))
    return out


def filter_swap():
    """필터 갈기: 돌려 빼는 끼익, 새 통이 걸리는 딸깍 둘."""
    g = np.random.default_rng(8931)
    d = 1.15
    t = t_axis(d)
    n = g.standard_normal(len(t))
    out = np.zeros_like(t)
    for at, w in ((0.14, 0.09), (0.36, 0.08), (0.78, 0.1)):  # 나사산 긁히는 소리
        teeth = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 46 * t))
        out += fft_filter(n, 1300, 4200) * teeth * np.exp(-((t - at) / w) ** 2) * 0.4
    for at, amp in ((0.5, 0.7), (0.98, 1.0)):
        q = np.clip(t - at, 0, None)
        out += (t >= at) * amp * sum(a * np.sin(2 * np.pi * f * q) * np.exp(-q * r) for f, a, r in ((310, 0.8, 60), (1240, 0.5, 95), (2900, 0.25, 150)))
    return out


def gas_burst():
    """오염체가 터지며 독가스가 새는 소리: 축축한 퍽 뒤에 길게 잦아드는 쉭."""
    g = np.random.default_rng(8941)
    d = 2.2
    t = t_axis(d)
    n = g.standard_normal(len(t))
    pop = fft_filter(n, 60, 420) * np.exp(-t / 0.05) * 1.4 + np.sin(2 * np.pi * (120 * t - 60 * t ** 2)) * np.exp(-t / 0.06) * 0.8
    hiss = fft_filter(g.standard_normal(len(t)), 1700, 7000) * np.clip(t / 0.06, 0, 1) * np.exp(-t / 0.62) * 0.55
    bubble = np.zeros_like(t)
    for at in g.uniform(0.08, 1.3, 16):
        q = np.clip(t - at, 0, None)
        bubble += (t >= at) * np.sin(2 * np.pi * (g.uniform(240, 520) * q + 900 * q ** 2)) * np.exp(-q * 55) * (1.4 - at) * 0.3
    return pop + hiss + bubble


V89_SOUNDS = {"mask_breath_1": lambda: mask_breath(0), "mask_breath_2": lambda: mask_breath(1), "cough_1": lambda: cough(0), "cough_2": lambda: cough(1), "cough_3": lambda: cough(2),
              "filter_low": filter_low, "filter_swap": filter_swap, "gas_burst": gas_burst}


# --- 장소 소리(v0.77). 저마다 고정 시드를 써서 다른 소리와 상관없이 항상 같은 파일이 나온다. ---
# 반복 소리는 크기를 RMS로 맞춘다: data/sfx.json의 dB만 보고 서로의 크기를 견줄 수 있게.

BED_RMS_DB = -20.0


def seeded(seed, fn):
    """fn을 고정 시드로 만든다."""
    def run():
        global rng
        keep = rng
        rng = np.random.default_rng(seed)
        out = fn()
        rng = keep
        return out
    return run


def write_bed(name, x):
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    x *= 10 ** (BED_RMS_DB / 20) / np.sqrt(np.mean(x * x))
    top = np.max(np.abs(x))
    if top > 0.89:  # 드문 꼭대기만 부드럽게 눌러 클리핑을 막는다
        x = np.where(np.abs(x) > 0.6, np.sign(x) * (0.6 + 0.29 * np.tanh((np.abs(x) - 0.6) / 0.29)), x)
    return write(name, x, peak=float(np.max(np.abs(x))), loop=True)


def ring_noise(n, lo, hi):
    """처음과 끝이 이어지는 잡음(주파수 영역에서 만들어 이음매가 없다)."""
    f = np.fft.rfftfreq(n, 1.0 / SR)
    g = 1.0 / (1.0 + (lo / np.maximum(f, 1e-3)) ** 4) / (1.0 + (f / hi) ** 4)
    out = np.fft.irfft(g * np.exp(1j * rng.uniform(0, 2 * np.pi, len(f))), n)
    return out / np.sqrt(np.mean(out * out))


def ring_swell(n, waves, lo=0.0):
    """한 바퀴에 정수 번 오르내리는 느린 물결(lo~1)."""
    t = np.arange(n) / n
    x = sum(np.sin(2 * np.pi * (k * t + rng.uniform())) / (i + 1) for i, k in enumerate(waves))
    x = (x - x.min()) / (x.max() - x.min())
    return lo + (1 - lo) * x


def ring_add(x, at, seg):
    """반복 소리의 at(표본)에 seg를 더한다. 끝을 넘으면 처음으로 돈다."""
    x[(at + np.arange(len(seg))) % len(x)] += seg


def cave_air():
    # 굴속 공기: 바위 틈을 지나는 낮은 울림. 노트북 스피커에서도 들리게 150~420Hz에 힘을 싣는다
    n = SR * 12
    out = ring_noise(n, 90, 340) * ring_swell(n, [2, 3, 5], 0.45)
    for f, a in [(148, 0.5), (223, 0.42), (331, 0.3), (418, 0.2)]:
        out += ring_noise(n, f * 0.94, f * 1.06) * ring_swell(n, [1, 3, 4], 0.1) * a
    return out + ring_noise(n, 900, 2600) * 0.07


def leaves():
    # 바람에 스치는 나뭇잎: 돌풍마다 높은 바스락거림이 일어난다
    n = SR * 11
    gust = ring_swell(n, [2, 3, 7], 0.3) ** 1.6
    out = ring_noise(n, 1500, 5200) * gust + ring_noise(n, 300, 1100) * 0.35 * gust
    flick = np.zeros(n)
    for k in rng.integers(0, n, 420):
        d = rng.uniform(0.012, 0.05)
        ring_add(flick, k, fft_filter(noise(d), 2200, 7500) * env_exp(d, d / 4) * rng.uniform(0.2, 1.0) * gust[k])
    return out + flick * 1.6


def crickets():
    # 밤 풀벌레: 귀뚜라미 네 마리가 저마다의 빠르기로 짧게 떨며 운다
    n = SR * 10
    out = np.zeros(n)
    for f, per, pulses, amp in [(4350, 0.625, 3, 1.0), (4720, 0.8, 4, 0.55), (3980, 1.0, 3, 0.4), (5150, 0.5, 2, 0.28)]:
        beat = per * SR
        shift = rng.uniform(0, beat)
        for i in range(int(round(n / beat))):
            if rng.uniform() < 0.07:
                continue
            for p in range(pulses):
                d = 0.026
                seg = np.sin(2 * np.pi * f * t_axis(d)) * np.sin(np.pi * np.arange(int(SR * d)) / (SR * d)) ** 1.5
                ring_add(out, int(shift + i * beat + p * 0.042 * SR), seg * amp * rng.uniform(0.85, 1.0))
    return out + ring_noise(n, 3000, 6500) * 0.012


def meadow():
    # 맑은 낮의 풀밭: 여치의 거친 떨림이 일었다 잦아든다
    n = SR * 11
    t = np.arange(n) / SR
    out = np.zeros(n)
    for lo, hi, rate, waves in [(5200, 7600, 38, [2, 5]), (4300, 6200, 27, [3, 4])]:
        rattle = np.maximum(np.sin(2 * np.pi * rate * t), 0) ** 3
        out += ring_noise(n, lo, hi) * rattle * np.maximum(ring_swell(n, waves) - 0.42, 0)
    return out + ring_noise(n, 1800, 5000) * 0.03


def high_wind():
    # 산마루 바람: 좁은 대역이 오르내리며 휘파람처럼 운다
    n = SR * 13
    out = ring_noise(n, 180, 650) * ring_swell(n, [2, 3, 5], 0.35)
    for f, waves, a in [(420, [1, 3], 0.6), (560, [2, 3], 0.5), (735, [1, 4], 0.36), (930, [3, 5], 0.2)]:
        out += ring_noise(n, f * 0.95, f * 1.05) * ring_swell(n, waves) ** 3 * a * 2.0
    return out


def room_hum():
    # 지하 시설: 전등과 변압기의 120Hz 웅웅거림, 환기구의 바람
    n = SR * 8
    t = np.arange(n) / SR
    out = sum(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) for f, a in [(120, 0.55), (240, 0.5), (360, 0.26), (480, 0.15), (720, 0.05)])
    return out * ring_swell(n, [1, 2], 0.85) + ring_noise(n, 160, 700) * 0.42


def ruin_air():
    # 버려진 건물 사이로 부는 바람: 골목에서 우는 낮은 바람과 멀리 떨리는 함석
    n = SR * 12
    out = ring_noise(n, 140, 520) * ring_swell(n, [2, 3, 5], 0.3)
    out += ring_noise(n, 265, 300) * ring_swell(n, [1, 4]) ** 2 * 0.7
    t = np.arange(n) / SR
    out += ring_noise(n, 900, 2400) * np.maximum(np.sin(2 * np.pi * 9 * t), 0) ** 2 * np.maximum(ring_swell(n, [3, 5]) - 0.6, 0) * 0.9
    return out


def lap():
    # 배 옆구리를 치는 잔물결
    n = SR * 9
    out = ring_noise(n, 150, 700) * 0.3 * ring_swell(n, [3, 5], 0.4)
    for i in range(13):
        d = rng.uniform(0.28, 0.6)
        body = fft_filter(noise(d), 220, 1500) * np.sin(np.pi * np.linspace(0, 1, int(SR * d))) ** 2
        at = int((i + rng.uniform(-0.3, 0.3)) * n / 13)
        ring_add(out, at, body * rng.uniform(1.5, 3.2))
        for k in range(3):
            f = rng.uniform(420, 950)
            b = np.sin(2 * np.pi * (f * t_axis(0.07) + 3200 * t_axis(0.07) ** 2)) * env_exp(0.07, 0.018, 0.005)
            ring_add(out, at + int(rng.uniform(0.05, d) * SR), b * rng.uniform(0.3, 0.8))
    return out


def drip(i):
    # 물방울이 고인 물에 떨어짐: 짧은 톡 소리 뒤에 올라가는 거품 소리. 메아리는 게임의 울림이 붙인다
    d = 0.3
    f = [980, 1320, 760, 1650][i]
    t = t_axis(d)
    plop = np.sin(2 * np.pi * (f * t + f * 1.6 * t * t)) * env_exp(d, 0.035, 0.002)
    tick = fft_filter(noise(d), 2500, 8000) * env_exp(d, 0.004) * 0.5
    late = np.roll(plop, int(SR * 0.055)) * 0.35
    late[:int(SR * 0.055)] = 0
    return plop + tick + late


def rock_settle(i):
    # 멀리서 바위가 내려앉음: 낮은 울림에 잔돌 구르는 소리
    d = 1.9
    out = fft_filter(noise(d), 60, 240) * env_ar(d, 0.12, 1.5) * 1.1
    for k in range(9 + 4 * i):
        at = int(SR * (0.15 + 1.3 * rng.uniform() ** 1.5))
        e = 0.06
        seg = fft_filter(noise(e), 500, 2600) * env_exp(e, 0.012) * rng.uniform(0.15, 0.6)
        out[at:at + len(seg)] += seg
    return out


def bird(i):
    # 새소리 네 가지: 휘파람 두 음, 빠른 떨림, 내려가는 지저귐, 맑은 세 음
    def note(f0, f1, d, amp=1.0, wob=0.0, hz=30):
        t = t_axis(d)
        f = f0 + (f1 - f0) * t / d + wob * np.sin(2 * np.pi * hz * t)
        ph = 2 * np.pi * np.cumsum(f) / SR
        return (np.sin(ph) + 0.12 * np.sin(2 * ph)) * np.sin(np.pi * t / d) ** 0.7 * amp
    gap = lambda s: np.zeros(int(SR * s))
    if i == 0:
        parts = [note(3900, 3700, 0.28), gap(0.07), note(3050, 3000, 0.42, 0.9)]
    elif i == 1:
        parts = sum([[note(4600 + 90 * k, 3700, 0.045, 0.6 + 0.04 * k), gap(0.022)] for k in range(11)], [])
    elif i == 2:
        parts = sum([[note(5200 - 330 * k, 4300 - 300 * k, 0.085, 1.0 - 0.09 * k), gap(0.045)] for k in range(6)], [])
    else:
        parts = [note(2700, 2950, 0.16), gap(0.05), note(3300, 3300, 0.2, 0.9, 60, 24), gap(0.05), note(2850, 2300, 0.26, 0.8)]
    return np.concatenate(parts)


def crow(i):
    # 까마귀: 거친 까악 두세 번
    parts = []
    for k in range(2 + i):
        d = 0.3
        t = t_axis(d)
        f = (560 - 40 * i) * (1 + 0.12 * np.sin(np.pi * t / d)) * (1 + 0.02 * noise(d))
        x = formant(saw(f, d) + 0.5 * noise(d), [(1250, 1.0), (2100, 0.7)], 420) * (1 + 0.5 * np.sin(2 * np.pi * 78 * t))
        parts += [x * np.sin(np.pi * t / d) ** 0.6, np.zeros(int(SR * 0.17))]
    return np.concatenate(parts)


def gull(i):
    # 갈매기: 높게 꺾였다 내려오는 울음이 이어진다
    parts = []
    for k in range(3 + i):
        d = 0.36 - 0.04 * k
        t = t_axis(d)
        f = 1150 + 520 * np.sin(np.pi * np.minimum(t / d * 1.5, 1.0)) - 90 * k
        ph = 2 * np.pi * np.cumsum(f) / SR
        x = np.sin(ph) + 0.55 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph) + 0.12 * noise(d)
        parts += [x * np.sin(np.pi * t / d) ** 0.5 * (1 - 0.14 * k), np.zeros(int(SR * 0.09))]
    return np.concatenate(parts)


def owl():
    # 부엉이: 낮게 우 — 우우
    def hoot(d, f):
        t = t_axis(d)
        ph = 2 * np.pi * np.cumsum(f * (1 + 0.03 * np.sin(np.pi * t / d))) / SR
        return (np.sin(ph) + 0.25 * np.sin(2 * ph) + 0.05 * fft_filter(noise(d), 200, 900)) * np.sin(np.pi * t / d) ** 0.8
    return np.concatenate([hoot(0.4, 395), np.zeros(int(SR * 0.28)), hoot(0.16, 400), np.zeros(int(SR * 0.09)), hoot(0.62, 385)])


def frog(i):
    # 개구리: 목주머니가 떨리는 개굴 소리
    parts = []
    for k in range(3 + 2 * i):
        d = 0.17
        t = t_axis(d)
        rate = 62 + 20 * i
        x = formant(saw(rate, d), [(620 + 160 * i, 1.0), (1500 + 200 * i, 0.6)], 260) * np.sin(np.pi * t / d) ** 0.6
        parts += [x, np.zeros(int(SR * 0.12))]
    return np.concatenate(parts)


def metal_creak(i):
    # 버려진 철골이 바람에 삐걱임
    d = 1.5 + 0.4 * i
    t = t_axis(d)
    f = 310 + 70 * i + 55 * np.sin(2 * np.pi * 0.9 * t) + 14 * np.sin(2 * np.pi * 6.3 * t)
    x = formant(saw(f, d), [(720, 1.0), (1430, 0.6), (2350, 0.3)], 170) * (0.35 + 0.65 * np.maximum(np.sin(2 * np.pi * (1.1 + 0.3 * i) * t), 0))
    return x * env_ar(d, 0.25, 0.6) + decaying_partials([523, 811, 1290], [0.5, 0.35, 0.2], d, [0.05, 0.04, 0.03])


def metal_bang():
    # 멀리서 함석판이 부딪힘
    d = 1.3
    out = decaying_partials([187, 296, 431, 640, 905, 1410], [0.5, 0.42, 0.3, 0.22, 0.14, 0.09], d, [0.7, 1.0, 0.8, 0.5, 0.35, 0.2])
    out += fft_filter(noise(d), 300, 3000) * env_exp(d, 0.03)
    again = np.roll(out, int(SR * 0.23)) * 0.4
    again[:int(SR * 0.23)] = 0
    return out + again


def thunder(i):
    # 천둥: 0 = 가까이(갈라지는 소리 뒤 우르릉), 1 = 멀리(낮게 구르는 소리만)
    d = 4.2 + 0.8 * i
    n = int(SR * d)
    t = t_axis(d)
    roll = np.zeros(n)
    for k in range(7):
        at = rng.uniform(0.0, 2.4)
        e = np.where(t > at, np.exp(-(t - at) / rng.uniform(0.4, 0.95)) * np.minimum((t - at) / 0.05, 1.0), 0.0)
        roll += fft_filter(noise(d), 45, rng.uniform(170, 420))[:n] * e * rng.uniform(0.5, 1.0)
    roll *= env_ar(d, 0.02 + 0.5 * i, 1.4)
    if i == 0:
        roll = roll / np.max(np.abs(roll)) + fft_filter(noise(d), 350, 4200) * env_exp(d, 0.11) * 0.8
    return roll


# 발밑: 땅마다 다른 발소리(풀, 모래·눈, 돌, 나무, 쇠)
def step_on(kind, i):
    d = 0.17
    w = 1.0 + 0.06 * i
    if kind == "grass":
        x = fft_filter(noise(d), 900 * w, 5200) * env_ar(d, 0.03, 0.12) * 0.9 + sine(62 * w, d) * env_exp(d, 0.022) * 0.35
    elif kind == "sand":
        x = fft_filter(noise(d), 350 * w, 1900) * env_ar(d, 0.045, 0.11) + sine(55 * w, d) * env_exp(d, 0.03) * 0.3
    elif kind == "snow":
        crunch = np.maximum(np.sin(2 * np.pi * (46 + 5 * i) * t_axis(d)), 0) ** 2
        x = fft_filter(noise(d), 700 * w, 3400) * (0.35 + crunch) * env_ar(d, 0.03, 0.1)
    elif kind == "stone":
        x = fft_filter(noise(d), 700 * w, 4600) * env_exp(d, 0.014) + sine(150 * w, d) * env_exp(d, 0.016) * 0.7
        for k in range(3):  # 잔돌
            at = int(SR * rng.uniform(0.02, 0.11))
            seg = fft_filter(noise(0.02), 1800, 6500) * env_exp(0.02, 0.004) * rng.uniform(0.15, 0.4)
            x[at:at + len(seg)] += seg
    elif kind == "wood":
        x = decaying_partials([118 * w, 203 * w, 342 * w], [0.05, 0.035, 0.02], d, [1.0, 0.7, 0.35]) + fft_filter(noise(d), 300, 1800) * env_exp(d, 0.012) * 0.6
    else:
        x = decaying_partials([233 * w, 417 * w, 689 * w, 1130 * w], [0.09, 0.07, 0.05, 0.03], d, [0.8, 0.7, 0.5, 0.25]) + fft_filter(noise(d), 500, 3600) * env_exp(d, 0.01) * 0.7
    x = x / np.sqrt(np.mean(x * x)) * 0.12  # 땅이 달라도 크기는 같게
    return np.clip(x, -0.95, 0.95)


STEP_KINDS = ["grass", "sand", "snow", "stone", "wood", "metal"]
V77_BEDS = {"cave_air": cave_air, "leaves": leaves, "crickets": crickets, "meadow": meadow, "high_wind": high_wind, "room_hum": room_hum, "ruin_air": ruin_air, "lap": lap}
V77_SOUNDS = {
    **{"drip_%d" % (i + 1): (lambda i=i: drip(i)) for i in range(4)},
    **{"rock_settle_%d" % (i + 1): (lambda i=i: rock_settle(i)) for i in range(2)},
    **{"bird_%d" % (i + 1): (lambda i=i: bird(i)) for i in range(4)},
    **{"crow_%d" % (i + 1): (lambda i=i: crow(i)) for i in range(2)},
    **{"gull_%d" % (i + 1): (lambda i=i: gull(i)) for i in range(2)},
    "owl": owl,
    **{"frog_%d" % (i + 1): (lambda i=i: frog(i)) for i in range(2)},
    **{"metal_creak_%d" % (i + 1): (lambda i=i: metal_creak(i)) for i in range(2)},
    "metal_bang": metal_bang,
    **{"thunder_%d" % (i + 1): (lambda i=i: thunder(i)) for i in range(2)},
}


def write_v100():
    for k, (name, fn) in enumerate(V100_LOOPS.items()):
        write(name, seeded(100000 + k, fn)(), peak=0.6, loop=True)
    for k, (name, fn) in enumerate(V100_SOUNDS.items()):
        write(name, seeded(100100 + k, fn)())


def write_v77():
    for k, (name, fn) in enumerate(V77_BEDS.items()):
        write_bed(name + "_loop", seeded(77000 + k, fn)())
    for k, (name, fn) in enumerate(V77_SOUNDS.items()):
        write(name, seeded(77100 + k, fn)())
    for k, kind in enumerate(STEP_KINDS):
        for i in range(3):
            x = seeded(77200 + k * 10 + i, lambda: step_on(kind, i))()
            write("step_%s_%d" % (kind, i + 1), x, peak=float(np.max(np.abs(x))))


def ship_horn():
    """큰 배의 기적: 아주 낮은 음들이 천천히 차올랐다 멀리 사그라진다."""
    d = 4.2
    t = t_axis(d)
    tone = np.zeros_like(t)
    for f, a in ((73.4, 1.0), (87.3, 0.8), (110.0, 0.45)):
        tone += a * np.tanh(saw(f, d) * 1.5)
    env = (1 - np.exp(-t * 7)) * np.where(t < 2.5, 1.0, np.exp(-(t - 2.5) * 2.6))
    body = normalize(fft_filter(tone, 55, 1300)) * env
    echo = np.zeros_like(t)
    for at, a in ((0.42, 0.3), (0.95, 0.17)):
        k = int(SR * at)
        echo[k:] += body[:-k] * a
    return (body + fft_filter(echo, 55, 600) + normalize(fft_filter(noise(d), 200, 1500)) * env * 0.04) * env_ar(d, 0.02, 0.4)


def ship_engine():
    """배 엔진(반복): 천천히 쿵쿵거리는 큰 디젤과 물을 미는 소리."""
    d = 2.4
    t = t_axis(d)
    out = np.zeros_like(t)
    for k, a in ((1, 0.7), (2, 1.0), (3, 0.5), (4, 0.45), (6, 0.25), (9, 0.12)):
        out += a * np.sin(2 * np.pi * 25 * k * t + k * 0.9) * (1.0 + 0.25 * np.sin(2 * np.pi * 5 * t + k))
    knock = (0.5 + 0.5 * np.sin(2 * np.pi * 10 * t)) ** 4
    clank = normalize(fft_filter(noise(d), 300, 1400)) * knock
    wash = normalize(fft_filter(noise(d), 90, 500))
    return make_loop(np.tanh(normalize(out) * 1.4) * 0.8 + clank * 0.22 + wash * 0.2)


V90_SOUNDS = {"ship_horn": ship_horn}
V90_LOOPS = {"ship_engine": ship_engine}


def main():
    if "--v77" in sys.argv:  # 장소 소리만 다시 만든다
        write_v77()
        return 0
    if "--v88" in sys.argv:
        for name, fn in V88_LOOPS.items():
            write(name, fn(), peak=0.6, loop=True)
        return 0
    if "--v100" in sys.argv:
        write_v100()
        return 0
    if "--v89" in sys.argv:
        for name, fn in V89_SOUNDS.items():
            write(name, fn())
        return 0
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
    for name, fn in V88_LOOPS.items():
        write(name, fn(), peak=0.6, loop=True)
    for name, fn in V89_SOUNDS.items():
        write(name, fn())
    for name, fn in V90_SOUNDS.items():
        write(name, fn())
    for name, fn in V90_LOOPS.items():
        write(name, fn(), peak=0.6, loop=True)
    write_v77()
    write_v100()
    total = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT) if f.endswith(".wav"))
    print("wrote %d sounds, %.1f KB" % (len(SOUNDS) + len(LOOPS) + len(WEAPON_SOUNDS) + len(WEAPON2_SOUNDS) + len(SPECIAL_SOUNDS), total / 1024))


if __name__ == "__main__":
    sys.exit(main())
