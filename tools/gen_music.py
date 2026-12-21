#!/usr/bin/env python3
"""배경 음악 합성기(개발용). 곡을 음표 목록으로 직접 쓰고 수식으로 소리를 만든다
(외부 녹음·샘플·음원 없음 → 라이선스 문제 없음, 이 프로젝트의 창작물).
실행: python3 tools/gen_music.py [--wav-dir /tmp/music_wav]  →  assets/music/*.ogg (44100Hz 스테레오)
OGG 변환에 oggenc(vorbis-tools)가 필요하다(개발할 때만, 게임에는 들어가지 않음).
같은 시드로 항상 같은 소리가 나온다(oggenc 판이 같으면 같은 파일).

곡:
- menu_theme : 시작 메뉴. 가단조 66BPM, 펠트 피아노 + 패드, 끝과 처음이 이어지는 반복 곡.
- day_fields : 낮 탐험 1. 라 도리안 80BPM, 기타 아르페지오 + 플루트.
- day_road   : 낮 탐험 2. 사 믹솔리디안 72BPM, 하프 + 벨 선율.
- night_dark : 밤. 마 프리지안 52BPM, 낮은 드론 + 어두운 패드 + 먼 종소리, 중간에 심장 박동.
- raid_pulse : 습격. 다단조 112BPM, 베이스 반복음 + 북 + 현악, 반복 곡.
"""
import argparse
import os
import subprocess
import sys
import wave

import numpy as np

SR = 44100
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "assets", "music")
OGG_QUALITY = "4"
OGG_SERIAL = 20261221  # 고정 일련번호(없으면 oggenc가 매번 다른 번호를 넣어 파일이 달라짐)


def hz(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def t_axis(n):
    return np.arange(n) / SR


def adsr(n, a, r, curve=1.0):
    """선형 올림 a초, 끝 r초 내림(클릭 없게 0에서 시작해 0으로 끝남)."""
    e = np.ones(n)
    na = max(1, min(n, int(a * SR)))
    nr = max(1, min(n - na if n > na else 1, int(r * SR)))
    e[:na] = np.linspace(0.0, 1.0, na) ** curve
    e[n - nr:] *= np.linspace(1.0, 0.0, nr) ** curve
    return e


def lowpass(x, hi):
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return np.fft.irfft(spec / (1.0 + (f / hi) ** 4), len(x))


def bandpass(x, lo, hi):
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    g = 1.0 / (1.0 + (lo / np.maximum(f, 1e-3)) ** 4) / (1.0 + (f / hi) ** 4)
    return np.fft.irfft(spec * g, len(x))


def pan2(x, pan):
    th = (pan + 1.0) * np.pi / 4.0
    return np.vstack([x * np.cos(th), x * np.sin(th)])


# --- 악기 (모두 모노 배열을 돌려줌, 길이 = 음 길이 + 울림) ---

def felt_piano(f, dur, vel, rng):
    """FM으로 만든 부드러운 피아노: 망치 순간 밝고 곧 둥글어짐."""
    ring = min(4.5, 1.2 + 260.0 / f)
    n = int((dur + 0.6) * SR)
    t = t_axis(n)
    idx = 1.6 * np.exp(-t / 0.18) + 0.25
    body = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t))
    body += 0.35 * np.sin(2 * np.pi * 2.0 * f * t) * np.exp(-t / 0.5)
    body += 0.12 * np.sin(2 * np.pi * 3.0 * f * t + 0.3) * np.exp(-t / 0.25)
    body += 0.07 * np.sin(2 * np.pi * 4.0 * f * t + 0.7) * np.exp(-t / 0.16)
    body += 0.04 * np.sin(2 * np.pi * 5.02 * f * t + 1.1) * np.exp(-t / 0.11)
    amp = np.exp(-t / ring)
    # 건반을 놓으면 빨리 줄어듦(댐퍼)
    off = int(dur * SR)
    if off < n:
        amp[off:] *= np.exp(-np.arange(n - off) / (0.18 * SR))
    thump = lowpass(rng.standard_normal(n) * np.exp(-t / 0.012), 900.0) * 0.25
    return (body * amp + thump) * adsr(n, 0.004, 0.05) * vel


def pluck(f, dur, vel, rng, bright=1.0, pos=0.22, decay=1.6):
    """뜯는 현(기타·하프): 줄 뜯는 위치로 배음 세기, 높은 배음일수록 빨리 사라짐."""
    n = int((dur + 1.2) * SR)
    t = t_axis(n)
    out = np.zeros(n)
    tau1 = decay * min(1.5, 220.0 / f + 0.5)
    for k in range(1, 14):
        if k * f > 9000:
            break
        a = abs(np.sin(np.pi * k * pos)) / (k ** (1.6 - 0.4 * bright))
        tau = tau1 / (1.0 + 0.45 * (k - 1) / bright)
        out += a * np.sin(2 * np.pi * k * f * t * (1.0 + 0.0004 * k) + rng.uniform(0, 6.28)) * np.exp(-t / tau)
    off = int(dur * SR)
    if off < n:
        out[off:] *= np.exp(-np.arange(n - off) / (0.35 * SR))
    return out * adsr(n, 0.003, 0.08) * vel * 0.6


def bell(f, dur, vel, rng, ratio=3.5, ring=3.5):
    """종소리(비화성 FM)."""
    n = int((dur + ring) * SR)
    t = t_axis(n)
    idx = 2.2 * np.exp(-t / 0.9)
    x = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * ratio * t))
    x += 0.3 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t / (ring * 0.4))
    return x * np.exp(-t / ring) * adsr(n, 0.004, 0.3) * vel * 0.5


def flute(f, dur, vel, rng):
    """부드러운 관악(사인 + 약한 배음 + 숨소리, 늦게 들어오는 비브라토)."""
    n = int((dur + 0.25) * SR)
    t = t_axis(n)
    vib = 1.0 + 0.0045 * np.sin(2 * np.pi * 5.0 * t) * np.clip((t - 0.35) / 0.4, 0.0, 1.0)
    ph = 2 * np.pi * np.cumsum(f * vib) / SR
    x = np.sin(ph) + 0.18 * np.sin(2 * ph) + 0.06 * np.sin(3 * ph)
    breath = bandpass(rng.standard_normal(n), f * 0.9, f * 3.0) * 0.05
    return (x + breath) * adsr(n, 0.09, 0.22, 1.3) * vel * 0.45


def pad(freqs, dur, vel, rng, cutoff=1800.0, attack=1.8, release=2.5, detune=0.006, lfo=0.09):
    """부드러운 합성 패드(톱니파를 배음으로 쌓고 높은 배음을 깎음). 스테레오."""
    n = int((dur + release) * SR)
    t = t_axis(n)
    out = np.zeros((2, n))
    for f in freqs:
        for ch in range(2):
            for d in (-detune, 0.0, detune):
                fd = f * (1.0 + d + (0.0015 if ch else -0.0015))
                ph0 = rng.uniform(0, 6.28)
                for k in range(1, 12):
                    fk = fd * k
                    if fk > 8000:
                        break
                    a = (1.0 / k) / (1.0 + (fk / cutoff) ** 2)
                    if a < 0.004:
                        break
                    out[ch] += a * np.sin(2 * np.pi * fk * t + ph0 * k)
    move = 1.0 + 0.12 * np.sin(2 * np.pi * lfo * t + rng.uniform(0, 6.28))
    env = adsr(n, attack, release, 1.5) * move
    return out * env * vel * (0.18 / max(1, len(freqs)) ** 0.5)


def strings(freqs, dur, vel, rng, cutoff=2600.0, attack=1.2, release=1.4):
    """현악 합주(비브라토 있는 패드, 조금 밝음). 스테레오."""
    n = int((dur + release) * SR)
    t = t_axis(n)
    out = np.zeros((2, n))
    for f in freqs:
        for ch in range(2):
            for d in (-0.004, 0.0035):
                rate = rng.uniform(4.6, 5.6)
                vib = 1.0 + 0.0035 * np.sin(2 * np.pi * rate * t + rng.uniform(0, 6.28))
                ph = 2 * np.pi * np.cumsum(f * (1.0 + d) * vib) / SR
                for k in range(1, 10):
                    if f * k > 9000:
                        break
                    a = (1.0 / k) / (1.0 + (f * k / cutoff) ** 2)
                    if a < 0.004:
                        break
                    out[ch] += a * np.sin(k * ph)
    env = adsr(n, attack, release, 1.6)
    return out * env * vel * (0.16 / max(1, len(freqs)) ** 0.5)


def drone(f, dur, vel, rng):
    """낮은 지속음 + 천천히 움직이는 바람 같은 잡음 띠. 스테레오."""
    n = int(dur * SR)
    t = t_axis(n)
    swell = 0.75 + 0.25 * np.sin(2 * np.pi * 0.05 * t - 1.2)
    base = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * 2 * f * t + 0.5) + 0.15 * np.sin(2 * np.pi * 3.01 * f * t)
    out = np.zeros((2, n))
    for ch in range(2):
        air = bandpass(rng.standard_normal(n), f * 3.0, f * 9.0) * 0.18
        out[ch] = (base * 0.7 + air) * swell
    return out * adsr(n, 4.0, 4.0, 1.5) * vel * 0.3


def bass_pluck(f, dur, vel, rng):
    """습격 베이스: 필터가 빨리 닫히는 톱니파."""
    n = int((dur + 0.15) * SR)
    t = t_axis(n)
    out = np.zeros(n)
    for k in range(1, 18):
        if k * f > 6000:
            break
        out += (1.0 / k) * np.sin(2 * np.pi * k * f * t) * np.exp(-t * (k - 1) * 9.0)
    out += 0.5 * np.sin(2 * np.pi * f * t)
    return out * adsr(n, 0.003, 0.06) * np.exp(-t / 0.5) * vel * 0.5


def kick(vel, rng):
    n = int(0.5 * SR)
    t = t_axis(n)
    fr = 52.0 + 80.0 * np.exp(-t / 0.035)
    ph = 2 * np.pi * np.cumsum(fr) / SR
    x = np.sin(ph) * np.exp(-t / 0.22)
    x += lowpass(rng.standard_normal(n) * np.exp(-t / 0.004), 3000.0) * 0.3
    return x * adsr(n, 0.001, 0.05) * vel


def tom(f, vel, rng, tau=0.35):
    n = int(0.9 * SR)
    t = t_axis(n)
    fr = f * (1.0 + 0.6 * np.exp(-t / 0.05))
    ph = 2 * np.pi * np.cumsum(fr) / SR
    x = np.sin(ph) * np.exp(-t / tau)
    x += lowpass(rng.standard_normal(n) * np.exp(-t / 0.05), 500.0) * 0.5
    return x * adsr(n, 0.001, 0.1) * vel


def snare(vel, rng):
    n = int(0.35 * SR)
    t = t_axis(n)
    x = bandpass(rng.standard_normal(n), 900.0, 5500.0) * np.exp(-t / 0.07)
    x += 0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.04)
    return x * adsr(n, 0.001, 0.05) * vel * 0.8


def shaker(vel, rng):
    n = int(0.12 * SR)
    t = t_axis(n)
    x = bandpass(rng.standard_normal(n), 6000.0, 12000.0) * np.exp(-t / 0.025)
    return x * adsr(n, 0.004, 0.03) * vel * 0.5


# --- 곡 버퍼 ---

class Song:
    def __init__(self, name, bpm, bars, seed, loop=False, tail=6.0, beats=4, reverb=3.0, wet=0.3):
        self.name = name
        self.spb = 60.0 / bpm
        self.beats = beats
        self.loop = loop
        self.length = int(round(bars * beats * self.spb * SR))
        self.n = self.length if loop else self.length + int(tail * SR)
        self.dry = np.zeros((2, self.n))
        self.send = np.zeros((2, self.n))
        self.rng = np.random.default_rng(seed)
        self.reverb = reverb
        self.wet = wet

    def at(self, bar, beat=0.0):
        """마디(0부터)·박 → 초."""
        return (bar * self.beats + beat) * self.spb

    def add(self, start, sig, pan=0.0, send=0.3, gain=1.0, jitter=0.006):
        if sig.ndim == 1:
            sig = pan2(sig, pan)
        sig = sig * gain
        if jitter > 0 and start > 0:
            start = max(0.0, start + self.rng.normal(0.0, jitter))
        s = int(round(start * SR))
        self._mix(self.dry, s, sig)
        if send > 0:
            self._mix(self.send, s, sig * send)

    def _mix(self, buf, s, sig):
        m = sig.shape[1]
        if self.loop:
            # 반복 곡: 곡 끝을 넘는 울림은 처음으로 감아 넣는다(이음매 없음)
            pos = s % self.length
            i = 0
            while i < m:
                k = min(m - i, self.length - pos)
                buf[:, pos:pos + k] += sig[:, i:i + k]
                i += k
                pos = 0
        else:
            e = min(self.n, s + m)
            if e > s:
                buf[:, s:e] += sig[:, : e - s]

    def vel(self, v, spread=0.08):
        return v * (1.0 + self.rng.uniform(-spread, spread))

    def render(self):
        ir = reverb_ir(self.reverb, self.rng)
        if self.loop:
            # 원형 합성곱: 끝의 잔향이 처음으로 이어짐
            L = self.length
            wet = np.zeros((2, L))
            for ch in range(2):
                irp = np.zeros(L)
                irp[: len(ir[ch])] = ir[ch][:L]
                wet[ch] = np.fft.irfft(np.fft.rfft(self.send[ch]) * np.fft.rfft(irp), L)
        else:
            nfft = 1 << int(np.ceil(np.log2(self.n + ir.shape[1])))
            wet = np.zeros((2, self.n))
            for ch in range(2):
                full = np.fft.irfft(np.fft.rfft(self.send[ch], nfft) * np.fft.rfft(ir[ch], nfft), nfft)
                wet[ch] = full[: self.n]
        mix = self.dry + wet * self.wet * 3.0
        if not self.loop:
            # 마지막 울림을 부드럽게 끝냄
            fade = int(2.5 * SR)
            mix[:, -fade:] *= np.linspace(1.0, 0.0, fade) ** 2
        return mix


def reverb_ir(seconds, rng):
    """잔향 응답: 낮은 소리는 오래, 높은 소리는 빨리 사라지는 잡음(좌우 따로)."""
    n = int(seconds * SR)
    t = t_axis(n)
    pre = int(0.022 * SR)
    ir = np.zeros((2, n + pre))
    for ch in range(2):
        nz = rng.standard_normal(n)
        lo = lowpass(nz, 1500.0) * np.exp(-t / (seconds / 6.9))
        hi = (nz - lowpass(nz, 1500.0)) * np.exp(-t / (seconds / 13.0))
        x = (lo + 0.6 * hi) * adsr(n, 0.01, 0.05)
        ir[ch, pre:] = x / np.sqrt(np.sum(x ** 2))
    return ir


# --- 곡 ---

def menu_theme():
    s = Song("menu_theme", 66, 16, 26121, loop=True, reverb=3.4, wet=0.34)
    chords = [
        ([45], [57, 60, 64, 71]),   # Am(add9)
        ([41], [57, 60, 64]),       # Fmaj7
        ([48], [55, 60, 64]),       # C
        ([47], [55, 59, 62]),       # G/B
        ([45], [57, 60, 64]),       # Am
        ([41], [57, 60, 64]),       # Fmaj7
        ([38], [57, 60, 65]),       # Dm7
        ([40], [57, 59, 64]),       # Esus4 → E
    ]
    for bar in range(16):
        bass, tones = chords[bar % 8]
        if bar % 8 == 7:
            s.add(s.at(bar), pad([hz(x) for x in tones], s.spb * 2, 0.9, s.rng, cutoff=2300), send=0.5)
            s.add(s.at(bar, 2), pad([hz(x) for x in [56, 59, 64]], s.spb * 2, 0.9, s.rng, cutoff=2300), send=0.5)
        else:
            s.add(s.at(bar), pad([hz(x) for x in tones], s.spb * 4, 0.9, s.rng, cutoff=2300), send=0.5)
        s.add(s.at(bar), felt_piano(hz(bass[0]), s.spb * 3.5, s.vel(0.36), s.rng), pan=-0.1, send=0.35)
        # 낮은 피아노 분산 화음(4분음표)
        arp = sorted(set([bass[0] + 12] + tones))[:4]
        if bar % 8 == 7:
            arp = [52, 57, 59, 56]
        for i, m in enumerate(arp):
            s.add(s.at(bar, i), felt_piano(hz(m), s.spb * 0.95, s.vel(0.28 if i else 0.32), s.rng), pan=0.15, send=0.4)
    melody = [  # (마디, 박, 길이(박), 음)
        (8, 0, 1.5, 76), (8, 1.5, 0.5, 74), (8, 2, 1, 72), (8, 3, 1, 71),
        (9, 0, 2, 69), (9, 2, 1, 72), (9, 3, 1, 76),
        (10, 0, 1.5, 79), (10, 1.5, 0.5, 77), (10, 2, 2, 76),
        (11, 0, 2, 74), (11, 2, 1, 71), (11, 3, 1, 74),
        (12, 0, 1.5, 72), (12, 1.5, 0.5, 71), (12, 2, 2, 69),
        (13, 0, 1, 69), (13, 1, 1, 72), (13, 2, 2, 77),
        (14, 0, 1.5, 76), (14, 1.5, 0.5, 74), (14, 2, 1, 72), (14, 3, 1, 69),
        (15, 0, 2, 71), (15, 2, 2, 68),
    ]
    for bar, beat, ln, m in melody:
        s.add(s.at(bar, beat), felt_piano(hz(m), s.spb * ln, s.vel(0.62), s.rng), pan=0.05, send=0.45)
    # 처음 8마디의 짧은 대답 음형(높은 피아노, 조용히)
    for bar, beat, m in [(1, 2, 76), (1, 3, 72), (3, 2, 74), (3, 3, 71), (5, 2, 76), (5, 3, 77), (6, 0, 76)]:
        s.add(s.at(bar, beat), felt_piano(hz(m), s.spb * 1.0, s.vel(0.26), s.rng), pan=0.3, send=0.6)
    return s


def calm_song(name, bpm, seed, chords, melody, answers, lead, arp_inst, pattern, bars=24):
    s = Song(name, bpm, bars, seed, loop=False, tail=6.0, reverb=3.0, wet=0.3)
    for bar in range(bars):
        tones = chords[bar % len(chords)]
        fade = 1.0 if bar < bars - 2 else (0.7 if bar == bars - 2 else 0.45)
        if bar >= 4:
            s.add(s.at(bar), pad([hz(x) for x in tones[1:4]], s.spb * 4, 0.7 * fade, s.rng, cutoff=2200, attack=2.2), send=0.45)
        # 아르페지오(8분음표). 마지막 마디는 첫 음만 길게
        if bar == bars - 1:
            s.add(s.at(bar), arp_inst(hz(tones[0]), s.spb * 4, 0.6, s.rng), pan=-0.2, send=0.35)
            continue
        for i, k in enumerate(pattern):
            v = (0.62 if i == 0 else 0.42) * fade
            if bar < 2:
                v *= 0.75 + 0.125 * bar
            s.add(s.at(bar, i * 0.5), arp_inst(hz(tones[k]), s.spb * 0.9, s.vel(v), s.rng), pan=-0.25 + 0.07 * k, send=0.3)
    for bar, beat, ln, m in melody:
        s.add(s.at(bar, beat), lead(hz(m), s.spb * ln, s.vel(0.55), s.rng), pan=0.2, send=0.4)
    for bar, beat, m in answers:
        s.add(s.at(bar, beat), bell(hz(m), s.spb * 2, s.vel(0.22), s.rng, ratio=2.0, ring=2.5), pan=0.4, send=0.6)
    return s


def day_fields():
    chords = [
        [50, 57, 60, 64, 65],  # Dm9
        [50, 55, 59, 62, 67],  # G/D
        [53, 57, 60, 64, 69],  # Fmaj7
        [52, 55, 60, 64, 67],  # C/E
        [50, 57, 60, 64, 65],  # Dm9
        [50, 55, 59, 62, 67],  # G/D
        [45, 52, 55, 60, 64],  # Am7
        [48, 55, 60, 64, 67],  # C
    ]
    melody = [
        (8, 0, 1.5, 69), (8, 1.5, 0.5, 67), (8, 2, 1, 65), (8, 3, 1, 64),
        (9, 0, 1, 62), (9, 1, 1, 64), (9, 2, 1, 67), (9, 3, 1, 71),
        (10, 0, 3, 69), (10, 3, 1, 67),
        (11, 0, 2, 64),
        (12, 0, 1, 65), (12, 1, 1, 67), (12, 2, 1, 69), (12, 3, 1, 72),
        (13, 0, 2, 71), (13, 2, 1, 69), (13, 3, 1, 67),
        (14, 0, 2, 69), (14, 2, 1, 64), (14, 3, 1, 67),
        (15, 0, 3, 64),
    ]
    answers = [(17, 2, 74), (19, 2, 72), (21, 0, 69), (22, 2, 74)]
    pick = lambda f, d, v, r: pluck(f, d, v, r, bright=1.0, pos=0.2, decay=1.4)
    return calm_song("day_fields", 80, 31337, chords, melody, answers, flute, pick, [0, 2, 3, 4, 1, 3, 2, 3])


def day_road():
    chords = [
        [43, 55, 59, 62, 67],  # G
        [41, 53, 57, 60, 65],  # F/G 느낌(믹솔리디안 bVII)
        [48, 55, 60, 64, 67],  # C
        [43, 55, 59, 62, 69],  # G(add9)
        [40, 52, 55, 59, 64],  # Em7
        [48, 55, 60, 64, 69],  # C(add6)
        [41, 53, 57, 60, 65],  # F
        [50, 57, 62, 66, 69],  # D
    ]
    melody = [
        (8, 0, 2, 71), (8, 2, 1, 74), (8, 3, 1, 72),
        (9, 0, 3, 69),
        (10, 0, 1, 67), (10, 1, 1, 69), (10, 2, 2, 72),
        (11, 0, 3, 71),
        (12, 0, 1.5, 71), (12, 1.5, 0.5, 69), (12, 2, 2, 67),
        (13, 0, 2, 64), (13, 2, 2, 67),
        (14, 0, 2, 69), (14, 2, 1, 65), (14, 3, 1, 69),
        (15, 0, 3, 66),
    ]
    answers = [(18, 0, 79), (20, 2, 76), (22, 0, 74)]
    harp = lambda f, d, v, r: pluck(f, d, v, r, bright=1.5, pos=0.12, decay=2.0)
    lead = lambda f, d, v, r: bell(f, d, v * 1.4, r, ratio=1.0, ring=1.8)
    return calm_song("day_road", 72, 4242, chords, melody, answers, lead, harp, [0, 3, 2, 4, 1, 4, 2, 3])


def night_dark():
    s = Song("night_dark", 52, 16, 666013, loop=False, tail=7.0, reverb=4.8, wet=0.38)
    cyc = [
        [40, 47, 54, 55],  # Em(add9)
        [36, 43, 52, 54],  # Cmaj7(#11) 일부
        [40, 47, 52, 55],  # Em
        [41, 48, 52, 57],  # F(바II, 프리지안)
    ]
    s.add(0.0, drone(hz(40), s.length / SR + 3.0, 0.8, s.rng), send=0.2)
    for bar in range(16):
        tones = cyc[bar % 4]
        v = 0.85 if 4 <= bar < 14 else 0.6
        s.add(s.at(bar), pad([hz(x) for x in tones], s.spb * 4, v, s.rng, cutoff=1100, attack=3.0, release=3.5, lfo=0.06), send=0.55)
    for bar, beat, m in [(1, 2, 83), (3, 1, 79), (5, 0, 78), (6, 3, 76), (9, 2, 83), (11, 0, 77), (13, 1, 79), (14, 3, 76)]:
        s.add(s.at(bar, beat), bell(hz(m), s.spb * 2, s.vel(0.3), s.rng, ratio=3.5, ring=4.0), pan=s.rng.uniform(-0.6, 0.6), send=0.8, gain=0.8)
    # 중간(9~12마디)에 낮은 심장 박동
    for bar in range(8, 12):
        for beat in (0.0, 2.0):
            g = 0.35 + 0.08 * (bar - 8)
            s.add(s.at(bar, beat), tom(hz(40), g, s.rng, tau=0.3), send=0.25)
            s.add(s.at(bar, beat + 0.42), tom(hz(40), g * 0.7, s.rng, tau=0.25), send=0.25)
    # 낮은 첼로 같은 선율(조금)
    for bar, beat, ln, m in [(4, 0, 3, 52), (5, 0, 3, 50), (6, 0, 4, 48), (7, 0, 4, 47), (12, 0, 3, 52), (13, 0, 2, 53), (13, 2, 2, 52), (14, 0, 6, 47)]:
        s.add(s.at(bar, beat), strings([hz(m)], s.spb * ln, s.vel(0.75), s.rng, cutoff=1200, attack=1.6, release=2.0), pan=-0.3, send=0.5)
    return s


def raid_pulse():
    s = Song("raid_pulse", 112, 16, 9113, loop=True, reverb=2.2, wet=0.24)
    roots = [36, 44, 41, 43]  # C2, Ab2, F2, G2
    upper = [[60, 63, 67], [60, 63, 68], [60, 65, 68], [59, 62, 67]]
    pattern = [0, 0, 12, 0, 0, 12, 7, 10]
    for bar in range(16):
        r = roots[bar % 4]
        for i, k in enumerate(pattern):
            v = 0.8 if i in (0, 4) else 0.58
            note = r + k
            if bar % 4 == 3 and i >= 6:
                note = r + (11 if i == 6 else 12)  # G 마디 끝: 이끎음
            s.add(s.at(bar, i * 0.5), bass_pluck(hz(note), s.spb * 0.45, s.vel(v), s.rng), pan=0.0, send=0.12)
        # 북: 1·3박 킥, 2·4박 스네어, 4박 뒤 낮은 북
        s.add(s.at(bar, 0), kick(s.vel(0.7), s.rng), send=0.1, jitter=0.0)
        s.add(s.at(bar, 2), kick(s.vel(0.6), s.rng), send=0.1, jitter=0.0)
        if bar % 2 == 1:
            s.add(s.at(bar, 2.5), kick(s.vel(0.42), s.rng), send=0.1, jitter=0.0)
        s.add(s.at(bar, 1), snare(s.vel(0.8), s.rng), pan=0.1, send=0.3, jitter=0.0)
        s.add(s.at(bar, 3), snare(s.vel(0.9), s.rng), pan=0.1, send=0.3, jitter=0.0)
        s.add(s.at(bar, 3.5), tom(hz(50), s.vel(0.5), s.rng), pan=-0.3, send=0.3, jitter=0.0)
        if bar >= 4:
            for i in range(8):
                s.add(s.at(bar, i * 0.5 + 0.25), shaker(s.vel(0.9), s.rng), pan=0.45, send=0.1, jitter=0.0)
        if bar % 8 == 7:  # 채우기
            for i, f in enumerate([55, 50, 45, 41]):
                s.add(s.at(bar, 3 + i * 0.25), tom(hz(f), 0.6 + 0.08 * i, s.rng), pan=-0.4 + 0.25 * i, send=0.3, jitter=0.0)
        # 현악: 5마디부터, 4마디마다 커짐
        if bar >= 4:
            grow = 0.55 + 0.15 * (bar % 4)
            s.add(s.at(bar), strings([hz(x) for x in upper[bar % 4]], s.spb * 4, grow, s.rng, attack=0.5, release=0.8), send=0.4)
        # 9마디부터 높은 반복음
        if bar >= 8:
            top = upper[bar % 4][2] + 12
            for i in range(8):
                m = top if i % 2 == 0 else upper[bar % 4][0] + 12
                s.add(s.at(bar, i * 0.5), pluck(hz(m), s.spb * 0.4, s.vel(0.42), s.rng, bright=1.4, decay=0.6), pan=0.35, send=0.35)
    # 처음 박의 강한 타격(반복할 때마다 마디 첫 박을 표시)
    s.add(s.at(0), tom(hz(43), 0.8, s.rng, tau=0.6), send=0.4, jitter=0.0)
    s.add(s.at(8), tom(hz(43), 0.8, s.rng, tau=0.6), send=0.4, jitter=0.0)
    return s


SONGS = [menu_theme, day_fields, day_road, night_dark, raid_pulse]


def finish(mix, target_rms_db=-19.0, peak_db=-1.0):
    """곡마다 비슷한 크기로: RMS를 맞추고, 넘치는 꼭대기는 부드럽게 눌러 peak_db 아래로."""
    rms = np.sqrt(np.mean(mix ** 2))
    g = 10 ** (target_rms_db / 20.0) / max(rms, 1e-9)
    y = mix * g
    lim = 10 ** (peak_db / 20.0)
    knee = lim * 0.7
    a = np.abs(y)
    over = a > knee
    y[over] = np.sign(y[over]) * (knee + (lim - knee) * np.tanh((a[over] - knee) / (lim - knee)))
    return y


def write_wav(path, stereo):
    data = (np.clip(stereo.T, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def check_ogg(ogg, y, loop):
    """OGG를 다시 풀어 길이가 표본 단위로 같은지, 반복 곡 이음매가 매끄러운지 확인(oggdec 필요)."""
    dec = ogg + ".check.wav"
    subprocess.run(["oggdec", "-Q", "-o", dec, ogg], check=True)
    try:
        with wave.open(dec) as w:
            n = w.getnframes()
            b = np.frombuffer(w.readframes(n), "<i2").reshape(-1, 2).T / 32768.0
    finally:
        os.remove(dec)
    if n != y.shape[1]:
        raise SystemExit("%s: 길이 다름 %d != %d" % (ogg, n, y.shape[1]))
    if loop:
        step99 = np.percentile(np.abs(np.diff(b, axis=1)), 99.9)
        seam = np.abs(b[:, 0] - b[:, -1]).max()
        if seam > step99:
            raise SystemExit("%s: 반복 이음매가 튐 %.4f > %.4f" % (ogg, seam, step99))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", default="/tmp/music_wav")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(args.wav_dir, exist_ok=True)
    for fn in SONGS:
        if args.only and fn.__name__ != args.only:
            continue
        s = fn()
        y = finish(s.render())
        wav = os.path.join(args.wav_dir, s.name + ".wav")
        write_wav(wav, y)
        ogg = os.path.join(OUT, s.name + ".ogg")
        subprocess.run(["oggenc", "-Q", "-q", OGG_QUALITY, "-s", str(OGG_SERIAL), "--discard-comments", "-o", ogg, wav], check=True)
        check_ogg(ogg, y, s.loop)
        peak = 20 * np.log10(np.max(np.abs(y)) + 1e-12)
        rms = 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)
        print("%-11s %6.2fs loop=%s peak=%.1fdB rms=%.1fdB ogg=%dKB" % (s.name, y.shape[1] / SR, s.loop, peak, rms, os.path.getsize(ogg) // 1024))


if __name__ == "__main__":
    sys.exit(main())
