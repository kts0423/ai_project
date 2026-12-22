"""광맥에서 광석이 드러난 자리를 정하는 이어 붙는 잡음 그림을 만든다(개발용).
실행: python3 -I tools/art/make_ore_noise.py assets/textures/nature/ore_noise.png
"""
import sys

import numpy as np
from PIL import Image

N = 256
rng = np.random.default_rng(51)
freq = np.hypot(np.fft.fftfreq(N)[:, None], np.fft.fftfreq(N)[None, :]) * N
amp = np.where((freq >= 2) & (freq < 90), 1.0 / np.maximum(freq, 1.0) ** 1.7, 0.0)
field = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * amp).real
# 값이 0~1에 고르게 퍼지도록 순위로 바꾼다(드러나는 넓이를 숫자 하나로 정할 수 있게)
rank = field.ravel().argsort().argsort().reshape(N, N) / (N * N - 1)
Image.fromarray((rank * 255).astype(np.uint8), "L").save(sys.argv[1])
