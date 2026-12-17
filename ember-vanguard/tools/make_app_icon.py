"""앱 아이콘 (512px): 벡터 배경 + 벡터 수호기사 원화를 합성.
사용: python3 tools/make_app_icon.py tools/vector_src assets/app_icon.png"""
import sys, io, cairosvg
from PIL import Image

SRC, OUT = sys.argv[1], sys.argv[2]
bg = '''<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512"><defs>
<linearGradient id="b" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3a2a7a"/><stop offset="1" stop-color="#120c2c"/></linearGradient>
<radialGradient id="g" cx="0.5" cy="0.62" r="0.5"><stop offset="0" stop-color="#ffb040" stop-opacity="0.85"/><stop offset="1" stop-color="#ff5010" stop-opacity="0"/></radialGradient></defs>
<rect x="8" y="8" width="496" height="496" rx="110" fill="url(#b)" stroke="#ffcf6a" stroke-width="10"/>
<circle cx="256" cy="300" r="230" fill="url(#g)"/></svg>'''
icon = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=bg.encode()))).convert("RGBA")
hero = Image.open(io.BytesIO(cairosvg.svg2png(url=SRC + "/hero_guardian_0.svg", output_width=460))).convert("RGBA")
icon.alpha_composite(hero, (20, 30))
mask = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=b'<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512"><rect x="8" y="8" width="496" height="496" rx="110" fill="#fff"/></svg>'))).split()[3]
out = Image.new("RGBA", (512, 512)); out.paste(icon, (0, 0), mask)
out.save(OUT)
print("app icon", out.size)
