"""벡터 원본(SVG)을 고해상도 PNG로 래스터화한다 (화면 표시 크기의 2배 해상도).
사용: python3 tools/rasterize_vector.py tools/vector_src assets/art [--all]

3D 전투로 바뀐 뒤 게임이 쓰는 PNG만 만든다: 초상화(hero_<k>_0/1)·아이콘·일부 이펙트.
몹·보스·배경·리그 파츠·나머지 이펙트 SVG는 이전 2D 전투용 원본이라 --all 일 때만 변환한다."""
import os, sys, cairosvg

SRC, DST = sys.argv[1], sys.argv[2]
ALL = "--all" in sys.argv[3:]
FX_USED = {"fx_crit", "fx_curse", "fx_explosion", "fx_heal", "fx_hit", "fx_magic_circle", "fx_slash", "fx_star4"}


def used(name):
    if name.startswith("icon_"):
        return True
    if name.startswith("hero_"):
        return name.endswith("_0") or name.endswith("_1")
    return name in FX_USED

# 이름 접두사별 출력 폭(px). 게임에서는 0.5배(=Art.VEC)로 표시 → 선명한 축소 + 밉맵.
WIDTH = {"hero_": 240, "mon_": 220, "boss_stage": 400, "boss_raid": 480, "icon_": 128,
         "bg_": 720, "fx_": None}

def width_for(name):
    if name.startswith("hero_") and name.endswith("_w"):
        return 349   # 무기 320 캔버스 → 몸통과 같은 배율(240/220)
    for k, v in WIDTH.items():
        if name.startswith(k):
            return v
    return None

n = 0
for f in sorted(os.listdir(SRC)):
    if not f.endswith(".svg"):
        continue
    base = f[:-4]
    if not (ALL or used(base)):
        continue
    out = os.path.join(DST, base + ".png")
    w = width_for(base)
    kw = {"output_width": w} if w else {"scale": 2.0}
    cairosvg.svg2png(url=os.path.join(SRC, f), write_to=out, **kw)
    n += 1
print("rasterized", n)
