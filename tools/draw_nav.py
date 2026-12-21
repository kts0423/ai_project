"""capture_nav.tscn이 내보낸 JSON을 위에서 본 그림으로 그린다(개발용).
사용: python3 tools/draw_nav.py nav.json nav.png
회색 = 좀비가 걸을 수 있는 곳, 갈색 = 토대(걸을 수 있음), 검정 = 벽·문틀, 주황 = 가시 울타리,
초록 선 = 도착하는 길, 빨간 선 = 막혀서 가장 가까운 곳까지 가는 길(그 뒤 부숨)."""
import json
import sys

from PIL import Image, ImageDraw

SCALE = 22  # px / m
HALF = 15.0  # 그림 반폭(m)


def main(src, dst):
    d = json.load(open(src, encoding="utf-8"))
    cx, cz = d["center"][0] + 4.0, d["center"][1] - 1.0
    size = int(HALF * 2 * SCALE)
    img = Image.new("RGB", (size, size), (238, 236, 226))
    dr = ImageDraw.Draw(img)

    def px(x, z):
        return ((x - cx + HALF) * SCALE, (z - cz + HALF) * SCALE)

    for poly in d["polys"]:
        pts = [px(p[0], p[1]) for p in poly]
        if len(pts) >= 3:
            dr.polygon(pts, fill=(176, 186, 196), outline=(140, 150, 160))
    for b in d["boxes"]:
        pts = [px(p[0], p[1]) for p in b["pts"]]
        if b["walkable"]:
            dr.polygon(pts, outline=(150, 105, 60))
    for b in d["boxes"]:
        pts = [px(p[0], p[1]) for p in b["pts"]]
        if not b["walkable"]:
            dr.polygon(pts, fill=(214, 120, 40) if b["type"] == "spikes" else (30, 30, 30))
    for p in d["paths"]:
        pts = [px(q[0], q[1]) for q in p["pts"]]
        col = (40, 150, 60) if p["reached"] else (200, 40, 40)
        if len(pts) > 1:
            dr.line(pts, fill=col, width=3)
            r = 4
            x, y = pts[0]
            dr.ellipse((x - r, y - r, x + r, y + r), fill=col)
        tx, ty = px(*p["to"])
        dr.line((tx - 6, ty - 6, tx + 6, ty + 6), fill=col, width=2)
        dr.line((tx - 6, ty + 6, tx + 6, ty - 6), fill=col, width=2)
    # 1m 눈금 막대
    dr.line((10, size - 12, 10 + 5 * SCALE, size - 12), fill=(0, 0, 0), width=3)
    dr.text((14, size - 30), "5 m", fill=(0, 0, 0))
    img.save(dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
