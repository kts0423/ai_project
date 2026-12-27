#!/usr/bin/env python3
"""미리 만든 에셋을 쓰는 자리로 옮긴다(개발용). 기능에 연결할 때 그 기능이 쓰는 것만 이름으로 고른다.
실행: python3 tools/take_prep.py sfx:plane_loop items:pack_small pieces:outer_wall_wood held:signal_smoke …   (이름 없이 부르면 남은 목록)
하는 일: 파일과 .import를 옮기고, .import의 경로를 고치고, 장부(asset_ledger.csv)의 효과음 개수를 다시 적는다.
쓰는 쪽(data/*.json 등)에 함께 적지 않으면 "쓰이지 않는 파일" 시험이 실패한다.
"""
import hashlib
import os
import re
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KINDS = {"sfx": ("assets/prep/sfx", "assets/sfx", ".wav"), "items": ("assets/prep/icons/items", "assets/icons/items", ".png"),
         "pieces": ("assets/prep/icons/pieces", "assets/icons/pieces", ".png"), "held": ("assets/prep/held", "assets/models/held", ".res"),
         "crew": ("assets/prep/icons/crew", "assets/icons/crew", ".png")}
LEDGER = "docs/licenses/asset_ledger.csv"


def main():
    os.chdir(ROOT)
    if len(sys.argv) < 2:
        for k, (src, _dst, ext) in KINDS.items():
            print(k + ":", " ".join(sorted(f[:-4] for f in os.listdir(src) if f.endswith(ext))) if os.path.isdir(src) else "")
        return
    jobs = []
    for a in sys.argv[1:]:
        kind, name = a.split(":")
        src, dst, ext = KINDS[kind]
        os.makedirs(dst, exist_ok=True)
        old, new = "%s/%s%s" % (src, name, ext), "%s/%s%s" % (dst, name, ext)
        if not os.path.exists(old) or os.path.exists(new):
            sys.exit("옮길 수 없음: %s → %s" % (old, new))
        jobs.append((old, new))
    for old, new in jobs:
        subprocess.check_call(["git", "mv", old, new])
        if os.path.exists(old + ".import"):
            subprocess.check_call(["git", "mv", old + ".import", new + ".import"])
            t = open(new + ".import", encoding="utf-8").read().replace("res://" + old, "res://" + new)
            t = re.sub(r"(imported/[^\"]*?)-[0-9a-f]{32}\.", lambda m: m.group(1) + "-" + hashlib.md5(("res://" + new).encode()).hexdigest() + ".", t)
            open(new + ".import", "w", encoding="utf-8").write(t)
        print(old, "→", new)
    n = sum(f.endswith(".wav") for f in os.listdir("assets/sfx"))
    s = open(LEDGER, encoding="utf-8", newline="").read()
    t = re.sub(r"Synthesized sound effects \(\d+ files\)", "Synthesized sound effects (%d files)" % n, s)
    if t != s:
        open(LEDGER, "w", encoding="utf-8", newline="").write(t)
        print("장부 효과음 %d개" % n)
    if any(new.startswith("assets/models/held") for _o, new in jobs):
        print("장부에 docs/licenses/prep_v*.csv의 held 줄을 옮겨 적을 것(파일 이름이 장부에 있어야 시험 통과)")


if __name__ == "__main__":
    main()
