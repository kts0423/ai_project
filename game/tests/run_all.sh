#!/usr/bin/env bash
# 헤드리스 자동 점검을 전부 돌립니다. 하나라도 "RESULT OK"가 안 나오면 실패(종료 코드 1).
# 사용: GODOT=/경로/godot tests/run_all.sh   (game 폴더에서 실행)
set -u
GODOT="${GODOT:-godot}"
cd "$(dirname "$0")/.."
"$GODOT" --headless --path . --import >/dev/null 2>&1 || true
fail=0
for t in data_test smoke_test meta_test mobile_test tutorial_test sound_test content_test endless_test stress_test; do
  out="$(timeout 600 "$GODOT" --headless --path . "res://tests/$t.tscn" 2>&1)"
  if echo "$out" | grep -q "^RESULT OK" && ! echo "$out" | grep -q "SCRIPT ERROR"; then
    echo "PASS $t"
  else
    echo "FAIL $t"
    echo "$out" | grep -E "FAIL|SCRIPT ERROR|RESULT|at: " | head -20
    fail=1
  fi
done
exit $fail
