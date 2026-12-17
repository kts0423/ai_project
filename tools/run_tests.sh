#!/usr/bin/env bash
# 자동 테스트 실행. 사용: tools/run_tests.sh [필터]
set -euo pipefail
cd "$(dirname "$0")/.."
GODOT="${GODOT:-godot}"
"$GODOT" --headless --path . --import >/dev/null 2>&1 || true
args=()
[[ $# -gt 0 ]] && args=(-- "--filter=$1")
exec "$GODOT" --headless --fixed-fps 60 --path . res://tests/test_runner.tscn "${args[@]}"
