#!/usr/bin/env bash
# 자동 테스트 실행. 사용: tools/run_tests.sh [필터]
# 나눠 실행: SHARD=1/3 tools/run_tests.sh (동시에 돌릴 땐 XDG_DATA_HOME을 묶음마다 다르게)
set -euo pipefail
cd "$(dirname "$0")/.."
GODOT="${GODOT:-godot}"
"$GODOT" --headless --path . --import >/dev/null 2>&1 || true
args=(--)
[[ $# -gt 0 ]] && args+=("--filter=$1")
[[ -n "${SHARD:-}" ]] && args+=("--shard=$SHARD")
exec "$GODOT" --headless --fixed-fps 60 --path . res://tests/test_runner.tscn "${args[@]}"
