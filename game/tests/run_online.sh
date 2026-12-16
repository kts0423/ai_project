#!/usr/bin/env bash
# 온라인 랭킹 점검: 로컬 Firebase Emulator(인증 + Firestore, 실제 보안 규칙 적용)를 띄우고 online_test 를 돌립니다.
# 필요: Java 11+, Node.js, firebase-tools (npm i -g firebase-tools)
# 사용: GODOT=/경로/godot tests/run_online.sh   (game 폴더에서 실행)
set -u
GODOT="${GODOT:-godot}"
FIREBASE="${FIREBASE:-firebase}"
cd "$(dirname "$0")/.."
GAME_DIR="$PWD"
"$GODOT" --headless --path . --import >/dev/null 2>&1 || true
cd backend/firebase
"$FIREBASE" emulators:exec --project demo-mallang --only auth,firestore \
  "\"$GODOT\" --headless --path \"$GAME_DIR\" res://tests/online_test.tscn" 2>&1 | tee /tmp/online_test.log | grep -E "^(ok|FAIL|RESULT)"
grep -q "^RESULT OK" /tmp/online_test.log
