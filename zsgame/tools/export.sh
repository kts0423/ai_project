#!/usr/bin/env bash
# 내보내기. 필요: Godot 4.7.2 export templates 설치.
set -euo pipefail
cd "$(dirname "$0")/.."
GODOT="${GODOT:-godot}"
mkdir -p build/windows build/linux
touch build/.gdignore
"$GODOT" --headless --path . --import >/dev/null 2>&1 || true
"$GODOT" --headless --path . --export-release "Windows Desktop" build/windows/ZSGame.exe
"$GODOT" --headless --path . --export-release "Linux" build/linux/ZSGame.x86_64
