#!/usr/bin/env bash
# C++ 네이티브 모듈 빌드(리눅스에서 리눅스용 + 윈도우용 교차 컴파일).
# 필요: python3 scons, g++, g++-mingw-w64-x86-64-posix
set -euo pipefail
cd "$(dirname "$0")/../native"
git -C .. submodule update --init native/godot-cpp
scons -j"$(nproc)" platform=linux target=template_debug
scons -j"$(nproc)" platform=linux target=template_release
scons -j"$(nproc)" platform=windows target=template_release use_mingw=yes
