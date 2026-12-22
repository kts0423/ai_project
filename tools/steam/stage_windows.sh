#!/usr/bin/env bash
# Steam 업로드용 폴더 준비(Steamworks SDK의 tools/ContentBuilder 구조에 맞춤).
# 사용: tools/steam/stage_windows.sh <AppID> <Windows DepotID> <버전> [ContentBuilder 경로]
#  - build/windows 의 내보낸 파일 + 안내문·라이선스를 content/windows 에 복사
#  - scripts/app_build.vdf, depot_build_windows.vdf 를 AppID·DepotID로 채워 만든다
# 업로드 자체(steamcmd +login ... +run_app_build ...)는 Steamworks 계정으로 사용자가 직접 실행한다.
set -euo pipefail
cd "$(dirname "$0")/../.."
APP_ID="${1:?AppID 필요}"
DEPOT_ID="${2:?Windows DepotID 필요}"
VERSION="${3:?버전 필요}"
CB="${4:-build/steam/ContentBuilder}"
[[ -f build/windows/ZSGame.exe ]] || { echo "build/windows/ZSGame.exe 없음: 먼저 tools/export.sh"; exit 1; }
[[ -d "${LICENSES_DIR:-}" ]] || { echo "LICENSES_DIR(엔진·godot-cpp·폰트 라이선스 폴더) 지정 필요"; exit 1; }
rm -rf "$CB/content/windows"
mkdir -p "$CB/content/windows" "$CB/scripts" "$CB/output"
cp build/windows/* "$CB/content/windows/"
cp tools/dist/README.txt tools/dist/run_mobile.bat tools/dist/run_compatibility.bat docs/THIRD_PARTY_NOTICES.md "$CB/content/windows/"
cp -r "$LICENSES_DIR" "$CB/content/windows/licenses"
# 모델 팩 원본 라이선스(CC0)도 함께: assets/models/quaternius_town/License.txt -> licenses/QUATERNIUS_TOWN_LICENSE.txt
for lic in assets/models/*/License.txt; do
  pack=$(basename "$(dirname "$lic")")
  cp "$lic" "$CB/content/windows/licenses/$(echo "$pack" | tr '[:lower:]' '[:upper:]')_LICENSE.txt"
done
sed -e "s/__APP_ID__/$APP_ID/" -e "s/__VERSION__/$VERSION/" -e "s/__DEPOT_ID_WINDOWS__/$DEPOT_ID/" tools/steam/app_build.vdf.template > "$CB/scripts/app_build.vdf"
sed -e "s/__DEPOT_ID_WINDOWS__/$DEPOT_ID/" tools/steam/depot_build_windows.vdf.template > "$CB/scripts/depot_build_windows.vdf"
echo "준비 완료: $CB/content/windows ($(ls "$CB/content/windows" | wc -l)개 항목), $CB/scripts/app_build.vdf"
echo "업로드: (ContentBuilder/builder 에서) steamcmd +login <계정> +run_app_build ../scripts/app_build.vdf +quit"
