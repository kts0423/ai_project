# ZSGame — 오픈월드 좀비 생존 샌드박스

1인칭 3D 오픈월드에서 파밍·제작·건축·자동화로 기지를 키우고, 밤과 습격을 버티다 무전기로 구조를 요청하는 좀비 생존 게임입니다.
엔진은 **Godot 4.7.2 stable**(MIT)이고, 외부 에셋은 모두 상업 사용·수정·재배포가 허용된 것만 씁니다(아래 라이선스).

- 현재 버전: **v0.28.0** (시험용 키 정리). 버전별 변경 내역은 `tools/dist/README.txt`.
- 클라우드(리눅스, 소프트웨어 렌더러)에서 v0.26.0 기준 자동 시험 482개 전체와 내보낸 게임 자체 점검(Forward+/Mobile/OpenGL)을 통과했습니다. v0.28.0은 바뀐 부분 관련 시험 73개(새 시험 7개 포함)와 내보낸 리눅스 빌드의 Forward+ 자체 점검(실행 옵션 없이 dev=off, `-- --dev`로 dev=on)을 통과했습니다.
- **아직 확인 안 된 것**: Windows 실제 실행, 실제 GPU(Iris Xe)에서의 FPS, 실제 게임패드, 사람이 들어 본 소리·음악, 밸런스.

## 들어 있는 것
- 끝없이 이어지는 지형 청크, 도로·마을·버려진 차량·건물(창틀·판자 창·간판), 가로등 밤 불빛, 풀, 날씨(비·폭풍)
- 좀비 여러 종류(시야·소리 추적, 길찾기), 밤 습격과 특수 좀비, 최종 습격
- 생존 수치(허기·갈증·체온·체력·기력), 근접 무기·총(탄창·재장전·머리 맞히기), 제작·기술 연구
- 건축(벽·문·계단·창문·가시 울타리, 등급 강화), 자동화(발전기·태양광·전선주·채굴기·제련기·컨베이어·자동 제작기·포탑)
- 마을 생존자(물물교환·방어 사격), 빗물 받이·텃밭, 무전기 구조 요청 → 엔딩
- 저장/불러오기, 한국어·영어, 키·게임패드 설정, 직접 합성한 효과음·배경 음악

## 실행
1. [Godot 4.7.2](https://godotengine.org/download/) 표준판(.NET 아님)을 받습니다.
2. 프로젝트 매니저 → 가져오기 → 이 폴더의 `project.godot` → 실행(F5).

C++ 모듈은 `bin/`에 빌드된 파일이 들어 있어 따로 빌드하지 않아도 됩니다. 다시 빌드하려면 `git submodule update --init`(godot-cpp 10.0.1-stable) 후 `tools/build_native.sh`.

```
tools/run_tests.sh [이름 필터]   # 자동 시험 (GODOT=godot 실행 파일 경로)
tools/export.sh                  # Windows/Linux 내보내기 → build/
ZSGame -- --selfcheck            # 내보낸 게임 자체 점검
```

## 조작
WASD 이동 · Shift 달리기 · Space 점프 · 왼쪽 클릭 공격(총은 사격) · R 재장전 · E 줍기·채집·상자·교환 · Tab/I 인벤토리 · C 제작·연구 · B 건축 · F5 저장 · F9 불러오기 · F3 정보 · Esc 메뉴
(F7 = 시험용 즉시 습격. 내보낸 게임에서는 `-- --dev` 실행 옵션(run_dev.bat)일 때만 동작, 에디터·자동 시험에서는 항상 동작)

## 폴더
| 경로 | 내용 |
|---|---|
| `game/` | 게임 코드(GDScript): core(EventBus·GameCommands·입력), player, items, world, zombies, combat, survival, building, factory, progress, npc, ui, audio, art, fx, save |
| `data/` | 아이템·제작법·기술·기계·전리품·생존자·날씨 등 JSON 데이터(코드 수정 없이 추가) |
| `assets/` | 모델·텍스처·글꼴(외부, 원본 License 동봉)과 직접 만든 효과음·음악·아이콘 |
| `locale/` | 영어 번역(`en.po`, `tools/i18n/extract.py`로 갱신) |
| `native/` | C++ GDExtension 원본, `godot-cpp/` 서브모듈 |
| `bin/` | 빌드된 C++ 모듈과 `.gdextension` |
| `tests/` | 자동 시험(`test_*.gd`) |
| `tools/` | 시험·빌드·내보내기, 스크린샷·아이콘·소리 생성 도구 |
| `docs/` | 라이선스 장부, 제3자 고지 |

## 라이선스
- 외부 에셋: Kenney(Survival Kit, Furniture Kit), Quaternius(Zombie Apocalypse Kit, Ultimate Nature Pack), Poly Haven 텍스처 = **CC0**. 글꼴 Noto Sans KR = **SIL OFL 1.1**(`assets/thirdparty/fonts/noto_sans_kr/OFL.txt`).
- 출처·해시·확인 날짜: `docs/licenses/asset_ledger.csv`. 엔진·godot-cpp 고지: `docs/THIRD_PARTY_NOTICES.md`.
- 효과음·음악·아이콘·게임 아이콘은 이 프로젝트에서 직접 만든 것입니다(생성 도구 `tools/`).
