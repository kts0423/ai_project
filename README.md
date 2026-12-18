# ZSGame (가칭) — 오픈월드 좀비 생존 샌드박스

엔진: **Godot 4.7.2 stable** (MIT). 버전은 Phase 경계에서만 올린다.
현재 단계: **Phase 7 이후 실제 아트 교체**(v0.7.0 + Poly Haven 텍스처, Kenney 모델·좀비 뼈대 애니메이션, 모두 CC0).

## 폴더
| 경로 | 내용 |
|---|---|
| `game/core` | EventBus(전역 신호), InputSetup(키 설정), GameCommands(상태 변경 요청의 단일 입구, 서버 권한 구조 대비), NativeStatus |
| `game/items` | ItemDB(`data/items.json` 로드), Inventory(슬롯·묶음, 노드가 아닌 데이터 객체) |
| `game/player` | 1인칭 플레이어(CharacterBody3D) |
| `game/world` | 테스트 월드, 바닥 아이템(Pickup) |
| `game/save` | SaveSystem(버전 번호, migrate, 원자적 쓰기, .bak 백업) |
| `game/ui` | HUD(코드로 구성) |
| `game/art` | SurfaceMaterials(`data/materials.json`, 텍스처 재질), ModelLibrary(`data/models.json`, 자원·도구·좀비 모델) |
| `assets/` | 외부 에셋(CC0). 원본 License.txt 동봉, 출처·해시는 장부에 기록 |
| `game/{survival,combat,zombies,building,automation}` | 이후 Phase용 빈 폴더 |
| `data/` | 데이터 파일(JSON) |
| `native/` | C++ 코드. `core/`=엔진 무관 규칙, `godot/`=GDExtension 연결부, `godot-cpp/`=서브모듈(10.0.1-stable) |
| `bin/` | 빌드된 네이티브 모듈과 `.gdextension` |
| `tests/` | 자동 테스트(`test_*.gd`) |
| `tools/` | 테스트·빌드·내보내기 스크립트, 스크린샷 도구 |
| `docs/licenses/asset_ledger.csv` | 외부 에셋 라이선스 장부(없는 에셋은 쓰지 않음) |

## 확장 규칙
- 저장 대상: 노드를 `persist` 그룹에 넣고 `get_persist_key()`, `save_state()`, `load_state(d)`를 구현.
- 상호작용 대상: `interact(player)`, `get_interaction_prompt()`, 선택적으로 `can_interact()` 구현.
- 아이템 추가: `data/items.json`에 항목 추가(코드 수정 불필요).
- 게임 상태 변경은 `GameCommands`를 거친다(멀티플레이 때 서버 검증 지점).

## 실행
```
tools/run_tests.sh            # 자동 테스트 (GODOT=godot 경로)
tools/build_native.sh         # C++ 모듈 빌드 (리눅스+윈도우)
tools/export.sh               # Windows/Linux 내보내기
ZSGame -- --selfcheck         # 내보낸 게임 자체 점검
```

## 조작
WASD 이동 · Shift 달리기 · Space 점프 · E 줍기 · Tab/I 인벤토리 · F5 저장 · F9 불러오기 · F3 정보 · Esc 마우스 해제
