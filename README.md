# ZSGame — 오픈월드 좀비 생존 샌드박스

[![zsgame-tests](https://github.com/kts0423/ai_project/actions/workflows/zsgame-tests.yml/badge.svg)](https://github.com/kts0423/ai_project/actions/workflows/zsgame-tests.yml)

1인칭 3D 오픈월드에서 물자를 모으고, 기지를 짓고, 생산 라인을 자동화해 밤 습격을 버티다가 무전기로 구조를 요청하는 PC 게임입니다.
**Godot 4.7.2 · GDScript · 한국어/영어 · 키보드/게임패드**

![습격 방어](docs/images/raid.gif)

| 마을 전투 | 자동화 공장 |
|---|---|
| ![마을 전투](docs/images/combat.jpg) | ![공장](docs/images/factory.jpg) |
| **기지 건축** | **생존자 교환** |
| ![기지](docs/images/base.jpg) | ![교환](docs/images/trade.jpg) |
| **산에서 바다로 흐르는 강** | **시드로 만든 섬 지도** |
| ![강](docs/images/river.jpg) | ![지도](docs/images/map.jpg) |

## 한눈에 보기
- **시작부터 엔딩까지 이어지는 게임**: 파밍 → 제작·연구(기술 17종) → 건축 → 전력·컨베이어 자동화 → 3일마다 습격 → 무전기 구조 요청 → 최종 방어 → 엔딩
- **시드로 만드는 섬**: 약 5km²의 섬에 설산·강·해안 도로·다리·마을을 만들고, 64m 청크로 나눠 불러오고 내림. 새 게임에서 시드를 고르고 지도로 미리 봄
- **코드 약 2.6만 줄 + 시험 약 1.5만 줄**, 자동 시험 677개
- **콘텐츠는 데이터로**: 아이템 63·제작법 44·기계 24·좀비 8종과 전리품·습격·날씨 값이 모두 `data/*.json`

## 기술적으로 볼 만한 부분
자세한 설명과 그림은 **[구조 문서](docs/ARCHITECTURE.md)**에 있습니다.

| 문제 | 해결 | 결과 | 코드 |
|---|---|---|---|
| 이동할 때 청크를 만들고 지우며 프레임이 끊김 | 지형 계산은 작업 스레드로, 노드 생성·충돌·길찾기 굽기·메모리 해제는 프레임마다 한 단계씩 | 8ms 넘는 프레임 2~6개 → 0~2개, 청크 내리기 최대 9~13ms → 2.3ms ¹ | [`chunk_manager.gd`](game/world/chunk_manager.gd) |
| 강과 도로는 청크 하나만 보고 정할 수 없음 | 시드로 섬 전체 설계도(산줄기 → 강 → 도로 → 다리)를 먼저 만들고, 청크는 그것을 읽어 자기 몫만 계산 | 섬 설계 약 0.2초 ¹, 강은 늘 바다로 흐르고 도로 기울기는 13% 아래 | [`island_map.gd`](game/world/island_map.gd), [`island_paths.gd`](game/world/island_paths.gd) |
| 좀비가 플레이어가 지은 벽을 뚫거나 멈춤 | 건축이 바뀐 청크만 길찾기 메시를 다시 굽고, 길이 없으면 앞을 막은 벽을 부숨 | 문·계단을 이용하고, 막히면 공성 | [`terrain_chunk.gd`](game/world/terrain_chunk.gd), [`zombie.gd`](game/zombies/zombie.gd) |
| 엔진이 구운 길찾기 메시에 겹친 다각형("edge error") | 서버와 같은 격자로 꼭짓점을 양자화해 가장자리를 세고, 겹친 조각만 제거 | 청크 625개 중 오류 5개 → 0개 | [`nav_mesh_fix.gd`](game/world/nav_mesh_fix.gd) |
| 좀비 90여 마리가 몰려오면 프레임이 멈칫함 | 항목별로 재서 원인을 찾음: 수십 마리가 같은 프레임에 길을 찾고 있었음 → 길찾기를 묶음으로 작업 스레드에, 판단 시점은 흩고, 물리 엔진 교체 | 물리 프레임 평균 14 → 5ms, 느린 5% 32 → 7ms, 600프레임 중 16.7ms를 넘은 것 135~153개 → 0~1개 ¹ | [`path_jobs.gd`](game/zombies/path_jobs.gd), [`path_follower.gd`](game/zombies/path_follower.gd) |
| 부서진 건물과 쓰러진 좀비가 그냥 사라짐 | 부품을 등급별 크기로 잘라 강체 조각으로 만들고, 받침을 잃은 부품은 통째로 떨어뜨려 부딪힐 때 쪼갬. 좀비는 뼈대를 강체 11개로 바꿈. 개수 상한을 두고 멈추면 강체를 지움 | 조각 60개가 무너지는 동안 물리 프레임이 평균 0.7ms, 래그돌 10개는 0.5ms 늘어남 ¹ | [`debris_field.gd`](game/physics/debris_field.gd), [`ragdoll.gd`](game/physics/ragdoll.gd) |
| 공장 계산을 화면 없이 시험하고 싶음 | 전력망·컨베이어·제작을 노드와 분리된 순수 계산 클래스로 | 잠자는 동안 최대 600초를 한 번에 계산, 단위 시험 가능 | [`factory_sim.gd`](game/factory/factory_sim.gd) |

¹ 클라우드 리눅스(CPU 4개)에서 화면 없이 잰 값입니다. 실제 그래픽 카드에서의 FPS는 아직 재지 않았습니다.

## 들어 있는 것
- **생존**: 허기·갈증·체온·스태미나·피로·출혈·감염이 서로 영향을 줌(감염 → 열 → 갈증 증가, 피로 → 회복 감소 등), 침대에서 잠자기
- **옷과 방어구**: 머리·몸통·팔·다리·발에 입는 12종. 맞은 부위에 입은 것만 막고 막은 만큼 닳음, 출혈·감염 줄이기, 추위·비 막기, 무거우면 느려짐, 입은 장갑과 소매가 1인칭 손에 보임
- **전투**: 근접 무기, 권총·산탄총·소총·기관단총(탄창·재장전·머리 맞히기·내구도), 활(당긴 만큼 세고, 박힌 화살은 다시 주움), 무기를 쥔 1인칭 손·팔(휘두르기·찌르기·탄창 교체), 소리로 좀비가 모임
- **좀비**: 시야·소리 추적, 일반 3종과 특수 4종(비명으로 동료를 부름, 자폭으로 벽을 부숨, 멀리서 산성 침을 뱉음, 앞의 철판으로 총알을 막음), 보스(내려치기·바위 던지기·격분)
- **채광과 벌목**: 도끼·곡괭이로 나무·바위·철 광맥·유황 광맥을 휘둘러 캐기, 약점 표시를 이어서 맞히면 덤, 다 벤 나무는 물리로 쓰러져 밑의 좀비를 덮침, 돌 화로로 제련해 철 도구와 화약 탄약 제작
- **건축**: 설계도를 들고 원형 메뉴에서 부품 24종(네모·세모 토대와 바닥, 벽 6종, 지붕, 계단 4종, 경사로, 문, 오르내리는 사다리 해치)을 골라 맞물려 놓기, 망치로 잔가지→나무→돌→철→강철 강화·회전·수리·철거, 안정도가 모자라면 무너짐, 기지 관리함에 재료를 넣어 두면 부서진 곳을 저절로 고침
- **물리**: 무너진 벽이 떨어지며 쪼개지고 밑의 좀비를 덮침, 맞은 쪽으로 쓰러지는 좀비, 튀고 구르는 사제 폭탄과 버린 물건, 폭발에 날아가는 조각과 시체, 낙하 피해
- **자동화**: 발전기·태양광·풍력·배터리·전선주·전등·자동문·채굴기·제련기·자동 제작기·컨베이어·자원 분류기·포탑, 감지 센서가 켜는 경보기와 전기 울타리, 빗물 받이·텃밭
- **월드**: 설산·숲·해변이 있는 섬과 지도, 강과 다리, 헤엄치기와 강물 마시기, 낮과 밤, 날씨 5종, 마을, 버려진 차량, 물물교환하는 생존자
- **그 밖**: 저장·불러오기, 키 바꾸기, 그래픽 품질 단계, 직접 합성한 효과음과 음악

## 실행
1. [Godot 4.7.2](https://godotengine.org/download/) 표준판(.NET 아님)을 받습니다.
2. 프로젝트 매니저 → 가져오기 → 이 폴더의 `project.godot` → F5

| 조작 | 키 | 조작 | 키 |
|---|---|---|---|
| 이동 / 달리기 / 점프 | WASD / Shift / Space | 인벤토리 | Tab, I |
| 공격·사격 / 재장전 | 왼쪽 클릭 / R | 제작·연구 | C |
| 줍기·채집·대화 | E | 건축 설계도 / 망치 | B / H (고르기: 오른쪽 클릭) |
| 빠른 칸 | 1~6, 마우스 휠 | 지도 / 버리기 | M / Q |
| 저장 / 불러오기 | F5 / F9 | 메뉴 / 정보 | Esc / F3 |

## 시험과 빌드
```bash
GODOT=/경로/godot tools/run_tests.sh            # 자동 시험 전체
GODOT=/경로/godot tools/run_tests.sh raid       # 이름에 raid가 들어간 시험만
SHARD=1/3 GODOT=/경로/godot tools/run_tests.sh  # 셋으로 나눈 첫 묶음(CI 방식)
GODOT=/경로/godot tools/export.sh               # Windows/Linux 내보내기 → build/
ZSGame -- --selfcheck                           # 내보낸 게임 자체 점검
```
GitHub에서는 [Actions](https://github.com/kts0423/ai_project/actions/workflows/zsgame-tests.yml)가 시험 전체를 세 묶음으로 나눠 실행합니다.

## 폴더
| 경로 | 내용 |
|---|---|
| `game/` | 게임 코드. 기능별 폴더(core, player, world, zombies, building, factory, survival, progress, npc, ui …) |
| `data/` | 아이템·제작법·기계·전리품·습격·날씨 등 JSON |
| `tests/` | 자동 시험 |
| `tools/` | 시험·빌드·측정·화면 캡처·소리 합성 도구 |
| `docs/` | 구조 문서, 라이선스 장부, 제3자 고지 |
| `assets/` `locale/` | 모델·텍스처·소리·글꼴, 영어 번역 |
| `native/` `bin/` | C++ GDExtension 연결 뼈대(불러오기 확인만 하며 게임 규칙은 아직 없음) |

## 아직 확인하지 못한 것
- 실제 그래픽 카드에서의 FPS(목표 사양: Intel Iris Xe 내장 그래픽), 실제 게임패드
- 처음 하는 사람 기준의 난이도와 수급 균형
- 멀티플레이는 없습니다. 상태 변경을 한곳으로 모아 둔 구조까지만 준비돼 있습니다.

## 라이선스
- 모델·텍스처: Kenney, Quaternius, Poly Haven(**CC0**). 글꼴: Noto Sans KR(**SIL OFL 1.1**). 엔진: Godot(**MIT**).
- 출처·해시·확인 날짜는 [`asset_ledger.csv`](docs/licenses/asset_ledger.csv), 고지문은 [`THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md)에 있습니다.
- 효과음·음악은 `tools/gen_sfx.py`·`tools/gen_music.py`로 합성했고, 아이템 아이콘은 `tools/gen_item_icons.gd`로 만들었습니다.
