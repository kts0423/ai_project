# 말랑 대모험 (프로토타입)

동글동글한 오리지널 캐릭터 **말랑이**가 몰려오는 적을 자동 공격으로 물리치며 성장하는 세로형 모바일 로그라이크 RPG 프로토타입입니다.
캐릭터·적·아이템은 모두 코드로 그린 오리지널 디자인이며, 외부 이미지를 쓰지 않습니다.

## 실행 방법 (데스크톱)

1. [Godot 4.7.x](https://godotengine.org/download/) **표준 버전**(.NET 아님)을 받습니다.
2. Godot 프로젝트 매니저에서 **가져오기(Import)** → 이 폴더의 `project.godot` 선택.
3. 처음 열면 폰트 등 리소스를 자동으로 임포트합니다. 끝나면 **F5**(프로젝트 실행).

데스크톱 창은 450×800(세로)으로 열리며, 게임 해상도는 720×1280 기준으로 늘어납니다.

## 조작

| 동작 | 키보드·마우스 | 휴대폰 |
|---|---|---|
| 이동 | WASD / 방향키, 또는 마우스 왼쪽 버튼 누른 채 드래그 | 화면 아무 곳이나 누르고 드래그 |
| 공격 | 자동 | 자동 |
| 강화 선택 | 1 · 2 · 3 키 또는 카드 클릭 | 카드 터치 |
| 다시 뽑기 | R 키 또는 버튼 | 버튼 |
| 일시정지 | Esc / P 또는 우측 상단 버튼 | 우측 상단 버튼 |
| 메뉴에서 시작 | Enter | 버튼 |
| 결과 화면 | Enter 다시 도전, Esc 메인으로 | 버튼 |

## 게임 흐름

1. **메인 메뉴**: 코인으로 영구 강화 6종을 사고 모험을 시작합니다.
2. **전투**: 적을 처치하면 경험치 사탕·코인이 떨어지고, 가끔 하트(회복)·자석(경험치 전부 끌어오기)이 나옵니다.
3. **레벨업**: 무기 4종 / 패시브 8종 중 3개가 제시되고 하나를 고릅니다. 패시브는 일반·희귀(1.5배)·전설(2배) 등급이 랜덤입니다.
4. **이벤트**: 45초마다 젤리 떼 포위, 50초부터 60초마다 왕관 젤리(처치 시 보물상자 → 추가 강화 선택).
5. **보스**: 3:00에 먹구름 대왕 등장(돌진, 박쥐 소환). 처치하면 클리어.
6. **결과**: 주운 코인(+영구 강화 보너스, 클리어 시 +50)을 저장하고 다시 메뉴로.

저장 위치는 Godot의 `user://save.json`입니다.

## 폴더 구조

```
game/
  project.godot           프로젝트 설정 (세로, 720x1280, 터치-마우스 에뮬레이션)
  scenes/main.tscn        시작 씬
  assets/fonts/           Jua 폰트 (SIL OFL 1.1, OFL.txt 참고)
  scripts/
    main.gd               화면 전환 (메뉴 → 전투 → 결과)
    autoload/game_data.gd 저장/불러오기, 영구 강화, UI 테마
    run/                  전투: run(진행), player, enemy, weapons, upgrades, projectile, pickup, fx, ground
    ui/                   hud, levelup, joystick, menu, result
    util/shapes.gd        캐릭터 그리기 함수
```

## 밸런스 조정 위치

- 적 능력치: `scripts/run/enemy.gd`의 `TYPES`
- 무기 수치: `scripts/run/upgrades.gd`의 `weapon_stats()`
- 패시브 수치·등급 확률: `scripts/run/upgrades.gd`의 `PASSIVES`, `RARITIES`
- 보스 등장 시간, 적 생성 속도, 경험치 곡선: `scripts/run/run.gd`의 `BOSS_TIME`, `_spawn()`, `_xp_for()`
- 영구 강화 가격·효과: `scripts/autoload/game_data.gd`의 `META_UPGRADES`

## 자동 점검 (선택)

```
godot --headless --path game res://tests/smoke_test.tscn    # 메뉴→전투→레벨업→보스→결과 흐름
godot --headless --path game res://tests/stress_test.tscn   # 4배속 2분 30초 부하 점검
```

마지막 줄에 `RESULT OK`가 나오면 통과입니다. 테스트는 저장 데이터를 초기화하니 주의하세요.

## 다음 단계

- Android APK 내보내기 설정(export preset, 키스토어)은 데스크톱 검증 후 추가합니다.
