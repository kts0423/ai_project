# 잿불 원정대 (Ember Vanguard)

[한국어](#한국어) | [English](#english)

<p>
  <img src="docs/hunt-ice.jpg" width="200">
  <img src="docs/skill-volcano.jpg" width="200">
  <img src="docs/boss.jpg" width="200">
  <img src="docs/heroes.jpg" width="200">
</p>

## 한국어

Godot 4.8로 만든 세로형 모바일 방치 RPG입니다. 영웅을 소환·합성해서 키우고, 사냥터를 돌아다니며 몰려오는 몹을 범위 공격으로 한꺼번에 쓸어 담는 게 핵심입니다. 손을 떼고 있어도 자동으로 사냥하고, 앱을 닫아 둔 동안의 보상도 받을 수 있습니다.

### 주요 기능

- **실시간 맵 사냥**: 5개 지역, 지역마다 일반맵 2개와 보스맵 1개 (총 15맵). 키보드나 가상 조이스틱으로 이동하고, 멈춰 있으면 공격과 스킬이 자동으로 나갑니다. 자동 사냥을 켜면 완전 방치도 됩니다.
- **몰려오는 몹**: 몹이 영웅 주변에서 계속 다시 생겨나 영웅에게 몰려옵니다. 골드로 동시 몹 수를 5마리에서 최대 30마리까지 늘릴 수 있고, 분당 처치 수·골드·경험치를 실측해서 화면에 보여 줍니다.
- **영웅 8종**: 수호기사, 광전사, 검객, 궁수, 도적, 원소술사, 주술사, 치유사. 클래스마다 기본 공격 범위(부채꼴·원·직선)와 고유 스킬이 다릅니다. 같은 클래스·등급 영웅 3명을 합성하면 한 단계 높은 등급이 됩니다.
- **보스전**: 최대 3명 출전, 90초 제한. 보스가 바닥에 예고 장판을 깔기 때문에 직접 움직여서 피할 수 있습니다. 보스는 낮은 확률로 스킬 각인석을 떨어뜨리고, 각인은 클래스 단위로 최대 5단계까지 스킬을 강화합니다.
- **성장 요소**: 장비(5등급, 뒤쪽 맵일수록 상위 등급), 원정대 레벨, 레이드, 일일 미션·출석·업적, 오프라인 보상(최대 8시간).

### 기술적으로 신경 쓴 부분

- **외부 아트 에셋 없음**: 3D 캐릭터(영웅 8·몹 8·보스 3), 배경 소품, 이펙트는 모두 GDScript 코드로 메시를 만들어 씁니다 (`char_models.gd`, `mesh_builder.gd`, `props3d.gd`). 관절 단위 애니메이션, 툰 셰이더와 외곽선 셰이더는 직접 작성했습니다. UI 아이콘과 초상화는 Python으로 SVG를 생성한 뒤 PNG로 변환했습니다 (`tools/`). 외부에서 가져온 건 폰트(SIL OFL)뿐입니다.
- **로직과 화면 분리**: `scripts/core/`는 노드에 의존하지 않는 순수 게임 로직이라 화면 없이(headless) 테스트할 수 있습니다. 화면 쪽(`scripts/game/`)은 로직이 내보내는 이벤트를 받아 연출만 담당합니다.
- **테스트와 밸런스 측정**: 헤드리스 테스트 112개(전투, 성장, 저장 데이터 변환, 3시간 자동 플레이 시뮬레이션 포함). 같은 조건이면 결과가 매번 같도록 시드를 고정해서, 밸런스 수치를 바꿀 때 분당 획득량과 진행 속도를 비교할 수 있게 했습니다.
- **모바일 대응**: 720x1280 세로 기준, 긴 화면 비율 대응, 저사양 기기를 고려해 Compatibility(OpenGL) 렌더러 사용.

### 실행 방법

1. [Godot 4.8](https://godotengine.org/download) 표준 버전(.NET 아님)을 받습니다.
2. 프로젝트 매니저에서 **가져오기**로 이 폴더의 `project.godot`를 엽니다.
3. 처음 열 때 리소스 가져오기가 끝나면 F5로 실행합니다.

조작: WASD/방향키 또는 화면을 누른 채 드래그해서 이동, Space/Shift로 블링크(순간이동). 공격과 스킬은 자동입니다.

테스트 실행:

```
godot --headless --path . -s res://tests/run_tests.gd
```

### 폴더 구조

```
scripts/core/    게임 로직 (전투, 영웅, 장비, 레이드, 저장, 밸런스 수치 config.gd)
scripts/game/    화면 (3D 무대, 캐릭터 모델, 이펙트, HUD/메뉴)
assets/shaders/  툰·외곽선·지면·이펙트 셰이더
tests/           헤드리스 테스트, 밸런스 측정, 시뮬레이션
tools/           아이콘·초상화·텍스처 생성 스크립트 (Python)
```

### 한계

- 실제 휴대폰에서의 프레임과 멀티 터치는 아직 확인하지 못했습니다 (리눅스 데스크톱에서만 실행).
- 효과음·배경음이 없습니다.
- 저장은 기기 로컬에만 됩니다.

---

## English

A portrait-mode idle RPG for mobile, built with Godot 4.8 (GDScript). You summon and merge heroes, then roam hunting grounds where monsters keep swarming in, and clear them in bulk with area attacks. It hunts on its own when you let go, and gives offline rewards while the app is closed.

### Features

- **Real-time field hunting**: 5 regions, each with 2 field maps and 1 boss map (15 maps). Move with the keyboard or a virtual joystick; attacks and skills fire automatically while standing still. Auto-hunt mode makes it fully idle.
- **Swarming monsters**: Monsters respawn around the hero and rush in. Spend gold to raise the monster count from 5 up to 30. Kills, gold and EXP per minute are measured live and shown on screen.
- **8 hero classes**: Guardian, Berserker, Swordsman, Archer, Rogue, Elementalist, Shaman, Healer. Each class has its own basic-attack shape (cone, circle, line) and signature skill. Merging three heroes of the same class and rarity produces one of the next rarity.
- **Boss fights**: Up to 3 heroes, 90-second limit. Bosses telegraph ground AoE circles that you can dodge manually. Bosses rarely drop engraving stones, which upgrade a class's skill up to 5 levels.
- **Progression**: Equipment with 5 rarities (better gear in later maps), account level, raids, daily missions, attendance, achievements, offline rewards (up to 8 hours).

### Technical notes

- **No external art assets**: The 3D characters (8 heroes, 8 monsters, 3 bosses), props and effects are generated as meshes in GDScript (`char_models.gd`, `mesh_builder.gd`, `props3d.gd`), with joint-based animation and hand-written toon and outline shaders. UI icons and portraits are generated as SVG with Python and rasterized (`tools/`). The only third-party assets are fonts (SIL OFL).
- **Logic separated from presentation**: `scripts/core/` is pure game logic with no node dependencies, so it runs headless in tests. `scripts/game/` consumes events from the logic and only handles visuals.
- **Tests and balance tooling**: 112 headless tests covering combat, progression, save migration and a 3-hour auto-play simulation. Runs are seeded and deterministic, so balance changes can be compared by per-minute income and progression time.
- **Mobile-ready**: 720x1280 portrait base resolution, tall aspect ratios supported, Compatibility (OpenGL) renderer for low-end devices.

### Running

1. Download [Godot 4.8](https://godotengine.org/download) (standard build, not .NET).
2. In the Project Manager, **Import** `project.godot` from this folder.
3. Wait for the initial import, then press F5.

Controls: WASD/arrow keys or drag anywhere to move, Space/Shift to blink. Attacks and skills are automatic.

Run tests:

```
godot --headless --path . -s res://tests/run_tests.gd
```

### Limitations

- Not yet tested on a real phone (frame rate, multi-touch); only run on Linux desktop.
- No sound effects or music yet.
- Saves are local to the device.

### Screenshots

<p>
  <img src="docs/hunt-desert.jpg" width="200">
  <img src="docs/summon.jpg" width="200">
</p>
