## 시스템 간 결합을 줄이기 위한 전역 신호 모음.
## 시스템은 서로를 직접 참조하지 않고 여기의 신호로 소식을 주고받는다.
extends Node
## 이 화면의 사람에게 보일 신호(바라보는 것, 가방, 든 것, 탄 수, 창 열기, 다침)는 Player.on_screen으로 낸다: 다른 화면의 사람 것은 여기로 오지 않는다.
## 화면 알림과 자리 없는 소리도 Player.tell·hear, 모두에게는 Players.tell_all·hear_all로 낸다.

## 바라보는 상호작용 대상이 바뀌었다. 대상이 없으면 prompt는 빈 문자열.
signal interaction_focus_changed(prompt: String)
## 인벤토리 내용이 바뀌었다.
signal inventory_changed(inventory: Inventory)
## 아이템을 실제로 획득했다.
signal item_picked_up(item_id: String, quantity: int)
## 채집으로 얻음(HUD가 모아서 보여 준다). weak = 약점을 맞힘.
signal harvested(item_id: String, quantity: int, weak: bool)
## 화면 알림 문구.
signal notification(text: String)
## 저장/불러오기 결과.
signal game_saved(slot: String, ok: bool)
signal game_loaded(slot: String, ok: bool)
## 인벤토리 같은 UI가 열려 게임 조작을 막는지 여부.
signal ui_blocking_changed(blocking: bool)
## 플레이어 상태.
signal player_damaged(amount: float)
signal player_died
## 총에 맞음: 쏜 쪽의 위치(화면에 방향을 보여 준다)
signal player_shot_from(position: Vector3)
signal player_respawned
## 월드의 누군가가 쓰러짐·일어남(규칙용. 위의 두 신호는 이 화면의 사람만)
signal person_died(person: Player)
signal person_woke(person: Player)
signal equipped_changed(item_id: String)
## 입은 것이 바뀌거나 닳음
signal gear_changed(gear: WornGear)
## 총 탄창·재장전 상태가 바뀜(HUD 표시용).
signal ammo_changed(item_id: String)
## 진행: 기술 연구 완료, 손 제작, 건축·기계 설치, 상자 뒤짐(목표 안내가 구독).
signal tech_unlocked(tech_id: String)
signal item_crafted(recipe_id: String)
signal structure_built(type: String)
## 건축물 등급을 올림
signal structure_upgraded(piece: Node)
## 아늑한 집에 들어섬(아늑함 0~100)
signal came_home(comfort: float)
signal container_looted
## 작은 볼거리를 발견함(PlaceSystem)
signal place_found(place_id: String)
## 첫 목표 안내가 바뀜(HUD).
signal objective_changed
## 좀비.
signal zombie_killed(type_id: String, position: Vector3)
## 무장 과학자가 쓰러짐.
signal scientist_killed(type_id: String, position: Vector3)
## 소리 발생(좀비 AI가 Phase 2부터 구독한다).
signal noise_emitted(position: Vector3, radius: float)
## 좀비가 건축물을 부수는 소리. 들은 좀비는 소리 난 곳이 아니라 그 좀비가 노리던 곳(target)으로 간다.
signal zombie_bash_noise(position: Vector3, radius: float, target: Vector3, source: Node)
## 기계 창을 열어 달라는 요청(HUD가 받는다). piece = 기계 StructurePiece.
signal machine_opened(piece: Node)
## 생존자에게 말을 걺(교환 창 열기)
signal survivor_opened(survivor: Node)
## 기지에 사는 생존자의 창을 엶(body = SettlerBody)
signal settler_opened(body: Node)
## 따라다니는 동료의 짐을 엶(body = SettlerBody)
signal pack_opened(body: Node)
## 기지에 사는 사람이 늘거나 줄어듦
signal settlers_changed
## 타고 온 차나 배가 내린 뒤 멈춰 섬
signal vehicle_parked(vehicle: Node)
## 차 짐칸을 엶(짐칸 창)
signal trunk_opened(vehicle: Node)
## 설계도나 뜯어보기로 제작법을 배움
signal blueprint_learned(recipe_id: String)
## 비명꾼이 소리를 질렀다(주변에 좀비를 더 부른다).
signal zombie_screamed(position: Vector3, calls: int, source: Node)
## 플레이어 건축물이 피해를 입었다(기지 공격 알림용).
signal structure_damaged(piece: Node, amount: float)
## 습격 진행 상태: "warning"(예고), "started", "wave", "ended".
signal raid_state_changed(state: String)
## 최종 목표: 구조대가 도착함(엔딩). stats = {day, kills, raids, built}
signal rescue_arrived(stats: Dictionary)
## 건축물 모양이 바뀜(짓기·부수기·문 열고 닫기). area = 바뀐 곳(월드 XZ), 크기 0이면 전체.
## 지형 청크가 이 근처 길찾기 메시를 다시 굽는다.
signal structure_nav_changed(area: Rect2)
## 큰 시설의 비상 발전기 상태가 바뀜(off·starting·on). id가 비면 모든 시설(불러오기)
signal facility_power_changed(facility_id: String, state: String)
## 보안 창고가 열리거나 도로 잠길 수 있게 됨(카드, 다시 채움, 보안 장애). id가 비면 모든 시설
signal vault_changed(facility_id: String)
## 침대에서 잠을 잤다(잔 시간(게임 시간), 깬 이유: rested·max·raid·hurt·died)
signal player_slept(hours: float, reason: String)
