extends TestCase
## v0.24 새 무기: 소총(한 발 강함·5발), 기관단총(누르고 있으면 연사), 창(긴 거리), 톱날 방망이(못 박힌 몽둥이 강화).
## 데이터·획득처(파밍·제작·연구·정비공)·모델·소리·아이콘, 실제 사격·연사·재장전·장치 입력.

var arena: Node3D
var player: Player
var spawner: ZombieSpawner
var noises: Array = []
var notes: Array = []


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	noises = []
	notes = []
	EventBus.noise_emitted.connect(_on_noise)
	EventBus.notification.connect(_on_note)
	GameCommands.combat.shoot_rng.seed = 2424
	await physics_frames(10)


func after_each() -> void:
	player.use_device_input = false
	player.attack_held = false
	EventBus.noise_emitted.disconnect(_on_noise)
	EventBus.notification.disconnect(_on_note)


func _on_noise(_pos: Vector3, radius: float) -> void:
	noises.append(radius)


func _on_note(text: String) -> void:
	notes.append(text)


func _arm(id: String, mag := -1, spare := 0) -> void:
	player.inventory.add_item(id, 1)
	assert_eq(GameCommands.items.request_equip(player, id), "equipped", "%s 장착" % id)
	if ItemDB.is_gun(id):
		player.arms.set_mag(id, int(ItemDB.get_gun(id)["magazine"]) if mag < 0 else mag)
		if spare > 0:
			player.inventory.add_item(str(ItemDB.get_gun(id)["ammo"]), spare)


func _zombie(type_id: String, dist: float) -> Zombie:
	var z := spawner.spawn(type_id, Vector3(0, 0, -dist), 31)
	z.face(z.global_position + Vector3(0, 0, -1))
	return z


func _aim_at_height(dist: float, y: float) -> void:
	var eye := player.get_eye_position()
	player.head.rotation.x = -atan2(eye.y - y, dist)


func _melee_range_of(id: String) -> float:
	return float(ItemDB.get_weapon(id)["range"])


func test_new_weapon_data_and_sources() -> void:
	assert_eq(ItemDB.load_errors.size(), 0, "아이템 정의 오류 없음: %s" % [ItemDB.load_errors])
	var rifle := ItemDB.get_gun("rifle")
	var smg := ItemDB.get_gun("smg")
	assert_eq(str(rifle["ammo"]), "rifle_ammo", "소총은 소총 탄")
	assert_eq(int(rifle["magazine"]), 5)
	assert_gt(float(rifle["damage"]), float(ItemDB.get_gun("pistol")["damage"]) * 2.0, "소총 한 발은 권총 두 발보다 강함")
	assert_gt(float(rifle["range"]), float(ItemDB.get_gun("pistol")["range"]), "소총 사거리가 더 김")
	assert_false(bool(rifle.get("automatic", false)), "소총은 한 발씩")
	assert_eq(str(smg["ammo"]), "pistol_ammo", "기관단총은 권총 탄을 같이 씀")
	assert_true(bool(smg.get("automatic", false)), "기관단총은 연사")
	assert_lt(float(smg["cooldown"]), 0.15)
	assert_true(ItemDB.has_item("rifle_ammo") and not ItemDB.is_gun("rifle_ammo"))
	# 근접: 창은 가장 멀리 닿고, 톱날 방망이는 못 박힌 몽둥이보다 강하다
	for id in ["pipe", "wood_club", "stone_axe", "knife", "barbed_bat", "saw_bat", "fire_axe"]:
		assert_gt(_melee_range_of("spear"), _melee_range_of(id) + 0.4, "창이 %s보다 멀리 닿음" % id)
	assert_gt(float(ItemDB.get_weapon("saw_bat")["damage"]), float(ItemDB.get_weapon("barbed_bat")["damage"]))
	# 손 모델(사진 재질)
	assert_eq(ModelLibrary.validate().size(), 0, "모델 설정 오류 없음: %s" % [ModelLibrary.validate()])
	for id in ["rifle", "smg", "spear", "saw_bat"]:
		var parts := ModelLibrary.held_parts(id)
		assert_gt(parts.size(), 0, "%s 손 모델" % id)
		var box := ModelLibrary.parts_aabb(parts)
		assert_gt(box.size.z, box.size.y, "%s 앞으로 뻗음" % id)
	for id in ["rifle", "smg"]:
		assert_lt(ModelLibrary.parts_aabb(ModelLibrary.held_parts(id)).size.z, 1.3, "%s 화면에 들어오는 길이" % id)
	# 제작·연구
	assert_true(CraftingDB.is_hand_recipe("spear") and CraftingDB.is_hand_recipe("saw_bat"), "창·톱날 방망이는 손 제작")
	assert_eq(int(CraftingDB.get_recipe("saw_bat")["inputs"].get("barbed_bat", 0)), 1, "톱날 방망이 = 못 박힌 몽둥이 강화")
	var asm := MachineDB.recipes_for("assembler")
	assert_true(asm.has("rifle_ammo"), "자동 제작기 소총 탄")
	assert_false(CraftingDB.is_hand_recipe("rifle_ammo"), "소총 탄은 손으로 못 만듦")
	assert_eq(str(CraftingDB.get_recipe("rifle_ammo").get("station", "")), "assembler")
	assert_eq(int(CraftingDB.get_recipe("rifle_ammo")["outputs"].get("rifle_ammo", 0)), 5, "한 번에 5발")
	assert_eq(asm[0], "ammo", "기본 제작법은 그대로 포탑 탄약")
	assert_eq(TechDB.unlocked_by("recipes", "spear"), "weapon_craft")
	assert_eq(TechDB.unlocked_by("recipes", "saw_bat"), "metalwork")
	assert_eq(TechDB.unlocked_by("recipes", "rifle_ammo"), "automation")
	# 파밍·정비공 교환
	var found := {}
	for t in LootDB.get_table_ids():
		for e: Dictionary in LootDB.table_entries(str(t)):
			found[str(e["item"])] = true
	for id in ["rifle", "smg", "rifle_ammo"]:
		assert_true(found.has(id), "%s 파밍 가능" % id)
	var sells := {}
	for o: Dictionary in SurvivorDB.role("mechanic")["offers"]:
		for k: String in o["get"]:
			sells[k] = true
	assert_true(sells.has("rifle") and sells.has("rifle_ammo"), "정비공이 소총·소총 탄 교환: %s" % [sells.keys()])
	# 소리·아이콘·장부
	for id in ["rifle_shot", "smg_shot"]:
		assert_true(Sfx.has_sound(id), "%s 소리" % id)
	assert_eq(str(rifle["sound"]), "rifle_shot")
	assert_eq(str(smg["sound"]), "smg_shot")
	for id in ["rifle", "smg", "rifle_ammo", "spear", "saw_bat"]:
		assert_true(ItemDB.get_icon(id) != null, "%s 아이콘" % id)
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	for f in ["rifle.res", "smg.res", "spear.res", "saw_bat.res"]:
		assert_true(ledger.contains(f), "장부에 %s" % f)


func test_rifle_body_shot_kills_walker_and_is_slow() -> void:
	_arm("rifle")
	var z := _zombie("walker", 20.0)
	await physics_frames(3)
	_aim_at_height(20.0, 0.6)
	var r := player.try_attack()
	await physics_frames(5)  # 총알이 닿을 때까지
	assert_true(r["fired"])
	assert_eq(r["hits"], 1)
	assert_eq(r["headshots"], 0, "몸통")
	assert_true(z.is_dead(), "워커(60)는 몸통 한 발")
	assert_eq(player.arms.get_mag("rifle"), 4)
	assert_true(noises.has(75.0), "소총 소리 75m: %s" % [noises])
	await physics_frames(36)
	assert_false(player.arms.try_shoot()["fired"], "0.6초 뒤에는 아직(1.2초 간격)")
	await physics_frames(40)
	assert_true(player.arms.try_shoot()["fired"], "1.2초 뒤 다시")


func test_rifle_headshot_multiplier() -> void:
	_arm("rifle")
	var z := _zombie("brute", 10.0)
	await physics_frames(3)
	_aim_at_height(10.0, z.head_bottom_y() + 0.15)
	var r := player.arms.try_shoot()
	await physics_frames(2)  # 총알이 닿을 때까지
	assert_eq(r["headshots"], 1, "머리")
	assert_almost(r["damage"], 75.0 * 2.5, 0.01, "머리 2.5배")
	assert_almost(z.health, 200.0 - 187.5, 0.01)


func test_smg_fires_while_held_and_stops_on_release() -> void:
	_arm("smg", 30)
	_zombie("brute", 6.0)
	await physics_frames(3)
	_aim_at_height(6.0, 0.8)
	player.attack_held = true
	await physics_frames(60)
	var fired := 30 - player.arms.get_mag("smg")
	assert_true(fired >= 8 and fired <= 11, "1초에 약 10발(0.1초 간격): %d" % fired)
	player.attack_held = false
	var left := player.arms.get_mag("smg")
	await physics_frames(30)
	assert_eq(player.arms.get_mag("smg"), left, "떼면 멈춤")


func test_held_trigger_does_not_auto_fire_single_shot_guns() -> void:
	_arm("pistol")
	_zombie("brute", 6.0)
	await physics_frames(3)
	player.attack_held = true
	await physics_frames(60)
	assert_eq(player.arms.get_mag("pistol"), 12, "권총은 누르고 있어도 연사 안 함")
	player.attack_held = false
	_arm("rifle")
	player.attack_held = true
	await physics_frames(90)
	assert_eq(player.arms.get_mag("rifle"), 5, "소총도 연사 안 함")


func test_smg_empties_reloads_and_keeps_firing() -> void:
	_arm("smg", 3, 40)
	_zombie("brute", 6.0)
	await physics_frames(3)
	_aim_at_height(6.0, 0.8)
	player.attack_held = true
	await physics_frames(30)
	assert_true(player.arms.is_reloading(), "탄창이 비면 자동 재장전")
	assert_eq(player.arms.get_mag("smg"), 0)
	await physics_frames(150)
	assert_false(player.arms.is_reloading(), "2.2초 뒤 재장전 끝")
	var mag := player.arms.get_mag("smg")
	assert_true(mag > 0 and mag < 30, "재장전 후 계속 쏨: 탄창 %d" % mag)
	assert_eq(player.inventory.count_item("pistol_ammo"), 10, "모자란 30발만 옮김")


func test_smg_without_ammo_does_not_spam() -> void:
	_arm("smg", 0, 0)
	player.attack_held = true
	await physics_frames(60)
	assert_false(player.arms.is_reloading())
	var empty_notes := notes.filter(func(n: String) -> bool: return n.contains("탄약 없음"))
	assert_eq(empty_notes.size(), 0, "탄약이 아예 없으면 누르고 있어도 알림·헛방을 되풀이하지 않음")
	player.attack_held = false


func test_held_fire_stops_when_dead_or_building() -> void:
	_arm("smg", 30)
	player.build.active = true
	player.attack_held = true
	await physics_frames(30)
	assert_eq(player.arms.get_mag("smg"), 30, "건축 모드에서는 안 쏨")
	player.build.active = false
	player.stats.health = 0.0
	player.stats.dead = true
	await physics_frames(30)
	assert_eq(player.arms.get_mag("smg"), 30, "죽으면 안 쏨")
	player.stats.dead = false
	player.stats.health = 100.0


func test_gamepad_trigger_hold_fires_smg() -> void:
	_arm("smg", 30)
	_zombie("brute", 6.0)
	await physics_frames(3)
	_aim_at_height(6.0, 0.8)
	player.use_device_input = true
	var ev := InputEventJoypadMotion.new()
	ev.axis = JOY_AXIS_TRIGGER_RIGHT
	ev.axis_value = 1.0
	Input.parse_input_event(ev)
	Input.flush_buffered_events()
	await physics_frames(45)
	var fired := 30 - player.arms.get_mag("smg")
	assert_gt(fired, 4, "오른쪽 트리거를 누르고 있으면 연사: %d발" % fired)
	ev = InputEventJoypadMotion.new()
	ev.axis = JOY_AXIS_TRIGGER_RIGHT
	ev.axis_value = 0.0
	Input.parse_input_event(ev)
	Input.flush_buffered_events()
	await physics_frames(2)
	var left := player.arms.get_mag("smg")
	await physics_frames(30)
	assert_eq(player.arms.get_mag("smg"), left, "떼면 멈춤")
	assert_false(player.attack_held)


func test_action_held_without_game_press_does_not_fire() -> void:
	# UI 클릭처럼 게임 화면이 누름을 받지 않았으면(공격 버튼만 눌린 상태) 연사하지 않는다
	_arm("smg", 30)
	player.use_device_input = true
	Input.action_press("attack")
	await physics_frames(30)
	Input.action_release("attack")
	assert_eq(player.arms.get_mag("smg"), 30, "게임에서 받은 누름이 없으면 안 쏨")


func test_spear_reaches_farther_than_bat() -> void:
	var z := spawner.spawn("brute", Vector3(0, 0, -2.6), 3)
	await physics_frames(3)
	player.head.rotation.x = -0.25
	for id in ["barbed_bat", "spear"]:
		player.inventory.add_item(id, 1)
		GameCommands.items.request_equip(player, id)
		player.attack_cooldown_left = 0.0
		player.stats.stamina = 100.0
		var r := player.try_attack()
		if id == "spear":
			assert_true(r["hit"], "창은 2.6m에 닿음")
			assert_almost(z.health, 200.0 - 30.0, 0.01)
		else:
			assert_false(r["hit"], "몽둥이는 2.6m에 안 닿음")
			assert_almost(z.health, 200.0, 0.01)


func test_saw_bat_hits_harder_and_is_crafted_from_barbed_bat() -> void:
	var inv := player.inventory
	inv.add_item("barbed_bat", 1)
	inv.add_item("scrap_metal", 4)
	assert_true(CraftingDB.craft(inv, "saw_bat"))
	assert_eq(inv.count_item("saw_bat"), 1)
	assert_eq(inv.count_item("barbed_bat"), 0, "몽둥이를 써서 만듦")
	assert_eq(inv.count_item("scrap_metal"), 0)
	GameCommands.items.request_equip(player, "saw_bat")
	var z := spawner.spawn("brute", Vector3(0, 0, -1.4), 3)
	await physics_frames(3)
	player.attack_cooldown_left = 0.0
	player.stats.stamina = 100.0
	player.head.rotation.x = -0.3
	var r := player.try_attack()
	assert_true(r["hit"])
	assert_almost(z.health, 160.0, 0.01, "톱날 방망이 40")
	inv.add_item("wood", 5)
	inv.add_item("scrap_metal", 3)
	assert_true(CraftingDB.craft(inv, "spear"), "창 = 나무 5 + 고철 3")
	assert_eq(inv.count_item("spear"), 1)


func test_new_guns_keep_magazine_in_save() -> void:
	_arm("smg", 17)
	player.inventory.add_item("rifle", 1)
	player.arms.set_mag("rifle", 3)
	var data := player.save_state()
	player.arms.set_mag("smg", 0)
	player.arms.set_mag("rifle", 0)
	player.load_state(data)
	assert_eq(player.equipped_id, "smg")
	assert_eq(player.arms.get_mag("smg"), 17)
	assert_eq(player.arms.get_mag("rifle"), 3)
