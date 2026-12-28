extends TestCase
## 플레이어 총(권총·산탄총)·새 근접 무기: 사격·탄창·재장전·머리 맞히기·벽 막힘·총소리 유인·저장, 데이터·모델.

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
	GameCommands.combat.shoot_rng.seed = 4242
	await physics_frames(10)


func after_each() -> void:
	EventBus.noise_emitted.disconnect(_on_noise)
	EventBus.notification.disconnect(_on_note)


func _on_noise(pos: Vector3, radius: float) -> void:
	noises.append(radius)


func _on_note(text: String) -> void:
	notes.append(text)


## 총을 들려 주고 탄창을 채운다.
func _arm(id: String, mag := -1, spare := 0) -> void:
	player.inventory.add_item(id, 1)
	assert_eq(GameCommands.items.request_equip(player, id), "equipped", "%s 장착" % id)
	player.arms.set_mag(id, int(ItemDB.get_gun(id)["magazine"]) if mag < 0 else mag)
	if spare > 0:
		player.inventory.add_item(str(ItemDB.get_gun(id)["ammo"]), spare)


func _zombie(type_id: String, dist: float, facing_away := true) -> Zombie:
	var z := spawner.spawn(type_id, Vector3(0, 0, -dist), 31)
	z.face(z.global_position + (Vector3(0, 0, -1) if facing_away else Vector3(0, 0, 1)))
	return z


## 눈높이에서 앞쪽 dist m, 높이 y인 곳을 겨눈다.
func _aim_at_height(dist: float, y: float) -> void:
	var eye := player.get_eye_position()
	player.head.rotation.x = -atan2(eye.y - y, dist)


func test_gun_data_models_recipes_and_loot() -> void:
	assert_eq(ItemDB.load_errors.size(), 0, "아이템 정의 오류 없음: %s" % [ItemDB.load_errors])
	for id in ["pistol", "shotgun"]:
		var g := ItemDB.get_gun(id)
		assert_false(g.is_empty(), "%s 총 설정" % id)
		assert_true(ItemDB.has_item(str(g["ammo"])), "%s 탄약 아이템" % id)
	assert_false(ItemDB.is_gun("pipe"), "파이프는 총이 아님")
	# 잘못된 총 설정은 읽을 때 잡힌다
	var db: Node = load("res://game/items/item_db.gd").new()
	db.load_from_json_text('{"items": [{"id": "g", "gun": {"damage": 1, "range": 1, "cooldown": 1, "magazine": 0, "reload": 1, "ammo": "nope", "noise": 1}}]}')
	assert_gt(db.load_errors.size(), 1, "없는 탄약·탄창 0 오류")
	db.free()
	# 손 모델(사진 재질)
	assert_eq(ModelLibrary.validate().size(), 0, "모델 설정 오류 없음: %s" % [ModelLibrary.validate()])
	for id in ["knife", "fire_axe", "barbed_bat", "pistol", "shotgun", "pipe", "wood_club", "stone_axe"]:
		assert_gt(ModelLibrary.held_parts(id).size(), 0, "%s 손 모델" % id)
	for id in ["knife", "fire_axe", "barbed_bat", "pistol", "shotgun"]:
		var box := ModelLibrary.parts_aabb(ModelLibrary.held_parts(id))
		assert_gt(box.size.z, box.size.y, "%s 앞으로 뻗음" % id)
		assert_lt(box.size.z, 1.3, "%s 길이 %.2f" % [id, box.size.z])
	# 제작법: 손으로 못 박힌 몽둥이, 자동 제작기로 탄약
	assert_true(CraftingDB.is_hand_recipe("barbed_bat"))
	var asm := MachineDB.recipes_for("assembler")
	assert_true(asm.has("pistol_ammo") and asm.has("shotgun_shell"), "자동 제작기 탄약 제작법")
	assert_eq(asm[0], "ammo", "자동 제작기 기본 제작법은 그대로 포탑 탄약")
	# 파밍: 총·탄약·새 근접 무기가 어딘가에서 나온다
	var loot_text := FileAccess.get_file_as_string("res://data/loot.json")
	var loot: Dictionary = JSON.parse_string(loot_text)
	var found := {}
	for t: String in loot["tables"]:
		for e: Dictionary in loot["tables"][t]["entries"]:
			found[str(e["item"])] = true
	for id in ["pistol", "shotgun", "pistol_ammo", "shotgun_shell", "knife", "fire_axe"]:
		assert_true(found.has(id), "%s 파밍 가능" % id)
	# 쓰는 모델 파일은 라이선스 장부에 적혀 있어야 한다
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	for f in ["pistol.res", "shotgun.res", "iron_axe.res", "knife.res", "barbed_bat.res"]:
		assert_true(ledger.contains(f), "장부에 %s" % f)
	var wavs := 0
	for n in DirAccess.get_files_at("res://assets/sfx/"):
		if n.ends_with(".wav"):
			wavs += 1
	assert_true(ledger.contains("Synthesized sound effects (%d files)" % wavs), "장부의 효과음 개수 %d" % wavs)


func test_pistol_body_shot_damages_and_uses_round() -> void:
	_arm("pistol")
	var z := _zombie("walker", 8.0)
	await physics_frames(3)
	_aim_at_height(8.0, 0.6)
	var r := player.try_attack()
	await physics_frames(2)  # 총알이 닿을 때까지
	assert_true(r["fired"], "공격 버튼이 총이면 사격")
	assert_eq(r["hits"], 1)
	assert_eq(r["headshots"], 0, "몸통")
	assert_almost(z.health, 60.0 - 34.0, 0.01)
	assert_eq(player.arms.get_mag("pistol"), 11, "탄창 1발 소모")
	assert_true(noises.has(45.0), "총소리 45m: %s" % [noises])
	assert_true(player.arms.is_muzzle_flash_visible(), "총구 불꽃")
	await physics_frames(10)
	assert_false(player.arms.is_muzzle_flash_visible(), "불꽃은 잠깐")


func test_headshot_multiplies_damage() -> void:
	_arm("pistol")
	var z := _zombie("walker", 8.0)
	await physics_frames(3)
	var neck := z.head_bottom_y()
	assert_gt(neck - z.global_position.y, 0.6, "목 높이 %.2f" % (neck - z.global_position.y))
	_aim_at_height(8.0, neck + 0.15)
	var r := player.arms.try_shoot()
	await physics_frames(2)  # 총알이 닿을 때까지
	assert_eq(r["headshots"], 1, "머리")
	assert_almost(r["damage"], 68.0, 0.01, "머리 2배")
	assert_true(z.is_dead(), "워커(60)는 머리 한 발")


func test_cooldown_between_shots() -> void:
	_arm("pistol")
	_zombie("brute", 8.0)
	await physics_frames(3)
	_aim_at_height(8.0, 0.6)
	assert_true(player.arms.try_shoot()["fired"])
	assert_false(player.arms.try_shoot()["fired"], "연사 간격(0.3초) 중")
	assert_eq(player.arms.get_mag("pistol"), 11)
	await physics_frames(20)
	assert_true(player.arms.try_shoot()["fired"], "0.3초 뒤")


func test_shotgun_pellets_add_up_on_one_target() -> void:
	_arm("shotgun")
	var z := _zombie("brute", 4.0)
	await physics_frames(3)
	_aim_at_height(4.0, 0.7)
	var r := player.arms.try_shoot()
	await physics_frames(2)  # 총알이 닿을 때까지
	var g := ItemDB.get_gun("shotgun")
	assert_eq(r["hits"], 1, "한 좀비로 합산")
	assert_gt(r["damage"], float(g["damage"]) * 4.0 - 0.1, "가까우면 산탄 대부분 명중: %.0f" % r["damage"])
	assert_lt(r["damage"], float(g["damage"]) * float(g["pellets"]) * float(g["headshot"]) + 0.1)
	assert_almost(z.health, 200.0 - float(r["damage"]), 0.01, "피해 합이 그대로 들어감")
	assert_eq(player.arms.get_mag("shotgun"), 5)
	assert_true(noises.has(60.0), "산탄총 소리 60m")


func test_spread_scatters_far_pellets() -> void:
	# 같은 방향 산탄 8발: 멀리서는 퍼져서 일부만 맞는다(퍼짐이 0이면 모두 맞음)
	_arm("shotgun")
	var z := _zombie("brute", 25.0)
	await physics_frames(3)
	_aim_at_height(25.0, 0.9)
	var r := player.arms.try_shoot()
	await physics_frames(9)  # 총알이 닿을 때까지
	var g := ItemDB.get_gun("shotgun")
	assert_eq(r["hits"], 1)
	assert_lt(r["damage"], float(g["damage"]) * float(g["pellets"]) - 0.1, "25m에서는 일부 빗나감: %.0f" % r["damage"])
	assert_gt(z.health, 0.0)


func test_wall_blocks_bullets() -> void:
	_arm("pistol")
	var wall := TestHelpers.make_box_body(Vector3(6, 3, 0.4), Vector3(0, 1.5, -4))
	arena.add_child(wall)
	var z := _zombie("walker", 8.0)
	await physics_frames(3)
	_aim_at_height(8.0, 0.6)
	var r := player.arms.try_shoot()
	await physics_frames(6)  # 총알이 닿을 때까지
	assert_true(r["fired"])
	assert_eq(r["hits"], 0, "벽에 막힘")
	assert_almost(z.health, 60.0, 0.01)


func test_reload_moves_ammo_after_delay() -> void:
	_arm("pistol", 3, 20)
	assert_true(GameCommands.combat.request_reload(player))
	assert_true(player.arms.is_reloading())
	assert_false(GameCommands.combat.request_reload(player), "재장전 중 다시 안 됨")
	player.attack_cooldown_left = 0.0
	assert_false(player.arms.try_shoot()["fired"], "재장전 중 사격 안 됨(탄창에 남은 탄이 있어도)")
	assert_eq(player.arms.get_mag("pistol"), 3)
	await physics_frames(60)
	assert_eq(player.arms.get_mag("pistol"), 3, "1.5초 전에는 아직")
	await physics_frames(40)
	assert_false(player.arms.is_reloading())
	assert_eq(player.arms.get_mag("pistol"), 12)
	assert_eq(player.inventory.count_item("pistol_ammo"), 11, "인벤토리에서 모자란 9발만 이동")
	assert_false(GameCommands.combat.request_reload(player), "가득 차면 재장전 안 함")


func test_partial_reload_and_dry_fire() -> void:
	_arm("pistol", 0, 5)
	assert_true(GameCommands.combat.request_reload(player))
	await physics_frames(100)
	assert_eq(player.arms.get_mag("pistol"), 5, "있는 만큼만")
	assert_eq(player.inventory.count_item("pistol_ammo"), 0)
	player.arms.set_mag("pistol", 0)
	assert_false(GameCommands.combat.request_reload(player), "탄약 없음")
	var r := player.arms.try_shoot()
	assert_true(r["empty"], "빈 탄창 + 탄약 없음")
	assert_false(r["fired"])
	assert_true(notes.any(func(n: String) -> bool: return n.contains("탄약 없음")), "알림: %s" % [notes])


func test_empty_trigger_starts_reload() -> void:
	_arm("shotgun", 0, 3)
	var r := player.arms.try_shoot()
	assert_true(r["reloading"], "빈 탄창이면 자동 재장전")
	assert_false(r["fired"])
	assert_true(player.arms.is_reloading())


func test_switching_weapon_cancels_reload() -> void:
	_arm("pistol", 0, 20)
	player.inventory.add_item("pipe", 1)
	assert_true(GameCommands.combat.request_reload(player))
	GameCommands.items.request_equip(player, "pipe")
	assert_false(player.arms.is_reloading(), "무기 바꾸면 취소")
	await physics_frames(100)
	GameCommands.items.request_equip(player, "pistol")
	assert_eq(player.arms.get_mag("pistol"), 0, "탄이 옮겨지지 않음")
	assert_eq(player.inventory.count_item("pistol_ammo"), 20)


func test_gunshot_attracts_distant_zombie() -> void:
	_arm("pistol")
	var far := spawner.spawn("walker", Vector3(0, 0, 32), 5)  # 등 뒤 32m: 보이지 않음
	far.face(far.global_position + Vector3(0, 0, 1))
	await physics_frames(5)
	assert_true(far.state in [Zombie.State.IDLE, Zombie.State.WANDER], "처음엔 모름")
	_aim_at_height(8.0, 0.6)
	player.arms.try_shoot()
	assert_eq(far.state, Zombie.State.INVESTIGATE, "총소리를 듣고 찾아옴")


func test_melee_swing_noise_does_not_reach_far_zombie() -> void:
	player.inventory.add_item("fire_axe", 1)
	GameCommands.items.request_equip(player, "fire_axe")
	var far := spawner.spawn("walker", Vector3(0, 0, 32), 5)
	far.face(far.global_position + Vector3(0, 0, 1))
	await physics_frames(5)
	player.try_attack()
	assert_true(far.state in [Zombie.State.IDLE, Zombie.State.WANDER], "근접 무기는 조용함")


func test_new_melee_weapons() -> void:
	for id in ["knife", "barbed_bat", "fire_axe"]:
		player.inventory.add_item(id, 1)
		GameCommands.items.request_equip(player, id)
		var w := ItemDB.get_weapon(id)
		var z := spawner.spawn("brute", Vector3(0, 0, -1.4), 3)
		await physics_frames(3)
		player.attack_cooldown_left = 0.0
		player.stats.stamina = 100.0
		player.head.rotation.x = -0.3
		var r := player.try_attack()
		assert_true(r["hit"], "%s 명중" % id)
		assert_almost(z.health, 200.0 - float(w["damage"]), 0.01, "%s 피해" % id)
		z.deactivate()
	assert_eq(HarvestDB.power("tree", player.equipped_id), 3.0, "도끼 채집 3배")


func test_save_and_load_keep_magazine() -> void:
	_arm("pistol", 7)
	player.inventory.add_item("shotgun", 1)
	player.arms.set_mag("shotgun", 4)
	var data := player.save_state()
	player.arms.set_mag("pistol", 0)
	player.arms.set_mag("shotgun", 0)
	player.load_state(data)
	assert_eq(player.equipped_id, "pistol")
	assert_eq(player.arms.get_mag("pistol"), 7)
	assert_eq(player.arms.get_mag("shotgun"), 4)
	assert_false(player.arms.is_reloading())
	# 잘못된 세이브 값은 탄창 크기로 자른다
	data["gun_mag"] = {"pistol": 99, "pipe": 5}
	player.load_state(data)
	assert_eq(player.arms.get_mag("pistol"), 12)
	assert_false(player.arms.gun_mag.has("pipe"), "총이 아닌 것은 무시")


func test_held_gun_pose_and_recoil_return() -> void:
	await physics_frames(40)  # 바닥에 내려서 손이 가라앉을 때까지
	_arm("pistol")
	var rest := ModelLibrary.held_view("pistol")
	assert_lt(player.weapon_view.position.y, rest.origin.y - 0.1, "아래에서 꺼내 든다")
	await process_frames(70)
	assert_true(player.weapon_view.transform.is_equal_approx(rest), "총은 설정의 화면 자세")
	assert_gt(player.weapon_view.get_children().filter(func(c: Node) -> bool: return c.name.begins_with("Held")).size(), 0)
	_aim_at_height(8.0, 0.6)
	player.arms.try_shoot()
	await process_frames(2)
	assert_false(player.weapon_view.transform.is_equal_approx(rest), "반동")
	await process_frames(70)
	assert_true(player.weapon_view.transform.is_equal_approx(rest), "제자리로 %s vs %s" % [player.weapon_view.transform, rest])
	player.inventory.add_item("knife", 1)
	GameCommands.items.request_equip(player, "knife")
	await process_frames(70)
	assert_true(player.weapon_view.transform.is_equal_approx(ModelLibrary.held_view("knife")), "바꿔 든 무기의 자세")


func test_hud_shows_magazine_and_reload() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	_arm("pistol", 11, 24)
	await process_frames(1)
	var text: String = hud._equip_label.text
	assert_true(text.contains("권총") and text.contains("11/12") and text.contains("예비 24"), text)
	player.arms.set_mag("pistol", 0)
	GameCommands.combat.request_reload(player)
	assert_true(hud._equip_label.text.contains("재장전 중"), hud._equip_label.text)
	await physics_frames(100)
	assert_true(hud._equip_label.text.contains("12/12") and hud._equip_label.text.contains("예비 12"), hud._equip_label.text)
