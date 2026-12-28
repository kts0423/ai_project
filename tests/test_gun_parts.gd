## v0.86 총 부착물, 석궁, 던지는 창, 거리에 따른 피해.
extends TestCase

var made: Array[Node] = []
var player: Player
var drops: Node3D
var noises: Array = []


func before_each() -> void:
	_keep(TestHelpers.make_box_body(Vector3(300, 1, 300), Vector3(0, -0.5, 0)))
	drops = _keep(load("res://game/world/dynamic_pickups.gd").new())
	player = load(TestHelpers.PLAYER_SCENE).instantiate()
	player.use_device_input = false
	_keep(player)
	player.global_position = Vector3(0, 0.05, 0)
	GameCommands.combat.shoot_rng.seed = 86
	noises.clear()
	EventBus.noise_emitted.connect(_on_noise)
	await physics_frames(5)


func after_each() -> void:
	EventBus.noise_emitted.disconnect(_on_noise)
	for n in made:
		if is_instance_valid(n):
			n.queue_free()
	made.clear()
	Ragdoll.active.clear()


func _on_noise(_p: Vector3, r: float) -> void:
	noises.append(r)


func _keep(n: Node) -> Node:
	add_child(n)
	made.append(n)
	return n


func _arm(id: String, parts: Array = []) -> void:
	player.inventory.add_item(id, 1)
	GameCommands.items.request_equip(player, id)
	for p: String in parts:
		player.inventory.add_item(p, 1)
		assert_true(GameCommands.combat.request_fit(player, id, p), "%s + %s" % [id, p])
	if ItemDB.is_gun(id):
		player.arms.set_mag(id, int(player.arms.held_gun()["magazine"]))


func _zombie(at: Vector3, type := "walker") -> Zombie:
	var z: Zombie = load("res://game/zombies/zombie.tscn").instantiate()
	_keep(z)
	z.activate(type, at, 7)
	z.set_physics_process(false)
	return z


func _aim_at(p: Vector3) -> void:
	var to := p - player.get_eye_position()
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length())


func _flying() -> Array:
	return get_children().filter(func(n: Node) -> bool: return n is Arrow and not n.is_queued_for_deletion())


func _pickups(id: String) -> Array:
	return drops.get_children().filter(func(p: Node) -> bool: return p is Pickup and (p as Pickup).item_id == id and (p as Pickup).quantity > 0)


# --- 자료 ---

func test_every_part_has_mount_model_and_source() -> void:
	assert_eq(ItemDB.load_errors, PackedStringArray())
	ModelLibrary.held_parts("rifle")
	for gun in ItemDB.get_all_ids():
		for part: String in ItemDB.get_gun(gun).get("parts", {}):
			assert_true(GunKit.fits(gun, part), "%s %s" % [gun, part])
			assert_eq(ModelLibrary.fitted_parts(gun, [part]).size(), 1, "%s에 %s 자리" % [gun, part])
			assert_true(ItemDB.get_icon(part) != null, part)
			if GunKit.slot_of(part) == "mag":
				assert_gt(int(ItemDB.get_gun(gun)["parts"][part]["magazine"]), int(ItemDB.get_gun(gun)["magazine"]), gun)
	for id: String in ["suppressor", "sight_reddot", "sight_scope", "mag_extended"]:
		assert_eq(TechDB.unlocked_by("recipes", id), "gun_parts")
		assert_true(CraftingDB.is_hand_recipe(id), id)
	for id: String in ["crossbow", "bolt_wood", "bolt_iron"]:
		assert_eq(TechDB.unlocked_by("recipes", id), "crossbow")
	assert_eq(TechDB.validate(), PackedStringArray())
	var db: Node = load("res://game/items/item_db.gd").new()
	db.load_from_json_text('{"items": [{"id": "g", "gun": {"ammo": "g", "magazine": 1, "bolts": ["x"], "parts": {"y": {}}}}]}')
	var errors := "\n".join(db.load_errors)
	assert_true(errors.contains("없는 볼트 x") and errors.contains("없는 부착물 y") and errors.contains("speed"), errors)
	db.free()


# --- 부착물 ---

func test_suppressor_hushes_and_shortens_reach() -> void:
	_arm("rifle")
	var muzzle := ModelLibrary.fitted_muzzle("rifle", [])
	GameCommands.combat.request_shoot(player)
	assert_almost(noises.max(), 75.0, 0.01)
	noises.clear()
	player.attack_cooldown_left = 0.0
	player.inventory.add_item("suppressor", 1)
	assert_true(GameCommands.combat.request_fit(player, "rifle", "suppressor"))
	assert_eq(player.inventory.count_item("suppressor"), 0, "가방에서 총으로")
	GameCommands.combat.request_shoot(player)
	assert_almost(noises.max(), 24.0, 0.01, "소음기")
	assert_eq(str(player.arms.held_gun()["sound"]), "rifle_suppressed")
	assert_true(Sfx.has_sound("rifle_suppressed"))
	assert_lt(ModelLibrary.fitted_muzzle("rifle", ["suppressor"]).z, muzzle.z - 0.1, "총구가 앞으로")
	assert_lt(float(player.arms.held_gun()["falloff"][0]), float(ItemDB.get_gun("rifle")["falloff"][0]))
	assert_eq(float(ItemDB.get_gun("rifle")["noise"]), 75.0, "원래 수치는 그대로")
	assert_true(GameCommands.combat.request_unfit(player, "rifle", "muzzle"))
	assert_eq(player.inventory.count_item("suppressor"), 1)
	assert_eq(float(player.arms.held_gun()["noise"]), 75.0)


func test_sights_change_aim() -> void:
	_arm("rifle", ["sight_reddot"])
	player.aiming.held = true
	await physics_frames(40)
	assert_true(player.aiming.shows_dot(player.arms.aim_spec()) and not player.sight.is_scoped())
	assert_lt(float(player.arms.aim_spec()["spread"]), 0.12)
	player.inventory.add_item("sight_scope", 1)
	assert_true(GameCommands.combat.request_fit(player, "rifle", "sight_scope"))
	assert_eq(player.inventory.count_item("sight_reddot"), 1, "있던 것은 가방으로")
	await physics_frames(40)
	assert_true(player.sight.is_scoped() and not player.aiming.shows_dot(player.arms.aim_spec()))
	assert_almost(player.camera.fov, GunAim.zoom_fov(player.sight.base_fov, 3.0), 0.5)
	assert_false(GameCommands.combat.request_fit(player, "rifle", "sight_scope"), "가방에 없으면 달 수 없음")
	player.inventory.add_item("sight_scope", 1)
	assert_false(GameCommands.combat.request_fit(player, "pistol", "sight_scope"), "맞지 않는 총")


func test_big_magazine_and_leftover_rounds() -> void:
	_arm("pistol", ["mag_extended"])
	player.arms.set_mag("pistol", 0)
	player.inventory.add_item("pistol_ammo", 40)
	assert_true(GameCommands.combat.request_reload(player))
	assert_almost(player.arms.reload_left, 1.5 * 1.15, 0.03)
	await physics_frames(120)
	assert_eq(player.arms.get_mag("pistol"), 18)
	assert_eq(player.inventory.count_item("pistol_ammo"), 22)
	assert_true(GameCommands.combat.request_unfit(player, "pistol", "mag"))
	assert_eq(player.arms.get_mag("pistol"), 12)
	assert_eq(player.inventory.count_item("pistol_ammo"), 28, "넘친 탄은 가방으로")


func test_parts_stay_when_gun_leaves() -> void:
	_arm("smg", ["suppressor", "sight_reddot", "mag_extended"])
	assert_eq(player.arms.get_mag("smg"), 45)
	player.inventory.add_item("smg", 1)
	GameCommands.items.request_drop(player, player.inventory.first_slot_of("smg"))
	assert_eq(player.arms.kit.parts_of("smg").size(), 3, "한 자루가 남아 있으면 그대로")
	GameCommands.items.request_drop(player, player.inventory.first_slot_of("smg"))
	assert_eq(player.arms.kit.fitted, {})
	for id: String in ["suppressor", "sight_reddot", "mag_extended"]:
		assert_eq(player.inventory.count_item(id), 1, id)
	assert_eq(player.arms.get_mag("smg"), 30)
	assert_eq(player.inventory.count_item("pistol_ammo"), 15)


func test_full_bag_drops_parts_on_ground() -> void:
	_arm("pistol", ["suppressor"])
	while player.inventory.used_slots() < player.inventory.slot_count:
		player.inventory.add_item("pipe", 1)
	assert_true(GameCommands.combat.request_unfit(player, "pistol", "muzzle"))
	assert_eq(_pickups("suppressor").size(), 1, "자리가 없으면 바닥에")


func test_use_from_bag_and_swap() -> void:
	player.inventory.add_item("suppressor", 1)
	assert_eq(GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("suppressor")), "", "총이 없으면 그대로")
	assert_eq(player.inventory.count_item("suppressor"), 1)
	player.inventory.add_item("pistol", 1)
	_arm("rifle")
	assert_eq(GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("suppressor")), "fitted")
	assert_eq(player.arms.kit.get_part("rifle", "muzzle"), "suppressor", "든 총에 먼저")
	player.inventory.add_item("suppressor", 1)
	GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("suppressor"))
	assert_eq(player.arms.kit.get_part("pistol", "muzzle"), "suppressor", "다음은 빈 총에")


func test_save_and_load_parts_and_bolt() -> void:
	_arm("rifle", ["sight_scope", "mag_extended"])
	_arm("crossbow")
	player.arms.loaded_bolt = "bolt_iron"
	var data: Dictionary = JSON.parse_string(JSON.stringify(player.save_state()))
	player.arms.kit.from_dict({"pistol": {"muzzle": "suppressor"}})
	player.load_state(data)
	assert_eq(player.arms.kit.fitted, {"rifle": {"sight": "sight_scope", "mag": "mag_extended"}})
	assert_eq(player.arms.get_mag("rifle"), 10)
	assert_eq(player.arms.loaded_bolt, "bolt_iron")
	assert_eq(player.inventory.count_item("suppressor"), 0, "앞 판의 부착물이 섞이지 않음")
	data["gun_parts"] = {"rifle": {"muzzle": "mag_extended", "sight": "nope"}, "pistol": {"muzzle": "suppressor"}, "x": 3}
	player.load_state(data)
	assert_eq(player.arms.kit.fitted, {}, "맞지 않는 것은 버림")
	assert_eq(player.arms.get_mag("rifle"), 5)
	data.erase("gun_parts")
	data.erase("bolt")
	player.load_state(data)
	assert_eq(player.arms.kit.fitted, {})


func test_death_bag_keeps_parts() -> void:
	var bags := DeathBags.new()
	_keep(bags)
	bags.drop_on_death = true
	_arm("pistol", ["suppressor"])
	player.apply_damage(9999.0)
	await physics_frames(2)
	assert_eq(bags.bags().size(), 1)
	var ids := bags.bags()[0].items.map(func(s: Dictionary) -> String: return s["id"])
	assert_true(ids.has("pistol") and ids.has("suppressor"), str(ids))
	assert_true(player.inventory.is_empty())


# --- 거리별 피해 ---

func test_damage_falls_with_distance() -> void:
	var g := ItemDB.get_gun("pistol")
	assert_eq(GunKit.reach_ratio(g, 5.0), 1.0)
	assert_almost(GunKit.reach_ratio(g, 30.0), 0.75, 0.001)
	assert_almost(GunKit.reach_ratio(g, 59.0), 0.5, 0.001)
	assert_eq(GunKit.reach_ratio({}, 59.0), 1.0)
	_arm("pistol")
	player.aiming.amount = 1.0
	var dealt: Array = []
	for d: float in [6.0, 40.0]:
		var z := _zombie(Vector3(0, 0, -d), "brute")
		await physics_frames(3)
		_aim_at(Vector3(0, 1.0, -d))
		var got := 0.0
		for i in 12:  # 먼 곳에서는 퍼져서 빗나가기도 한다
			player.attack_cooldown_left = 0.0
			player.arms.set_mag("pistol", 12)
			var shot := GameCommands.combat.request_shoot(player)
			await physics_frames(9)  # 총알이 닿을 때까지
			if shot["hits"] > 0 and shot["headshots"] == 0:
				got = float(shot["damage"])
				break
		dealt.append(got)
		z.queue_free()
		await physics_frames(2)
	assert_gt(dealt[0], 0.0)
	assert_almost(dealt[1] / dealt[0], GunKit.reach_ratio(g, 40.0), 0.03, str(dealt))


# --- 석궁 ---

func test_crossbow_loads_shoots_and_bolt_sticks() -> void:
	_arm("crossbow")
	player.arms.set_mag("crossbow", 0)
	player.inventory.add_item("bolt_wood", 5)
	_keep(TestHelpers.make_box_body(Vector3(6, 6, 0.6), Vector3(0, 2, -20.3)))
	assert_true(player.arms.try_shoot()["reloading"], "빈 석궁은 당기기 시작")
	await physics_frames(100)
	assert_eq(player.arms.get_mag("crossbow"), 0, "2.6초 전")
	await physics_frames(70)
	assert_eq(player.arms.get_mag("crossbow"), 1)
	assert_eq(player.arms.loaded_bolt, "bolt_wood")
	assert_eq(player.inventory.count_item("bolt_wood"), 4)
	player._process(0.016)
	assert_eq(player.view_model.crossbow.pulled, 1.0, "시위가 걸림")
	assert_eq(player.view_model.crossbow.bolt, "bolt_wood")
	player.aiming.held = true
	await physics_frames(40)
	noises.clear()
	assert_true(player.arms.try_shoot()["fired"])
	assert_lt(noises.max(), 10.0, "조용함")
	assert_false(player.arms.is_muzzle_flash_visible(), "불꽃 없음")
	var bolt: Arrow = _flying()[0]
	bolt.spec = bolt.spec.duplicate()
	bolt.spec["break"] = 0.0
	player._process(0.016)
	assert_eq(player.view_model.crossbow.pulled, 0.0)
	await physics_frames(40)
	assert_eq(_pickups("bolt_wood").size(), 1, "벽에 박혀 주울 수 있음")
	assert_gt(_pickups("bolt_wood")[0].global_position.y, 0.6, "거의 곧게 날아감")


func test_crossbow_swaps_bolts() -> void:
	_arm("crossbow")
	player.arms.set_mag("crossbow", 0)
	player.inventory.add_item("bolt_wood", 2)
	GameCommands.combat.request_reload(player)
	await physics_frames(165)
	assert_eq(player.arms.loaded_bolt, "bolt_wood")
	assert_false(GameCommands.combat.request_switch_bolt(player), "다른 볼트가 없음")
	player.inventory.add_item("bolt_iron", 3)
	assert_true(GameCommands.combat.request_switch_bolt(player))
	assert_eq(player.inventory.count_item("bolt_wood"), 2, "들어 있던 것은 돌아옴")
	await physics_frames(165)
	assert_eq(player.arms.loaded_bolt, "bolt_iron")
	assert_eq(player.inventory.count_item("bolt_iron"), 2)
	var z := _zombie(Vector3(0, 0, -8), "brute")
	await physics_frames(3)
	_aim_at(Vector3(0, 1.0, -8))
	player.aiming.amount = 1.0
	var hp := z.health
	player.arms.try_shoot()
	await physics_frames(20)
	assert_almost(hp - z.health, 108.0, 12.0, "쇠 볼트의 피해")


# --- 던지는 창 ---

func test_spear_stabs_or_flies() -> void:
	_arm("spear")
	assert_true(player.try_attack()["attacked"], "그냥 누르면 찌름")
	assert_eq(_flying().size(), 0)
	await physics_frames(60)
	_keep(TestHelpers.make_box_body(Vector3(6, 6, 0.6), Vector3(0, 2, -10.3)))
	await physics_frames(2)
	player.aiming.held = true
	assert_false(player.try_attack()["attacked"], "아직 덜 들어 올림")
	await physics_frames(30)
	assert_true(player.try_attack()["attacked"])
	assert_eq(player.inventory.count_item("spear"), 0)
	assert_eq(player.equipped_id, "", "하나뿐이면 맨손")
	await physics_frames(40)
	var stuck := _pickups("spear")
	assert_eq(stuck.size(), 1)
	assert_true(stuck[0].stuck)
	assert_eq(stuck[0].durability, 106, "한 번에 4 닳음")
	assert_almost(stuck[0].global_position.z, -10.16, 0.05, "촉이 박힘")
	drops.load_state(JSON.parse_string(JSON.stringify(drops.save_state())))
	await physics_frames(2)
	assert_true(_pickups("spear")[0].stuck and _pickups("spear")[0].durability == 106, "저장해도 박힌 채")
	GameCommands.gather.request_pickup(player, _pickups("spear")[0])


func test_spear_lodges_and_returns_with_wear() -> void:
	_arm("spear")
	player.inventory.set_durability(player.inventory.first_slot_of("spear"), 50)
	var z := _zombie(Vector3(0, 0, -7), "brute")
	await physics_frames(3)
	_aim_at(Vector3(0, 1.1, -7))
	player.aiming.amount = 1.0
	var hp := z.health
	assert_true(GameCommands.combat.request_hurl(player) != null)
	await physics_frames(30)
	assert_gt(hp - z.health, 50.0)
	assert_eq(z.lodged, {"spear": 1})
	var saved: Dictionary = JSON.parse_string(JSON.stringify(z.save_state()))
	z._clear_arrows()
	z.load_state(saved)
	assert_eq(z.lodged, {"spear": 1})
	z.take_damage(9999.0, player)
	await physics_frames(2)
	assert_eq(_pickups("spear").size(), 1)
	assert_eq(_pickups("spear")[0].durability, 46)


func test_worn_out_spear_breaks_on_hit() -> void:
	_arm("spear")
	player.inventory.set_durability(player.inventory.first_slot_of("spear"), 3)
	player.head.rotation.x = -0.6
	assert_true(GameCommands.combat.request_hurl(player) != null)
	await physics_frames(40)
	assert_eq(_pickups("spear").size() + _flying().size(), 0, "부서져 없어짐")


# --- 화면 ---

func test_bag_row_fits_and_removes() -> void:
	var row := GunPartsRow.new()
	_keep(row)
	_arm("shotgun")
	player.inventory.add_item("mag_extended", 1)
	row.show_for(player, "shotgun")
	assert_true(row.visible)
	assert_false((row._cells["muzzle"] as Button).visible, "산탄총은 총구 자리 없음")
	assert_true((row._cells["sight"] as Button).disabled, "달 것이 가방에 없음")
	var pieces := func() -> int: return player.view_model.weapon.get_children().filter(func(c: Node) -> bool: return c.name.begins_with("Held")).size()
	var plain: int = pieces.call()
	(row._cells["mag"] as Button).pressed.emit()
	assert_eq(player.arms.kit.get_part("shotgun", "mag"), "mag_extended")
	assert_eq(pieces.call(), plain + 1, "손에 든 총에도 보임")
	(row._cells["mag"] as Button).pressed.emit()
	assert_eq(player.inventory.count_item("mag_extended"), 1)
	row.show_for(player, "pipe")
	assert_false(row.visible)
