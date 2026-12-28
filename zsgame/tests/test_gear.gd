## v0.37 방어구: 입고 벗기, 부위별 막기와 닳음, 출혈·감염 막기, 추위·비, 걸음, 수리, 저장, 인벤토리 옆 창.
extends TestCase

const PLATE: Array[String] = ["metal_helmet", "metal_vest", "metal_bracers", "metal_leg_guards", "work_boots"]
const WARM: Array[String] = ["beanie", "padded_jacket", "work_gloves", "padded_pants", "work_boots"]

var arena: Node3D
var player: Player
var spawner: ZombieSpawner
var notes: Array[String] = []


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	player.gear.rng.seed = 7
	notes.clear()
	EventBus.notification.connect(_on_note)
	await physics_frames(5)


func after_each() -> void:
	EventBus.notification.disconnect(_on_note)
	WorldTime.force_weather("clear")


func _on_note(text: String) -> void:
	notes.append(text)


func _noted(part: String) -> bool:
	return notes.any(func(n: String) -> bool: return n.contains(part))


func _dress(ids: Array[String]) -> void:
	for id in ids:
		player.gear.put_on({"id": id})


func _give(id: String, dur := 0) -> int:
	player.inventory.add_item(id, 1, [dur] if dur > 0 else [])
	return player.inventory.first_slot_of(id)


func test_data() -> void:
	assert_eq(ItemDB.load_errors, PackedStringArray(), "아이템 데이터")
	assert_eq(TechDB.validate(), PackedStringArray(), "기술 데이터")
	var per_slot := {}
	for id in ItemDB.get_all_ids():
		var w := ItemDB.get_wear(id)
		if w.is_empty():
			continue
		per_slot[w["slot"]] = int(per_slot.get(w["slot"], 0)) + 1
		assert_true(WornGear.SLOTS.has(w["slot"]), id)
		assert_eq(ItemDB.get_max_stack(id), 1, id)
		assert_gt(ItemDB.get_max_durability(id), 0.0, id)
		assert_false(ItemDB.is_handy(id), id + ": 빠른 칸을 차지하지 않음")
		for type: String in w["protect"]:
			assert_true(WornGear.DAMAGE_TYPES.has(type), "%s: %s" % [id, type])
		for part: String in w.get("covers", {}):
			assert_true(WornGear.SLOTS.has(part), "%s: %s" % [id, part])
		var hand := CraftingDB.is_hand_recipe(id)
		assert_true(hand or _is_loot(id), id + ": 만들거나 주울 수 있음")
	for slot in WornGear.SLOTS:
		assert_gt(per_slot.get(slot, 0), 0.0, slot + " 칸에 입을 것이 있음")
	var hits: Dictionary = player.gear.cfg["hits"]
	for hit: String in hits:
		assert_true(WornGear.DAMAGE_TYPES.has(hits[hit]["type"]), hit)
		for part: String in hits[hit]["parts"]:
			assert_true(WornGear.SLOTS.has(part), "%s: %s" % [hit, part])


func _is_loot(id: String) -> bool:
	for table: String in LootDB.get_table_ids():
		for e: Dictionary in LootDB.table_entries(table):
			if e["item"] == id:
				return true
	return false


# --- 입고 벗기 ---

func test_wear_swap_and_take_off() -> void:
	var slot := _give("padded_jacket", 50)
	assert_gt(slot, Inventory.HOTBAR_SLOTS - 1, "가방 칸으로 들어감")
	assert_eq(GameCommands.items.request_use_slot(player, slot), "worn")
	assert_eq(player.gear.get_worn("body"), {"id": "padded_jacket", "dur": 50}, "닳은 정도 그대로")
	assert_true(player.inventory.is_slot_empty(slot), "인벤토리에서 빠짐")
	var vest := _give("metal_vest")
	assert_eq(GameCommands.items.request_use_slot(player, vest), "worn")
	assert_eq(player.gear.worn_id("body"), "metal_vest")
	assert_eq(player.inventory.get_slot(vest)["id"], "padded_jacket", "입고 있던 것은 그 칸으로")
	assert_eq(player.inventory.get_durability(vest), 50)
	assert_true(GameCommands.items.request_take_off(player, "body"))
	assert_eq(player.gear.worn_id("body"), "")
	assert_eq(player.inventory.count_item("metal_vest"), 1)
	assert_false(GameCommands.items.request_take_off(player, "body"), "벗을 것이 없음")
	# 자리가 없으면 벗지 못한다
	GameCommands.items.request_wear(player, player.inventory.first_slot_of("metal_vest"))
	player.inventory.add_item("pipe", 24)
	assert_false(GameCommands.items.request_take_off(player, "body"))
	assert_eq(player.gear.worn_id("body"), "metal_vest", "그대로 입고 있음")
	assert_true(_noted("자리가 없어"))
	assert_false(GameCommands.items.request_wear(player, player.inventory.first_slot_of("pipe")), "입는 물건이 아님")


# --- 막기 ---

func test_absorb_by_part_and_wear_down() -> void:
	var g := player.gear
	assert_eq(g.absorb(10.0, "bite")["damage"], 10.0, "맨몸은 그대로")
	_dress(["metal_vest"])
	assert_almost(g.protection("body", "claw"), 0.5, 0.001)
	assert_eq(g.protection("head", "claw"), 0.0, "덮지 않은 부위")
	var hit_body := 0
	var total := 0.0
	for i in 300:
		var res := g.absorb(1.0, "bite")
		total += res["blocked"]
		if res["part"] == "body":
			hit_body += 1
			assert_almost(res["damage"], 0.5, 0.001)
			assert_true(res["hard"])
		else:
			assert_almost(res["damage"], 1.0, 0.001, "다른 부위는 그대로: " + res["part"])
	assert_gt(hit_body, 85.0, "몸통을 40% 정도 맞음")
	assert_lt(hit_body, 155.0)
	assert_almost(ItemDB.get_max_durability("metal_vest") - g.get_worn("body")["dur"], total, 1.01, "막은 만큼 닳음")
	# 겹침: 재킷 소매(60%)와 장갑
	_dress(["padded_jacket", "work_gloves"])
	assert_almost(g.protection("hands", "claw"), 1.0 - (1.0 - 0.2 * 0.6) * (1.0 - 0.2), 0.001)
	# 폭발은 온몸이 나눠 받는다
	var blast := g.absorb(100.0, "blast")
	assert_lt(blast["damage"], 100.0)
	assert_gt(blast["damage"], 85.0)
	assert_eq(g.absorb(100.0, "")["damage"], 100.0, "모르는 방식은 못 막음")


func test_breaks_and_warns() -> void:
	_dress(["metal_vest"])
	player.gear.get_worn("body")["dur"] = 72  # 경고 기준(68) 바로 위
	while not _noted("거의 망가졌습니다") and notes.size() < 3 and not player.gear.is_empty():
		player.stats.health = 100.0
		player.apply_damage(4.0, false, false, "bite")
	assert_true(_noted("철판 조끼: 거의 망가졌습니다"))
	player.gear.get_worn("body")["dur"] = 3
	for i in 60:
		player.stats.health = 100.0
		player.apply_damage(20.0, false, false, "bite")
		if player.gear.is_empty():
			break
	assert_true(player.gear.is_empty(), "다 닳으면 없어짐")
	assert_true(_noted("철판 조끼: 부서졌습니다"))


func test_plate_against_real_zombie() -> void:
	var lost := {}
	for dressed: bool in [false, true]:
		if dressed:
			_dress(PLATE)
		player.global_position = Vector3.ZERO
		player.stats.reset()
		var z := spawner.spawn("walker", Vector3(0, 0.05, -1.2), 31)
		z.state = Zombie.State.CHASE
		var hits := [0, 0.0]
		var count := func(a: float) -> void:
			hits[0] += 1
			hits[1] += a
		EventBus.player_damaged.connect(count)
		for i in 1200:
			player.stats.bleeding = false
			player.stats.infection = 0.0
			await get_tree().physics_frame
			if hits[0] >= 4:
				break
		EventBus.player_damaged.disconnect(count)
		assert_eq(hits[0], 4, "좀비가 네 번 때림")
		lost[dressed] = hits[1]
		z.deactivate()
		await physics_frames(2)
	assert_almost(lost[false], 40.0, 0.01, "맨몸")
	assert_lt(lost[true], 32.0, "철판을 두르면 덜 다침(발만 맞아도 25%)")
	assert_lt(player.gear.condition("body") + player.gear.condition("head") + player.gear.condition("hands") + player.gear.condition("legs") + player.gear.condition("feet"), 5.0, "닳음")


func test_guard_keeps_out_infection() -> void:
	var counts := {}
	for dressed: bool in [false, true]:
		if dressed:
			_dress(PLATE)
		var bitten := 0
		for i in 200:
			player.stats.reset()
			for slot in WornGear.SLOTS:
				player.gear.repair(slot, 1.0)
			player.apply_damage(1.0, true, true, "bite")
			bitten += 1 if player.stats.is_infected() else 0
		counts[dressed] = bitten
	assert_eq(counts[false], 200, "맨몸은 공격자가 정한 그대로")
	assert_gt(counts[true], 35.0)
	assert_lt(counts[true], 95.0, "약 70%를 막음")


func test_fall_blast_and_acid_use_gear() -> void:
	player.apply_damage(30.0, false, false, "fall")
	assert_almost(player.stats.health, 70.0, 0.1)
	_dress(["work_boots"])
	player.stats.reset()
	player.apply_damage(30.0, false, false, "fall")
	assert_almost(player.stats.health, 100.0 - 30.0 * (1.0 - 0.6 * 0.35 - 0.4 * 0.35 * 0.2), 0.1, "작업화가 떨어질 때 덜 다치게")
	player.stats.reset()
	_dress(PLATE)
	AreaHit.damage_player(player, player.global_position + Vector3(0, AreaHit.PLAYER_CENTER, 0), 4.0, 40.0, "blast")
	assert_lt(player.stats.health, 81.0)
	assert_gt(player.stats.health, 70.0, "폭발 약 35% 막음")


# --- 추위·비·걸음 ---

func test_cold_and_rain() -> void:
	var g := player.gear
	assert_eq(g.felt_temperature(2.0, 12.0), 2.0)
	_dress(["padded_jacket"])
	assert_almost(g.felt_temperature(2.0, 12.0), 9.0, 0.001)
	assert_almost(g.felt_temperature(8.0, 12.0), 12.0, 0.001, "덥게 만들지는 않음")
	assert_eq(g.felt_temperature(25.0, 12.0), 25.0)
	assert_almost(g.felt_temperature(2.0, 12.0, 1.0), 2.0 + 7.0 * 0.4, 0.001, "흠뻑 젖으면 덜 따뜻함")
	_dress(WARM)
	# 밤의 높은 산(-3도)에 한 시간(600초): 맨몸은 저체온, 껴입으면 멀쩡
	var bare := SurvivalStats.new()
	var warm := SurvivalStats.new()
	for i in 600:
		bare.tick(1.0, false, -3.0)
		warm.tick(1.0, false, g.felt_temperature(-3.0, 12.0))
	assert_true(bare.is_cold(), "%.1f" % bare.body_temp)
	assert_false(warm.is_cold(), "%.1f" % warm.body_temp)
	WorldTime.force_weather("rain")
	for slot in WornGear.SLOTS:
		g.take_off(slot)
	assert_almost(player.senses.wetness(), 1.0, 0.001, "비에 젖음")
	_dress(["raincoat"])
	assert_almost(player.senses.wetness(), 0.2, 0.001)
	_dress(["work_boots", "hard_hat"])
	assert_almost(player.senses.wetness(), 0.0, 0.001, "비옷·안전모·작업화면 안 젖음")
	player.water.wet_left = 5.0
	assert_almost(player.senses.wetness(), 1.0, 0.001, "물에 빠지면 비옷도 소용없음")


func test_heavy_plate_slows() -> void:
	assert_eq(player.gear.speed_multiplier(), 1.0)
	_dress(PLATE)
	assert_almost(player.gear.speed_multiplier(), 0.89, 0.001)
	player.move_input = Vector2(0, 1)
	await physics_frames(60)
	assert_almost(Vector2(player.velocity.x, player.velocity.z).length(), player.walk_speed * 0.89, 0.05)
	player.move_input = Vector2.ZERO


# --- 수리·저장 ---

func test_repair_kit_fixes_worn_gear() -> void:
	_dress(["metal_vest", "work_boots"])
	player.gear.get_worn("body")["dur"] = 100
	player.gear.get_worn("feet")["dur"] = 150
	player.inventory.add_item("repair_kit", 3)
	var kit := player.inventory.first_slot_of("repair_kit")
	var ratio := float(ItemDB.get_use_effects("repair_kit")["repair"])
	assert_eq(GameCommands.items.request_use_slot(player, kit), "used", "빈손이면 가장 닳은 방어구")
	assert_eq(player.gear.get_worn("body")["dur"], 100 + ceili(340 * ratio))
	assert_eq(player.inventory.count_item("repair_kit"), 2)
	# 손에 든 것이 닳았으면 그것부터
	player.inventory.add_item("pipe", 1, [20])
	GameCommands.items.request_equip(player, "pipe")
	GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("repair_kit"))
	assert_gt(player.inventory.get_durability(player.inventory.first_slot_of("pipe")), 20.0)
	assert_eq(player.gear.get_worn("feet")["dur"], 150)
	player.inventory.set_durability(player.inventory.first_slot_of("pipe"), 9999)
	for slot in WornGear.SLOTS:
		player.gear.repair(slot, 1.0)
	assert_eq(GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("repair_kit")), "", "모두 멀쩡하면 안 씀")
	assert_eq(player.inventory.count_item("repair_kit"), 1)


func test_save_and_old_save() -> void:
	_dress(PLATE)
	player.gear.get_worn("legs")["dur"] = 33
	var data: Dictionary = JSON.parse_string(JSON.stringify(player.save_state()))
	var worn := player.gear.to_dict()
	for slot in WornGear.SLOTS:
		player.gear.take_off(slot)
	player.load_state(data)
	assert_eq(player.gear.to_dict(), worn, "입은 것과 닳은 정도")
	data.erase("gear")
	player.load_state(data)
	assert_true(player.gear.is_empty(), "예전 저장은 아무것도 안 입음")
	player.gear.from_dict({"head": {"id": "metal_vest", "dur": 5}, "body": {"id": "no_such"}, "feet": 3})
	assert_true(player.gear.is_empty(), "칸이 안 맞거나 없는 물건은 버림")


# --- 화면 ---

func test_hands_show_worn_colors() -> void:
	var skel: Skeleton3D = player.view_model.arms["right"].skel
	assert_true(ArmMesh.part(skel, "Palm").visible and ArmMesh.part(skel, "Fore").visible, "맨손에 걷은 소매")
	_dress(["work_gloves", "padded_jacket"])
	var look := player.gear.look()
	for case: Array in [["Glove", "glove"], ["Sleeve", "sleeve"]]:
		var part := ArmMesh.part(skel, case[0])
		assert_true(part.visible, "%s가 보임" % case[0])
		assert_eq((part.material_override as ShaderMaterial).get_shader_parameter("dye"), look[case[1]], "입은 것의 색")
	assert_false(ArmMesh.part(skel, "Palm").visible or ArmMesh.part(skel, "Fore").visible, "맨살이 남지 않음")
	player.gear.take_off("hands")
	player.gear.take_off("body")
	assert_true(ArmMesh.part(skel, "Palm").visible and ArmMesh.part(skel, "Rolled").visible, "벗으면 원래대로")
	assert_false(ArmMesh.part(skel, "Glove").visible or ArmMesh.part(skel, "Sleeve").visible)


func test_panel_lists_and_takes_off() -> void:
	var hud: CanvasLayer = load("res://game/ui/hud.gd").new()
	add_child(hud)
	await process_frames(2)
	hud.set_inventory_open(true)
	assert_true(hud.bag.gear_panel.visible)
	assert_eq(hud.bag.gear_panel.lines()[0], "머리: 없음")
	var slot := _give("metal_helmet")
	hud.bag.inv_list.select(slot)
	hud.bag._refresh_inv_detail()
	assert_true(hud.bag._inv_detail.text.contains("좀비 공격 −50%"), hud.bag._inv_detail.text)
	hud.bag._on_inventory_activated(slot)
	assert_eq(hud.bag.gear_panel.lines()[0], "머리: 철판 투구  100%")
	assert_almost(hud.bag.gear_panel.figure._shield["head"], 0.5, 0.001)
	hud.bag.gear_panel.list.item_activated.emit(0)
	assert_eq(player.gear.worn_id("head"), "", "더블클릭으로 벗음")
	assert_eq(hud.bag.gear_panel.lines()[0], "머리: 없음")
	assert_eq(player.inventory.count_item("metal_helmet"), 1)
	hud.set_inventory_open(false)
	assert_false(hud.bag.gear_panel.visible)
	hud.queue_free()
