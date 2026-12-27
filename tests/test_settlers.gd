## v0.68: 생존자를 기지로 부르기 — 조건, 여섯 가지 일, 끼니와 잠, 위험, 창, 저장.
extends TestCase

const SLOT := "unit_test_settlers"

var arena: Node3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var sys: SettlerSystem
var reg: SurvivorRegistry
var town: Survivor
var bed: StructurePiece
var store: FactorySim.Machine


func after_each() -> void:
	if is_instance_valid(arena):
		arena.free()
	arena = null
	SaveSystem.delete_save(SLOT)


## 기지: 플레이어 침대(-6, 0)와 빈 침대(0, 0), 보관함(4, 0). 마을 생존자는 (20, 15).
func _base(items := {}, bodies := false, walls: Array = []) -> void:
	var a := TestHelpers.make_nav_arena(self, walls.map(func(w: Array) -> Node: return TestHelpers.make_box_body(w[0], w[1])), 90.0)
	arena = a["root"]
	player = a["player"]
	reg = SurvivorRegistry.new()
	arena.add_child(reg)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	sys = SettlerSystem.new()
	sys.bodies_allowed = bodies
	arena.add_child(sys)
	town = Survivor.new()
	town.setup("t_s", 7, Vector2(0, 1))
	town.position = Vector3(20, 0, 15)
	arena.add_child(town)
	var own := _put("bed", Vector3(-6, 0, 0))
	player.waking.home_bed = own.piece_id
	bed = _put("bed", Vector3.ZERO)
	store = fs.sim.get_machine(_put("storage", Vector3(4, 0, 0)).piece_id)
	for id: String in items:
		fs.sim.insert(store, id, items[id])
	player.global_position = Vector3(0, 0.1, 9)
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 5000:
		await get_tree().physics_frame
		var map := player.get_world_3d().navigation_map
		if NavigationServer3D.map_get_iteration_id(map) > 0 and NavigationServer3D.map_get_closest_point_owner(map, Vector3(5, 0, 5)) == (a["region"] as NavigationRegion3D).get_rid():
			break


func _put(type: String, at: Vector3, tier := "") -> StructurePiece:
	return bs.place(type, Transform3D(Basis(), at), 1.0, tier, 0, true)


func _machine(type: String, at: Vector3) -> FactorySim.Machine:
	return fs.sim.get_machine(_put(type, at).piece_id)


func _settler(job: String, role := "trader") -> Settler:
	var s := Settler.new()
	s.key = "t_%d" % sys.people.size()
	s.character = "lis"
	s.role = role
	s.job = job
	s.health = 120.0
	s.fed = 500.0
	sys._give_bed(s, sys.free_beds()[0])
	s.pos = s.home + Vector3(1, 0, 0)
	sys.people.append(s)
	return s


## 몸 없이 sec초를 보낸다(기계도 함께). keep_fed = 끼니 걱정 없이.
func _pass(sec: float, keep_fed := true) -> void:
	for i in int(sec * 2.0):
		if keep_fed:
			for s in sys.people:
				s.fed = 500.0
		fs.advance(0.5)
		sys.skip(0.5)


func _have(item: String) -> int:
	return int(store.inputs.get(item, 0))


## 보관함·기계·손에 있는 이 아이템의 합.
func _all(item: String) -> int:
	var n := 0
	for m: FactorySim.Machine in fs.sim.machines.values():
		n += int(m.inputs.get(item, 0)) + int(m.outputs.get(item, 0))
	for s in sys.people:
		n += int(s.carry.get(item, 0))
	return n


func _until(cond: Callable, sec: float) -> float:
	for i in int(sec * 60.0):
		if cond.call():
			return i / 60.0
		await get_tree().physics_frame
	return -1.0


# ---------------------------------------------------------------- 자료

func test_data_and_actions_are_valid() -> void:
	assert_true(SettlerDB.validate().is_empty(), ", ".join(SettlerDB.validate()))
	for a: String in SettlerBody.ANIMS.values():
		assert_true(People.library().has_animation(a), "동작 " + a)
	var good := SettlerDB.cfg()
	var bad := good.duplicate(true)
	bad["farm"]["waters"] = ["no_such"]
	bad["perks"]["medic"] = ["juggle"]
	SettlerDB._cfg = bad
	assert_eq(SettlerDB.validate().size(), 2, "틀린 자료를 잡음")
	SettlerDB._cfg = good


# ---------------------------------------------------------------- 부르기

func test_invite_needs_friendship_a_bed_and_food() -> void:
	await _base()
	assert_true(sys.invite_block(town).contains("0/3"), "먼저 친해져야 함")
	player.global_position = town.global_position + Vector3(0, 0, 1.5)
	for i in 3:
		player.inventory.clear()
		for item: String in town.offers()[0]["give"]:
			player.inventory.add_item(item, int(town.offers()[0]["give"][item]))
		assert_true(GameCommands.people.request_trade(player, town, 0), "교환")
	assert_true(sys.invite_block(town).contains("음식"), sys.invite_block(town))
	assert_false(GameCommands.people.request_invite(player, town), "음식이 없으면 안 옴")
	fs.sim.insert(store, "canned_food", 4)
	bs.destroy(bed)
	assert_true(sys.invite_block(town).contains("침대"), "내 침대뿐이면 안 옴")
	bed = _put("bed", Vector3.ZERO)
	assert_eq(town.panel_info(player.inventory)["invite"], "", "이제 부를 수 있음")
	assert_true(GameCommands.people.request_invite(player, town))
	assert_false(town.visible, "마을 자리에서 떠남")
	assert_false(GameCommands.people.request_talk(player, town) and town.collision_layer != 0, "떠난 자리에는 말을 걸 수 없음")
	var s := sys.people[0]
	assert_false(s.is_here(), "걸어오는 중")
	_pass(SettlerDB.num("invite", "travel_min") + 1.0)
	assert_true(s.is_here(), "도착")
	assert_eq([s.role, s.bed_id], [town.role, bed.piece_id])


func test_dismiss_returns_home_and_leaves_goods() -> void:
	await _base({"canned_food": 5})
	town.state["trades"] = 3
	var s := sys.invite(town)
	_pass(60.0)
	s.clear_steps()
	s.carry = {"wood": 7}
	s.rounds = 5
	sys.dismiss(s)
	assert_true(sys.people.is_empty() and town.visible and town.collision_layer != 0, "마을에 다시 서 있음")
	assert_eq([_have("wood"), _have("pistol_ammo")], [7, 5], "들고 있던 것은 두고 감")


func test_player_taking_the_bed_moves_the_settler() -> void:
	await _base({"canned_food": 5})
	var s := _settler("haul")
	player.waking.home_bed = bed.piece_id
	_pass(1.0)
	assert_true(s.bed_id != bed.piece_id, "플레이어 침대는 쓰지 않음")
	assert_gt(s.bed_id, 0, "비게 된 침대로 옮김")
	bs.destroy(bs.get_piece(s.bed_id))
	_pass(1.0)
	assert_eq([s.bed_id, sys.status_text(s)], [0, "잘 침대가 없음"])


# ---------------------------------------------------------------- 일

func test_farmer_keeps_a_garden_going() -> void:
	await _base({"potato": 5, "rain_water": 12})
	var g := _machine("garden", Vector3(0, 0, 6))
	var s := _settler("farm", "medic")
	WorldTime.set_hour(8.0)
	_pass(1600.0)
	assert_true(int(s.tally.get("potato", 0)) >= 8, "두 번은 거둠: %s" % s.tally)
	assert_eq(_have("rain_water") + int(g.inputs.get("rain_water", 0)) < 12, true, "물을 줌")
	var planted := int(g.job)
	var made := int(s.tally["potato"]) + int(g.outputs.get("potato", 0))
	assert_eq(_all("potato"), 5 + made - int(made / 4.0) - planted, "감자는 심은 만큼만 줄어듦")


func test_farmer_sows_seeds_feeds_and_fills_the_tank() -> void:
	await _base({"carrot_seeds": 2, "tomato_seeds": 2, "carrot": 40, "fertilizer": 2, "rain_water": 20})
	var g := _machine("planter_long", Vector3(0, 0, 6))
	var w := _machine("sprinkler", Vector3(3, 0, 6))
	var c := _machine("compost_bin", Vector3(-3, 0, 6))
	var s := _settler("farm")
	WorldTime.set_hour(8.0)
	_pass(200.0)
	assert_eq([g.crop, g.sown, g.fed], ["tomato", 2, true], "모자란 작물부터, 거름도 줌: " + sys.status_text(s))
	assert_gt(int(w.inputs.get("rain_water", 0)), 3, "물뿌리개 물통을 채움")
	assert_true(c.job or not c.outputs.is_empty() or _have("fertilizer") > 0, "남는 당근으로 거름을 만듦")


func test_cook_mixes_ingredients() -> void:
	await _base({"raw_meat": 3, "potato": 9, "carrot": 8, "wood": 30})
	var p := _machine("pot_tripod", Vector3(0, 0, 6))
	var s := _settler("cook")
	_pass(200.0)
	assert_eq([p.recipe, _have("meat_stew"), _have("potato"), _have("carrot")], ["meat_stew", 3, 6, 5], sys.status_text(s))


func test_farmer_empties_the_rain_collector() -> void:
	await _base()
	var r := _machine("rain_collector", Vector3(0, 0, 6))
	r.outputs["rain_water"] = 6
	_settler("farm")
	_pass(60.0)
	assert_eq([_have("rain_water"), r.outputs.size()], [6, 0])


func test_cook_uses_fire_and_brings_food() -> void:
	await _base({"raw_meat": 7, "wood": 20, "potato": 6})
	var f := _machine("campfire", Vector3(0, 0, 6))
	var s := _settler("cook")
	_pass(240.0)
	assert_eq([_have("cooked_meat"), _all("raw_meat")], [7, 0], sys.status_text(s))
	assert_eq(_all("potato"), 6, "씨감자는 남김")
	assert_lt(_have("wood"), 20, "나무를 땜")
	assert_eq(f.inputs.has("raw_meat"), false)


func test_cook_grills_small_fish_but_leaves_bait() -> void:
	await _base({"small_fish": 12, "wood": 20})
	_machine("campfire", Vector3(0, 0, 6))
	var s := _settler("cook")
	_pass(240.0)
	assert_eq([_have("cooked_fish"), _all("small_fish")], [4, 4], sys.status_text(s))


func test_cook_relights_a_fire_that_went_out() -> void:
	await _base({"wood": 20})
	var f := _machine("campfire", Vector3(0, 0, 6))
	fs.sim.set_recipe(f, "cooked_meat")
	f.inputs = {"raw_meat": 3}
	_settler("cook")
	_pass(120.0)
	assert_eq(_have("cooked_meat"), 3, "꺼진 불에 땔감을 더 넣고 다 익힘")


func test_cook_respects_a_fire_in_use() -> void:
	await _base({"raw_meat": 5, "wood": 20})
	var f := _machine("campfire", Vector3(0, 0, 6))
	fs.sim.set_recipe(f, "charcoal")
	f.enabled = false
	_settler("cook")
	_pass(60.0)
	assert_eq([f.recipe, _have("raw_meat")], ["charcoal", 5], "꺼 둔 불은 건드리지 않음")


func test_hauler_moves_output_and_feeds_generator() -> void:
	await _base({"wood": 60})
	var d := _machine("drill", Vector3(0, 0, 6))
	var g := _machine("generator", Vector3(3, 0, 6))
	d.outputs = {"stone": 20, "scrap_metal": 5}
	_settler("haul")
	_pass(90.0)
	assert_true(_have("stone") >= 20, str(_have("stone")))
	assert_true(_have("scrap_metal") >= 5, str(_have("scrap_metal")))
	assert_gt(int(g.inputs.get("wood", 0)), 9, "땔감을 채움")
	assert_eq(_all("wood") <= 60, true)


func test_hauler_leaves_belts_alone() -> void:
	await _base()
	var d := _machine("drill", Vector3(0, 0, 6))
	d.enabled = false
	d.outputs = {"stone": 20}
	var other := _machine("storage", Vector3(30, 0, 6))
	fs.sim.add_link(d.id, other.id, 5.0)
	var s := _settler("haul")
	_pass(3.0)
	assert_eq(s.note, "옮길 것이 없음", "컨베이어가 가져가는 기계는 그대로")


func test_repairer_pays_the_hammer_price() -> void:
	await _base({"stone": 100, "wood": 100})
	var w := _put("wall", Vector3(0, 0, 6), "stone")
	w.hp = w.max_hp() * 0.5
	var bill := bs.repair_cost(w)
	var s := _settler("repair", "mechanic")
	_pass(60.0)
	assert_almost(w.hp, w.max_hp(), 0.01, "다 고침")
	for item: String in bill:
		assert_almost(100.0 - _all(item) + float(s.debt.get(item, 0.0)), float(bill[item]), 1.01, item)
	assert_eq(s.tally.get("repair"), 1)


func test_repairer_says_what_is_missing() -> void:
	await _base()
	var w := _put("wall", Vector3(0, 0, 6), "stone")
	w.hp = 1.0
	var s := _settler("repair")
	_pass(5.0)
	assert_true(sys.status_text(s).contains(ItemDB.get_display_name("stone")), sys.status_text(s))
	assert_eq(w.hp, 1.0)


func test_gatherer_brings_what_is_short() -> void:
	await _base({"wood": 200})
	sys.spots = {"tree": [Vector3(10, 0, 10)], "rock": [Vector3(-10, 0, 10)]}
	var s := _settler("gather")
	_pass(120.0)
	assert_gt(_have("stone"), 5, "모자란 돌부터")
	assert_eq(_all("stone"), int(s.tally["stone"]), "모은 만큼만")
	sys.spots = {}
	s.clear_steps()
	s.carry.clear()
	_pass(1.0)
	assert_eq(s.note, "가까운 나무나 바위가 없음")


func test_full_store_keeps_goods_in_hand() -> void:
	await _base({"stone": 300})
	var s := _settler("gather")
	s.carry = {"wood": 4}
	_pass(30.0)
	assert_eq([s.carry, s.note], [{"wood": 4}, "보관함이 가득 참"])
	fs.sim.take(store, "stone", 50)
	_pass(40.0)
	assert_eq(_have("wood"), 4, "자리가 나면 넣음")


func test_two_people_share_the_work() -> void:
	await _base()
	_put("bed", Vector3(0, 0, -4))
	var d := _machine("drill", Vector3(0, 0, 6))
	d.outputs = {"stone": 40}
	var a := _settler("haul")
	var b := _settler("haul")
	_pass(1.0)
	var claims := [a.step().get("claim", ""), b.step().get("claim", "")]
	assert_eq(claims.count("m%d" % d.id), 1, "한 기계는 한 사람이: %s" % [claims])


func test_comfort_perk_and_hunger_change_speed() -> void:
	await _base()
	var s := _settler("haul", "trader")
	assert_almost(s.work_rate(), 1.0, 0.001)
	s.cozy = 100.0
	assert_almost(s.work_rate(), 1.3, 0.001, "아늑하면 빠름")
	s.job = "cook"
	assert_almost(s.work_rate(), 1.95, 0.001, "잘하는 일")
	s.fed = 0.0
	assert_almost(s.work_rate(), 0.975, 0.001, "배고프면 절반")


# ---------------------------------------------------------------- 끼니와 잠

func test_meals_come_from_the_store() -> void:
	await _base({"baked_potato": 6, "potato": 4})
	var s := _settler("haul")
	s.fed = 0.0
	_pass(40.0, false)
	assert_eq(_have("baked_potato"), 4, "한 끼에 두 개")
	assert_gt(s.fed, 400.0)
	fs.sim.take(store, "baked_potato", 9)
	s.fed = 0.0
	s.clear_steps()
	_pass(30.0, false)
	assert_eq(_have("potato"), 4, "씨감자는 먹지 않음")
	assert_true(s.is_hungry())


func test_starving_people_stop_working_until_fed() -> void:
	await _base()
	var d := _machine("drill", Vector3(0, 0, 6))
	d.enabled = false
	d.outputs = {"stone": 20}
	var s := _settler("haul")
	s.fed = -5000.0
	_pass(60.0, false)
	assert_eq(_have("stone"), 0, "굶으면 일을 안 함")
	assert_eq(sys.people.size(), 1, "떠나지는 않음")
	fs.sim.insert(store, "canned_food", 3)
	_pass(90.0, false)
	assert_eq(_have("stone"), 20, "먹으면 다시 일함")


func test_night_is_for_sleep_except_guards() -> void:
	await _base({"canned_food": 9})
	_put("bed", Vector3(0, 0, -4))
	var a := _settler("haul")
	var b := _settler("guard")
	WorldTime.set_hour(23.0)
	_pass(20.0)
	assert_eq([a.asleep, b.asleep], [true, false])
	WorldTime.set_hour(10.0)
	_pass(40.0)
	assert_eq([a.asleep, b.asleep], [false, true], "보초는 낮에 잠")


func test_player_sleep_moves_their_time_too() -> void:
	await _base({"canned_food": 9})
	var d := _machine("drill", Vector3(0, 0, 6))
	d.outputs = {"stone": 30}
	_settler("haul")
	player.global_position = Vector3(-6, 0.1, 2)
	player.stats.fatigue = 60.0
	var r := GameCommands.rest.request_sleep(player, bs.get_piece(player.waking.home_bed))
	assert_true(r["slept"], str(r))
	assert_true(_have("stone") >= 30, str(_have("stone")))


func test_days_of_work_never_make_or_lose_goods() -> void:
	await _base({"potato": 12, "wood": 80, "raw_meat": 6, "canned_food": 4, "rain_water": 10})
	_put("bed", Vector3(0, 0, -4))
	_put("bed", Vector3(4, 0, -4))
	_machine("garden", Vector3(0, 0, 6))
	_machine("campfire", Vector3(4, 0, 6))
	sys.spots = {"tree": [Vector3(10, 0, 10)]}
	var cook := _settler("cook")
	_settler("farm")
	_settler("gather")
	WorldTime.set_hour(6.5)
	WorldTime.time_scale = 1.0
	for i in 3000:
		WorldTime.advance(1.0)
		fs.advance(1.0)
		sys.skip(1.0)
	assert_true(cook.fed > 0.0 and _all("wood") > 150, "이틀 동안 나무를 해 옴: %d" % _all("wood"))
	for m: FactorySim.Machine in fs.sim.machines.values():
		for item: String in m.inputs:
			assert_true(int(m.inputs[item]) >= 0, "%s %s" % [m.type, item])
	assert_eq(_all("raw_meat"), 0, "고기는 다 구움")
	assert_true(_all("potato") >= 4, "씨감자가 남아 있음")
	assert_true(sys.people.all(func(s: Settler) -> bool: return not s.is_starving()), "텃밭과 모닥불로 셋이 이틀을 버팀")


# ---------------------------------------------------------------- 몸

func test_body_walks_works_and_carries() -> void:
	await _base({}, true)
	var d := _machine("drill", Vector3(0, 0, 9))
	d.enabled = false
	d.outputs = {"stone": 12}
	player.global_position = Vector3(8, 0.1, 9)
	var s := _settler("haul")
	await physics_frames(20)
	assert_true(s.body != null, "가까우면 몸이 섬")
	var seen := {}
	var t := await _until(func() -> bool:
		seen[s.body.current_action()] = true
		return _have("stone") == 12, 60.0)
	assert_gt(t, 5.0, "걸어서 옮김: %s" % sys.status_text(s))
	for a: String in ["work_walk", "work_busy", "work_carry"]:
		assert_true(seen.has(a), "%s 동작: %s" % [a, seen.keys()])
	assert_eq(s.body.warps, 0, "건너뛰지 않음 " + s.body.last_warp)
	player.global_position = Vector3(-6, 0.1, 9)
	s.body.global_position = Vector3(-6, 0.1, 9.2)
	await physics_frames(5)
	assert_lt(player.global_position.distance_to(Vector3(-6, 0, 9)), 0.6, "플레이어를 밀어내지 않음")


func test_body_opens_and_closes_a_door() -> void:
	await _base({}, true)
	var door := _put("door", Vector3(0, 0, 4))
	var s := _settler("haul")
	await physics_frames(20)
	s.body.global_position = Vector3(0, 0.1, 7)
	s.clear_steps()
	s.steps = [{"at": Vector3(0, 0, -2), "reach": 0.8, "act": "idle", "sec": 5.0, "do": ""}]
	s.body.route.walk_to(s.steps[0]["at"], 1.55)
	s.body._door = door  # 시험장 바닥은 문에서 끊기지 않으므로 고르는 일은 건너뜀
	s.body.route.door_left = 20.0
	assert_true((await _until(func() -> bool: return door.is_open, 8.0)) >= 0.0, "문을 엶")
	assert_true((await _until(func() -> bool: return not door.is_open and s.body.global_position.z < 3.0, 12.0)) >= 0.0, "지나간 뒤 닫음")


func test_sleeper_lies_on_the_bed() -> void:
	await _base({}, true)
	WorldTime.set_hour(23.0)
	var s := _settler("haul")
	assert_true((await _until(func() -> bool: return s.asleep, 20.0)) >= 0.0, "시간 안에")
	await physics_frames(10)
	var head := s.body.visual.global_transform * Vector3(0, 1.7, 0)
	assert_lt(absf(head.x - bed.global_position.x), 0.2, "침대 위 %s" % head)
	assert_lt(absf(head.z - bed.global_position.z), 1.1)
	assert_true(head.y >= 0.4 and head.y <= 1.0, str(head.y))
	assert_false(s.body.is_target(), "자는 사람은 노리지 않음")


func test_workers_hide_and_guards_shoot() -> void:
	await _base({"pistol_ammo": 30, "canned_food": 5}, true)
	_put("bed", Vector3(0, 0, -4))
	WorldTime.set_hour(20.5)
	player.global_position = Vector3(-20, 0.1, -20)
	var a := _settler("haul")
	var b := _settler("guard")
	assert_true((await _until(func() -> bool: return b.rounds == 12, 30.0)) >= 0.0, "탄을 챙김")
	var spawner := get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner
	a.body.global_position = Vector3(0, 0.1, 5)
	b.body.global_position = Vector3(2, 0.1, 5)
	var z := spawner.spawn("walker", Vector3(1, 0.1, 15))
	await physics_frames(40)
	assert_true(a.hiding, "일꾼은 숨음: %s" % sys.status_text(a))
	assert_true((await _until(func() -> bool: return z.is_dead(), 25.0)) >= 0.0, "보초가 잡음")
	assert_lt(b.rounds, 12, "탄이 줄어듦")
	assert_true((await _until(func() -> bool: return not a.hiding, 10.0)) >= 0.0, "다시 일하러 감")


func test_knocked_down_people_rest_and_return() -> void:
	await _base({"canned_food": 5}, true)
	var s := _settler("haul")
	await physics_frames(20)
	s.body.take_damage(500.0, player)
	assert_false(s.is_down(), "플레이어 총에는 다치지 않음")
	s.body.apply_damage(500.0)
	assert_true(s.is_down() and s.body.is_dead() and not s.body.is_target())
	await physics_frames(5)
	_pass(SettlerDB.num("health", "down_sec") + 1.0)
	assert_false(s.is_down(), "쉬고 나면 일어남")
	assert_gt(s.health, 100.0)
	await physics_frames(5)
	assert_true(s.body.is_target())


## 빈 총으로 여럿과 맞붙지 않고 탄을 가지러 갔다 와서 다시 쏜다.
func test_empty_guard_fetches_ammo_under_attack() -> void:
	await _base({"pistol_ammo": 30, "canned_food": 5}, true)
	WorldTime.set_hour(20.5)
	player.global_position = Vector3(-25, 0.1, -25)
	var b := _settler("guard")
	await physics_frames(20)
	b.body.global_position = Vector3(2, 0.1, 5)
	b.rounds = 0
	var spawner := get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner
	var zs := [spawner.spawn("walker", Vector3(1, 0.1, 14)), spawner.spawn("walker", Vector3(3, 0.1, 14)), spawner.spawn("walker", Vector3(5, 0.1, 14))]
	assert_true((await _until(func() -> bool: return b.rounds > 0, 12.0)) >= 0.0, "탄을 채움: %s" % sys.status_text(b))
	assert_true((await _until(func() -> bool: return zs.all(func(z: Zombie) -> bool: return z.is_dead() or not z.is_active()), 40.0)) >= 0.0, "모두 잡음")
	assert_false(b.is_down())


func test_worker_fights_one_but_runs_from_many() -> void:
	await _base({"canned_food": 5}, true)
	WorldTime.set_hour(12.0)
	player.global_position = Vector3(-25, 0.1, -25)
	var a := _settler("haul")
	await physics_frames(20)
	var spawner := get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner
	a.body.global_position = Vector3(0, 0.1, 14)
	var z := spawner.spawn("walker", Vector3(0, 0.1, 19))
	assert_true((await _until(func() -> bool: return z.is_dead(), 25.0)) >= 0.0, "혼자 온 좀비는 쫓아냄: %s" % sys.status_text(a))
	a.health = 120.0
	a.body.global_position = Vector3(0, 0.1, 14)
	for i in 3:
		spawner.spawn("walker", Vector3(-2 + i * 2, 0.1, 19)).go_investigate(a.pos)
	assert_true((await _until(func() -> bool: return a.hiding, 6.0)) >= 0.0, "여럿이면 달아남: %s" % sys.status_text(a))
	assert_true((await _until(func() -> bool: return a.body.route.is_near(sys.bed_step(a)), 12.0)) >= 0.0, "침대 곁까지")
	assert_false(a.is_down())


## 가구와 벽 사이처럼 둘레와 끊긴 길찾기 조각에는 서지 않는다.
func test_stands_only_where_it_can_walk_away() -> void:
	await _base({}, true)
	var pocket := NavigationMesh.new()  # 보관함(30, 0)의 왼쪽은 외딴 조각, 오른쪽은 넓은 바닥
	pocket.vertices = PackedVector3Array([Vector3(-0.4, 0, -0.4), Vector3(0.4, 0, -0.4), Vector3(0.4, 0, 0.4), Vector3(-0.4, 0, 0.4)])
	pocket.add_polygon(PackedInt32Array([0, 1, 2, 3]))
	var r := NavigationRegion3D.new()
	r.navigation_mesh = pocket
	r.position = Vector3(200, 0, 0)
	arena.add_child(r)
	var wide := NavigationRegion3D.new()
	var nm := NavigationMesh.new()
	nm.vertices = PackedVector3Array([Vector3(-3, 0, -3), Vector3(3, 0, -3), Vector3(3, 0, 3), Vector3(-3, 0, 3)])
	nm.add_polygon(PackedInt32Array([0, 1, 2, 3]))
	wide.navigation_mesh = nm
	wide.position = Vector3(205, 0, 0)
	arena.add_child(wide)
	var map := player.get_world_3d().navigation_map
	var t0 := Time.get_ticks_msec()
	while NavigationServer3D.map_get_closest_point(map, Vector3(200, 0, 0)).distance_to(Vector3(200, 0, 0)) > 0.3 and Time.get_ticks_msec() - t0 < 5000:
		await get_tree().physics_frame
	assert_lt(sys.room_at(Vector3(200, 0, 0)), SettlerSystem.ROOMY, "외딴 조각")
	assert_true(sys.room_at(Vector3(205, 0, 0)) >= SettlerSystem.ROOMY, "넓은 바닥")
	assert_almost(sys._standing_place(null, Vector3(201.2, 0, 0), [Vector3(-1.2, 0, 0), Vector3(1.8, 0, 0)]).x, 203.0, 0.1, "넓은 쪽을 고름")


func test_path_to_a_rock_is_not_cut() -> void:
	await _base({}, true)
	var s := _settler("gather")
	await physics_frames(20)
	var b := s.body
	b.route.goal = Vector3(10, 0, 0)
	b.route._reach = 1.9
	b.nav.path = PackedVector3Array([Vector3.ZERO, Vector3(8.5, 0.5, 0)])
	b.nav._reaches_target = false
	b.nav.queued = false
	b.nav.in_flight = false
	assert_false(b.route.is_cut(), "손이 닿는 데서 끝난 길")
	b.route._reach = 0.7
	assert_true(b.route.is_cut(), "못 미친 길")
	b.nav.index = 0
	assert_almost(b.nav.remaining(Vector3.ZERO), 8.51, 0.05)


## 나선 계단과 사다리 해치는 길찾기 바닥이 없어도 오르내린다.
func test_climbs_spiral_stairs_and_ladder() -> void:
	await _base({}, true)
	var upper := NavigationRegion3D.new()  # 시험장에는 청크가 없어 위층 길찾기 바닥을 따로 깐다
	upper.navigation_mesh = NavigationMesh.new()
	upper.navigation_mesh.vertices = PackedVector3Array([Vector3(-1.4, 0, 0), Vector3(1.4, 0, 0), Vector3(1.4, 0, 3.4), Vector3(-1.4, 0, 3.4)])
	upper.navigation_mesh.add_polygon(PackedInt32Array([0, 1, 2, 3]))
	upper.position = Vector3(0, 3.2, 15.6)
	arena.add_child(upper)
	var s := _settler("haul")
	await physics_frames(20)
	for type: String in ["stairs_spiral", "ladder_hatch", "stairs_u"]:
		var top := 3.0 if type == "ladder_hatch" else 0.0
		var p := _put(type, Vector3(0, top, 14))
		var way := SettlerRoute.climb_ways(p)[0]
		for i in 4:  # 나가는 쪽 바닥
			_put("floor", Vector3(0, 3, 14) + Vector3(0, 0, 3).rotated(Vector3.UP, i * PI * 0.5))
		await physics_frames(4)
		s.body.global_position = way[0] + Vector3.UP * 0.05
		s.clear_steps()
		s.steps = [{"at": Vector3(0, 3, 17.5), "reach": 0.7, "act": "idle", "sec": 60.0, "do": ""}]
		assert_true((await _until(func() -> bool: return s.working and s.pos.y > 2.8, 25.0)) >= 0.0, "%s로 올라감: %s" % [type, s.pos])
		assert_eq(s.body.warps, 0, "오르며 건너뛰지 않음 " + s.body.last_warp)
		s.clear_steps()
		s.steps = [{"at": way[0] + Vector3(6, 0, 0), "reach": 0.7, "act": "idle", "sec": 60.0, "do": ""}]
		assert_true((await _until(func() -> bool: return s.working and s.pos.y < 0.3, 30.0)) >= 0.0, "%s로 내려감: %s" % [type, s.pos])
		assert_eq(s.body.warps, 0, "건너뛰지 않음 " + s.body.last_warp)
		bs.destroy(p)
		await physics_frames(4)


func test_badly_hurt_people_rest_until_well() -> void:
	await _base({"canned_food": 5})
	WorldTime.set_hour(12.0)
	var s := _settler("gather")
	s.health = 40.0
	_pass(5.0)
	assert_true(s.weary)
	assert_eq(sys.status_text(s), "다쳐서 쉬는 중")
	_pass(60.0)
	assert_true(s.weary, "조금 나은 것으로는 나가지 않음: %.0f" % s.health)
	_pass(40.0)
	assert_false(s.weary, "%.0f" % s.health)


func test_far_away_work_goes_on_without_a_body() -> void:
	await _base({}, true)
	var d := _machine("drill", Vector3(0, 0, 6))
	d.outputs = {"stone": 12}
	var s := _settler("haul")
	await physics_frames(20)
	assert_true(s.body != null, "몸")
	player.global_position = Vector3(0, 0.1, 400)
	await physics_frames(20)
	assert_true(s.body == null, "멀면 몸을 거둠")
	_pass(60.0)
	assert_true(_have("stone") >= 12, str(_have("stone")))


# ---------------------------------------------------------------- 창·목표·저장

func test_windows_and_objective() -> void:
	await _base({"canned_food": 5}, true)
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	player.global_position = town.global_position + Vector3(0, 0, 1.5)
	await physics_frames(2)
	GameCommands.people.request_talk(player, town)
	assert_true(hud.desk.shop_panel.invite.visible and hud.desk.shop_panel.invites["farm"].disabled, "아직 못 부름")
	town.state["trades"] = 3
	hud.desk.refresh_machine()
	assert_false(hud.desk.shop_panel.invites["farm"].disabled)
	player.objectives.start_new()
	for i in Objectives.list().size():
		if Objectives.list()[i]["id"] == "settler":
			player.objectives.step = i
	var step: int = player.objectives.step
	hud.desk.shop_panel.invites["farm"].pressed.emit()
	assert_false(hud.machine_open, "부르고 나면 창이 닫힘")
	assert_eq(sys.people.size(), 1)
	assert_eq(sys.people[0].job, "farm", "고른 일을 맡고 옴")
	assert_gt(player.objectives.step, step, "목표를 이룸")
	var s := sys.people[0]
	s.arrive_left = 0.01
	player.global_position = Vector3(1, 0.1, 3)
	await physics_frames(30)
	player.global_position = s.body.global_position + Vector3(0, 0, 1.2)
	assert_true(GameCommands.people.request_settler(player, s.body))
	assert_true(hud.desk.settler_panel.visible)
	hud.desk.settler_panel.jobs["repair"].pressed.emit()
	assert_eq(s.job, "repair")
	hud.desk.settler_panel.trade_pressed.emit()
	assert_true(hud.desk.shop_panel.visible and not hud.desk.settler_panel.visible and not hud.desk.shop_panel.invite.visible, "기지에서도 거래")
	GameCommands.people.request_settler(player, s.body)
	hud.desk.settler_panel._leave.pressed.emit()
	assert_eq(sys.people.size(), 1, "한 번 누르면 묻기만")
	hud.desk.settler_panel._leave.pressed.emit()
	assert_true(sys.people.is_empty() and not hud.machine_open)


func test_save_and_load() -> void:
	await _base({"canned_food": 5})
	town.state["trades"] = 3
	var s := sys.invite(town)
	_pass(60.0)
	sys.set_job(s, "gather")
	s.carry = {"wood": 3}
	s.rounds = 4
	s.fed = 123.0
	sys.spots = {"tree": [Vector3(10, 0, 10)]}
	var before := s.to_dict()
	assert_eq(SaveSystem.save_game(SLOT), OK)
	sys.dismiss(s)
	assert_true(town.visible)
	assert_eq(SaveSystem.load_game(SLOT), OK)
	assert_eq(sys.people.size(), 1)
	assert_eq(JSON.stringify(sys.people[0].to_dict()), JSON.stringify(before))
	assert_false(town.visible, "떠난 자리는 비어 있음")
	assert_eq(sys.spots, {"tree": [Vector3(10, 0, 10)]})
	var data := {"game": SaveSystem.GAME_ID, "version": SaveSystem.SAVE_VERSION, "nodes": {}}
	assert_eq(SaveSystem.apply_save_data(data), OK)
	assert_true(sys.people.is_empty() and town.visible, "예전 저장: 아무도 없음")


func test_broken_save_is_ignored() -> void:
	await _base()
	sys.load_state({"people": [5, {"key": "a", "character": "nobody"}, {"key": "b", "character": "lis", "role": "medic", "job": "x", "carry": {"zzz": 3}}], "spots": {"moon": [1]}})
	assert_eq(sys.people.size(), 1)
	assert_eq([sys.people[0].job, sys.people[0].carry, sys.spots], ["haul", {}, {}])


func test_losing_the_bed_is_told_once_and_work_resumes_with_a_new_one() -> void:
	await _base()
	var s := _settler("gather")
	var told: Array[String] = []
	var hear := func(text: String) -> void:
		if text.contains("침대"):
			told.append(text)
	EventBus.notification.connect(hear)
	for b in sys.free_beds():
		bs.destroy(b)
	bs.destroy(sys.piece(s.bed_id))
	_pass(5.0)
	EventBus.notification.disconnect(hear)
	assert_eq(told.size(), 1, "한 번만 알림")
	assert_eq(s.note, "잘 침대가 없음", "일을 멈춤")
	_put("bed", Vector3(4, 0, 0))
	_pass(2.0)
	assert_true(s.bed_id > 0 and s.note != "잘 침대가 없음", "새 침대가 생기면 다시 일함")


func test_an_open_door_leaf_does_not_trap_people() -> void:
	await _base({}, true)
	var door := _put("door", Vector3(0, 0, 6))
	door.set_open(true)
	var leaf: Vector3 = door._shapes[0].global_position
	var s := _settler("gather")
	await physics_frames(20)
	var b := s.body
	s.clear_steps()
	s.steps = [{"at": Vector3(leaf.x + 3.0, 0, leaf.z), "reach": 0.8, "act": "idle", "sec": 5.0, "do": ""}]
	b.global_position = Vector3(leaf.x - 1.0, 0.1, leaf.z)
	b.route.walk_to(s.steps[0]["at"], 1.5)
	assert_true((await _until(func() -> bool: return b.route.slipped.has(door), 5.0)) >= 0.0, "문짝에 끼면 비켜 준 것으로 봄")
	door.set_open(false)
	b.route.mind_doors()
	assert_true(b.route.slipped.is_empty() and not b.get_collision_exceptions().has(door), "닫히면 다시 막힘")


## 침대 곁에 설 곳이 없으면 매 프레임 다시 찾지 않고 1초 뒤에, 둘레가 바뀌면 바로 다시 찾는다(v0.75).
func test_blocked_bed_side_is_not_searched_every_frame() -> void:
	await _base()
	var s := _settler("farm")
	var b := sys.piece(s.bed_id)
	for w: Array in [[Vector3(4, 2, 0.2), Vector3(0, 1, 0.9)], [Vector3(4, 2, 0.2), Vector3(0, 1, -0.9)], [Vector3(0.2, 2, 4), Vector3(0.7, 1, 0)], [Vector3(0.2, 2, 4), Vector3(-0.7, 1, 0)]]:
		var box := TestHelpers.make_box_body(w[0], b.global_position + (w[1] as Vector3))
		box.collision_layer = SettlerBody.LAYER_STRUCTURE
		arena.add_child(box)
	await physics_frames(2)
	sys._stand.clear()
	var at: Vector3 = sys.bed_step(s)["at"]
	assert_true(sys._stand.has(s.bed_id), "못 찾은 것도 기억함")
	assert_almost(float(sys._stand[s.bed_id]["until"]) - sys._clock, SettlerSystem.STAND_RETRY, 0.001, "짧게만 기억함")
	assert_eq(sys.bed_step(s)["at"], at)
	EventBus.structure_nav_changed.emit(Rect2(0, 0, 1, 1))
	assert_true(sys._stand.is_empty(), "둘레가 바뀌면 바로 다시 찾음")


## 함께 하기: 손님에게 알리는 모습. 자는 사람은 침대 위에 누운 자리로 간다.
func test_settler_is_told_to_guests() -> void:
	await _base({}, true)
	var s := _settler("wood")
	s.pos = Vector3(1, 0, 1)
	for i in 120:
		if is_instance_valid(s.body):
			break
		await get_tree().physics_frame
	s.body.net_id = 9
	var note := NetFoes.Note.new(s.body)
	note.take(100)
	assert_eq([note.card()["kind"], note.card()["model"]], [NetFoes.Kind.SETTLER, "lis"])
	assert_lt(note.pose.at.distance_to(s.body.global_position), 0.05)
	s.body.set_physics_process(false)
	s.asleep = true
	s.body._place_visual("lie")
	note.take(200)
	assert_eq(SettlerBody.ANIMS.keys()[note.pose.look], "lie")
	assert_lt(note.pose.at.distance_to(s.body.visual.global_position), 0.05)
