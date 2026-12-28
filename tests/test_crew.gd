## v0.98: 역할을 골라 영입하기 — 집안일 담당(급한 일부터·줍기·정리·비질), 물 주는 모습, 따라다니며 싸우는 동료(명령·짐·무기·쓰러짐·차·저장).
extends TestCase

const SLOT := "unit_test_crew"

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



func _escort(items := {}) -> Settler:
	var s := _settler("escort", "mechanic")
	for id: String in items:
		fs.sim.insert(s.pack(), id, items[id])
	return s


## 동료를 데리고 나선다(몸이 설 때까지 기다린다).
func _go(s: Settler) -> void:
	await _until(func() -> bool: return s.body != null, 3.0)
	assert_eq(GameCommands.people.request_order(player, "", "follow"), 1, "따라나섬")


func _zombie(at: Vector3, stunned := false) -> Zombie:
	var z: Zombie = load("res://game/zombies/zombie.tscn").instantiate()
	arena.add_child(z)
	z.activate("walker", at)
	if stunned:
		z.stun_left = 999.0
	return z


# ---------------------------------------------------------------- 자료

func test_roles_have_icons_and_someone_good_at_each() -> void:
	assert_eq(SettlerDB.roles().size(), 3)
	for id: String in SettlerDB.roles():
		assert_true(SettlerDB.job_icon(id) != null, id)
		assert_true(["trader", "mechanic", "medic"].any(func(r: String) -> bool: return SettlerDB.has_perk(r, id)), id + "를 잘하는 사람")
	for o: Array in HudCrew.ORDERS.values():
		assert_true(SettlerDB.icon(o[0]) != null, o[0])
	for id: String in ["broom", "watering_can"]:
		assert_false(ModelLibrary.held_parts(id).is_empty(), id)
	for t: String in ItemDB.get_all_ids():
		if SettlerArms.is_firearm(t) or float(ItemDB.get_weapon(t).get("damage", 0.0)) >= 20.0:
			assert_true(SettlerView.TOOLS.has(t), t + "을 든 모습을 손님에게도 알림")


# ---------------------------------------------------------------- 집안일

func test_chores_go_by_urgency() -> void:
	await _base({"wood": 200, "raw_meat": 20, "canned_food": 40})
	var gen := _machine("generator", Vector3(0, 0, 6))
	var drill := _machine("drill", Vector3(-3, 0, 6))
	drill.outputs = {"stone": 12}
	_machine("campfire", Vector3(3, 0, 6))
	var s := _settler("chores")
	_pass(40.0)
	assert_gt(int(gen.inputs.get("wood", 0)) + int(gen.fuel_left > 0.0), 0, "발전기 땔감부터")
	_pass(60.0)
	assert_gt(_have("stone"), 11, "기계가 만든 것을 옮김")
	_pass(500.0)
	assert_gt(_have("cooked_meat"), 0, "고기를 구움")
	assert_eq(s.job, "chores")
	assert_true(s.tally.has("sweep"), "비질까지: %s" % str(s.tally))


func test_chores_cook_first_when_food_runs_low() -> void:
	await _base({"wood": 60, "raw_meat": 10, "canned_food": 1})
	_machine("campfire", Vector3(3, 0, 6))
	_machine("drill", Vector3(-3, 0, 6)).outputs = {"stone": 12}
	var s := _settler("chores")
	s.steps = SettlerJobs.plan(sys, s)
	assert_true(s.steps[-1].has("recipe"), "끼니가 모자라면 요리부터: %s" % str(s.steps[-1]))


func test_chores_pick_up_things_and_keep_their_wear() -> void:
	await _base({"canned_food": 40})
	var root: Node = load("res://game/world/dynamic_pickups.gd").new()
	arena.add_child(root)
	root.spawn("scrap_metal", 5, Vector3(3, 0.2, 5))
	root.spawn("pipe", 1, Vector3(4, 0.2, 5), "", 33)
	root.spawn("scrap_metal", 5, Vector3(40, 0.2, 5))
	var s := _settler("chores")
	_pass(10.0)
	assert_eq(_have("scrap_metal"), 0, "방금 내려놓은 것은 잠깐 둔다")
	_pass(90.0)
	assert_eq(_have("scrap_metal"), 5, "집 둘레의 것만 주워 넣음")
	assert_eq(_have("pipe"), 1)
	assert_eq(store.wear.get("pipe"), [33], "닳은 정도 그대로")
	assert_eq(int(s.tally["pick"]), 6)
	assert_true(root.get_children().any(func(p: Pickup) -> bool: return p.quantity == 5), "먼 것은 그대로")


func test_chores_tidy_stores_and_stop() -> void:
	await _base({"canned_food": 40, "scrap_metal": 20, "wood": 3})
	var second := _machine("storage", Vector3(4, 0, 3))
	second.keeps[ItemGroups.of("scrap_metal")] = true
	var s := _settler("chores")
	sys.mark_swept(s.home)
	_pass(60.0)
	assert_eq(int(second.inputs.get("scrap_metal", 0)), 20, "갈래를 맡은 보관함으로")
	assert_eq(_have("scrap_metal"), 0)
	assert_eq(_have("canned_food") + int(second.inputs.get("canned_food", 0)), 40)
	_pass(30.0)
	assert_eq(int(s.tally["tidy"]), 23, "되풀이하지 않음: %s" % str(s.tally))
	assert_eq(s.note, "집안일을 다 해 둠")


func test_sweeping_makes_home_cozier_for_a_day() -> void:
	await _base({"canned_food": 40})
	var s := _settler("chores")
	var before := fs.comfort_at(s.home)
	_pass(120.0)
	assert_almost(fs.comfort_at(s.home), before + SettlerDB.num("chores", "sweep_comfort"), 0.1)
	assert_almost(fs.comfort_at(s.home + Vector3(15, 0, 0)), 0.0, 0.1, "먼 곳은 그대로")
	var d := sys.save_state()
	sys.load_state(d)
	assert_gt(sys.swept_at(s.home), 0.0, "저장됨")
	WorldTime.day += 2
	assert_almost(sys.swept_at(s.home), 0.0, 0.01)
	WorldTime.day -= 2


func test_watering_uses_the_can() -> void:
	await _base({"rain_water": 10, "potato": 20, "canned_food": 20}, true)
	var g := _machine("garden", Vector3(0, 0, 6))
	fs.sim.insert(g, "potato", 4)
	var s := _settler("farm", "medic")
	assert_gt(await _until(func() -> bool: return s.body != null and s.body.in_hand_now() == "watering_can" and s.body.current_action() == "work_water", 40.0), 0.0, "물뿌리개를 들고 물을 줌: %s" % s.note)


# ---------------------------------------------------------------- 따라다니기

func test_escort_follows_waits_and_goes_home() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort()
	await _go(s)
	player.global_position = Vector3(30, 0.1, 20)
	assert_gt(await _until(func() -> bool: return s.pos.distance_to(player.global_position) < 4.5, 20.0), 0.0, "따라옴: %.1fm" % s.pos.distance_to(player.global_position))
	assert_eq(GameCommands.people.request_order(player, "", "stay"), 1)
	var at := s.pos
	player.global_position = Vector3(-36, 0.1, 30)
	await physics_frames(180)
	assert_lt(s.pos.distance_to(at), 1.5, "기다림")
	assert_eq(GameCommands.people.request_order(player, "", "follow"), 1)
	assert_gt(await _until(func() -> bool: return s.pos.distance_to(player.global_position) < 4.5, 25.0), 0.0)
	assert_eq(GameCommands.people.request_order(player, "", "home"), 1)
	assert_false(sys.people.is_empty())
	assert_gt(await _until(func() -> bool: return s.arrive_left > 0.0, 14.0), 0.0, "기지로 떠남")
	assert_true(s.body == null and s.order == "home")
	_pass(20.0)
	assert_true(s.is_here() and s.pos.distance_to(s.home) < 6.0, "돌아와 있음")


func test_only_two_come_along() -> void:
	await _base({"canned_food": 20}, true)
	_put("bed", Vector3(0, 0, -3))
	_put("bed", Vector3(0, 0, -6))
	var all: Array[Settler] = [_escort(), _escort(), _escort()]
	await _until(func() -> bool: return all[2].body != null, 3.0)
	assert_eq(GameCommands.people.request_order(player, "", "follow"), 2, "휘파람으로 두 사람까지")
	assert_eq(GameCommands.people.request_order(player, all[2].key, "follow"), 0, "세 번째는 못 데려감")
	assert_eq(SettlerCrew.mates(sys, player).size(), 2)


func test_left_behind_escort_catches_up_without_a_body() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort()
	await _go(s)
	await physics_frames(5)
	player.global_position = Vector3(400, 0.1, 0)
	assert_gt(await _until(func() -> bool: return s.body == null, 3.0), -0.5, "멀면 몸을 거둠")
	for i in 100:
		sys._tick(s, 1.0)
	assert_lt(s.pos.distance_to(player.global_position), 60.0, "뒤따라옴: %.0fm" % s.pos.distance_to(player.global_position))


# ---------------------------------------------------------------- 싸우기

func test_escort_shoots_with_ammo_from_the_pack() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort({"pistol": 1, "pistol_ammo": 30})
	await _go(s)
	await physics_frames(30)
	var z := _zombie(player.global_position + Vector3(5, 0, 4), true)
	var gone := Players.add_body(arena, "Gone", Vector3(12, 0.1, 12))
	z.struck_by = gone  # 마지막으로 때린 손님은 방을 나갔다
	gone.free()
	assert_gt(await _until(func() -> bool: return z.is_dead(), 25.0), 0.0, "쏘아 쓰러뜨림(발사 %d)" % s.body.shots)
	assert_gt(s.body.shots, 0)
	assert_eq(int(s.bag.inputs.get("pistol_ammo", 0)) + int(s.mags.get("pistol", 0)), 30 - s.body.shots, "쏜 만큼 탄이 줄어듦")
	assert_eq(s.bag.wear["pistol"], [ItemDB.get_max_durability("pistol") - s.body.shots], "총도 닳음")


func test_escort_keeps_firing_when_two_take_turns_biting() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort({"rifle": 1, "rifle_ammo": 40})
	await _go(s)
	await physics_frames(30)
	var pair := [_zombie(s.pos + Vector3(4, 0, 5), true), _zombie(s.pos + Vector3(-4, 0, 5), true)]
	for z: Zombie in pair:
		z.health = 5000.0
	for i in 20:
		s.body.escort.on_hurt(pair[i % 2])
		await physics_frames(18)
	assert_gt(s.body.shots, 2, "표적이 번갈아 바뀌어도 쏨")


func test_escort_uses_a_blade_without_ammo_and_fists_without_a_blade() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort({"pistol": 1, "pipe": 1})
	await _go(s)
	var z := _zombie(s.pos + Vector3(0, 0, 5), true)
	assert_gt(await _until(func() -> bool: return z.is_dead(), 25.0), 0.0, "쇠파이프로")
	assert_eq(s.body.shots, 0)
	assert_true(s.bag.wear.has("pipe"))
	Vehicle.sim().take(s.pack(), "pipe", 1)
	var y := _zombie(s.pos + Vector3(0, 0, 5), true)
	assert_gt(await _until(func() -> bool: return y.is_dead(), 30.0), 0.0, "맨손으로")


func test_quiet_escort_holds_fire_until_noticed() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort({"pistol": 1, "pistol_ammo": 30})
	await _go(s)
	GameCommands.people.request_order(player, "", "quiet")
	var z := _zombie(player.global_position + Vector3(0, 0, 9), true)
	await physics_frames(180)
	assert_eq(s.body.shots, 0, "먼저 쏘지 않음")
	z.take_damage(1.0, player)
	assert_gt(await _until(func() -> bool: return s.body.shots > 0, 6.0), 0.0, "내가 공격하면 함께")


func test_no_shot_through_people() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort({"pistol": 1, "pistol_ammo": 30})
	await _go(s)
	GameCommands.people.request_order(player, "", "stay")
	await physics_frames(30)
	var dir := (player.global_position - s.pos).normalized()
	var arms := s.body.escort.arms
	assert_false(arms.is_safe(s.pos + Vector3.UP * 1.5, player.global_position + dir * 6.0 + Vector3.UP * 1.1), "플레이어 너머")
	assert_true(arms.is_safe(s.pos + Vector3.UP * 1.5, s.pos - dir * 6.0 + Vector3.UP * 1.1))
	assert_almost(s.body.take_damage(30.0, player), 0.0, 0.01, "내 총알에는 다치지 않음")


func test_weapon_fits_the_distance() -> void:
	assert_gt(SettlerArms.worth("shotgun", 4.0), SettlerArms.worth("rifle", 4.0), "가까이는 산탄총")
	assert_gt(SettlerArms.worth("rifle", 35.0), SettlerArms.worth("shotgun", 35.0), "멀리는 소총")
	assert_almost(SettlerArms.worth("pistol", 100.0), 0.0, 0.01)


func test_fallen_escort_is_revived_or_goes_to_bed() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort()
	await _go(s)
	s.body.take_damage(500.0)
	assert_true(s.is_fallen() and s.is_down() and not s.body.is_target())
	player.global_position = s.pos + Vector3(0, 0.1, 1.2)
	assert_false(GameCommands.people.request_revive(player, s.body), "붕대가 없음")
	player.inventory.add_item("bandage", 1)
	assert_true(GameCommands.people.request_revive(player, s.body))
	assert_eq(player.inventory.count_item("bandage"), 0)
	assert_false(s.is_down())
	assert_almost(s.health, 60.0, 1.0)
	assert_eq(s.order, "follow", "다시 따라옴")
	await physics_frames(10)
	s.body.take_damage(500.0)
	s.fallen_left = 0.2
	await physics_frames(30)
	assert_true(not s.is_fallen() and s.down_left > 0.0 and s.order == "home", "못 일으키면 침대로")
	assert_lt(s.pos.distance_to(s.home), 3.0)


func test_escort_heals_and_eats_from_the_pack() -> void:
	await _base({}, true)
	var s := _escort({"bandage": 2, "canned_food": 3})
	await _go(s)
	s.health = 40.0
	s.fed = -5.0
	assert_gt(await _until(func() -> bool: return s.health > 80.0, 15.0), 0.0, "붕대를 감음")
	assert_eq(int(s.bag.inputs["bandage"]), 1)
	assert_gt(s.fed, 0.0, "짐의 음식을 먹음")
	assert_lt(int(s.bag.inputs.get("canned_food", 0)), 3)


# ---------------------------------------------------------------- 짐·차

func test_pack_commands() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort()
	await _until(func() -> bool: return s.body != null, 3.0)
	player.global_position = s.pos + Vector3(0, 0.1, 1.2)
	for i: Array in [["pistol", 1], ["pistol_ammo", 40], ["bandage", 3], ["stone", 20]]:
		player.inventory.slots[20 + player.inventory.slots.count(null) % 3] = null
		player.inventory.add_item(i[0], i[1])
	assert_eq(GameCommands.people.request_pack_put(player, s.body, "pistol"), 1)
	assert_eq(GameCommands.people.request_pack_put(player, s.body, "pistol_ammo", 25), 25)
	assert_true(SettlerCrew.is_useful(s, "pistol_ammo") and SettlerCrew.is_useful(s, "bandage") and not SettlerCrew.is_useful(s, "stone") and not SettlerCrew.is_useful(s, "rifle_ammo"))
	s.body.escort.arms.rest()
	s.mags = {"pistol": 12}
	s.bag.inputs["pistol_ammo"] = 13
	assert_eq(GameCommands.people.request_pack_take(player, s.body, "pistol"), 1)
	assert_true(s.mags.is_empty())
	assert_eq(int(s.bag.inputs["pistol_ammo"]), 25, "탄창의 탄은 짐에 남음")
	player.global_position = Vector3(30, 0.1, 30)
	assert_eq(GameCommands.people.request_pack_take(player, s.body, "pistol_ammo"), 0, "멀면 안 됨")


func test_changing_the_job_returns_the_pack() -> void:
	await _base({"canned_food": 20})
	var s := _escort({"pistol": 1, "pistol_ammo": 30})
	s.bag.wear = {"pistol": [77]}
	s.mags = {"pistol": 5}
	assert_true(sys.set_job(s, "chores"))
	_pass(30.0)
	assert_eq(_have("pistol"), 1)
	assert_eq(_have("pistol_ammo"), 35, "탄창에 있던 것까지")
	assert_eq(store.wear["pistol"], [77])


func test_escort_restocks_at_home() -> void:
	await _base({"canned_food": 20, "pistol_ammo": 100, "bandage": 6})
	var s := _escort({"pistol": 1})
	_pass(90.0)
	assert_eq(int(s.bag.inputs["pistol_ammo"]) + _have("pistol_ammo"), 100)
	assert_gt(int(s.bag.inputs["pistol_ammo"]), 40, "탄약을 채움")
	assert_eq(int(s.bag.inputs["bandage"]) + _have("bandage"), 6)
	assert_gt(_have("bandage"), 1, "보관함에도 남겨 둠")


func test_escort_rides_along() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort()
	var garage := VehicleSystem.new()
	arena.add_child(garage)
	var car := garage.add_vehicle("car_pickup", Transform3D(Basis(), Vector3(14, 0.05, 14)))
	car.parts = (car.def["parts"] as Dictionary).duplicate()
	car.fuel = 20.0
	await _go(s)
	player.global_position = car.global_transform * Vector3(1.7, 0, 0)
	await physics_frames(60)
	assert_true(GameCommands.rides.request_drive(player, car), "차에 탐")
	assert_gt(await _until(func() -> bool: return s.body.escort.riding == car, 12.0), 0.0, "옆자리에 탐")
	assert_true(car.crew.has(s.body) and not s.body.is_target())
	await physics_frames(5)
	assert_eq(s.body.look_bits(), SettlerBody.ANIMS.keys().find("sit"))
	assert_lt(s.pos.distance_to(car.global_position), 2.0)
	GameCommands.rides.request_get_off(player)
	assert_gt(await _until(func() -> bool: return s.body.escort.riding == null, 2.0), -0.5, "함께 내림")
	assert_false(car.crew.has(s.body))
	assert_almost(s.body.global_basis.y.y, 1.0, 0.01, "똑바로 섬")


## 물에 뜬 배에도 건너 타고, 깊은 물에서는 앞사람이 내려도 배에 남아 있다가 발이 닿는 곳에서 내린다.
func test_escort_goes_by_boat() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort()
	var harbor := VehicleSystem.new()
	arena.add_child(harbor)
	var boat := harbor.add_vehicle("raft", Transform3D(Basis(), Vector3(14, 0.4, 14))) as Boat
	var sea := boat.drive as BoatDrive
	sea.test_level = 3.0
	boat.global_position.y = 3.0 - float(boat.def["draft"])
	await _go(s)
	player.global_position = boat.global_transform * Vector3(1.7, 0.2, 0)
	await physics_frames(1)
	assert_true(GameCommands.rides.request_drive(player, boat), "배에 탐")
	assert_gt(await _until(func() -> bool: return s.body.escort.riding == boat, 14.0), 0.0, "더 못 다가가는 물가에서 건너 탐")
	await physics_frames(10)
	assert_lt(s.pos.distance_to(boat.global_position), 2.0)
	GameCommands.rides.request_get_off(player)
	await physics_frames(90)
	assert_true(s.body.escort.riding == boat and boat.crew.has(s.body), "깊은 물에서는 배에 남음")
	assert_eq(s.mood, "배에서 기다리는 중")
	GameCommands.people.request_order(player, "", "stay")
	await physics_frames(60)
	assert_true(s.body.escort.riding == boat, "기다리라고 해도 물에는 내리지 않음")
	GameCommands.people.request_order(player, "", "follow")
	sea.test_level = 0.6
	boat.global_position.y = 0.45
	assert_gt(await _until(func() -> bool: return s.body.escort.riding == null, 4.0), -0.5, "발이 닿는 곳에서 내림")
	assert_false(boat.crew.has(s.body))
	assert_lt(absf(s.pos.y), 1.0)


# ---------------------------------------------------------------- 저장·창

func test_escort_state_survives_saving() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort({"rifle": 1, "rifle_ammo": 20})
	s.bag.wear = {"rifle": [50]}
	await _go(s)
	GameCommands.people.request_order(player, "", "quiet")
	await physics_frames(10)
	sys.bodies_allowed = false
	await physics_frames(20)
	s.mags = {"rifle": 3}
	assert_eq(SaveSystem.save_game(SLOT), OK)
	var before := JSON.stringify(s.to_dict())
	assert_eq(SaveSystem.load_game(SLOT), OK)
	var now := sys.people[0]
	assert_eq(now.order, "follow")
	assert_true(now.quiet and now.is_escorting())
	assert_eq(JSON.stringify(now.to_dict()), before)
	var told: Dictionary = sys.net_parts()[now.key]
	assert_false((told["escort"] as Dictionary).has("leader"), "손님의 열쇠는 알리지 않음")
	assert_eq(int(told["escort"]["seat"]), 0)
	assert_eq(int(told["bag"]["items"]["rifle_ammo"]), 20)


func test_crew_window_and_whistle() -> void:
	await _base({"canned_food": 20}, true)
	var hud: Hud = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	var s := _escort({"pistol": 1, "pistol_ammo": 9})
	await _until(func() -> bool: return s.body != null, 3.0)
	player.global_position = s.body.global_position + Vector3(0, 0, 1.2)
	assert_true(GameCommands.people.request_settler(player, s.body))
	var panel := hud.desk.settler_panel
	assert_true(panel._crew.visible and panel.orders["stay"].disabled and not panel.orders["follow"].disabled)
	panel.pack_pressed.emit()
	assert_true(hud.desk.storage_panel.visible and hud.desk.storage_panel.held_count("pistol_ammo") == 9, "짐 창")
	hud.desk.close_machine()
	GameCommands.people.request_settler(player, s.body)
	panel.orders["follow"].pressed.emit()
	assert_true(s.order == "follow" and not hud.machine_open)
	hud.crew.refresh(player, true, 1.0)
	assert_true(hud.crew.rows[0]["box"].visible and not hud.crew.rows[1]["box"].visible)
	assert_true((hud.crew.rows[0]["note"] as Label).text.contains("9"), (hud.crew.rows[0]["note"] as Label).text)
	hud.crew.whistle()
	assert_eq(s.order, "stay")
	hud.crew.whistle()
	assert_eq(s.order, "follow")
	hud.crew.open_menu()
	hud.crew.menu.point_at(hud.crew.menu.find("quiet"))
	assert_true(hud.crew.menu.choose() and s.quiet)


func test_scientist_fires_back_at_the_escort() -> void:
	await _base({"canned_food": 20}, true)
	var s := _escort({"rifle": 1, "rifle_ammo": 40})
	await _go(s)
	var science := ScientistSystem.new()
	arena.add_child(science)
	var squad := ScientistSquad.new("t", science.cover)
	await _until(func() -> bool: return s.pos.distance_to(player.global_position) < 4.5, 6.0)
	GameCommands.people.request_order(player, "", "stay")
	player.global_position = Vector3(-40, 0.1, -40)
	var foe := science.spawn("guard", {"key": "", "pos": s.pos + Vector3(14, 0, 0), "yaw": 0.0}, squad, 0)
	await physics_frames(2)
	foe.take_damage(1.0, s.body)
	assert_eq(foe.state, Scientist.State.COMBAT, "맞으면 싸움에 들어감")
	assert_gt(await _until(func() -> bool: return foe.foe == s.body and foe.shots > 0, 8.0), 0.0, "동료를 쏨")
	assert_gt(await _until(func() -> bool: return foe.is_dead() or s.is_fallen(), 60.0), 0.0, "어느 한쪽이 쓰러짐(동료 %d발, 체력 %d)" % [s.body.shots, roundi(s.health)])
