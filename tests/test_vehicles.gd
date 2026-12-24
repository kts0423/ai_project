## v0.71: 고쳐서 모는 차 — 부품 달기, 연료, 운전, 부딪힘, 치기, 짐칸과 짐 내리기, 끼임, 저장.
extends TestCase

const SLOT := "unit_test_vehicles"

var arena: Node3D
var player: Player
var spawner: ZombieSpawner
var sys: VehicleSystem


func after_each() -> void:
	if is_instance_valid(arena):
		arena.free()
	arena = null
	SaveSystem.delete_save(SLOT)


func _arena(walls: Array = [], size := 260.0) -> void:
	var bodies: Array = []
	for w: Array in walls:
		bodies.append(TestHelpers.make_box_body(w[0], w[1]))
	var a := TestHelpers.make_nav_arena(self, bodies, size)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	sys = VehicleSystem.new()
	arena.add_child(sys)
	await physics_frames(5)


func _car(kind := "car_pickup", at := Vector3(0, 0.05, 0), yaw := 0.0) -> Vehicle:
	var v := sys.add_vehicle(kind, Transform3D(Basis(Vector3.UP, yaw), at))
	v.parts = (v.def["parts"] as Dictionary).duplicate()
	v.fuel = 20.0
	v.refresh_look()
	return v


func _get_in(v: Vehicle) -> void:
	player.global_position = v.global_transform * Vector3(1.7, 0, 0)
	await physics_frames(2)
	assert_true(GameCommands.rides.request_drive(player, v), "차에 탐")


## 물리에서 바로 조종 입력을 넣는다(Player가 매 프레임 다시 쓰므로 입력값으로 넣음).
func _hold(input: Vector2, sec: float, brake := false) -> void:
	for i in int(sec * 60.0):
		player.move_input = input
		if brake:
			player.jump_requested = true
		await get_tree().physics_frame
	player.move_input = Vector2.ZERO


func _wreck(kind := "car_pickup", at := Vector3(0, 0, 0)) -> LootContainer:
	var lc := LootContainer.new()
	lc.kind = kind
	lc.node_id = "wreck_1"
	lc.loot_seed = 77
	lc.position = at
	lc.add_to_group("vehicles")
	arena.add_child(lc)
	lc.ensure_rolled()
	return lc


# ---------------------------------------------------------------- 자료

func test_data_is_valid() -> void:
	assert_true(VehicleDB.validate().is_empty(), ", ".join(VehicleDB.validate()))
	for kind: String in VehicleDB.kinds():
		for s in 40:
			var p := VehicleDB.found_parts(kind, s)
			assert_eq(p, VehicleDB.found_parts(kind, s), "같은 차는 같은 부품")
			assert_false(VehicleDB.missing_text(kind, p).is_empty(), "처음부터 다 있는 차는 없음")
	for id: String in ["car_tire", "engine_parts", "car_battery", "biofuel"]:
		assert_false(CraftingDB.get_recipe(id).is_empty(), id)


func test_unfixable_car_always_gives_a_tire() -> void:
	assert_false(VehicleDB.has("car_sports"))
	for s in 60:
		var tires := 0
		for e: Dictionary in LootDB.roll_for_container("car_sports", s):
			tires += int(e["qty"]) if e["item"] == "car_tire" else 0
		assert_gt(tires, 0, "승용차에서는 언제나 타이어")


# ---------------------------------------------------------------- 고치기

func test_wreck_becomes_a_vehicle_with_the_first_part() -> void:
	await _arena()
	var lc := _wreck()
	player.global_position = Vector3(2.4, 0.1, 0)
	await physics_frames(2)
	assert_false(lc.is_fixable(), "뒤지기 전에는 뒤지기가 먼저")
	lc.set_items([])
	assert_true(lc.is_fixable() and lc.can_interact(), "비우면 고칠 수 있음")
	assert_eq(GameCommands.rides.request_fix_wreck(player, lc), null, "부품이 없으면 못 고침")
	assert_true(sys.all().is_empty() and lc.visible, "그대로 버려져 있음")
	var before := VehicleDB.found_parts("car_pickup", lc.loot_seed)
	var need: Dictionary = VehicleDB.get_def("car_pickup")["parts"]
	player.inventory.add_item("car_tire", 4)
	var v := GameCommands.rides.request_fix_wreck(player, lc)
	assert_true(v != null and lc.gone and not lc.visible, "잔해 대신 차가 섬")
	assert_eq(int(v.parts["car_tire"]), 4, "타이어를 다 닮")
	assert_eq(player.inventory.count_item("car_tire"), int(before["car_tire"]), "모자란 만큼만 씀")
	assert_false(v.is_complete() or GameCommands.rides.request_drive(player, v), "부품이 모자라면 못 탐")
	player.inventory.add_item("engine_parts", 2)
	player.inventory.add_item("car_battery", 1)
	player.inventory.add_item("fuel", 40)
	player.inventory.add_item("metal_plate", 20)
	assert_true(GameCommands.rides.request_service_vehicle(player, v))
	assert_true(v.is_complete() and v.can_run(), "다 고침")
	assert_almost(v.fuel, float(v.def["tank"]), 1.0, "연료를 가득")
	assert_eq(v.hp_percent(), 100, "철판으로 차체까지")
	assert_gt(player.inventory.count_item("fuel"), 0, "남은 연료는 그대로")
	assert_eq(int(need["engine_parts"]), int(v.parts["engine_parts"]))


func test_looking_at_each_part_offers_a_different_action() -> void:
	await _arena()
	var v := _car()
	assert_eq(v.zone_at(v.global_transform * Vector3(0, 1, 2.3)), "hood")
	assert_eq(v.zone_at(v.global_transform * Vector3(0.9, 1, 0.1)), "door")
	assert_eq(v.zone_at(v.global_transform * Vector3(0, 1, -2.3)), "trunk")
	var opened: Array = []
	var on_open := func(c: Node) -> void: opened.append(c)
	EventBus.trunk_opened.connect(on_open)
	player.global_position = Vector3(0, 0.1, -4.0)
	await physics_frames(2)
	v.interact(player)
	EventBus.trunk_opened.disconnect(on_open)
	assert_eq(opened, [v], "뒤에서는 짐칸")
	player.global_position = Vector3(1.8, 0.1, 0.1)
	await physics_frames(2)
	v.interact(player)
	assert_eq(player.seat.driving, v, "옆에서는 타기")


# ---------------------------------------------------------------- 운전

func test_every_vehicle_reaches_speed_stops_and_turns() -> void:
	await _arena([], 700.0)
	for kind: String in VehicleDB.kinds():
		var v := _car(kind, Vector3(0, 0.05, -300))
		await _get_in(v)
		await physics_frames(40)
		assert_almost(v.global_position.y, 0.0, 0.06, kind + ": 바퀴로 제 높이에 섬")
		assert_eq(v.drive.grounded, v.wheels.size(), kind + ": 모든 바퀴가 땅에")
		await _hold(Vector2(0, 1), 14.0)
		assert_gt(v.drive.v, float(v.def["speed"]) * 0.88, kind + ": 최고 속도 가까이")
		assert_lt(v.drive.v, float(v.def["speed"]) * 1.03, kind + ": 최고 속도를 넘지 않음")
		assert_almost(v.global_position.x, 0.0, 1.0, kind + ": 곧게 감")
		var z := v.global_position.z
		var t := 0
		while v.drive.v > 0.3 and t < 600:
			player.move_input = Vector2(0, -1)
			await get_tree().physics_frame
			t += 1
		assert_lt(v.global_position.z - z, 40.0, kind + ": 40m 안에 섬")
		var y := v.yaw()
		await _hold(Vector2(0, 1), 2.0)
		await _hold(Vector2(1, 1), 3.0)
		assert_lt(wrapf(v.yaw() - y, -PI, PI), -0.6, kind + ": 오른쪽으로 돎")
		assert_gt(v.global_transform.basis.y.y, 0.95, kind + ": 뒤집히지 않음")
		player.seat.get_off()
		v.free()


## 실제 키 입력으로 몰 때의 손 브레이크(다른 시험은 장치 입력을 끄고 값을 직접 넣는다)
func test_jump_key_is_the_handbrake() -> void:
	await _arena()
	var v := _car()
	await _get_in(v)
	player.use_device_input = true
	Input.action_press("jump")
	await get_tree().physics_frame
	await get_tree().physics_frame
	var held := v.drive.handbrake
	Input.action_release("jump")
	await get_tree().physics_frame
	await get_tree().physics_frame
	player.use_device_input = false
	assert_true(held, "점프 키를 누르는 동안 손 브레이크")
	assert_false(v.drive.handbrake, "떼면 풀림")


func test_leaving_a_fast_car_asks_first() -> void:
	await _arena()
	var v := _car("car_pickup", Vector3(0, 0.05, -60))
	await _get_in(v)
	await _hold(Vector2(0, 1), 4.0)
	assert_gt(v.linear_velocity.length(), Vehicle.EXIT_SAFE_SPEED)
	var hp := player.stats.health
	assert_true(player.try_interact())
	assert_eq(player.seat.driving, v, "빠를 때 한 번은 알리기만")
	assert_true(player.try_interact())
	assert_eq(player.seat.driving, null, "곧 한 번 더 누르면 뛰어내림")
	assert_lt(player.stats.health, hp, "그 대신 다침")
	player.stats.health = hp
	player.stats.fractures.clear()
	await physics_frames(200)
	await _get_in(v)
	player.try_interact()
	assert_eq(player.seat.driving, null, "서 있으면 바로 내림")
	assert_almost(player.stats.health, hp, 0.5)


func test_hard_turn_at_top_speed_does_not_roll_over() -> void:
	await _arena([], 700.0)
	for kind: String in VehicleDB.kinds():
		var v := _car(kind, Vector3(0, 0.05, -300))
		await _get_in(v)
		player.stats.health = 100.0
		await _hold(Vector2(0, 1), 11.0)
		var low := 1.0
		for i in 150:
			player.move_input = Vector2(1, 1) if i < 75 else Vector2(-1, 1)
			await get_tree().physics_frame
			low = minf(low, v.global_transform.basis.y.y)
		player.stats.health = 1000.0
		assert_gt(low, 0.9, "%s: 급하게 꺾어도 서 있음(%.2f)" % [kind, low])
		player.seat.get_off()
		v.free()


func test_climbs_a_slope_and_holds_there_when_parked() -> void:
	await _arena()
	var ramp := TestHelpers.make_box_body(Vector3(14, 1, 70), Vector3(0, 9.0, 45))
	ramp.rotation_degrees.x = -17.0
	arena.add_child(ramp)
	for kind: String in ["car_pickup", "army_truck"]:
		var v := _car(kind, Vector3(0, 0.05, -6))
		await _get_in(v)
		await _hold(Vector2(0, 1), 7.5)
		assert_gt(v.global_position.y, 4.0, kind + ": 17도 비탈을 오름")
		await _hold(Vector2(0, 0), 2.5, true)
		player.seat.get_off()
		var at := v.global_position
		await physics_frames(240)
		assert_true(v.freeze, kind + ": 내리면 멈춰 굳음")
		assert_lt(v.global_position.distance_to(at), 0.6, kind + ": 비탈에서 미끄러지지 않음")
		v.free()


func test_fuel_burns_and_runs_out() -> void:
	await _arena([], 500.0)
	var v := _car("car_pickup", Vector3(0, 0.05, -200))
	await _get_in(v)
	await _hold(Vector2(0, 1), 5.0)
	var used := 20.0 - v.fuel
	assert_gt(used, 0.05, "달린 만큼 줄어듦")
	assert_lt(used, 1.0, "한 통으로 멀리 감")
	v.fuel = 0.001
	await _hold(Vector2(0, 1), 9.0)
	assert_eq(v.fuel, 0.0)
	assert_lt(v.drive.v, 13.0, "연료가 없으면 느려짐")
	assert_false(v.why_not().is_empty())


func test_crash_hurts_the_car_and_the_driver() -> void:
	await _arena([[Vector3(30, 4, 2), Vector3(0, 2, 60)]])
	var v := _car("car_pickup", Vector3(0, 0.05, 40))
	await _get_in(v)
	await _hold(Vector2(0, 1), 1.2)
	v.linear_velocity = Vector3(0, 0, 18)
	v._last_v = v.linear_velocity
	var hp := v.hp
	await _hold(Vector2(0, 1), 2.0)
	assert_gt(v.crashes, 0, "부딪힘을 느낌")
	assert_lt(v.hp, hp - 40.0, "차체가 상함")
	assert_lt(player.stats.health, 100.0, "탄 사람도 다침")
	assert_gt(player.stats.health, 20.0, "한 번에 죽지는 않음")
	assert_lt(v.global_position.z, 59.0, "벽을 뚫지 않음")
	v.hurt(9999.0)
	assert_false(v.can_run(), "다 부서지면 못 감")
	assert_true(is_instance_valid(v) and sys.all().size() == 1, "차는 없어지지 않음")


func test_runs_over_zombies_and_shields_the_driver() -> void:
	await _arena()
	var v := _car("car_pickup", Vector3(0, 0.05, -30))
	await _get_in(v)
	player.apply_damage(20.0, true, true, "bite")
	assert_almost(player.stats.health, 96.0, 0.01, "차가 대신 맞음")
	assert_false(player.stats.bleeding, "문 안에서는 피가 안 남")
	var z := spawner.spawn("walker", Vector3(0, 0.1, 10))
	var hp := v.hp
	await _hold(Vector2(0, 1), 5.0)
	assert_true(not is_instance_valid(z) or z.is_dead(), "치인 좀비가 쓰러짐")
	assert_lt(v.hp, hp, "차도 조금 상함")
	assert_gt(v.global_position.z, 12.0, "뚫고 지나감")


func test_getting_out_uses_a_free_side() -> void:
	await _arena([[Vector3(1, 3, 8), Vector3(1.75, 1.5, 0)]])
	var v := _car()
	assert_true(v.board(player))
	await physics_frames(3)
	assert_eq(player.collision_mask, 0)
	player.try_interact()
	assert_eq(player.seat.driving, null, "내림")
	assert_lt(player.global_position.x, -1.0, "막힌 문 반대쪽으로")
	await physics_frames(30)
	assert_almost(player.global_position.y, 0.0, 0.1, "땅에 섬")
	assert_true(player.collision_mask != 0)


func test_weapons_and_building_wait_while_driving() -> void:
	await _arena()
	player.inventory.add_item("pistol", 1)
	player.set_equipped("pistol")
	var v := _car()
	await _get_in(v)
	assert_false(bool(player.arms.try_shoot().get("fired", false)), "운전 중에는 못 쏨")
	player.inventory.add_item("building_plan", 1)
	player.build.toggle_tool("building_plan")
	assert_false(player.build.active, "운전 중에는 못 지음")


# ---------------------------------------------------------------- 짐칸

func test_trunk_carries_and_unloads_to_nearby_stores() -> void:
	await _arena()
	var bs := BuildingSystem.new()
	bs.name = "BuildingSystem"
	arena.add_child(bs)
	var fs := FactorySystem.new()
	arena.add_child(fs)
	await physics_frames(2)
	var v := _car()
	player.global_position = Vector3(0, 0.1, -3.6)
	await physics_frames(2)
	player.inventory.add_item("wood", 80)
	player.inventory.add_item("knife", 1, [7])
	assert_eq(GameCommands.rides.request_trunk_put(player, v, "wood"), 80)
	assert_eq(GameCommands.rides.request_trunk_put(player, v, "knife"), 1)
	assert_eq(v.cargo_count(), 81)
	assert_eq(int(GameCommands.rides.request_unload(player, v)["moved"]), 0, "둘레에 보관함이 없으면 그대로")
	var a := fs.sim.add_machine(9001, "storage", Vector3(6, 0, 0))
	var b := fs.sim.add_machine(9002, "storage", Vector3(8, 0, 0))
	b.keeps["material"] = true
	var r := GameCommands.rides.request_unload(player, v)
	assert_eq([int(r["moved"]), int(r["left"])], [81, 0], "한 번에 다 내림")
	assert_eq(int(b.inputs.get("wood", 0)), 80, "나무는 재료를 맡은 보관함으로")
	assert_eq(int(a.inputs.get("knife", 0)), 1, "칼은 갈래를 안 정한 보관함으로")
	fs.sim.take(a, "knife", 1)
	assert_eq(fs.sim.last_taken_wear, [7], "닳은 정도도 그대로")
	v.board(player)
	assert_eq(GameCommands.rides.request_trunk_put(player, v, "wood"), 0, "타고 있을 때는 못 엶")


func test_trunk_window_moves_items() -> void:
	await _arena()
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	var v := _car()
	player.global_position = Vector3(0, 0.1, -3.6)
	player.inventory.add_item("stone", 40)
	await physics_frames(3)
	assert_true(GameCommands.rides.request_open_trunk(player, v))
	await get_tree().process_frame
	assert_true(hud.desk.storage_panel.visible and hud.machine_open, "짐칸 창이 열림")
	assert_true(hud.desk.storage_panel.buttons["unload"].visible and not hud.desk.storage_panel.buttons["tidy"].visible)
	hud.desk._on_storage("put", "stone", true)
	assert_eq(int(v.hold.inputs.get("stone", 0)), 20, "절반 넣기")
	hud.desk._on_storage("take", "stone", false)
	assert_eq(player.inventory.count_item("stone"), 40, "다시 꺼냄")
	hud.desk.close_machine()
	assert_false(hud.desk.storage_panel.visible)


# ---------------------------------------------------------------- 끼임과 저장

func test_wedged_and_overturned_cars_can_be_recovered() -> void:
	await _arena([[Vector3(20, 3, 1), Vector3(0, 1.5, 3.2)]])
	var v := _car()
	await _get_in(v)
	await _hold(Vector2(0, 1), 3.5)
	assert_true(v.wedged, "밟아도 안 가면 끼인 것")
	assert_true(GameCommands.rides.request_recover_vehicle(player, v), "탄 채 끌어내기")
	player.seat.get_off()
	v.global_transform = Transform3D(Basis(Vector3.FORWARD, PI), Vector3(20, 2.0, 0))
	v.freeze = true
	assert_true(v.is_stranded(), "뒤집힘")
	player.global_position = Vector3(22, 0.1, 0)
	await physics_frames(2)
	assert_true(GameCommands.rides.request_recover_vehicle(player, v), "밖에서 끌어내기")
	await physics_frames(240)
	assert_gt(v.global_transform.basis.y.y, 0.98, "바로 섬")
	assert_true(v.freeze, "다시 굳음 %s %s 땅 %d" % [v.linear_velocity, v.angular_velocity, v.drive.grounded])


func test_save_and_load_keeps_car_cargo_and_driver() -> void:
	await _arena()
	var lc := _wreck("car_truck", Vector3(20, 0, 0))
	lc.set_items([])
	player.global_position = Vector3(17.5, 0.1, 0)
	player.inventory.add_item("engine_parts", 4)
	await physics_frames(2)
	var t := GameCommands.rides.request_fix_wreck(player, lc)
	assert_true(t != null)
	var v := _car("army_pickup", Vector3(-10, 0.05, 0), 0.7)
	v.fuel = 11.5
	v.hp = 321.0
	v.trunk().inputs = {"iron_ore": 55}
	await _get_in(v)
	await _hold(Vector2(0, 1), 1.5)
	var at := v.global_position
	var y := v.yaw()
	var fuel := v.fuel
	assert_eq(SaveSystem.save_game(SLOT), OK)
	await _hold(Vector2(1, 1), 2.0)
	assert_eq(SaveSystem.load_game(SLOT), OK)
	await physics_frames(4)
	assert_eq(sys.all().size(), 2, "두 대 모두")
	var back := player.seat.driving
	assert_true(back != null and back.kind == "army_pickup", "타고 있던 차에 다시 탐")
	assert_lt(back.global_position.distance_to(at), 0.6)
	assert_almost(wrapf(back.yaw() - y, -PI, PI), 0.0, 0.05)
	assert_almost(back.fuel, fuel, 0.05)
	assert_almost(back.hp, 321.0, 0.5)
	assert_eq(int(back.hold.inputs.get("iron_ore", 0)), 55)
	assert_true(lc.gone, "고친 잔해는 계속 없음")
	sys.reset_state()
	assert_true(sys.all().is_empty() and player.seat.driving == null, "차가 없던 저장")
	assert_true(lc.visible and lc.can_interact(), "잔해가 돌아옴")
