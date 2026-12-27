## v0.100: 헬기 — 시동과 이륙, 제자리·전진·돌기, 멈추기, 착륙과 부딪힘, 날개가 닿을 때, 엔진 꺼짐, 조립품 놓기, 짐과 저장, 실제 섬.
extends TestCase

const SLOT := "unit_test_heli"

var arena: Node3D
var world: Node3D
var player: Player
var sys: VehicleSystem
var cm: ChunkManager


func after_each() -> void:
	for n: Node3D in [arena, world]:
		if is_instance_valid(n):
			n.free()
	arena = null
	world = null
	SaveSystem.delete_save(SLOT)


func _arena(walls: Array = []) -> void:
	var bodies: Array = []
	for w: Array in walls:
		bodies.append(TestHelpers.make_box_body(w[0], w[1]))
	var a := TestHelpers.make_nav_arena(self, bodies, 400.0)
	arena = a["root"]
	player = a["player"]
	sys = VehicleSystem.new()
	arena.add_child(sys)
	await physics_frames(3)


func _heli(kind := "heli_light", at := Vector3(0, 0.05, 0), yaw := 0.0) -> Heli:
	var v := sys.add_vehicle(kind, Transform3D(Basis(Vector3.UP, yaw), at)) as Heli
	v.parts = (v.def["parts"] as Dictionary).duplicate()
	v.fuel = float(v.def["tank"])
	v.hp = v.max_hp()
	v.refresh_look()
	return v


func _get_in(v: Heli) -> void:
	player.global_position = v.global_transform * Vector3(1.9, 0.2, 0.6)
	await physics_frames(2)
	assert_true(GameCommands.rides.request_drive(player, v), "헬기에 탐")


func _hold(input: Vector2, sec: float) -> void:
	for i in int(sec * 60.0):
		player.move_input = input
		await get_tree().physics_frame
	player.move_input = Vector2.ZERO


const UP := Vector2(0, 1)
const DOWN := Vector2(0, -1)


## 시동을 걸고 h(m)쯤까지 올라가 머문다.
func _climb_to(v: Heli, h: float) -> void:
	for i in 60 * 25:
		player.move_input = UP
		await get_tree().physics_frame
		if v.air().height > h:
			break
	player.move_input = Vector2.ZERO
	await _hold(Vector2.ZERO, 1.5)


func test_heli_data_is_valid() -> void:
	assert_eq(VehicleDB.validate(), PackedStringArray())
	for kind: String in VehicleDB.heli_kinds():
		var d := VehicleDB.get_def(kind)
		assert_true(CraftingDB.get_recipe(d["kit"]).size() > 0, kind + " 조립품 제작법")
		assert_eq(VehicleDB.heli_of_item(d["kit"]), kind)


func test_heli_takes_off_hovers_and_lands() -> void:
	for kind: String in VehicleDB.heli_kinds():
		await _arena()
		var v := _heli(kind)
		await _get_in(v)
		await _hold(UP, 1.0)
		assert_lt(v.global_position.y, 0.3, kind + " 날개가 돌기 전에는 뜨지 않음")
		await _climb_to(v, 12.0)
		var y := v.global_position.y
		await _hold(Vector2.ZERO, 4.0)
		print("%s: 높이 %.1f → %.1f, 기움 %.3f, 흘러감 %.2f" % [kind, y, v.global_position.y, v.global_transform.basis.y.y, Vector2(v.linear_velocity.x, v.linear_velocity.z).length()])
		assert_almost(v.global_position.y, y, 0.8, kind + " 손을 놓으면 그 높이")
		assert_gt(v.global_transform.basis.y.y, 0.99, kind + " 바로 섬")
		assert_true(v.is_flying())
		var sec := 0.0
		while v.air().grounded < 2 and sec < 15.0:
			await _hold(DOWN, 0.1)
			sec += 0.1
		await _hold(DOWN, 1.0)
		print("%s: 내려앉기 %.1f초, 차체 %d%%" % [kind, sec, v.hp_percent()])
		assert_lt(sec, 8.0, kind)
		assert_eq(v.hp_percent(), 100, kind + " 내리기 키만으로 살며시 앉음")
		player.seat.step_out()
		assert_true(player.seat.driving == null, kind + " 바로 내림")
		await physics_frames(90)
		assert_true(v.freeze, kind + " 세워짐")
		after_each()
		await process_frames(2)


func test_heli_flies_forward_turns_and_brakes() -> void:
	for kind: String in VehicleDB.heli_kinds():
		await _arena()
		var v := _heli(kind)
		await _get_in(v)
		await _climb_to(v, 20.0)
		var y := v.global_position.y
		v.air().tip(Vector2(0, 9.0))
		await _hold(Vector2.ZERO, 14.0)
		var top := v.air().v
		print("%s: 최고 속도 %.1f(정한 값 %.1f), 높이 변화 %.1f" % [kind, top, v.def["speed"], v.global_position.y - y])
		assert_almost(top, float(v.def["speed"]), 3.0, kind)
		assert_almost(v.global_position.y, y, 5.0, kind + " 앞으로 기울여도 높이를 크게 잃지 않음")
		var yaw := v.global_rotation.y
		await _hold(Vector2(1, 0), 1.0)
		var right := angle_difference(yaw, v.global_rotation.y)
		assert_lt(right, -0.15, kind + " D = 오른쪽으로 돎")
		var from := v.global_position
		var sec := 0.0
		while Vector2(v.linear_velocity.x, v.linear_velocity.z).length() > 1.5 and sec < 12.0:
			player.jump_requested = true
			await physics_frames(1)
			sec += 1.0 / 60.0
		print("%s: 멈추기 %.1f초 %.0fm" % [kind, sec, from.distance_to(v.global_position)])
		assert_lt(sec, 9.0, kind + " 제자리에 멈춤")
		after_each()
		await process_frames(2)


func test_autorotation_softens_the_landing() -> void:
	for flare: bool in [false, true]:
		await _arena()
		var v := _heli()
		await _get_in(v)
		await _climb_to(v, 40.0)
		v.fuel = 0.0
		var sink := 0.0
		for i in 60 * 20:
			player.move_input = UP if flare and v.air().height < 5.0 else Vector2.ZERO
			await get_tree().physics_frame
			sink = minf(sink, v.linear_velocity.y)
			if v.air().grounded > 0:
				break
		player.move_input = Vector2.ZERO
		await physics_frames(30)
		print("엔진 꺼짐 (늦춤 %s): 가장 빠르게 %.1fm/s, 차체 %d%%, 체력 %d" % [flare, sink, v.hp_percent(), roundi(player.stats.health)])
		assert_gt(sink, -10.0, "돌던 날개가 떨어지는 속도를 붙듦")
		assert_true(v.air().grounded > 0)
		assert_false(player.stats.dead)
		if flare:
			assert_gt(v.hp_percent(), 93, "땅에 닿기 직전에 늦추면 멀쩡함")
		else:
			assert_lt(v.hp_percent(), 92, "그냥 닿으면 상함")
		after_each()
		await process_frames(2)


func test_rotor_strike_and_hard_crash_hurt() -> void:
	await _arena([[Vector3(2, 30, 30), Vector3(0, 15, 22)]])
	var v := _heli()
	await _get_in(v)
	await _climb_to(v, 8.0)
	v.air().tip(Vector2(0, 0.25))
	for i in 60 * 8:
		await get_tree().physics_frame
		if v.struck > 0:
			break
	assert_gt(v.struck, 0, "날개가 벽에 닿음")
	assert_lt(v.hp_percent(), 100, "차체가 상함")
	print("벽에 닿은 뒤: 차체 %d%%, 체력 %d, 날개 %.2f" % [v.hp_percent(), roundi(player.stats.health), v.air().rotor])
	await physics_frames(60 * 6)
	print("6초 뒤: 닿은 횟수 %d, 차체 %d%%, 높이 %.1f, 체력 %d" % [v.struck, v.hp_percent(), v.air().height, roundi(player.stats.health)])
	assert_true(is_instance_valid(v), "부서져도 사라지지 않음")


func test_mouse_moves_the_stick_not_the_view() -> void:
	await _arena()
	var v := _heli()
	await _get_in(v)
	await _climb_to(v, 10.0)
	player.look_up_sign = 1.0
	player.rotate_look(0.0, 0.2)
	assert_almost(v.air().lean.y, 0.2, 0.001, "마우스를 앞으로 밀면 기수가 내려감")
	player.look_up_sign = -1.0
	player.rotate_look(-0.1, -0.1)
	assert_almost(v.air().lean.y, 0.3, 0.001, "위아래 시점 뒤집기는 비행에 섞이지 않음")
	assert_almost(v.air().lean.x, 0.1, 0.001, "오른쪽으로")
	Settings.set_value("invert_fly", true)
	player.look_up_sign = 1.0
	player.rotate_look(0.0, 0.1)
	assert_almost(v.air().lean.y, 0.2, 0.001, "헬기만 따로 뒤집을 수 있음")
	Settings.set_value("invert_fly", false)
	player.seat.looking = true
	var pitch := player.head.rotation.x
	player.rotate_look(0.0, 0.2)
	assert_almost(player.head.rotation.x, pitch + 0.2, 0.001, "둘러보는 동안은 시점")
	assert_false(bool(player.try_attack().get("attacked", false)), "조종 중에는 때리지 않음")


func test_leaving_in_the_air_needs_a_second_press() -> void:
	await _arena()
	var v := _heli()
	await _get_in(v)
	await _climb_to(v, 25.0)
	player.seat.step_out()
	assert_true(player.seat.driving == v, "한 번은 알리기만")
	player.seat.step_out()
	assert_true(player.seat.driving == null, "두 번이면 뛰어내림")
	await physics_frames(60 * 6)
	assert_true(player.stats.dead or player.stats.health < 60.0, "떨어지면 크게 다침")
	assert_true(v.freeze and v.hp > 0.0, "빈 헬기는 스스로 내려앉음(차체 %d%%, 높이 %.1f)" % [v.hp_percent(), v.air().height])


func test_kit_is_placed_on_flat_open_ground_only() -> void:
	await _arena([[Vector3(1, 6, 30), Vector3(-9, 3, 0)]])
	player.global_position = Vector3(0, 0.1, 0)
	player.rotation.y = 0.0
	player.inventory.add_item("heli_light_kit", 1)
	await physics_frames(2)
	var slot := player.inventory.first_slot_of("heli_light_kit")
	assert_eq(GameCommands.items.request_use_slot(player, slot), "placed")
	assert_eq(player.inventory.count_item("heli_light_kit"), 0)
	var v := sys.all()[0] as Heli
	assert_true(v != null and v.is_complete() and v.fuel == 0.0, "부품은 다 있고 연료는 없음")
	assert_gt(v.global_position.distance_to(player.global_position), 4.0)
	assert_eq(sys.markers().size() + sys.markers(true).size(), 0, "차나 배로 세지 않음")
	assert_eq(sys.heli_markers().size(), 1)
	player.inventory.add_item("heli_cargo_kit", 1)
	player.rotation.y = PI * 0.5  # 벽 쪽
	await physics_frames(2)
	assert_eq(GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("heli_cargo_kit")), "", "날개가 벽에 걸리는 자리")
	assert_eq(player.inventory.count_item("heli_cargo_kit"), 1, "그대로 지님")


func test_service_trunk_and_save() -> void:
	await _arena()
	var v := sys.add_vehicle("heli_cargo", Transform3D(Basis(), Vector3(0, 0.05, 0))) as Heli
	v.parts = {}
	player.global_position = v.global_transform * Vector3(0.0, 0.1, 4.6)
	for item: String in v.def["parts"]:
		player.inventory.add_item(item, int(v.def["parts"][item]))
	player.inventory.add_item("fuel", 30)
	await physics_frames(2)
	assert_true(GameCommands.rides.request_service_vehicle(player, v))
	GameCommands.rides.request_service_vehicle(player, v)
	assert_true(v.is_complete(), "부품을 다 닮")
	assert_eq(ceili(v.fuel), 30)
	player.global_position = v.global_transform * Vector3(2.0, 0.1, -1.6)
	player.inventory.add_item("stone", 50)
	assert_eq(GameCommands.rides.request_trunk_put(player, v, "stone", 50), 50, "짐칸")
	v.hp = 333.0
	v.air().rotor = 0.4
	var d: Dictionary = JSON.parse_string(JSON.stringify(sys.save_state()))
	sys.load_state(d)
	var w := sys.all()[0] as Heli
	assert_true(w != null and w.kind == "heli_cargo")
	assert_eq([w.cargo_count(), ceili(w.fuel), roundi(w.hp)], [50, 30, 333])
