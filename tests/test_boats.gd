## v0.72: 배 — 뜨기, 노 젓기와 엔진, 타고 내리기, 열린 배에서 손에 든 것 쓰기, 띄우기·거두기, 떠다니는 화물, 저장.
extends TestCase

const SLOT := "unit_test_boats"
const LEVEL := 3.0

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


## 수면이 LEVEL인 시험장(바닥은 0).
func _arena(walls: Array = []) -> void:
	var bodies: Array = []
	for w: Array in walls:
		bodies.append(TestHelpers.make_box_body(w[0], w[1]))
	var a := TestHelpers.make_nav_arena(self, bodies, 200.0)
	arena = a["root"]
	player = a["player"]
	sys = VehicleSystem.new()
	arena.add_child(sys)
	await physics_frames(3)


func _boat(kind: String, at := Vector3(0, LEVEL, 0), yaw := 0.0) -> Boat:
	var v := sys.add_vehicle(kind, Transform3D(Basis(Vector3.UP, yaw), at)) as Boat
	if is_instance_valid(arena):
		(v.drive as BoatDrive).test_level = LEVEL
	v.global_position.y = LEVEL - float(v.def["draft"]) if is_instance_valid(arena) else at.y
	v.parts = (v.def["parts"] as Dictionary).duplicate()
	v.fuel = float(v.def["tank"]) * 0.5
	v.refresh_look()
	return v


func _get_in(v: Boat) -> void:
	player.global_position = v.global_transform * Vector3(1.7, 0.2, 0)
	await physics_frames(1)
	assert_true(GameCommands.rides.request_drive(player, v), "배에 탐")


func _hold(input: Vector2, sec: float) -> void:
	for i in int(sec * 60.0):
		player.move_input = input
		await get_tree().physics_frame
	player.move_input = Vector2.ZERO


func _open() -> void:
	world = load("res://game/world/open_world.tscn").instantiate()
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	sp.enabled = false
	sp.max_alive = 0
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	sys = VehicleSystem.find(get_tree())


func _place(kind: String) -> Dictionary:
	for f: Dictionary in cm.gen.atlas.places():
		if f["kind"] == kind:
			return f
	return {}


func _go(at: Vector3) -> void:
	cm.load_around_now(at, 1)
	player.global_position = at
	player.velocity = Vector3.ZERO
	for i in 400:
		await get_tree().physics_frame
		if i > 5 and cm._pending.is_empty() and cm._collision_queue.is_empty():
			break
		player.global_position = at


# ---------------------------------------------------------------- 자료

func test_data_is_valid() -> void:
	assert_eq(VehicleDB.validate(), PackedStringArray())
	assert_false("raft" in VehicleDB.kinds(), "차 목록에는 배가 없음")
	for kind: String in VehicleDB.boat_kinds():
		assert_true(VehicleDB.has(kind) and VehicleDB.boat_of_item(VehicleDB.get_def(kind)["kit"]) == kind, kind)
		assert_false(CraftingDB.get_recipe(VehicleDB.get_def(kind)["kit"]).is_empty(), "만들 수 있음: " + kind)
		assert_false(GameCommands.items.can_equip(VehicleDB.get_def(kind)["kit"]), "손에 들지 않고 씀")


# ---------------------------------------------------------------- 물 위

func test_boats_float_level_at_their_draft() -> void:
	await _arena()
	for kind: String in VehicleDB.boat_kinds():
		var b := _boat(kind)
		b.global_position.y = LEVEL + 0.6
		await _get_in(b)
		await _hold(Vector2.ZERO, 5.0)
		assert_almost(b.wet_depth(), float(b.def["draft"]), 0.09, kind + " 잠긴 깊이")
		assert_gt(b.global_transform.basis.y.y, 0.99, kind + " 바로 섬")
		assert_true(b.drive.grounded == 4 and not b.stalled, kind)
		player.seat.get_off()
		b.free()


func test_rowing_and_motoring_move_turn_and_glide_to_a_stop() -> void:
	await _arena()
	for kind: String in VehicleDB.boat_kinds():
		var b := _boat(kind, Vector3(0, LEVEL, -60))
		await _get_in(b)
		var top := float(b.def["speed"])
		await _hold(Vector2(0, 1), 9.0)
		assert_gt(b.drive.v, top * 0.8, kind + " 속도 %.1f" % b.drive.v)
		assert_lt(b.drive.v, top * 1.02, kind + " 최고 속도를 넘지 않음")
		var before := b.yaw()
		await _hold(Vector2(1, 1), 1.0)
		assert_lt(wrapf(b.yaw() - before, -PI, PI), -0.3, kind + " 오른쪽으로 돎")
		await _hold(Vector2(0, 0), 0.2)
		var side := absf(b.linear_velocity.dot(b.global_transform.basis.x))
		await _hold(Vector2(0, -1), 4.0)
		assert_lt(b.drive.v, 0.0, kind + " 뒤로")
		assert_lt(side, top * 0.6, kind + " 옆으로 크게 미끄러지지 않음 %.1f" % side)
		player.seat.get_off()
		b.free()


func test_rowing_makes_no_notices() -> void:
	await _arena()
	var b := _boat("raft")
	var notes: Array = []
	var cb := func(t: String) -> void: notes.append(t)
	await _get_in(b)
	EventBus.notification.connect(cb)
	await _hold(Vector2(0, 1), 1.0)
	EventBus.notification.disconnect(cb)
	assert_eq(notes, [], "뗏목은 연료가 없으니 연료 알림도 없음")


func test_raft_turns_on_the_spot_and_needs_no_fuel() -> void:
	await _arena()
	var b := _boat("raft")
	b.fuel = 0.0
	assert_true(b.is_complete() and b.can_run(), "부품과 연료 없이")
	await _get_in(b)
	var y := b.yaw()
	await _hold(Vector2(-1, 0), 2.0)
	assert_gt(wrapf(b.yaw() - y, -PI, PI), 0.6, "제자리에서 왼쪽으로")
	assert_lt(absf(b.drive.v), 0.5)
	var m := _boat("boat_motor", Vector3(20, LEVEL, 0))
	player.seat.get_off()
	m.fuel = 0.0
	await _get_in(m)
	await _hold(Vector2(0, 1), 2.0)
	assert_lt(m.linear_velocity.length(), 0.4, "연료가 없는 모터보트는 가지 않음")
	assert_false(m.why_not().is_empty())


func test_open_boat_lets_you_use_what_you_hold() -> void:
	await _arena()
	var b := _boat("raft")
	player.inventory.add_item("pistol", 1)
	player.inventory.add_item("pistol_ammo", 20)
	player.set_equipped("pistol")
	player.arms.set_mag("pistol", 5)
	await _get_in(b)
	assert_false(player.seat.in_cab(), "배는 열려 있음")
	assert_true(player.arms.try_shoot().get("fired", false), "배에서 쏨")
	assert_false(player.senses.is_sheltered(), "비를 맞음")
	var h: float = player.stats.health
	player.apply_damage(10.0, false, false, "bullet")
	assert_lt(player.stats.health, h - 5.0, "배는 막아 주지 않음")


# ---------------------------------------------------------------- 내리기

func test_hands_hold_the_wheel() -> void:
	await _arena()
	var v := _boat("boat_motor")
	assert_false(v.view.hand_shown("left"), "아무도 안 탔으면 손이 없음")
	await _get_in(v)
	await process_frames(2)
	assert_true(v.view.hand_shown("left") and v.view.hand_shown("right"), "맨손이면 두 손으로 핸들")
	var wheel: Array = v.def["steer_wheel"]
	var at := Vector3(wheel[0], wheel[1], wheel[2])
	for turn: float in [0.0, 1.0, -3.0]:
		v.view.pose_steer(turn)
		var palms := {}
		for side: String in ["left", "right"]:
			var arm: ArmRig = v.view._hands[side]
			palms[side] = v.view._rider.transform * arm.palm()
			assert_almost((palms[side] as Vector3).distance_to(at), VehicleView.RIM, 0.03, "손이 테 위에 있음")
			assert_gt(arm.elbow.z, arm.hand.origin.z, "팔꿈치는 몸 쪽")
			assert_lt(arm.forced, 3.0, "손목이 꺾일 수 있는 만큼만")
		assert_true(palms["left"].x > palms["right"].x, "두 손이 엇갈리지 않음")
	player.inventory.add_item("pistol", 1)
	player.set_equipped("pistol")
	await process_frames(2)
	assert_false(v.view.hand_shown("right"), "물건을 쥔 손은 핸들에서 뗌")
	player.set_equipped("")
	player.seat.get_off()
	await process_frames(2)
	assert_false(v.view.hand_shown("left") or v.view.hand_shown("right"), "내리면 손이 사라짐")


## 뗏목: 두 손이 노를 쥔 채 한쪽에서 몇 번 젓고 반대쪽으로 넘긴다. 젓는 동안 노깃이 물에 잠기고, 되돌릴 때는 물 밖으로 나온다.
func test_rowing_dips_the_blade_on_both_sides() -> void:
	await _arena()
	var raft := _boat("raft")
	var view := raft.view as RaftView
	var blade_end := ((view._steer.get_child(0) as MeshInstance3D).mesh.get_aabb().position.y) * Vector3.UP
	var lying := view._steer.transform
	assert_almost((lying * blade_end).y, lying.origin.y, 0.02, "아무도 안 타면 갑판에 눕혀 둠")
	await _get_in(raft)
	await _hold(Vector2(0, 1), 0.5)
	assert_true(view.hand_shown("left") and view.hand_shown("right"))
	var water := float(raft.def["draft"])
	var wet := {"left": 0, "right": 0}  # 젓는 동안(phase의 앞 절반) 물에 잠긴 채 지나간 프레임
	var dry := 0
	var strokes := RaftView.STROKES * 2
	var last := {}
	for i in strokes * 60:
		var phase := i * PI / 60.0
		view.pose_paddle(phase, 1.0)
		var tip: Vector3 = view._steer.transform * blade_end
		var part := fmod(phase / PI, 1.0)
		if part > 0.15 and part < 0.45 and tip.y < water - 0.05:
			wet["left" if tip.x > 0.0 else "right"] += 1
		elif part > 0.7 and part < 0.9 and tip.y > water:
			dry += 1
		var off: Array[float] = []  # 손바닥이 노에서 떨어진 거리
		for side: String in ["left", "right"]:
			var arm: ArmRig = view._hands[side]
			var palm: Vector3 = view._steer.transform.affine_inverse() * (view._rider.transform * arm.palm())
			off.append(Vector2(palm.x, palm.z).length())
			assert_lt(arm.forced, 3.0, "%s 손목이 꺾일 수 있는 만큼만 (%d)" % [side, i])
			if last.has(side):
				assert_lt((last[side] as Vector3).distance_to(arm.hand.origin), 0.06, "%s 손이 튀지 않음 (%d)" % [side, i])
			last[side] = arm.hand.origin
		assert_lt(off.min(), 0.04, "언제나 한 손은 노를 쥐고 있음 (%d)" % i)
		if not RaftView.is_passing(phase):
			assert_lt(off.max(), 0.04, "젓는 동안은 두 손으로 쥠 (%d)" % i)
	assert_gt(wet["left"], RaftView.STROKES * 12, "왼쪽에서 젓는 동안 노깃이 물에 잠김")
	assert_gt(wet["right"], RaftView.STROKES * 12, "오른쪽에서 젓는 동안 노깃이 물에 잠김")
	assert_gt(dry, strokes * 8, "되돌릴 때는 물 밖")
	player.seat.get_off()
	await process_frames(2)
	assert_true(view._steer.transform.is_equal_approx(lying), "내리면 노를 다시 내려놓음")


func test_leaving_steps_onto_a_pier_or_into_the_water() -> void:
	await _arena([[Vector3(4, 4.4, 20), Vector3(3.6, 2.2, 0)]])  # 수면 위 1.4m 상판
	var b := _boat("boat_motor")
	await _get_in(b)
	await _hold(Vector2.ZERO, 0.5)
	assert_true(player.try_interact(), "내림")
	assert_almost(player.global_position.y, 4.4, 0.3, "선착장 위")
	await physics_frames(100)
	assert_true(b.freeze, "사람이 내리면 그 자리에 섬")
	b.global_position.x = -30.0
	b.freeze = true
	await _get_in(b)
	await _hold(Vector2.ZERO, 0.3)
	player.seat.get_off()
	assert_almost(player.global_position.y, LEVEL - WaterSense.FLOAT_DEPTH, 0.2, "물속으로")
	assert_gt(Vector2(player.global_position.x - b.global_position.x, player.global_position.z - b.global_position.z).length(), 1.2, "배 옆")


func test_beached_boat_is_pushed_back_to_the_water() -> void:
	await _arena()
	var b := _boat("boat_motor")
	b.global_position.y = LEVEL + 0.1
	b.freeze = true
	assert_true(b.is_stranded(), "뭍에 있음")
	player.global_position = b.global_transform * Vector3(1.6, 0.0, -0.3)
	await physics_frames(1)
	assert_true(b.get_interaction_prompt().contains("띄우기"), b.get_interaction_prompt())
	assert_true(GameCommands.rides.request_recover_vehicle(player, b))
	await physics_frames(120)
	assert_almost(b.wet_depth(), float(b.def["draft"]), 0.1, "다시 뜸")


# ---------------------------------------------------------------- 짐과 고치기

func test_repair_cargo_and_packing_the_raft() -> void:
	await _arena()
	var b := _boat("raft")
	b.freeze = true
	b.hp = 150.0
	player.global_position = b.global_transform * Vector3(0, 0.0, -2.2)
	await physics_frames(1)
	assert_eq(b.zone_for(player), "hood", "뒤에서는 고치기·거두기")
	player.inventory.add_item("wood", 10)
	b.interact(player)
	assert_eq(b.hp, b.max_hp(), "나무로 고침")
	assert_eq(player.inventory.count_item("wood"), 5, "모자란 만큼만")
	assert_gt(GameCommands.rides.request_trunk_put(player, b, "wood", 5), 0, "짐을 실음")
	assert_false(GameCommands.rides.request_pack_boat(player, b), "짐이 있으면 못 거둠")
	b.hold.inputs.clear()
	b.interact(player)
	await process_frames(2)
	assert_eq(player.inventory.count_item("raft"), 1, "가방으로")
	assert_true(sys.all().is_empty())


func test_boat_left_afloat_can_be_boarded_whatever_the_waves() -> void:
	await _arena()
	for kind: String in VehicleDB.boat_kinds():
		var b := _boat(kind)
		for i in 600:
			await get_tree().physics_frame
			if b.freeze and i > 60:
				break
		assert_true(b.freeze, kind + " 저절로 닻을 내림")
		var stranded := 0
		for i in 120:  # 서 있는 배는 그대로이고 물결만 오르내린다
			(b.drive as BoatDrive)._time = i * 0.1
			stranded += int(b.is_stranded())
		assert_eq(stranded, 0, kind + " 떠 있는데 '물에 띄우기'가 나오면 탈 수 없음")
		b.global_position.y = LEVEL + 0.1
		assert_true(b.is_stranded(), kind + " 뭍에 올라간 배는 띄워야 함")
		b.free()


func test_save_state_round_trip_keeps_boat_cargo_and_damage() -> void:
	await _arena()
	var b := _boat("boat_motor", Vector3(3, LEVEL, 4), 0.7)
	b.hp = 111.0
	player.global_position = b.global_transform * Vector3(0, 0.3, 2.9)
	player.inventory.add_item("stone", 30)
	await physics_frames(1)
	assert_eq(b.zone_for(player), "trunk", "앞은 짐 상자")
	GameCommands.rides.request_trunk_put(player, b, "stone", 30)
	var d: Dictionary = JSON.parse_string(JSON.stringify(sys.save_state()))
	var at := b.global_position
	sys.load_state(d)
	var c := sys.all()[0] as Boat
	assert_true(c != null and c.kind == "boat_motor", "배로 돌아옴")
	assert_almost(c.global_position.distance_to(at), 0.0, 0.01)
	assert_almost(c.hp, 111.0, 0.01)
	assert_eq(c.cargo_count(), 30)
	assert_eq(sys.markers().size(), 0, "지도에 차로 나오지 않음")
	assert_eq(sys.markers(true).size(), 1)
	d["list"].append({"kind": "no_such_boat", "position": [0, 0, 0], "rotation": [0, 0, 0, 1]})
	sys.load_state(d)
	assert_eq(sys.all().size(), 1, "모르는 종류는 건너뜀")


# ---------------------------------------------------------------- 실제 섬

func test_harbor_launch_ride_and_reload() -> void:
	_open()
	var f := _place("harbor")
	var end: Vector3 = (f["xform"] as Transform3D) * Vector3(3.2, 1.6, 15.0)
	end.y = cm.gen.island.sea + 1.5
	await _go(end)
	await physics_frames(30)
	assert_almost(player.global_position.y, cm.gen.island.sea + 1.4, 0.15, "선착장 끝에 섬")
	player.rotation.y = (f["xform"] as Transform3D).basis.get_euler().y + PI
	player.inventory.add_item("raft", 1)
	assert_eq(GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("raft")), "launched", "바다 쪽으로 띄움")
	assert_eq(player.inventory.count_item("raft"), 0)
	var b := sys.all()[0] as Boat
	assert_true(b.board(player))
	await physics_frames(60)
	assert_true(b.drive.grounded == 4 and absf(b.wet_depth() - float(b.def["draft"])) < 0.12, "바다에 뜸 %.2f" % b.wet_depth())
	assert_eq(SaveSystem.save_game(SLOT), OK)
	player.seat.get_off()
	sys.load_state({})
	assert_eq(SaveSystem.load_game(SLOT), OK)
	await physics_frames(20)
	assert_eq(sys.all().size(), 1)
	assert_true(player.seat.driving is Boat, "탄 채로 이어짐")


func test_repaired_harbor_boat_floats_where_you_can_step_aboard() -> void:
	_open()
	for f: Dictionary in cm.gen.atlas.places():
		if f["kind"] != "harbor":
			continue
		var x: Transform3D = f["xform"]
		await _go(x * Vector3(6.0, 1.0, -4.0))
		var at := x * Vector3(7.6, 0.0, -7.4)
		at.y = cm.gen.height(at.x, at.z) + 0.1
		var b := sys.add_vehicle("boat_motor", Transform3D(x.basis, at)) as Boat
		b.parts = (b.def["parts"] as Dictionary).duplicate()
		var t := Time.get_ticks_usec()
		assert_true(b.recover(), "띄울 물")
		print("%s: %.1fm 옮김, %.1fms" % [f["name"], Vector2(b.global_position.x - at.x, b.global_position.z - at.z).length(), (Time.get_ticks_usec() - t) / 1000.0])
		assert_true(b._footing() != Vector3.INF, "헤엄치지 않고 타는 자리 %s" % str(x.affine_inverse() * b.global_position))
		var ahead := b.global_position + b.global_transform.basis.z * 6.0
		# 잠기는 깊이(0.25m)의 두 배면 바닥에 닿지 않고 나간다(얕은 모래톱을 낀 포구가 있음)
		assert_gt(cm.gen.water_depth(ahead.x, ahead.z), float(b.def["draft"]) * 2.0, "뱃머리가 트인 물 쪽")
		b.queue_free()
		await process_frames(2)


func test_wandering_zombies_stay_off_islets() -> void:
	_open()
	var f := _place("castaway")
	var at := Vector3(f["center"].x, 0, f["center"].y)
	at.y = cm.gen.height(at.x, at.z) + 1.0
	await _go(at)
	await physics_frames(30)
	var spawner: ZombieSpawner = world.get_node("ZombieSpawner")
	spawner.hard_cap = 10
	for k in 20:
		assert_true(spawner.try_spawn_near(at) == null, "떠도는 좀비는 작은 섬에 생기지 않음")
	assert_true(spawner.try_spawn_ring(at, 6.0, 20.0, "walker") != null, "정한 종류(섬에 자리 잡은 좀비·불러온 좀비)는 생김")


func test_flotsam_drifts_in_deep_water_and_stays_looted() -> void:
	_open()
	var g := cm.gen
	var fl := FlotsamSystem.find(get_tree())
	var when := FlotsamSystem.period()
	var n := 0
	var at := Vector2.INF
	for x in range(-15, 16):
		for z in range(-25, 8):
			var p := FlotsamSystem.spot(g, Vector2i(x, z), when)
			assert_eq(p, FlotsamSystem.spot(g, Vector2i(x, z), when), "같은 날은 같은 자리")
			if p != Vector2.INF:
				n += 1
				at = p
				assert_gt(g.water_depth(p.x, p.y), 2.9)
	assert_gt(n, 15, "바다에 %d개" % n)
	fl.set_physics_process(false)
	fl.update(g, Vector3(at.x + 5.0, 0, at.y))
	assert_gt(fl._nodes.size(), 0, "가까이 가면 떠 있음")
	var key: String = fl._nodes.keys()[0]
	var lc: LootContainer = fl._nodes[key]
	lc.ensure_rolled()
	assert_false(lc.items.is_empty())
	lc.set_items([])
	var d: Dictionary = JSON.parse_string(JSON.stringify(fl.save_state()))
	fl.load_state(d)
	fl.update(g, Vector3(at.x + 5.0, 0, at.y))
	assert_false(fl._nodes.has(key), "비운 상자는 다시 나오지 않음")


func test_bottle_letter_reveals_a_place_at_sea() -> void:
	_open()
	var places := PlaceSystem.find(get_tree())
	player.inventory.add_item("bottle_letter", 1)
	assert_eq(GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("bottle_letter")), "read")
	assert_eq(places.known.size(), 1)
	var f := cm.gen.atlas.places().filter(func(e: Dictionary) -> bool: return places.known.has(e["id"]))
	assert_true(f[0]["def"]["where"] in ["islet", "sea"], "바다 위의 자리")
	assert_eq(player.inventory.count_item("bottle_letter"), 0)
