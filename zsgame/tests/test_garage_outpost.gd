## v0.78: 차고 문·선착장·탈것 정비대와 전진 기지(천막·깃발·일어날 곳 고르기).
extends TestCase

const SLOT := "unit_test_garage"
const TRUCKS := ["car_pickup", "car_truck", "army_pickup", "army_truck"]

var arena: Node3D
var world: Node3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var sys: VehicleSystem
var camps: OutpostSystem


func after_each() -> void:
	for n: Node3D in [arena, world]:
		if is_instance_valid(n):
			n.free()
	arena = null
	world = null
	SaveSystem.delete_save(SLOT)


func _arena() -> void:
	var a := TestHelpers.make_nav_arena(self, [], 160.0)
	arena = a["root"]
	player = a["player"]
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	sys = VehicleSystem.new()
	arena.add_child(sys)
	camps = OutpostSystem.new()
	arena.add_child(camps)
	player.global_position = Vector3(0, 0.2, 12)
	await physics_frames(4)


func _car(kind: String, at: Vector3, yaw := 0.0) -> Vehicle:
	var v := sys.add_vehicle(kind, Transform3D(Basis(Vector3.UP, yaw), at))
	v.parts = (v.def["parts"] as Dictionary).duplicate()
	v.fuel = 10.0
	v.refresh_look()
	return v


func _hold(input: Vector2, sec: float) -> void:
	for i in int(sec * 60.0):
		player.move_input = input
		await get_tree().physics_frame
	player.move_input = Vector2.ZERO


## 토대 가로 2칸 × 세로 3칸(윗면 0.1m, 안쪽이 -Z)과 앞쪽 가운데의 차고 문.
func _garage() -> Array[StructurePiece]:
	for x: float in [-1.5, 1.5]:
		for z in 3:
			bs.place("foundation", Transform3D(Basis(), Vector3(x, 0.1, -1.5 - z * 3.0)), 1.0)
	var out: Array[StructurePiece] = [bs.place("garage_frame", Transform3D(Basis(), Vector3(0, 0.1, 0)))]
	out.append(bs.place("garage_door", Transform3D(Basis(), Vector3(0, 0.1, 0))))
	return out


# ---------------------------------------------------------------- 차고

func test_garage_frame_needs_two_foundations() -> void:
	await _arena()
	var a := bs.place("foundation", Transform3D(Basis(), Vector3(-1.5, 0.1, -1.5)), 1.0)
	await physics_frames(2)
	var aim := {"collider": a, "position": Vector3(-0.3, 0.1, -0.1), "normal": Vector3.UP}
	var ev := bs.placer.evaluate("garage_frame", aim, Vector3(0, 0, 6), 0.0)
	assert_false(ev["ok"], "토대 한 칸에는 못 세움")
	assert_true(str(ev["reason"]).contains("두 칸"), str(ev["reason"]))
	bs.place("foundation", Transform3D(Basis(), Vector3(1.5, 0.1, -1.5)), 1.0)
	await physics_frames(2)
	ev = bs.placer.evaluate("garage_frame", aim, Vector3(0, 0, 6), 0.0)
	assert_true(ev["ok"], str(ev["reason"]))
	assert_lt((ev["xform"] as Transform3D).origin.distance_to(Vector3(0, 0.1, 0)), 0.01, "두 칸의 가운데")
	var frame := bs.place("garage_frame", ev["xform"])
	await physics_frames(2)
	ev = bs.placer.evaluate("wall", {"collider": a, "position": Vector3(-1.5, 0.1, -0.1), "normal": Vector3.UP}, Vector3(0, 0, 6), 0.0)
	assert_false(ev["ok"] and (ev["xform"] as Transform3D).origin.distance_to(Vector3(-1.5, 0.1, 0)) < 0.1, "문틀 자리에 벽을 겹쳐 세우지 못함")
	ev = bs.placer.evaluate("garage_door", {"collider": frame, "position": Vector3(0, 1.0, 0), "normal": Vector3.BACK}, Vector3(0, 0, 6), 0.0)
	assert_true(ev["ok"], "문틀에 문: %s" % ev["reason"])
	bs.place("wall", Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(-3, 0.1, -1.5)))
	bs.place("wall_half", Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(-3, 3.1, -1.5)))
	await physics_frames(2)
	ev = bs.placer.evaluate("floor", {"collider": frame, "position": Vector3(-1.5, 4.5, 0.1), "normal": Vector3.BACK}, Vector3(0, 0, 6), 0.0)
	assert_true(ev["ok"], "문틀 위에 지붕 바닥: %s" % ev["reason"])
	assert_almost((ev["xform"] as Transform3D).origin.y, 4.6, 0.02, "벽과 반벽을 쌓은 높이와 맞음")


func test_every_car_drives_in_and_out() -> void:
	await _arena()
	var g := _garage()
	for x: float in [-3.0, 3.0]:
		for z in 3:
			bs.place("wall", Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(x, 0.1, -1.5 - z * 3.0)))
			bs.place("wall_half", Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(x, 3.1, -1.5 - z * 3.0)))
	for kind: String in TRUCKS:
		var v := _car(kind, Vector3(0, 0.1, 9), PI)  # 앞이 -Z
		player.global_position = v.global_transform * Vector3(1.9, 0, 0)
		await physics_frames(2)
		assert_true(GameCommands.rides.request_drive(player, v), kind)
		assert_true(GameCommands.build.garage_ahead(player) == g[1], "가까운 차고 문을 앎")
		assert_false(g[1].is_open)
		player.try_attack()
		assert_true(g[1].is_open, "차 안에서 좌클릭으로 엶")
		for i in 300:
			player.move_input = Vector2(0, 0.4 if v.global_position.z > -4.6 else 0.0)
			await get_tree().physics_frame
			if v.global_position.z < -4.6 and v.linear_velocity.length() < 0.3:
				break
			if v.global_position.z < -4.6:
				player.jump_requested = true
		assert_lt(v.global_position.z, -4.4, "%s 안으로 들어감" % kind)
		assert_eq(v.crashes, 0, "%s 부딪히지 않음" % kind)
		player.try_attack()
		assert_false(g[1].is_open, "%s 들어간 뒤 닫힘" % kind)
		player.try_attack()
		for i in 480:
			player.move_input = Vector2(0, -0.7 if v.global_position.z < 3.2 else 0.0)
			await get_tree().physics_frame
			if v.global_position.z >= 3.2:
				break
		assert_gt(v.global_position.z, 3.0, "%s 뒤로 나옴" % kind)
		player.seat.get_off()
		v.free()
		g[1].set_open(false)
		await physics_frames(2)


## 비탈에 지은 차고: 1m 높은 토대로 경사로 두 줄을 타고 오른다.
func test_every_car_climbs_the_ramps() -> void:
	await _arena()
	for x: float in [-1.5, 1.5]:
		for z in 3:
			bs.place("foundation", Transform3D(Basis(), Vector3(x, 1.0, -1.5 - z * 3.0)), 1.5)
		bs.place("ramp", Transform3D(Basis(), Vector3(x, 1.0, 0)))
	bs.place("garage_frame", Transform3D(Basis(), Vector3(0, 1.0, 0)))
	for kind: String in TRUCKS:
		var v := _car(kind, Vector3(0, 0.1, 10), PI)
		player.global_position = v.global_transform * Vector3(1.9, 0, 0)
		await physics_frames(2)
		assert_true(GameCommands.rides.request_drive(player, v), kind)
		for i in 420:
			player.move_input = Vector2(0, 0.5)
			await get_tree().physics_frame
			if v.global_position.z < -4.0:
				break
		assert_lt(v.global_position.z, -3.9, "%s 경사로를 오름" % kind)
		assert_almost(v.global_position.y, 1.0, 0.3, "%s 토대 위" % kind)
		assert_eq(v.crashes, 0, "%s 부딪히지 않음" % kind)
		player.seat.get_off()
		v.free()
		await physics_frames(2)


func test_garage_door_does_not_close_on_a_car() -> void:
	await _arena()
	var g := _garage()
	g[1].set_open(true)
	_car("car_pickup", Vector3(0, 0.15, 0), PI)
	player.global_position = Vector3(2.2, 0.2, 1.2)
	await physics_frames(3)
	assert_true(g[1].is_hole_blocked())
	assert_false(GameCommands.build.request_toggle_door(player, g[1]), "차 위로 닫지 않음")
	assert_true(g[1].is_open)
	assert_true(g[0].can_interact() and g[0].get_interaction_prompt().contains("닫기"), "열린 문은 문틀을 보고 닫음")
	sys.all()[0].free()
	await physics_frames(2)
	g[0].interact(player)
	assert_false(g[1].is_open)


# ---------------------------------------------------------------- 정비대

func _bay_and_store() -> Array:
	var bay := bs.place("service_bay", Transform3D(Basis(), Vector3(4, 0, 0)), 1.0, "", 0, true)
	var box := bs.place("storage", Transform3D(Basis(), Vector3(7, 0, 0)), 1.0, "", 0, true)
	await physics_frames(2)
	return [bay, fs.sim.get_machine(box.piece_id), fs.sim.get_machine(bay.piece_id)]


func test_bay_services_and_unloads_by_hand() -> void:
	await _arena()
	var b: Array = await _bay_and_store()
	var box: FactorySim.Machine = b[1]
	var v := _car("car_pickup", Vector3(0, 0.05, 0))
	v.hp = v.max_hp() - 90.0
	player.global_position = Vector3(4, 0.1, -1.6)
	await physics_frames(2)
	assert_false(GameCommands.rides.request_bay_service(player, b[0], v), "재료가 없으면 그대로")
	fs.sim.insert(box, "metal_plate", 5)
	fs.sim.insert(box, "fuel", 6)
	fs.sim.insert(v.hold, "stone", 30)
	var kinds: Array = fs.panel.panel_info(b[0].piece_id, player.inventory)["actions"].map(func(a: Dictionary) -> String: return a["kind"])
	assert_eq(kinds, ["service", "unload_car", "toggle"], "창의 단추")
	assert_true(GameCommands.rides.request_bay_service(player, b[0], v))
	assert_eq([v.hp, v.fuel], [v.max_hp(), 16.0], "보관함의 재료로 손봄")
	assert_eq([int(box.inputs.get("metal_plate", 0)), int(box.inputs.get("fuel", 0))], [3, 0], "쓴 만큼만 줄어듦")
	assert_eq(int(GameCommands.rides.request_bay_unload(player, b[0], v)["moved"]), 30)
	assert_eq(int(box.inputs.get("stone", 0)), 30)
	player.global_position = Vector3(4, 0.1, -14)
	await physics_frames(2)
	assert_eq(int(GameCommands.rides.request_bay_unload(player, b[0], v)["moved"]), 0, "멀면 못 씀")


func test_bay_tends_a_car_that_comes_home() -> void:
	await _arena()
	var b: Array = await _bay_and_store()
	var box: FactorySim.Machine = b[1]
	fs.sim.insert(box, "metal_plate", 5)
	var v := _car("car_pickup", Vector3(0, 0.05, 0))
	v.hp = v.max_hp() - 40.0
	fs.sim.insert(v.hold, "stone", 30)
	fs.sim.insert(v.hold, "fuel", 7)
	player.global_position = v.global_transform * Vector3(1.7, 0, 0)
	await physics_frames(2)
	assert_true(GameCommands.rides.request_drive(player, v))
	await physics_frames(20)
	assert_eq(v.cargo_count(), 37, "타고 있는 동안은 그대로")
	v.leave()
	await physics_frames(120)
	assert_eq(int(box.inputs.get("stone", 0)), 30, "내리면 짐을 내림")
	assert_eq(int(v.hold.inputs.get("fuel", 0)), 7, "짐칸의 연료는 남김")
	assert_eq(v.hp, v.max_hp())
	b[2].enabled = false
	fs.sim.insert(v.hold, "wood", 5)
	v.board(player)
	v.leave()
	await physics_frames(120)
	assert_eq(int(v.hold.inputs.get("wood", 0)), 5, "꺼 두면 손대지 않음")
	b[2].enabled = true
	fs.sim.take(box, "metal_plate", 99)
	v.hp = v.max_hp() * 0.5
	var said: Array[String] = []
	var hear := func(t: String) -> void: said.append(t)
	EventBus.notification.connect(hear)
	v.board(player)
	v.leave()
	await physics_frames(120)
	EventBus.notification.disconnect(hear)
	assert_true(said.any(func(t: String) -> bool: return t.contains("재료가 없어")), "고칠 것이 있는데 재료가 없으면 알림: %s" % [said])


# ---------------------------------------------------------------- 전진 기지

func test_wake_places_and_choice() -> void:
	await _arena()
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	var home := bs.place("bed", Transform3D(Basis(), Vector3(0, 0, 0)), 1.0, "", 0, true)
	var near := bs.place("bed", Transform3D(Basis(), Vector3(6, 0, 0)), 1.0, "", 0, true)
	var tent := bs.place("tent", Transform3D(Basis(), Vector3(60, 0, 0)), 1.0, "", 0, true)
	bs.place("outpost_flag", Transform3D(Basis(), Vector3(64, 0, 0)), 1.0, "", 0, true)
	player.waking.home_bed = home.piece_id
	await physics_frames(2)
	var list := camps.wake_places(player)
	assert_eq(list.map(func(w: Dictionary) -> int: return w["id"]), [home.piece_id, tent.piece_id], "모인 침대는 한곳(%d 빠짐)" % near.piece_id)
	assert_true(str(list[1]["name"]).contains("전진 기지"), str(list[1]["name"]))
	player.stats.take_damage(10000.0) if player.stats.has_method("take_damage") else player.apply_damage(10000.0)
	await process_frames(2)
	assert_true(player.stats.dead and hud.death.is_death_screen_visible())
	var buttons: Array = hud.death._wake_box.get_children().filter(func(n: Node) -> bool: return n is Button)
	assert_eq(buttons.size(), 2)
	assert_true((buttons[0] as Button).disabled, "싸우며 누르던 클릭으로 골라지지 않게 잠깐 잠김")
	player.use_device_input = true
	var key := InputEventAction.new()
	key.action = "respawn"
	key.pressed = true
	player._unhandled_input(key)
	assert_true(player.stats.dead, "쓰러지며 누른 재장전 키로 일어나지 않음")
	await physics_frames(60)
	assert_false((buttons[0] as Button).disabled, "곧 풀림")
	(buttons[1] as Button).pressed.emit()
	assert_false(player.stats.dead)
	assert_lt(player.global_position.distance_to(tent.global_position), 3.0, "고른 천막에서 일어남")
	assert_gt(player.global_position.distance_to(tent.global_position), 1.5, "천막 앞에 섬")
	assert_eq(player.waking.home_bed, home.piece_id, "마지막으로 잔 곳은 그대로")
	assert_eq(hud.death._wake_box.get_child_count(), 0)
	player.apply_damage(10000.0)
	await physics_frames(60)
	player._unhandled_input(key)
	assert_false(player.stats.dead, "잠깐 뒤에는 키로 일어남")
	assert_lt(player.global_position.distance_to(home.global_position), 2.5)
	player.use_device_input = false


func test_unlit_campfire_is_not_a_stopped_machine() -> void:
	await _arena()
	var flag := bs.place("outpost_flag", Transform3D(Basis(), Vector3(0, 0, 0)), 1.0, "", 0, true)
	var fire := bs.place("campfire", Transform3D(Basis(), Vector3(3, 0, 0)), 1.0, "", 0, true)
	await physics_frames(5)
	fs.advance(1.0)
	assert_eq(camps.info(flag)["stopped"], 0, "안 쓰는 모닥불")
	fs.sim.insert(fs.sim.get_machine(fire.piece_id), "berries", 5)
	fs.advance(1.0)
	assert_eq(camps.info(flag)["stopped"], 1, "재료는 있는데 나무가 떨어진 모닥불")


func test_tent_sleeps_but_is_not_a_settler_bed() -> void:
	await _arena()
	var tent := bs.place("tent", Transform3D(Basis(), Vector3(0, 0, 0)), 1.0, "", 0, true)
	assert_true(tent.is_bed() and tent.is_camp())
	var settlers := SettlerSystem.new()
	arena.add_child(settlers)
	await physics_frames(2)
	assert_eq(settlers.free_beds().size(), 0, "천막은 생존자 침대로 치지 않음")
	player.global_position = Vector3(0, 0.1, -1.8)
	player.stats.fatigue = 60.0
	await physics_frames(2)
	assert_true(GameCommands.rest.request_sleep(player, tent)["slept"], "천막에서 잠")
	assert_eq(player.waking.home_bed, tent.piece_id)


func test_side_objective_built_is_noticed() -> void:
	await _arena()
	player.objectives.active = true
	player.objectives.step = Objectives.index_of("outpost")
	player.objectives._check_state()
	assert_eq(str(player.objectives.current()["id"]), "outpost")
	bs.place("outpost_flag", Transform3D(Basis(), Vector3(9, 0, 0)), 1.0, "", 0, true)
	EventBus.structure_built.emit("outpost_flag")
	assert_eq(player.objectives.step, Objectives.index_of("outpost") + 1, "깃발을 세우면 바로 이룸")


# ---------------------------------------------------------------- 진짜 섬

func _open() -> ChunkManager:
	world = load("res://game/world/open_world.tscn").instantiate()
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	sp.enabled = false
	sp.max_alive = 0
	(world.get_node("Animals") as AnimalSystem).enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	bs = world.get_node("BuildingSystem")
	fs = world.get_node("FactorySystem")
	sys = VehicleSystem.find(get_tree())
	camps = OutpostSystem.find(get_tree())
	return world.get_node("ChunkManager")


func _go(cm: ChunkManager, at: Vector3) -> void:
	cm.load_around_now(at, 1)
	for i in 400:
		player.global_position = at
		player.velocity = Vector3.ZERO
		await get_tree().physics_frame
		if i > 5 and cm._pending.is_empty() and cm._collision_queue.is_empty():
			break


## 바닷가에서 곧장 깊어지는 자리와 바다 쪽 방향.
func _shore(g: TerrainGen) -> Dictionary:
	var c: Vector2 = g.island.origin + Vector2.ONE * g.island.n * g.island.cell * 0.5
	for k in 72:
		var dir := Vector2.from_angle(k * TAU / 72.0)
		var r := g.island.n * g.island.cell * 0.5
		while r > 200.0 and g.water_depth(c.x + dir.x * r, c.y + dir.y * r) > 0.0:
			r -= 1.0
		var p := c + dir * r
		var d := g.water_depth(p.x + dir.x * 14.0, p.y + dir.y * 14.0)
		if d > 1.6 and d < 6.0 and g.atlas.places().all(func(f: Dictionary) -> bool: return p.distance_to(f["center"]) > 80.0):
			return {"at": p, "dir": dir}
	return {}


func test_pier_reaches_deep_water_and_boat_docks() -> void:
	var cm := _open()
	var g := cm.gen
	var s := _shore(g)
	assert_false(s.is_empty(), "바닷가를 찾음")
	if s.is_empty():
		return
	var p: Vector2 = s["at"]
	var dir := Vector3(s["dir"].x, 0, s["dir"].y)
	await _go(cm, Vector3(p.x, g.height(p.x, p.y) + 0.6, p.y))
	var yaw := atan2(-dir.x, -dir.z)
	var last: StructurePiece = null
	for i in 6:
		var aim: Dictionary
		if last == null:
			var from := Vector3(p.x, g.water_level(p.x, p.y) + 1.8, p.y)
			aim = {"from": from, "dir": (dir - Vector3.UP * 0.5).normalized()}
		else:
			aim = {"collider": last, "position": last.global_position + dir * 1.45, "normal": Vector3.UP}
		await physics_frames(2)
		var ev := bs.placer.evaluate("pier", aim, Vector3(p.x, 0, p.y), yaw)
		assert_true(ev["ok"], "%d번째 칸: %s" % [i + 1, ev["reason"]])
		if not ev["ok"]:
			return
		last = bs.place("pier", ev["xform"], ev["depth"])
	var end := last.global_position
	assert_gt(g.water_depth(end.x, end.z), 1.2, "토대를 놓을 수 없는 깊이까지")
	assert_almost(end.y - g.water_level(end.x, end.z), 0.6, 0.35, "수면 위 높이")
	await physics_frames(2)
	var on := bs.placer.evaluate("service_bay", {"collider": last, "position": end, "normal": Vector3.UP}, end, yaw)
	assert_true(on["ok"], "선착장 위에 기계: %s" % on["reason"])
	var side := Vector3(dir.z, 0, -dir.x)
	var boat := sys.add_vehicle("boat_motor", Transform3D(Basis(Vector3.UP, atan2(dir.x, dir.z)), end + side * 2.75)) as Boat
	boat.parts = (boat.def["parts"] as Dictionary).duplicate()
	boat.fuel = 10.0
	boat.global_position.y = g.water_level(end.x, end.z) - float(boat.def["draft"])
	player.global_position = end + Vector3.UP * 0.1 + side * 0.9
	await physics_frames(10)
	assert_true(GameCommands.rides.request_drive(player, boat), "선착장에서 바로 탐")
	await physics_frames(60)
	assert_eq(boat.crashes, 0, "대어 둔 배가 부딪혀 상하지 않음")
	player.seat.get_off()
	await physics_frames(20)
	assert_almost(player.global_position.y, end.y, 0.25, "선착장으로 내림")
	assert_true(player.is_on_floor())
	# 발이 닿는 얕은 물에서도 어느 쪽에 대었든 물속이 아니라 선착장으로 내린다
	var shallow: StructurePiece = null
	for q: StructurePiece in bs.pieces.values():
		var deep := g.water_depth(q.global_position.x, q.global_position.z)
		if q.type == "pier" and deep > 0.7 and deep < 1.3:
			shallow = q
	assert_true(shallow != null, "얕은 물 위의 칸")
	if shallow != null:
		var by := shallow.global_position
		for s2: float in [1.0, -1.0]:
			boat.global_transform = Transform3D(Basis(Vector3.UP, atan2(dir.x, dir.z)), Vector3(by.x, g.water_level(by.x, by.z) - float(boat.def["draft"]), by.z) + side * 2.75 * s2)
			await physics_frames(2)
			assert_almost(boat._footing(player.get_rid()).y, by.y, 0.2, "%s쪽에 대고 내림" % ("오른" if s2 > 0.0 else "왼"))


## 바닷가에서 걸어, 깊은 물에서 헤엄쳐 선착장에 오른다.
func test_walk_and_swim_up_onto_a_pier() -> void:
	var cm := _open()
	var g := cm.gen
	var s := _shore(g)
	var p: Vector2 = s["at"]
	var dir := Vector3(s["dir"].x, 0, s["dir"].y)
	await _go(cm, Vector3(p.x, g.height(p.x, p.y) + 0.6, p.y))
	var yaw := atan2(-dir.x, -dir.z)
	var lv := g.water_level(p.x + dir.x * 14.0, p.y + dir.z * 14.0)
	var tiles: Array[StructurePiece] = []
	for i in 6:
		var at := Vector3(p.x, 0, p.y) + dir * (1.5 + i * 3.0)
		at.y = lv + 0.6
		tiles.append(bs.place("pier", Transform3D(Basis(Vector3.UP, yaw), at), maxf(at.y - g.height(at.x, at.z), 0.6) + 0.5))
	await physics_frames(3)
	var side := Vector3(dir.z, 0, -dir.x)
	var low := Vector3.INF  # 걸어서 닿는 얕은 물, 상판보다 한 걸음(0.45m) 넘게 낮은 곳
	for q in tiles:
		var by := q.global_position + side * 3.5
		by.y = g.height(by.x, by.z)
		if low == Vector3.INF and lv - by.y > 0.1 and lv - by.y < 1.0:
			low = by
	assert_true(low != Vector3.INF, "얕은 물")
	player.global_position = low + Vector3.UP * 0.1
	player.rotation.y = atan2(side.x, side.z)
	await physics_frames(20)
	assert_false(player.water.swimming)
	player.move_input = Vector2(0, 1)
	var walked := false
	for i in 240:
		await physics_frames(1)
		if player.is_on_floor() and absf(player.global_position.y - (lv + 0.6)) < 0.12:
			walked = true
			break
	player.move_input = Vector2.ZERO
	assert_true(walked, "얕은 물에서 걸어 올라감(높이 차 %.2f)" % (lv + 0.6 - player.global_position.y))
	var end := tiles[5].global_position
	player.global_position = end + side * 4.0 - Vector3.UP * 1.8
	player.rotation.y = atan2(side.x, side.z)
	await physics_frames(60)
	assert_true(player.water.swimming, "헤엄치는 중")
	player.move_input = Vector2(0, 1)
	var up := false
	for i in 240:
		await physics_frames(1)
		if player.is_on_floor() and absf(player.global_position.y - end.y) < 0.12:
			up = true
			break
	player.move_input = Vector2.ZERO
	assert_true(up, "헤엄치다 기어오름(높이 차 %.2f)" % (end.y - player.global_position.y))


func test_flag_scouts_names_and_saves() -> void:
	var cm := _open()
	await _go(cm, player.global_position)
	var here := player.global_position
	var flag := bs.place("outpost_flag", Transform3D(Basis(), here + Vector3(3, 0, 0)), 1.0, "", 0, true)
	var places := PlaceSystem.find(get_tree())
	var before := places.known.size()
	camps.update()
	assert_eq(places.known.size(), before + 1, "세우면 하나를 알아냄")
	camps.update()
	assert_eq(places.known.size(), before + 1, "하루에 하나만")
	WorldTime.day += 1
	camps.update()
	assert_eq(places.known.size(), before + 2, "다음 날 하나 더")
	assert_true(camps.name_of(flag).contains(MapView.cell_of(cm.gen, Vector2(flag.global_position.x, flag.global_position.z))))
	assert_eq(camps.compass_marks(Vector2(here.x + 100.0, here.z)).size(), 1)
	assert_eq(camps.compass_marks(Vector2(here.x, here.z)).size(), 0, "곁에서는 표시 안 함")
	await physics_frames(2)
	var ev := bs.placer.evaluate("outpost_flag", {"collider": world, "position": here + Vector3(-4, 0, 0), "normal": Vector3.UP}, here, 0.0)
	assert_false(ev["ok"], "바로 옆에 또 세우지 못함")
	assert_true(SaveSystem.save_game(SLOT) == OK)
	var seen := places.known.duplicate()
	camps.scouted.clear()
	bs.clear_all()
	assert_true(SaveSystem.load_game(SLOT) == OK)
	await physics_frames(3)
	assert_eq(camps.flags().size(), 1)
	camps.update()
	assert_eq(places.known, seen, "불러와도 같은 날 또 알아내지 않음")


## 선착장 가장자리에 서서 띄운 뗏목은 그 자리에서 바로 탈 수 있다.
func test_raft_launched_from_a_pier_is_in_reach() -> void:
	var cm := _open()
	var g := cm.gen
	var s := _shore(g)
	var p: Vector2 = s["at"]
	var dir := Vector3(s["dir"].x, 0, s["dir"].y)
	await _go(cm, Vector3(p.x, g.height(p.x, p.y) + 0.6, p.y))
	var yaw := atan2(-dir.x, -dir.z)
	var end := Vector3.ZERO
	for i in 7:
		end = Vector3(p.x, 0, p.y) + dir * (1.5 + i * 3.0)
		end.y = g.water_level(p.x + dir.x * 14.0, p.y + dir.z * 14.0) + 0.6
		bs.place("pier", Transform3D(Basis(Vector3.UP, yaw), end), maxf(end.y - g.height(end.x, end.z), 0.6) + 0.5)
	await physics_frames(3)
	for way: Vector3 in [dir, Vector3(dir.z, 0, -dir.x), Vector3(-dir.z, 0, dir.x)]:
		player.global_position = end + way * 1.2 + Vector3.UP * 0.05
		player.rotation.y = atan2(-way.x, -way.z)
		await physics_frames(10)
		var raft := VehicleSystem.find(get_tree()).launch("raft", player.global_position, player.rotation.y)
		assert_true(raft != null, "뗏목이 뜸")
		if raft == null:
			continue
		await physics_frames(40)
		var to := raft.global_position + Vector3.UP * 0.4 - player.get_eye_position()
		player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length())
		await physics_frames(3)
		assert_true(player.get_focused() == raft, "가운데를 바라보면 안내가 뜸(%.1fm)" % to.length())
		assert_true(player._focus_text.contains("타기"), "안내가 타기: %s" % player._focus_text)
		player.try_interact()
		assert_true(player.seat.driving == raft, "그 자리에서 탐")
		raft.leave()
		await physics_frames(2)
		raft.free()
		await physics_frames(2)
