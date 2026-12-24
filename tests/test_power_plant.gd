## v0.45: 발전소 — 자리, 건물, 길찾기, 연료·밸브·시동, 며칠 뒤 멈춤, 섬 가로등과 전력 인입함, 먼 풍경의 굴뚝, 저장.
extends TestCase

const ID := "f_power_plant"

var cfg: Dictionary
var world: Node3D
var player: Player
var cm: ChunkManager
var sys: FacilitySystem
var sp: ZombieSpawner
var f: Dictionary
var _saved_day := 1
var _saved_hour := 12.0


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]
	_saved_day = WorldTime.day
	_saved_hour = WorldTime.hour


func after_each() -> void:
	WorldTime.day = _saved_day
	WorldTime.set_hour(_saved_hour)


static func _plant(g: TerrainGen) -> Dictionary:
	for e: Dictionary in g.atlas.facilities():
		if e["kind"] == "power_plant":
			return e
	return {}


## 열린 월드에서 발전소 기준 자리(x, z)로 옮기고 둘레 청크를 올린다.
func _go(x: float, z: float, lift := 0.1, ring := 1) -> void:
	if world == null or not is_instance_valid(world):
		world = load("res://game/world/open_world.tscn").instantiate()
		sp = world.get_node("ZombieSpawner")
		sp.enabled = false
		sp.max_alive = 0
		add_child(world)
		player = world.get_node("Player")
		player.use_device_input = false
		cm = world.get_node("ChunkManager")
		sys = FacilitySystem.find(get_tree())
		f = _plant(cm.gen)
	var p := _at(x, z, lift)
	cm.load_around_now(p, ring)
	player.global_position = p
	player.velocity = Vector3.ZERO
	await physics_frames(3)


func _at(x: float, z: float, lift := 0.0) -> Vector3:
	var w := FacilityGen.to_world(f, Vector2(x, z))
	return Vector3(w.x, float(f["pad_h"]) + lift, w.y)


func _wait_nav() -> void:
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 25000:
		await get_tree().physics_frame
		if cm.chunks.values().all(func(c: TerrainChunk) -> bool: return c.is_nav_on_map()):
			return


func _device(kind: String) -> FacilityDevice:
	for n in world.find_children("*", "Node3D", true, false):
		if n is FacilityDevice and n.kind == kind:
			return n
	return null


## 장치 앞에 서서 쓴다(앞 = 장치의 +Z).
func _use(kind: String) -> bool:
	var d := _device(kind)
	assert_true(d != null, "장치 " + kind)
	if d == null:
		return false
	player.global_position = d.global_transform * Vector3(0, 0.05, 1.1)
	player.velocity = Vector3.ZERO
	return GameCommands.sites.request_use_device(player, d)


func _start_running() -> void:
	sys.do_step(ID, "fuel")
	sys.do_step(ID, "valve")
	assert_true(sys.start_generator(ID))
	sys.state_of(ID)["left"] = 0.05
	await physics_frames(8)
	assert_eq(sys.power(ID), FacilitySystem.POWER_ON)


# ---------------------------------------------------------------- 자리와 데이터

func test_every_seed_gets_a_plant_and_keeps_the_base() -> void:
	assert_gt(TerrainGen.LATEST_WORLD, 4)
	for s: int in [20261217, 2, 9, 77, 5555]:
		var tag := "시드 %d: " % s
		var g5 := TerrainGen.new(cfg, {}, 5, s)
		var g4 := TerrainGen.new(cfg, {}, 4, s)
		var p := _plant(g5)
		assert_false(p.is_empty(), tag + "발전소가 있음")
		if p.is_empty():
			continue
		assert_eq(g4.atlas.facilities().size(), 1, tag + "판 4에는 군사시설만")
		var base: Dictionary = g4.atlas.facilities()[0]
		assert_eq(g5.atlas.facilities()[0]["center"], base["center"], tag + "군사시설 자리는 그대로")
		assert_false((p["reach_rect"] as Rect2).intersects(base["reach_rect"]), tag + "두 시설이 안 겹침")
		assert_gt(p["pad_h"], g5.island.sea + 1.0, tag + "물 위")
		assert_gt((p["center"] as Vector2).length(), 400.0, tag + "시작점에서 떨어져 있음")
		var half: Vector2 = p["lhalf"]
		for t: Dictionary in g5.atlas.all_towns():
			assert_false((t["bbox"] as Rect2).intersects(FacilityGen.bounds(p, half)), tag + "마을과 안 겹침")
		for q: Vector2 in [Vector2.ZERO, half * 0.98, -half * 0.98, Vector2(half.x, -half.y) * 0.98]:
			var w := FacilityGen.to_world(p, q)
			assert_almost(g5.height(w.x, w.y), p["pad_h"], 0.02, tag + "평평한 땅")
		# 판 4 저장의 땅은 발전소 자리만 빼고 같다
		for i in 24:
			var w: Vector2 = base["center"] + Vector2.from_angle(i) * (20.0 + i * 60.0)
			if not (p["reach_rect"] as Rect2).has_point(w):
				assert_almost(g5.height(w.x, w.y), g4.height(w.x, w.y), 0.0001, tag + "다른 땅은 그대로")


func test_layout_data_is_valid() -> void:
	var g := TerrainGen.new(cfg)
	var p := _plant(g)
	var def: Dictionary = p["def"]
	var half: Vector2 = p["lhalf"]
	assert_eq(g.area_name(p["center"].x, p["center"].y), "발전소")
	var kinds := {}
	var devices := {}
	var rects: Array = []
	for e: Dictionary in def["buildings"]:
		assert_true(FacilityGen.SIZES.has(e["type"]), "크기 정의 %s" % e["type"])
		var at := Vector2(e["pos"][0], e["pos"][1])
		var size: Vector2 = FacilityGen.SIZES[e["type"]]
		if absf(fposmod(float(e["yaw_deg"]), 180.0) - 90.0) < 1.0:
			size = Vector2(size.y, size.x)
		assert_true(absf(at.x) + size.x <= half.x and absf(at.y) + size.y <= half.y, "%s 담장 안" % e["type"])
		var data := FacilityShapes.build(e["type"], 7, "t_", Transform3D())
		assert_false((data["mesh"] as Dictionary).is_empty(), "모양 %s" % e["type"])
		for c: Dictionary in data["containers"]:
			kinds[c["kind"]] = true
		for n: Dictionary in data["nodes"]:
			if n["kind"] == "device":
				devices[n["device"]] = true
		rects.append(Rect2(at - size, size * 2.0))
	for v: Array in def["vehicles"]:
		kinds[v[0]] = true
	for k: String in kinds:
		assert_true(LootDB.has_container(k), "상자 종류 %s" % k)
		assert_false(ModelLibrary.container_parts(k, LootDB.container_def(k)["size"]).is_empty(), "모델 %s" % k)
	assert_true(kinds.has("electric_cabinet") and kinds.has("parts_crate"))
	assert_true(devices.has("hopper") and devices.has("valve") and devices.has("lever"), "장치 셋 %s" % [devices.keys()])
	for e: Array in def["props"]:
		assert_false(ModelLibrary.prop_parts(e[0]).is_empty(), "소품 %s" % e[0])
	for r: Array in def["residents"]:
		assert_true(ZombieDB.types().has(r[0]), "좀비 종류 %s" % r[0])
		assert_true(absf(r[1]) < half.x - 2.0 and absf(r[2]) < half.y - 2.0, "주둔 자리는 담장 안 %s" % [r])
	for w: Array in def["power"]["waves"]:
		for t: String in w[1]:
			assert_true(ZombieDB.types().has(t))
	for s: Dictionary in def["power"]["steps"]:
		for id: String in s.get("needs", {}):
			assert_true(ItemDB.has_item(id), "준비물 %s" % id)
	assert_eq(float(ZombieDB.get_type("worker")["spawn_weight"]), 0.0, "작업자 좀비는 시설에만")


func test_copper_wire_can_be_found() -> void:
	var got := 0
	for s in 40:
		for e: Dictionary in LootDB.roll_for_container("electric_cabinet", s + 1):
			got += int(e["qty"]) if e["item"] == "copper_wire" else 0
	assert_gt(got, 40, "배전함에서 구리 전선")
	assert_false(TechDB.unlocked_by("machines", "grid_box").is_empty())
	assert_true(StructureDB.machine_menu.has("grid_box"))


# ---------------------------------------------------------------- 실제 월드

func test_zombies_reach_every_room() -> void:
	await _go(0.0, 10.0, 0.1, 2)
	await _wait_nav()
	var map := cm.get_world_3d().navigation_map
	var from := _at(0.0, 58.0)
	from.y = cm.gen.height(from.x, from.z)
	var goals: Array = [["터빈 홀", -4.0, -8.5, 0.0], ["보일러실", -24.0, -9.0, 0.0], ["조작실", 16.0, 14.0, 0.0], ["정비소", 34.0, 33.0, 0.0], ["석탄장", -39.5, 9.0, 0.0], ["변전소", 30.0, 9.0, 0.0]]
	for e: Array in goals:
		var to := _at(e[1], e[2], e[3])
		var path := NavigationServer3D.map_get_path(map, from, to, true)
		assert_true(path.size() > 1 and path[path.size() - 1].distance_to(to) < 1.3, "%s까지 닿음" % e[0])
	for kind: String in ["hopper", "valve", "lever"]:  # 장치 앞에 설 자리
		var d := _device(kind)
		if d == null:
			_fail("장치 없음 " + kind)
			continue
		var to := d.global_transform * Vector3(0, 0, 1.1)
		var path := NavigationServer3D.map_get_path(map, from, to, true)
		assert_true(path.size() > 1 and path[path.size() - 1].distance_to(to) < 1.0, "%s 앞까지 닿음 %s" % [kind, path[path.size() - 1].distance_to(to) if path.size() > 0 else -1.0])


## 보일러 계단은 발전소가 어떤 각도로 놓여도 길찾기로 이어진다.
func test_boiler_stairs_connect_at_any_angle() -> void:
	var shape := FacilityShapes.build("boiler_house", 7, "t_", Transform3D())
	var valve := Vector3.ZERO
	for n: Dictionary in shape["nodes"]:
		if n["kind"] == "device" and n["device"] == "valve":
			valve = n["pos"] + Basis(Vector3.UP, float(n.get("yaw", 0.0))) * Vector3(0, 0, 1.1)
	assert_gt(valve.y, 2.5, "밸브는 위층 발판에 있음")
	var map := NavigationServer3D.map_create()
	NavigationServer3D.map_set_active(map, true)
	for deg: float in [0.0, 13.0, 27.0, 45.0, 58.0, 71.0, 84.0, 90.0]:
		var xf := Transform3D(Basis(Vector3.UP, deg_to_rad(deg)), Vector3(0.11, 0, 0.07))
		var src := NavigationMeshSourceGeometryData3D.new()
		src.add_faces(shape["nav_faces"], xf)
		src.add_faces(BuildingGen.box_tris(Vector3(50, 0.2, 50), Transform3D(Basis(), Vector3(0, -0.1, 0))), Transform3D())
		var nm := NavigationMesh.new()
		nm.agent_radius = 0.5
		nm.agent_max_slope = 40.0
		nm.agent_max_climb = 0.5
		nm.edge_max_error = 1.0
		NavigationServer3D.bake_from_source_geometry_data(nm, src)
		var region := NavigationServer3D.region_create()
		NavigationServer3D.region_set_map(region, map)
		NavigationServer3D.region_set_navigation_mesh(region, nm)
		var from := xf * Vector3(0, 0, 14)
		var t0 := Time.get_ticks_msec()
		while Time.get_ticks_msec() - t0 < 8000:
			await physics_frames(1)
			if NavigationServer3D.map_get_iteration_id(map) > 0 and NavigationServer3D.map_get_closest_point_owner(map, from) == region:
				break
		var path := NavigationServer3D.map_get_path(map, from, xf * valve, true)
		assert_true(path.size() > 1 and path[path.size() - 1].distance_to(xf * valve) < 1.0, "%.0f도에서 밸브까지" % deg)
		NavigationServer3D.free_rid(region)
		await physics_frames(1)
	NavigationServer3D.free_rid(map)


func test_fuel_valve_and_lever_start_the_plant() -> void:
	await _go(-20.0, 0.0, 0.1, 2)
	var said: Array[String] = []
	var on_said := func(t: String) -> void: said.append(t)
	EventBus.notification.connect(on_said)
	player.inventory.remove_item("charcoal", player.inventory.count_item("charcoal"))
	assert_false(_use("lever"), "준비 전에는 시동이 안 걸림")
	assert_eq(sys.missing_steps(ID).size(), 2)
	assert_false(_use("hopper"), "숯이 없으면 못 넣음")
	player.inventory.add_item("charcoal", 14)
	assert_false(_use("hopper"), "숯 14개로는 모자람")
	assert_eq(player.inventory.count_item("charcoal"), 14, "모자라면 쓰지 않음")
	player.inventory.add_item("charcoal", 3)
	assert_true(_use("hopper"))
	assert_eq(player.inventory.count_item("charcoal"), 2, "15개를 씀")
	assert_false(_use("hopper"), "두 번 넣지 않음")
	assert_false(_use("lever"), "밸브가 남음")
	assert_true(_use("valve"))
	assert_false(sys.grid_on())
	assert_true(_use("lever"), "시동")
	assert_eq(sys.power(ID), FacilitySystem.POWER_STARTING)
	# 떠나면 꺼지지만 준비한 것은 남는다
	var here := player.global_position
	player.global_position = here + Vector3(0, 250, 0)
	await physics_frames(2)
	assert_eq(sys.power(ID), FacilitySystem.POWER_OFF)
	assert_eq(sys.missing_steps(ID).size(), 0, "연료와 밸브는 그대로")
	player.global_position = here
	player.velocity = Vector3.ZERO
	assert_true(_use("lever"))
	sys.state_of(ID)["left"] = 0.1
	await physics_frames(12)
	assert_eq(sys.power(ID), FacilitySystem.POWER_ON)
	assert_true(sys.grid_on())
	assert_almost(sys.grid_days_left(), 4.0, 0.05)
	assert_true(said.any(func(t: String) -> bool: return t.contains("섬 전체에 전기")), "알림 %s" % [said])
	EventBus.notification.disconnect(on_said)
	# 저장하고 읽어도 돈다
	var d: Dictionary = JSON.parse_string(JSON.stringify(sys.save_state()))
	sys.reset_state()
	assert_false(sys.grid_on())
	sys.load_state(d)
	assert_true(sys.grid_on())
	assert_almost(sys.grid_days_left(), 4.0, 0.05)
	# 나흘이 지나면 멈추고 준비부터 다시
	WorldTime.day += 4
	WorldTime.set_hour(fmod(WorldTime.hour + 0.5, 24.0) if WorldTime.hour < 23.0 else 23.9)
	WorldTime.day += 1
	await physics_frames(20)
	assert_eq(sys.power(ID), FacilitySystem.POWER_OFF, "연료가 떨어짐")
	assert_eq(sys.missing_steps(ID).size(), 2)


func test_running_plant_lights_the_island() -> void:
	await _go(0.0, 20.0, 0.1, 1)
	var lights := world.find_children("*", "StreetLights", true, false)[0] as StreetLights
	var lamps := func() -> Array:
		var out := []
		for c: TerrainChunk in cm.chunks.values():
			out.append_array(c.lamps)
		return out
	assert_gt((lamps.call() as Array).size(), 4, "발전소의 가로등")
	# 고장난 등을 하나 정해 둔다
	var one: Dictionary = (lamps.call() as Array)[0]
	one["state"] = StreetLights.BROKEN
	one.erase("own_state")
	await _start_running()
	for i in 30:
		lights.step(0.1)
	assert_true((lamps.call() as Array).all(func(l: Dictionary) -> bool: return l["state"] == StreetLights.ON), "모두 켜짐")
	sys.state_of(ID)["until"] = 0.0
	await physics_frames(20)
	assert_false(sys.grid_on())
	for i in 30:
		lights.step(0.1)
	assert_eq(one["state"], StreetLights.BROKEN, "멈추면 원래대로")


func test_grid_box_needs_road_and_plant() -> void:
	await _go(0.0, 50.0, 0.1, 1)
	var fac := world.find_children("*", "FactorySystem", true, false)[0] as FactorySystem
	var road := _at(0.0, float(f["driveway"]["z1"]))
	assert_true(fac.ground._road_near(road, 25.0), "진입로 끝은 도로 곁")
	assert_false(fac.ground._road_near(_at(0.0, -40.0), 25.0), "발전소 뒤쪽은 도로에서 멂")
	assert_eq(FactorySim.STATUS_TEXT.has("no_grid") and FactorySim.STATUS_TEXT.has("no_road"), true)
	var sim := FactorySim.new()
	sim.add_machine(1, "grid_box", Vector3.ZERO)
	sim.add_machine(2, "electric_miner" if MachineDB.has_machine("electric_miner") else "light", Vector3(2, 0, 0))
	var m: FactorySim.Machine = sim.machines[1]
	m.site = 0.0
	sim.grid_on = true
	sim.tick(1.0)
	assert_eq(m.status, "no_road")
	assert_eq(PowerGrid.free_output(sim, m, 1.0, 1.0), 0.0)
	m.site = 1.0
	sim.tick(1.0)
	assert_eq(m.status, "working")
	assert_eq(PowerGrid.free_output(sim, m, 0.0, 0.0), 120.0)
	sim.grid_on = false
	sim.tick(1.0)
	assert_eq(m.status, "no_grid")
	assert_eq(PowerGrid.free_output(sim, m, 0.0, 0.0), 0.0)
	# 열린 월드의 공장은 발전소 상태를 따라간다
	fac.advance(0.1)
	assert_false(fac.sim.grid_on)
	await _start_running()
	fac.advance(0.1)
	assert_true(fac.sim.grid_on)


## 청크가 내려가 있으면 먼 풍경이 굴뚝과 냉각탑을 대신 그린다(둘이 겹쳐 보이지 않는다).
func test_landmarks_show_from_far_away() -> void:
	await _go(0.0, 0.0, 0.1, 2)
	var shown := func() -> Dictionary:
		var out := {}
		cm.horizon.update_mask(cm.chunks)
		for c: Vector2i in cm.horizon.landmarks:
			for lm: Node3D in cm.horizon.landmarks[c]:
				assert_eq(lm.visible, not cm.chunks.has(c), "올라온 청크의 건물은 숨김 " + lm.name)
				if lm.visible:
					out[str(lm.name).get_slice("_", 1)] = true
		return out
	var near: Dictionary = shown.call()
	assert_false(near.has("chimney"), "가까이에서는 진짜 굴뚝만")
	assert_true(near.has("radio"), "먼 군사시설의 전파탑은 보임")
	for c: Vector2i in cm.chunks.keys():
		cm.unload(c)
	var far: Dictionary = shown.call()
	assert_true(far.has("chimney") and far.has("cooling"), "멀리서 보이는 굴뚝과 냉각탑 %s" % [far.keys()])
	cm.rebuild_world(3)
	assert_true(cm.horizon.landmarks.is_empty(), "시설이 없는 예전 월드")
