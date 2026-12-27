## v0.44: 큰 시설(군사시설) — 자리 정하기, 땅 고르기, 건물·담장, 망루 사다리, 비상 발전기와 무기고 셔터, 주둔 좀비, 저장.
extends TestCase

const SLOT := "unit_test_facility"
const ID := "f_military"

var cfg: Dictionary
var world: Node3D
var player: Player
var cm: ChunkManager
var sys: FacilitySystem
var sp: ZombieSpawner
var f: Dictionary


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]


func after_each() -> void:
	SaveSystem.delete_save(SLOT)


## 열린 월드에서 시설 기준 자리(x, z)로 옮기고 둘레 청크를 올린다.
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
		f = cm.gen.atlas.facilities()[0]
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
		var ok := true
		for c: TerrainChunk in cm.chunks.values():
			ok = ok and c.is_nav_on_map()
		if ok:
			return


func _node(cls: String) -> Node3D:
	for n in world.find_children("*", "Node3D", true, false):
		if n.get_script() != null and (n.get_script() as Script).get_global_name() == cls:
			return n
	return null


# ---------------------------------------------------------------- 자리와 땅

func test_every_seed_gets_a_flat_reachable_base() -> void:
	for s: int in [20261217, 1, 3, 77, 4242]:
		var g := TerrainGen.new(cfg, {}, 4, s)
		var tag := "시드 %d: " % s
		var list := g.atlas.facilities()
		assert_eq(list.size(), 1, tag + "군사시설 하나")
		if list.is_empty():
			continue
		var b: Dictionary = list[0]
		var c: Vector2 = b["center"]
		var half: Vector2 = b["lhalf"]
		assert_gt(c.length(), 400.0, tag + "시작점에서 떨어져 있음")
		assert_gt(b["pad_h"], g.island.sea + 1.0, tag + "물 위")
		assert_eq(TerrainGen.new(cfg, {}, 4, s).atlas.facilities()[0]["center"], c, tag + "같은 시드 = 같은 자리")
		for t: Dictionary in g.atlas.all_towns():
			assert_false((t["bbox"] as Rect2).intersects(FacilityGen.bounds(b, half)), tag + "마을과 안 겹침")
		for q: Vector2 in [Vector2.ZERO, half * 0.98, -half * 0.98, Vector2(half.x, -half.y) * 0.98, Vector2(-half.x, half.y) * 0.98]:
			var w := FacilityGen.to_world(b, q)
			assert_almost(g.height(w.x, w.y), b["pad_h"], 0.02, tag + "평평한 땅 %s" % q)
			assert_eq(FacilityGen.to_local(b, w).snapped(Vector2.ONE * 0.01), q.snapped(Vector2.ONE * 0.01), tag + "좌표 되돌리기")
		# 정문에서 도로 가운데까지 걸어갈 수 있는 비탈
		var way: Dictionary = b["driveway"]
		var last := float(b["pad_h"])
		var steepest := 0.0
		var z := half.y
		while z < float(way["z1"]) + 4.0:
			z += 1.0
			var w := FacilityGen.to_world(b, Vector2(0, z))
			var h := g.height(w.x, w.y)
			steepest = maxf(steepest, absf(h - last))
			last = h
		assert_lt(steepest, 0.3, tag + "진입로 기울기")


## 예전 저장(판 3)에는 시설이 없고 지형도 그대로다.
func test_old_worlds_keep_their_ground() -> void:
	var g4 := TerrainGen.new(cfg, {}, 4)
	var g3 := TerrainGen.new(cfg, {}, 3)
	assert_eq(g3.atlas.facilities().size(), 0)
	assert_eq(TerrainGen.new(cfg, {}, 2).atlas.facilities().size(), 0)
	var b: Dictionary = g4.atlas.facilities()[0]
	var c: Vector2 = b["center"]
	assert_true(g3.atlas.facility_at(c.x, c.y).is_empty())
	assert_false(g4.atlas.facility_at(c.x, c.y).is_empty())
	assert_eq(g4.area_name(c.x, c.y), "군사시설", "화면 위 지역 이름")
	var reach: Rect2 = b["reach_rect"]
	var changed := 0
	for j in 9:
		for i in 9:
			var p := c + Vector2(i - 4, j - 4) * 45.0
			var same := absf(g3.height(p.x, p.y) - g4.height(p.x, p.y)) < 0.0001
			if not reach.has_point(p):
				assert_true(same, "시설 밖 땅은 두 판이 같음 %s" % p)
			elif not same:
				changed += 1
	assert_gt(changed, 3, "시설 자리는 평평하게 바뀜")
	var o := g3.chunk_of_xz(c)
	for part: Dictionary in ChunkBuilder.build_chunk(g3, o.x, o.y).get("town_buildings", []):
		assert_true(part.get("type") != "command", "판 3 청크에는 시설 건물이 없음")


func test_layout_data_is_valid() -> void:
	var g := TerrainGen.new(cfg)
	var b: Dictionary = g.atlas.facilities()[0]
	var def: Dictionary = b["def"]
	var half: Vector2 = b["lhalf"]
	var kinds := {}
	var solid: Array = []  # 건물 벽 상자(주둔 좀비 자리가 벽 속이 아닌지)
	for e: Dictionary in def["buildings"]:
		assert_true(FacilityGen.SIZES.has(e["type"]), "크기 정의 %s" % e["type"])
		var at := Vector2(e["pos"][0], e["pos"][1])
		var size: Vector2 = FacilityGen.SIZES[e["type"]]
		if absf(fposmod(float(e["yaw_deg"]), 180.0) - 90.0) < 1.0:
			size = Vector2(size.y, size.x)
		assert_true(absf(at.x) + size.x <= half.x and absf(at.y) + size.y <= half.y, "%s 담장 안" % e["type"])
		var xf := Transform3D(Basis(Vector3.UP, deg_to_rad(float(e["yaw_deg"]))), Vector3(at.x, 0, at.y))
		var data := FacilityShapes.build(e["type"], 7, "t_", xf)
		assert_false((data["mesh"] as Dictionary).is_empty(), "모양 %s" % e["type"])
		for c: Dictionary in data["containers"]:
			kinds[c["kind"]] = true
		for n: Dictionary in data["nodes"]:
			kinds["node:" + str(n["kind"])] = true
		solid.append([Rect2(at - size, size * 2.0), e["type"]])
	for v: Array in def["vehicles"]:
		kinds[v[0]] = true
	for k: String in kinds:
		if not k.begins_with("node:"):
			assert_true(LootDB.has_container(k), "상자 종류 %s" % k)
	assert_true(kinds.has("command_safe") and kinds.has("weapon_rack") and kinds.has("node:shutter") and kinds.has("node:generator") and kinds.has("node:ladder"))
	for p: Array in def["props"]:
		assert_false(ModelLibrary.prop_parts(p[0]).is_empty(), "소품 %s" % p[0])
	var types := {}
	for r: Array in def["residents"]:
		types[r[0]] = true
		assert_true(absf(r[1]) < half.x - 2.0 and absf(r[2]) < half.y - 2.0, "주둔 자리는 담장 안 %s" % [r])
	for w: Array in def["power"]["waves"]:
		for t: String in w[1]:
			types[t] = true
	for t: String in types:
		assert_true(ZombieDB.types().has(t), "좀비 종류 %s" % t)
	assert_true(types.has("soldier"))
	assert_eq(float(ZombieDB.get_type("soldier")["spawn_weight"]), 0.0, "병사 좀비는 시설에만")


## 건물·차량·상자는 청크 경계와 상관없이 꼭 한 번씩만 놓인다.
func test_chunks_split_the_base_without_duplicates() -> void:
	var g := TerrainGen.new(cfg)
	var b: Dictionary = g.atlas.facilities()[0]
	var r: Rect2 = b["reach_rect"]
	var a := g.chunk_of_xz(r.position)
	var z := g.chunk_of_xz(r.end)
	var count := {}
	var ids := {}
	var vehicles := 0
	var props := 0
	var worst := 0.0
	for cz in range(a.y, z.y + 1):
		for cx in range(a.x, z.x + 1):
			var t0 := Time.get_ticks_usec()
			var parts := FacilityGen.chunk_parts(g, cx, cz)
			worst = maxf(worst, (Time.get_ticks_usec() - t0) / 1000.0)
			for e: Dictionary in parts["buildings"]:
				count[e["type"]] = int(count.get(e["type"], 0)) + 1
				for c: Dictionary in e["containers"]:
					assert_false(ids.has(c["id"]), "상자 id 겹침 %s" % c["id"])
					ids[c["id"]] = true
			for v: Dictionary in parts["vehicles"]:
				assert_false(ids.has(v["id"]))
				ids[v["id"]] = true
				vehicles += 1
			props += (parts["props"] as Array).size()
	var want := {}
	for e: Dictionary in b["def"]["buildings"]:
		want[e["type"]] = int(want.get(e["type"], 0)) + 1
	for t: String in want:
		assert_eq(int(count.get(t, 0)), want[t], "건물 수 " + t)
	assert_eq(vehicles, (b["def"]["vehicles"] as Array).size())
	assert_eq(props, (b["def"]["props"] as Array).size())
	assert_gt(ids.size(), 25, "전리품 상자 수")
	print("    [성능] 시설 청크 조각 계산 최대 %.1fms, 상자 %d개" % [worst, ids.size()])


# ---------------------------------------------------------------- 실제 월드

func test_zombies_can_walk_in_and_reach_every_building() -> void:
	await _go(0.0, 20.0, 0.1, 2)
	await _wait_nav()
	var map := cm.get_world_3d().navigation_map
	var from := _at(0.0, 52.0)
	from.y = cm.gen.height(from.x, from.z)
	# [이름, x, z, 높이]: 정문 앞 도로 쪽에서 건물 안쪽까지
	for e: Array in [["지휘소 안", 0.5, -20.5, 0.0], ["막사 안", -37.5, 23.0, 0.0], ["둘째 막사 안", -37.5, 1.5, 0.0], ["차고 안", 38.0, 11.0, 0.0], ["의무 천막", 20.5, 26.0, 0.0], ["무기고 앞", -36.0, -20.0, 0.0], ["발전기", 17.0, -28.3, 0.0], ["헬기장", 31.0, -22.0, 0.0], ["지휘소 2층", 2.0, -20.4, 3.45]]:
		var to := _at(e[1], e[2], e[3])
		var path := NavigationServer3D.map_get_path(map, from, to, true)
		assert_gt(path.size(), 1, "%s 길" % e[0])
		if path.size() > 1:
			assert_lt(path[path.size() - 1].distance_to(to), 1.3, "%s까지 닿음" % e[0])
	# 담장은 막혀 있다: 왼쪽 담장 바깥에서 안쪽으로 곧장 갈 수 없다
	var out := _at(-56.0, 10.0)
	var inside := _at(-47.0, 10.0)
	var around := NavigationServer3D.map_get_path(map, out, inside, true)
	var length := 0.0
	for i in range(1, around.size()):
		length += around[i].distance_to(around[i - 1])
	assert_gt(length, 25.0, "담장을 돌아가야 함")


## 시설은 도로를 따라 아무 각도로나 놓인다: 어느 각도에서도 지휘소 계단이 길찾기로 이어져야 한다.
func test_command_stairs_connect_at_any_angle() -> void:
	var faces: PackedVector3Array = FacilityShapes.build("command", 7, "t_", Transform3D())["nav_faces"]
	var map := NavigationServer3D.map_create()
	NavigationServer3D.map_set_active(map, true)
	for deg: float in [0.0, 13.0, 27.0, 45.0, 58.0, 71.0, 84.0, 90.0]:
		var xf := Transform3D(Basis(Vector3.UP, deg_to_rad(deg)), Vector3(0.11, 0, 0.07))
		var src := NavigationMeshSourceGeometryData3D.new()
		src.add_faces(faces, xf)
		src.add_faces(BuildingGen.box_tris(Vector3(40, 0.2, 40), Transform3D(Basis(), Vector3(0, -0.1, 0))), Transform3D())
		var nm := NavigationMesh.new()
		nm.agent_radius = 0.5
		nm.agent_max_slope = 40.0
		nm.agent_max_climb = 0.5
		nm.edge_max_error = 1.0
		NavigationServer3D.bake_from_source_geometry_data(nm, src)
		var region := NavigationServer3D.region_create()
		NavigationServer3D.region_set_map(region, map)
		NavigationServer3D.region_set_navigation_mesh(region, nm)
		var t0 := Time.get_ticks_msec()
		while Time.get_ticks_msec() - t0 < 8000:  # 길찾기 맵에 실제로 들어갈 때까지(비동기)
			await physics_frames(1)
			if NavigationServer3D.map_get_iteration_id(map) > 0 and NavigationServer3D.map_get_closest_point_owner(map, xf * Vector3(0, 0, 9)) == region:
				break
		var to := xf * Vector3(3.0, 3.45, -1.0)
		var path := NavigationServer3D.map_get_path(map, xf * Vector3(0, 0, 9), to, true)
		assert_true(path.size() > 1 and path[path.size() - 1].distance_to(to) < 1.0, "%.0f도에서 2층까지 (%s)" % [deg, path[path.size() - 1] if not path.is_empty() else "길 없음"])
		NavigationServer3D.free_rid(region)
		await physics_frames(1)
	NavigationServer3D.free_rid(map)


func test_walls_and_shutter_stop_the_player() -> void:
	await _go(-36.0, -17.5)
	var space := cm.get_world_3d().direct_space_state
	var ray := func(a: Vector3, b: Vector3) -> bool: return not space.intersect_ray(PhysicsRayQueryParameters3D.create(a, b, 1)).is_empty()
	assert_true(ray.call(_at(-36.0, -19.0, 1.2), _at(-36.0, -25.0, 1.2)), "닫힌 셔터")
	assert_true(ray.call(_at(-40.0, -19.0, 1.2), _at(-40.0, -25.0, 1.2)), "무기고 벽")
	assert_true(ray.call(_at(-56.0, 10.0, 1.2), _at(-46.0, 10.0, 1.2)), "담장")
	assert_false(ray.call(_at(-56.0, -13.0, 1.2), _at(-47.0, -13.0, 1.2)), "무너진 곳은 지나갈 수 있음")
	var sh := _node("FacilityShutter") as FacilityShutter
	assert_true(sh != null)
	if sh != null:
		assert_true(sh.can_interact())
		assert_false(sh.is_open())
	# 시설 안에는 지을 수 없다
	var bs := world.get_node("BuildingSystem") as BuildingSystem
	assert_true(bs.placer.in_facility(_at(0.0, 0.0)))
	assert_false(bs.placer.in_facility(Vector3.ZERO))


func test_climb_the_watchtower() -> void:
	await _go(45.0, 34.2)
	var best: FixedLadder = null
	for l in get_tree().get_nodes_in_group("ladders"):
		if l is FixedLadder and (best == null or l.global_position.distance_to(player.global_position) < best.global_position.distance_to(player.global_position)):
			best = l
	assert_true(best != null, "망루 사다리")
	if best == null:
		return
	var top := best.global_position.y
	assert_gt(top - float(f["pad_h"]), 4.0, "높은 망루")
	player.global_position = best.global_transform * Vector3(0, -best.climb_height() + 0.05, 0.6)
	player.rotation.y = best.global_rotation.y
	await physics_frames(10)
	player.move_input = Vector2(0, 1)
	for i in 400:
		await physics_frames(1)
		if player.is_on_floor() and player.global_position.y > top - 0.1:
			break
	player.move_input = Vector2.ZERO
	await physics_frames(20)
	assert_almost(player.global_position.y, top, 0.12, "망루 바닥에 올라섬")
	assert_true(player.is_on_floor())
	assert_almost(player.stats.health, player.stats.max_of("health"), 0.01)


func test_generator_opens_the_armory() -> void:
	await _go(17.0, -27.6)
	await _wait_nav()
	var gen := _node("FacilityGenerator") as FacilityGenerator
	var sh := _node("FacilityShutter") as FacilityShutter
	assert_true(gen != null and sh != null, "발전기와 셔터")
	if gen == null or sh == null:
		return
	var said: Array[String] = []
	var on_said := func(t: String) -> void: said.append(t)
	EventBus.notification.connect(on_said)
	assert_true(gen.can_interact())
	while player.inventory.count_item("repair_kit") > 0:
		player.inventory.remove_item("repair_kit", 1)
	assert_false(GameCommands.sites.request_start_generator(player, gen), "수리 도구가 있어야 함")
	assert_eq(sys.power(ID), FacilitySystem.POWER_OFF)
	player.inventory.add_item("repair_kit", 1)
	sp.enabled = true
	var before := sp.active_count()
	assert_true(GameCommands.sites.request_start_generator(player, gen))
	assert_eq(player.inventory.count_item("repair_kit"), 0, "수리 도구를 씀")
	assert_eq(sys.power(ID), FacilitySystem.POWER_STARTING)
	assert_false(GameCommands.sites.request_start_generator(player, gen), "두 번 걸리지 않음")
	assert_false(gen.can_interact())
	for i in 100:
		player.stats.health = 100.0
		await physics_frames(1)
	assert_gt(sp.active_count(), before, "사이렌에 좀비가 몰려옴")
	assert_false(sh.is_open(), "아직 닫혀 있음")
	# 멀리 떠나면 꺼진다. 고쳐 둔 것은 남아서 다음엔 수리 도구가 필요 없다
	var here := player.global_position
	player.global_position = here + Vector3(0, 200, 0)
	await physics_frames(2)
	assert_eq(sys.power(ID), FacilitySystem.POWER_OFF, "떠나면 멈춤")
	player.global_position = here
	player.velocity = Vector3.ZERO
	await physics_frames(2)
	assert_true(GameCommands.sites.request_start_generator(player, gen), "다시 걸기")
	for z in sp.get_active():
		z.deactivate()
	sys.state_of(ID)["left"] = 0.2
	await physics_frames(20)
	assert_eq(sys.power(ID), FacilitySystem.POWER_ON)
	await physics_frames(int(FacilityShutter.OPEN_SEC * 60.0) + 20)
	assert_true(sh.is_open(), "셔터가 열림")
	var space := cm.get_world_3d().direct_space_state
	assert_true(space.intersect_ray(PhysicsRayQueryParameters3D.create(_at(-36.0, -19.0, 1.2), _at(-36.0, -23.5, 1.2), 1)).is_empty(), "들어갈 수 있음")
	assert_true(said.any(func(t: String) -> bool: return t.contains("무기고가 열렸습니다")), "알림 %s" % [said])
	EventBus.notification.disconnect(on_said)
	# 저장하고 다시 읽어도 열려 있다
	var d: Dictionary = JSON.parse_string(JSON.stringify(sys.save_state()))
	sys.reset_state()
	assert_eq(sys.power(ID), FacilitySystem.POWER_OFF)
	assert_false(sh.is_open(), "새 게임은 닫힘")
	sys.load_state(d)
	assert_eq(sys.power(ID), FacilitySystem.POWER_ON)
	await physics_frames(int(FacilityShutter.OPEN_SEC * 60.0) + 20)
	assert_true(sh.is_open())


func test_garrison_stands_guard_and_returns_after_days() -> void:
	await _go(0.0, 6.0, 0.1, 2)
	await _wait_nav()
	sp.enabled = true
	WorldTime.day = 3
	for i in 1200:
		await physics_frames(1)
		player.stats.health = 100.0
		player.global_position = _at(0.0, 6.0, 0.1)
		if sys.garrison_count(ID) >= 12:
			break
	var n := sys.garrison_count(ID)
	assert_gt(n, 11, "주둔 좀비가 자리를 지킴")
	var zs := sp.get_active().filter(func(z: Zombie) -> bool: return z.post.begins_with(ID))
	assert_eq(zs.size(), n)
	assert_true(zs.any(func(z: Zombie) -> bool: return z.type_id == "soldier"), "병사 좀비")
	# 저장해도 자리를 기억하고, 불러온 뒤 두 번 세우지 않는다
	var z0: Zombie = zs[0]
	assert_eq(z0.save_state()["post"], z0.post)
	var key: String = z0.post.split("#")[1]
	sys.load_state(JSON.parse_string(JSON.stringify(sys.save_state())))
	await physics_frames(2)
	assert_true(sys.garrison_count(ID) >= n, "불러온 뒤 자리와 다시 이어짐")
	# 죽으면 그 자리는 나흘 동안 비어 있다
	z0.take_damage(9999.0)
	await physics_frames(40)
	assert_true((sys.state_of(ID)["killed"] as Dictionary).has(key), "죽은 자리 기록")
	for i in 90:
		await physics_frames(1)
		player.global_position = _at(0.0, 6.0, 0.1)
	assert_true((sys.state_of(ID)["killed"] as Dictionary).has(key), "바로 다시 서지 않음")
	WorldTime.day = 3 + FacilitySystem.RESPAWN_DAYS
	var list: Array = f["def"]["residents"]
	var post := Vector2(list[int(key)][1], list[int(key)][2])
	for i in 600:
		await physics_frames(1)
		player.stats.health = 100.0
		player.global_position = _at(post.x + (30.0 if post.x < 0.0 else -30.0), post.y * 0.5, 0.1)
		if not (sys.state_of(ID)["killed"] as Dictionary).has(key):
			break
	assert_false((sys.state_of(ID)["killed"] as Dictionary).has(key), "나흘 뒤 다시 채워짐")
	WorldTime.day = 1


func test_map_shows_the_base() -> void:
	var g := TerrainGen.new(cfg)
	var view := MapView.new()
	view.size = Vector2(520, 520)
	add_child(view)
	view.set_gen(g)
	view.finish_now()
	await process_frames(3)
	assert_eq(view._facilities.size(), g.atlas.facilities().size())
	assert_eq(str(view._facilities[0]["name"]), "군사시설")


func test_army_gear_and_loot() -> void:
	for id: String in ["combat_helmet", "ballistic_vest", "combat_boots"]:
		assert_true(ItemDB.has_item(id))
		assert_gt(ItemDB.get_max_durability(id), 0)
	var got := {}
	for k: String in ["ammo_crate", "weapon_rack", "army_locker", "file_cabinet", "command_safe", "med_crate", "army_truck", "army_pickup"]:
		assert_false(ModelLibrary.container_parts(k, LootDB.container_def(k)["size"]).is_empty(), "모델 %s" % k)
		for s in 60:
			for e: Dictionary in LootDB.roll_for_container(k, s + 1):
				got[e["item"]] = true
	for id: String in ["rifle", "sniper_rifle", "rifle_ammo", "combat_helmet", "ballistic_vest", "combat_boots", "radio_parts"]:
		assert_true(got.has(id), "전리품에 나옴: " + id)
