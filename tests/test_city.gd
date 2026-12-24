## v0.57: 대도시 — 자리(월드 판 10), 배치 자료, 가까운/먼 두 벌의 건물 모양, 계단 오르기, 나눠 세우기와 저장, 은행 금고 사건.
extends TestCase

const ID := "f_city"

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
	if is_instance_valid(world):
		world.free()
	world = null


static func _city(g: TerrainGen) -> Dictionary:
	for e: Dictionary in g.atlas.facilities():
		if e["kind"] == "city":
			return e
	return {}


func _at(x: float, z: float, lift := 0.0) -> Vector3:
	var w := FacilityGen.to_world(f, Vector2(x, z))
	return Vector3(w.x, float(f["pad_h"]) + lift, w.y)


func _go(x: float, z: float, lift := 0.1, ring := 1) -> void:
	if not is_instance_valid(world):
		world = load("res://game/world/open_world.tscn").instantiate()
		sp = world.get_node("ZombieSpawner")
		sp.enabled = false
		sp.max_alive = 0
		add_child(world)
		player = world.get_node("Player")
		player.use_device_input = false
		cm = world.get_node("ChunkManager")
		sys = FacilitySystem.find(get_tree())
		f = _city(cm.gen)
	var p := _at(x, z, lift)
	cm.load_around_now(p, ring)
	player.global_position = p
	player.velocity = Vector3.ZERO
	await physics_frames(3)


func _nodes(type: Variant) -> Array:
	return world.find_children("*", "Node3D", true, false).filter(func(n: Node) -> bool: return is_instance_of(n, type) and str(n.get("facility")) == ID)


func _device(kind: String) -> FacilityDevice:
	for n: FacilityDevice in _nodes(FacilityDevice):
		if n.kind == kind:
			return n
	return null


func _use(kind: String) -> bool:
	var d := _device(kind)
	assert_true(d != null, "장치 " + kind)
	if d == null:
		return false
	player.global_position = d.global_transform * Vector3(0, 0.05, 1.1)
	player.velocity = Vector3.ZERO
	return GameCommands.sites.request_use_device(player, d)


# ---------------------------------------------------------------- 자리와 자료

func test_new_islands_get_a_city_and_nothing_else_moves() -> void:
	for s: int in [20261217, 1, 5, 77]:
		var tag := "시드 %d: " % s
		var old := TerrainGen.new(cfg, {}, 9, s)
		var g := TerrainGen.new(cfg, {}, 10, s)
		var c := _city(g)
		assert_true(_city(old).is_empty(), tag + "판 9 저장에는 도시가 없음")
		assert_false(c.is_empty(), tag + "도시가 있음")
		if c.is_empty():
			continue
		assert_eq(g.atlas.facilities().size(), old.atlas.facilities().size() + 1)
		for i in old.atlas.facilities().size():
			assert_eq(g.atlas.facilities()[i]["center"], old.atlas.facilities()[i]["center"], tag + "다른 시설은 그 자리")
			assert_false((c["reach_rect"] as Rect2).intersects(old.atlas.facilities()[i]["reach_rect"]), tag + "안 겹침")
		var half: Vector2 = c["lhalf"]
		for t: Dictionary in g.atlas.all_towns():
			assert_false((t["bbox"] as Rect2).intersects(FacilityGen.bounds(c, half)), tag + "마을과 안 겹침")
		for q: Vector2 in [Vector2.ZERO, half * 0.98, -half * 0.98, Vector2(half.x, -half.y) * 0.98]:
			var w := FacilityGen.to_world(c, q)
			assert_almost(g.height(w.x, w.y), c["pad_h"], 0.02, tag + "평평한 땅")
		assert_true(g.atlas.metro_stations().any(func(m: Dictionary) -> bool: return str(m["id"]).contains("city")), tag + "지하철역도 생김")
		for i in 16:  # 예전 저장의 땅은 도시 자리만 빼고 같다
			var w := Vector2.from_angle(i * 1.7) * (80.0 + i * 110.0)
			if not (c["reach_rect"] as Rect2).has_point(w):
				assert_almost(g.height(w.x, w.y), old.height(w.x, w.y), 0.0001, tag + "다른 땅은 그대로")


func test_layout_data_is_valid() -> void:
	f = _city(TerrainGen.new(cfg))
	var def: Dictionary = f["def"]
	var half: Vector2 = f["lhalf"]
	var kinds := {}
	var devices := {}
	var rects: Array = []
	for e: Dictionary in def["buildings"]:
		var at := Vector2(e["pos"][0], e["pos"][1])
		var size: Vector2 = FacilityGen.SIZES[e["type"]]
		if absf(fposmod(float(e["yaw_deg"]), 180.0) - 90.0) < 1.0:
			size = Vector2(size.y, size.x)
		assert_true(absf(at.x) + size.x <= half.x and absf(at.y) + size.y <= half.y, "%s 도시 안" % e["type"])
		var data := FacilityShapes.build(e["type"], 7, "t_", Transform3D())
		for c: Dictionary in data["containers"]:
			kinds[c["kind"]] = true
			assert_true(absf(c["pos"].x) < FacilityGen.SIZES[e["type"]].x and absf(c["pos"].z) < FacilityGen.SIZES[e["type"]].y, "%s의 상자는 건물 안 %s" % [e["type"], c["pos"]])
		for n: Dictionary in data["nodes"]:
			if n["kind"] == "device":
				devices[n["device"]] = true
		# 건물 몸통은 차도에 걸치지 않는다
		var body := AABB()
		for b: Dictionary in data["boxes"]:
			if b["collide"]:
				body = body.merge((b["xform"] as Transform3D) * AABB(-b["size"] * 0.5, b["size"]))
		body = Transform3D(Basis(Vector3.UP, deg_to_rad(float(e["yaw_deg"]))), Vector3(at.x, 0, at.y)) * body
		for x: float in def["streets"]["x"]:
			assert_false(body.position.x < x + 4.0 and body.end.x > x - 4.0, "%s가 세로 거리를 막지 않음" % e["type"])
		for z: float in def["streets"]["z"]:
			assert_false(body.position.z < z + 4.0 and body.end.z > z - 4.0, "%s가 가로 거리를 막지 않음" % e["type"])
		var r := Rect2(body.position.x, body.position.z, body.size.x, body.size.z)
		for o: Array in rects:
			assert_false(r.intersects(o[1]), "%s와 %s가 겹치지 않음" % [e["type"], o[0]])
		rects.append([e["type"], r])
	for v: Array in def["vehicles"]:
		kinds[v[0]] = true
	for k: String in kinds:
		assert_true(LootDB.has_container(k), "상자 종류 %s" % k)
		assert_false(ModelLibrary.container_parts(k, LootDB.container_def(k)["size"]).is_empty(), "모델 %s" % k)
	for k: String in ["deposit_box", "atm", "office_safe", "weapon_rack", "lab_cabinet", "fridge", "shelf"]:
		assert_true(kinds.has(k), "도시에 있는 상자 %s" % k)
	assert_true(devices.has("breaker") and devices.has("drill") and devices.has("lever"), "장치 셋")
	for p: Array in def["props"]:
		assert_false(ModelLibrary.prop_parts(p[0]).is_empty(), "소품 %s" % p[0])
		for o: Array in rects:
			if not o[0] in ["tower_crane", "fountain", "construction"]:
				assert_false((o[1] as Rect2).grow(-0.3).has_point(Vector2(p[1], p[2])), "소품 %s가 %s에 박히지 않음" % [p, o[0]])
	for w: Array in def["power"]["waves"]:
		for t: String in w[1]:
			assert_true(ZombieDB.types().has(t))
	for r: Array in def["residents"]:
		assert_true(ZombieDB.types().has(r[0]), "좀비 종류 %s" % r[0])


# ---------------------------------------------------------------- 건물 모양

func _tris(m: Dictionary) -> int:
	var n := 0
	for k: String in m:
		n += (m[k]["verts"] as PackedVector3Array).size() / 3
	return n


func test_buildings_have_a_cheap_far_shape() -> void:
	for t: String in ["apartment", "office", "hospital", "police", "mall", "bank", "garage", "market_hall", "construction", "tower_a", "tower_b", "tower_c"]:
		var d := FacilityShapes.build(t, 11, "t_", Transform3D())
		assert_true(d.has("mesh_far"), "%s의 먼 모양" % t)
		if not d.has("mesh_far"):
			continue
		assert_lt(_tris(d["mesh_far"]), 1100, "%s 먼 모양은 가볍다" % t)
		assert_lt(d["mesh_far"].size(), 3, "%s 먼 모양은 재질 둘까지" % t)
		assert_gt(float(d["near_range"]), CityShapes.NEAR)
		# 두 모양의 높이와 너비가 같아 바뀔 때 튀지 않는다
		var a := TerrainChunk.building_mesh(d).get_aabb()
		var b := TerrainChunk.building_mesh(d, "mesh_far").get_aabb()
		assert_almost(a.end.y, b.end.y, 1.3 if t != "construction" else 3.0, "%s 높이" % t)  # 공사장은 계단실·철근이 가까울 때만
		assert_true(absf(a.size.x - b.size.x) < 1.6, "%s 너비 %s %s" % [t, a.size, b.size])


func test_long_english_signs_stay_on_the_board() -> void:
	var was := TranslationServer.get_locale()
	TranslationServer.set_locale("en")
	for t: String in ["mall", "police", "hospital", "foundry", "recycle_shed"]:
		for n: Dictionary in FacilityShapes.build(t, 11, "t_", Transform3D())["nodes"]:
			if n["kind"] != "metro_sign":
				continue
			var sign := FacilityNodes.make(n) as MetroSign
			add_child(sign)
			await process_frames(2)
			assert_lt(sign.get_aabb().size.x, float(n["fit"]) / 0.92 + 0.01, "%s 간판 글 '%s'" % [t, sign.text])
			assert_gt(sign.get_aabb().size.x, 0.3)
			sign.free()
	TranslationServer.set_locale(was)


func test_shared_build_equals_fresh_build() -> void:
	var xf := Transform3D(Basis(Vector3.UP, 0.7), Vector3(3, 1, 2))
	var a := FacilityShapes.build("bank", 5, "k_", xf)
	var one := FacilityShapes.build_shared("bank", 5, "k_", Transform3D())
	one["nodes"][0]["facility"] = "x"
	var b := FacilityShapes.build_shared("bank", 5, "k_", xf)
	assert_eq(a["containers"], b["containers"])
	assert_eq(a["nav_faces"], b["nav_faces"])
	assert_eq(b["xform"], xf)
	assert_false((b["nodes"][0] as Dictionary).has("facility"), "먼저 받은 쪽이 적은 것이 섞이지 않음")


# ---------------------------------------------------------------- 걷기

func test_walk_up_the_apartment_stairs_and_to_the_roof() -> void:
	# 아파트(-88, 58)는 뒤집혀 놓임(180도): 건물 기준 (x, z) = 시설 기준 (-88 - x, 58 - z)
	await _go(-88.0 + 1.1, 58.0 + 0.4)
	var up := Basis(Vector3.UP, float(f["yaw"]) + PI)
	for k in 5:
		var base := float(f["pad_h"]) + k * CityShapes.FLOOR
		for leg: Array in [[Vector3(-1.1, 0, -1.0), Vector3(0, 0, -1), 130], [Vector3(-1.1, 0, -4.8), Vector3(1, 0, 0), 70], [Vector3(1.1, 0, -4.8), Vector3(0, 0, 1), 150]]:
			var dir: Vector3 = up * (leg[1] as Vector3)
			player.rotation.y = atan2(-dir.x, -dir.z)
			player.move_input = Vector2(0, 1)
			await physics_frames(leg[2])
			player.move_input = Vector2.ZERO
			await physics_frames(4)
		assert_gt(player.global_position.y, base + CityShapes.FLOOR - 0.15, "%d층에서 한 층 오름" % (k + 1))
		# 앞으로 나온 자리에서 다음 계단 앞으로
		player.global_position = _at(-88.0 + 1.1, 58.0 + 0.6, (k + 1) * CityShapes.FLOOR + 0.05)
		player.velocity = Vector3.ZERO
		await physics_frames(6)
	assert_almost(player.global_position.y, float(f["pad_h"]) + 5 * CityShapes.FLOOR, 0.15, "옥상에 섬")


func test_split_building_keeps_box_state() -> void:
	await _go(0.0, 60.0)
	var c := cm.gen.chunk_of(_at(18.5, 24.0))
	cm.unload_chunk(c) if cm.has_method("unload_chunk") else null
	var data := ChunkBuilder.build_chunk(cm.gen, c.x, c.y)
	var late: Dictionary = {}
	for b: Dictionary in data["buildings"]:
		if b["type"] == "bank":
			late = b
	assert_false(late.is_empty(), "은행이 이 청크에 있음")
	if late.is_empty():
		return
	assert_gt((late["boxes"] as Array).size(), TerrainChunk.LATE_BOXES)
	var box: String = late["containers"][0]["id"]
	var ch := TerrainChunk.new()
	ch.defer_collision = true
	ch.set_meta("chunk_size", cm.gen.chunk_size)
	ch.setup(data, cm.gen, {box: {"searched": true, "items": []}}, cm._nav_template)
	assert_true(ch.has_pending_buildings(), "큰 건물은 나중에")
	assert_true(ch.collect_states().has(box), "아직 안 세운 건물의 상자 상태도 저장에 남음")
	while ch.has_pending_buildings():
		ch.build_late()
	assert_true(ch.containers.any(func(l: LootContainer) -> bool: return l.node_id == box), "세우면 상자가 생김")
	add_child(ch)
	assert_true(ch.collect_states().has(box), "연 상자로 되살아남")
	ch.free()


# ---------------------------------------------------------------- 은행 금고

func test_checkpoint_generator_does_not_run_the_drill() -> void:
	await _go(-42.0, -63.0, 0.15)
	var list := _nodes(FacilityGenerator)
	assert_eq(list.size(), 1, "검문소의 발전기")
	if list.is_empty():
		return
	var gen: FacilityGenerator = list[0]
	assert_false(sys.runs_on_generator(ID))
	assert_false(gen.can_interact(), "은행 드릴과 상관없는 장식")
	player.inventory.add_item("repair_kit", 1)
	player.global_position = gen.global_transform * Vector3(0, 0.05, 1.3)
	await physics_frames(2)
	assert_false(GameCommands.sites.request_start_generator(player, gen))
	assert_eq(sys.power(ID), FacilitySystem.POWER_OFF)
	assert_eq(player.inventory.count_item("repair_kit"), 1, "수리 도구를 헛되이 쓰지 않음")
	assert_true(sys.runs_on_generator("f_military"), "군사시설은 발전기로 돎")


func test_drill_opens_the_vault() -> void:
	await _go(12.0, 24.0, 0.15, 2)
	var sh: FacilityShutter = _nodes(FacilityShutter)[0]
	assert_true(_nodes(FacilityLamp).size() > 0)
	assert_false(_use("lever"), "준비 전에는 못 돌림")
	assert_false(_use("drill"), "재료가 있어야 함")
	assert_true(_use("breaker"), "주차 건물 차단기")
	assert_true(sys.has_step(ID, "breaker"))
	player.inventory.add_item("metal_plate", 4)
	player.inventory.add_item("copper_wire", 3)
	assert_true(_use("drill"))
	assert_eq(player.inventory.count_item("metal_plate"), 0, "재료를 씀")
	sp.enabled = true
	assert_true(_use("lever"), "드릴 시동")
	assert_eq(sys.power(ID), FacilitySystem.POWER_STARTING)
	for i in 90:
		player.stats.health = 100.0
		await physics_frames(1)
	assert_gt(sp.active_count(), 2, "소리에 좀비가 몰려옴")
	assert_false(sh.is_open())
	sp.enabled = false
	for z in sp.get_active():
		z.deactivate()
	sys.state_of(ID)["left"] = 0.1
	await physics_frames(12)
	assert_eq(sys.power(ID), FacilitySystem.POWER_ON)
	await physics_frames(int(FacilityShutter.OPEN_SEC * 60.0) + 20)
	assert_true(sh.is_open(), "금고 문이 열림")
	var boxes := cm.chunk_at(sh.global_position).containers.filter(func(l: LootContainer) -> bool: return l.kind == "deposit_box")
	assert_eq(boxes.size(), 4, "대여 금고 넷")
	var space := cm.get_world_3d().direct_space_state
	var inside := sh.global_transform * Vector3(0, 1.3, -1.2)
	var outside := sh.global_transform * Vector3(-1.1, 1.75, 2.0)
	assert_true(space.intersect_ray(PhysicsRayQueryParameters3D.create(outside, inside, 1)).is_empty(), "들어갈 수 있음")
	var saved: Dictionary = JSON.parse_string(JSON.stringify(sys.save_state()))
	sys.reset_state()
	assert_false(sh.is_open())
	sys.load_state(saved)
	await physics_frames(int(FacilityShutter.OPEN_SEC * 60.0) + 20)
	assert_true(sh.is_open(), "불러와도 열려 있음")
