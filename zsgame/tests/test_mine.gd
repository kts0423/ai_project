## v0.88: 노천 광산 — 자리(월드 판 16, 마른 땅), 구덩이, 배치 자료, 거대 굴착기(연료·광석·물결·저장통·멈춤·저장), 버킷 바퀴.
extends TestCase

const ID := "f_strip_mine"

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


static func _find(g: TerrainGen) -> Dictionary:
	for e: Dictionary in g.atlas.facilities():
		if e["kind"] == "strip_mine":
			return e
	return {}


func _at(x: float, z: float, lift := 0.0) -> Vector3:
	var w := FacilityGen.to_world(f, Vector2(x, z))
	return Vector3(w.x, float(f["pad_h"]) + lift, w.y)


func _go(x: float, z: float, lift := 0.1) -> void:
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
		f = _find(cm.gen)
	var p := _at(x, z, lift)
	cm.load_around_now(p, 2)
	player.global_position = p
	player.velocity = Vector3.ZERO
	await physics_frames(3)


func _device(kind: String) -> FacilityDevice:
	for n: Node in world.find_children("*", "Node3D", true, false):
		if n is FacilityDevice and n.facility == ID and n.kind == kind:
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

func test_new_islands_get_a_mine_and_nothing_else_moves() -> void:
	var dry := 0
	for s: int in [20261217, 1, 5, 42]:
		var tag := "시드 %d: " % s
		var old := TerrainGen.new(cfg, {}, 15, s)
		var g := TerrainGen.new(cfg, {}, 16, s)
		var c := _find(g)
		assert_true(_find(old).is_empty(), tag + "판 15 저장에는 없음")
		assert_false(c.is_empty(), tag + "노천 광산이 있음")
		if c.is_empty():
			continue
		assert_eq(g.atlas.facilities().size(), old.atlas.facilities().size() + 1)
		for i in old.atlas.facilities().size():
			assert_eq(g.atlas.facilities()[i]["center"], old.atlas.facilities()[i]["center"], tag + "다른 시설은 그 자리")
			assert_false(FacilityGen.bounds(c, c["lhalf"]).intersects(FacilityGen.bounds(old.atlas.facilities()[i], old.atlas.facilities()[i]["lhalf"])), tag + "다른 시설과 안 겹침")
		if g.climate(c["center"].x, c["center"].y).y >= FacilityGen.DRY_MIN:
			dry += 1
		assert_true(g.atlas.metro_stations().any(func(m: Dictionary) -> bool: return str(m["id"]).contains("strip_mine")), tag + "지하철역도 생김")
		# 구덩이: 굴착기·트럭이 선 바닥은 평평하고 물에 잠기지 않는다
		for e: Dictionary in c["def"]["buildings"]:
			var y := FacilityGen.stand_y(e)
			var w := FacilityGen.to_world(c, Vector2(e["pos"][0], e["pos"][1]))
			assert_almost(g.height(w.x, w.y), float(c["pad_h"]) + y, 0.05, tag + "%s가 선 땅" % e["type"])
		for q: Vector2 in [Vector2(-34, -24), Vector2(-10, -24), Vector2(-34, -8), Vector2(-10, -8)]:
			var w := FacilityGen.to_world(c, q)
			assert_almost(g.height(w.x, w.y), float(c["pad_h"]) - MineShapes.PIT, 0.05, tag + "무한궤도 밑")
		assert_gt(float(c["pad_h"]) - MineShapes.PIT, g.island.sea + 1.0, tag + "구덩이가 바다보다 높음")
	assert_true(dry >= 3, "거의 늘 마른 땅에 있음 (%d/4)" % dry)


func test_layout_data_is_valid() -> void:
	f = _find(TerrainGen.new(cfg))
	var def: Dictionary = f["def"]
	var half: Vector2 = f["lhalf"]
	var kinds := {}
	var devices := {}
	var solid: Array = []  # [건물 번호, 종류, 상자 크기, 자리]
	for i in (def["buildings"] as Array).size():
		var e: Dictionary = def["buildings"][i]
		var own: Vector2 = FacilityGen.SIZES[e["type"]]
		var xf := Transform3D(Basis(Vector3.UP, deg_to_rad(float(e["yaw_deg"]))), Vector3(e["pos"][0], FacilityGen.stand_y(e), e["pos"][1]))
		var data := FacilityShapes.build(e["type"], 7, "t_", Transform3D())
		for c: Dictionary in data["containers"]:
			kinds[c["kind"]] = true
			assert_true(absf(c["pos"].x) < own.x and absf(c["pos"].z) < own.y, "%s의 상자는 건물 안 %s" % [e["type"], c["pos"]])
		for n: Dictionary in data["nodes"]:
			if n["kind"] == "device":
				devices[n["device"]] = true
		var body := AABB()
		for b: Dictionary in data["boxes"]:
			if b["collide"]:
				body = body.merge((b["xform"] as Transform3D) * AABB(-b["size"] * 0.5, b["size"]))
				solid.append([i, e["type"], b["size"], xf * (b["xform"] as Transform3D)])
		assert_true(maxf(absf(body.position.x), body.end.x) <= own.x + 0.05 and maxf(absf(body.position.z), body.end.z) <= own.y + 0.05, "%s의 몸통은 자리 크기 안 %s" % [e["type"], body])
		var all := xf * body
		assert_true(maxf(absf(all.position.x), absf(all.end.x)) <= half.x and maxf(absf(all.position.z), absf(all.end.z)) <= half.y, "%s 담장 안" % e["type"])
	for a in solid.size():  # 건물끼리 실제로 부딪히는 상자가 없다(굴착기 팔은 다른 것 위를 지나간다)
		var ba: AABB = (solid[a][3] as Transform3D) * AABB(-solid[a][2] * 0.5, solid[a][2])
		for b in range(a + 1, solid.size()):
			if solid[a][0] != solid[b][0]:
				var bb: AABB = (solid[b][3] as Transform3D) * AABB(-solid[b][2] * 0.5, solid[b][2])
				var over := ba.intersection(bb).size
				assert_false(minf(over.x, minf(over.y, over.z)) > 0.15, "%s와 %s가 겹치지 않음" % [solid[a][1], solid[b][1]])
	for v: Array in def["vehicles"]:
		kinds[v[0]] = true
	for k: String in kinds:
		assert_true(LootDB.has_container(k), "상자 종류 %s" % k)
		assert_false(ModelLibrary.container_parts(k, LootDB.container_def(k)["size"]).is_empty(), "모델 %s" % k)
	assert_eq(devices, {"fueler": true, "lever": true, "picker": true, "bunker": true})
	var g := TerrainGen.new(cfg)
	for p: Array in def["props"] + def["vehicles"]:
		if not str(p[0]).contains("car_") and not str(p[0]).contains("army_"):
			assert_false(ModelLibrary.prop_parts(p[0]).is_empty(), "소품 %s" % p[0])
		var w := FacilityGen.to_world(f, Vector2(p[1], p[2]))
		var at := Vector3(p[1], g.height(w.x, w.y) - float(f["pad_h"]) + 0.5, p[2])
		for s: Array in solid:
			assert_false(AABB(-s[2] * 0.5, s[2]).grow(0.2).has_point((s[3] as Transform3D).affine_inverse() * at), "%s가 %s에 박히지 않음" % [p, s[1]])
	for r: Array in def["residents"]:
		assert_true(ZombieDB.types().has(r[0]), "좀비 종류 %s" % r[0])
	for w: Dictionary in def["power"]["waves"]:
		for t: String in w:
			assert_true(ZombieDB.types().has(t), "물결 좀비 %s" % t)
	for ore: String in DigWork.ores(f):
		assert_true(ItemDB.has_item(ore), "광석 %s" % ore)
	for i in 30:
		assert_false(DigWork.wave(f, i).is_empty(), "물결은 끝없이 이어짐")


# ---------------------------------------------------------------- 거대 굴착기

func test_excavator_digs_the_chosen_ore_while_fuel_lasts() -> void:
	await _go(-22.0, -4.0, -6.9)
	player.inventory.from_dict({"slots": []})
	assert_false(_use("lever"), "연료 없이는 못 돌림")
	assert_false(_use("fueler"), "연료가 있어야 함")
	assert_false(_use("bunker"), "빈 저장통")
	player.inventory.add_item("fuel", 25)
	assert_true(_use("fueler"))
	assert_eq(player.inventory.count_item("fuel"), 15, "한 번에 10개")
	assert_true(_use("fueler"))
	assert_almost(DigWork.fuel(sys, f), 20.0, 0.001)
	assert_eq(DigWork.picked(sys, f), "iron_ore")
	assert_true(_use("picker"))
	assert_eq(DigWork.picked(sys, f), "copper_ore")
	assert_true(_use("lever"), "돌리기")
	assert_true(DigWork.running(sys, f))
	for i in 60:
		player.stats.health = 100.0
		await physics_frames(1)
	var c := DigWork.cfg(f)
	var burnt := 20.0 - DigWork.fuel(sys, f)
	assert_almost(burnt * float(c["fuel"]["seconds"]), 1.0, 0.1, "1초치 연료")
	assert_almost(float(DigWork.bin(sys, f)["copper_ore"]), burnt * float(c["ores"]["copper_ore"]), 0.01, "태운 만큼 캠")
	assert_true(_device("lever").get_interaction_prompt().contains(str(ceili(DigWork.seconds_left(sys, f)))), "남은 시간 %s" % _device("lever").get_interaction_prompt())
	# 저장하고 불러와도 그대로
	sys.state_of(ID)["bin"] = {"copper_ore": 33.7, "iron_ore": 5.0}
	var saved: Dictionary = JSON.parse_string(JSON.stringify(sys.save_state()))
	var fuel := DigWork.fuel(sys, f)
	sys.reset_state()
	assert_eq(DigWork.bin_count(sys, f), 0)
	sys.load_state(saved)
	assert_almost(DigWork.fuel(sys, f), fuel, 0.001)
	assert_eq(DigWork.picked(sys, f), "copper_ore")
	assert_eq(DigWork.bin_count(sys, f), 38)
	if DigWork.running(sys, f):
		assert_true(_use("lever"), "세우기")
	assert_false(DigWork.running(sys, f))
	assert_true(_use("bunker"), "광석 꺼내기")
	assert_eq(player.inventory.count_item("copper_ore"), 33)
	assert_eq(player.inventory.count_item("iron_ore"), 5)
	assert_eq(DigWork.bin_count(sys, f), 0)
	# 연료가 떨어지면 스스로 선다
	assert_true(_use("lever"))
	sys.state_of(ID)["fuel"] = 0.02
	await physics_frames(20)
	assert_false(DigWork.running(sys, f), "연료가 떨어지면 멈춤")
	# 저장통이 차면 선다
	DigWork.add_fuel(sys, f, 5)
	assert_true(_use("lever"))
	sys.state_of(ID)["bin"] = {"stone": float(c["bin"])}
	await physics_frames(3)
	assert_false(DigWork.running(sys, f), "가득 차면 멈춤")
	assert_false(_use("lever"), "가득 찬 채로는 못 돌림")


func test_digging_draws_waves_and_stops_when_you_leave() -> void:
	await _go(-22.0, -4.0, -6.9)
	DigWork.add_fuel(sys, f, 40)
	assert_eq(DigWork.room(sys, f), 0)
	var heard: Array = []
	var cb := func(at: Vector3, r: float) -> void: heard.append(r)
	EventBus.noise_emitted.connect(cb)
	sp.enabled = true
	assert_true(_use("lever"))
	await physics_frames(3)
	sys.state_of(ID)["dug"] = 5.9
	for i in 60:
		player.stats.health = 100.0
		await physics_frames(1)
	EventBus.noise_emitted.disconnect(cb)
	assert_true(heard.has(float(f["def"]["power"]["noise"])), "큰 소리")
	assert_eq(int(sys.state_of(ID)["wave"]), 1, "첫 물결")
	assert_gt(sp.active_count(), 2, "좀비가 몰려옴")
	sp.enabled = false
	for z in sp.get_active():
		z.deactivate()
	sys.state_of(ID)["dug"] = 5.9 + float(DigWork.cfg(f)["every"])
	await physics_frames(12)
	assert_eq(int(sys.state_of(ID)["wave"]), 2, "다음 물결")
	player.global_position = _at(0.0, 180.0, 1.0)
	await physics_frames(3)
	assert_false(DigWork.running(sys, f), "멀리 떠나면 멈춤")
	assert_gt(DigWork.fuel(sys, f), 30.0, "남은 연료는 그대로")


func test_zombies_climb_the_excavator_stairs() -> void:
	await _go(-22.0, -13.0, 0.4)
	for i in 1500:
		await physics_frames(1)
		if i > 60 and cm.chunks.values().all(func(c: TerrainChunk) -> bool: return c.is_nav_on_map()):
			break
	var z := sp.spawn("runner", _at(-6.0, -25.6, -6.9), 1)  # 계단 앞을 곧장 보고 오면 첫 칸 모서리에 끼곤 했다
	for i in 720:
		player.global_position = _at(-28.0, -22.0, 0.3)
		player.stats.health = 100.0
		if i % 60 == 0:
			EventBus.noise_emitted.emit(player.global_position, 60.0)
		await physics_frames(1)
		if z.global_position.distance_to(player.global_position) < 2.3:
			break
	assert_lt(z.global_position.distance_to(player.global_position), 2.5, "갑판까지 올라옴 (남은 높이 %.1f)" % (player.global_position.y - z.global_position.y))


func test_zombies_never_appear_on_top_of_a_truck() -> void:
	await _go(6.0, -20.0, -6.8)
	for i in 1500:
		await physics_frames(1)
		if i > 60 and cm.chunks.values().all(func(c: TerrainChunk) -> bool: return c.is_nav_on_map()):
			break
	var map := world.get_world_3d().navigation_map
	var bed := NavigationServer3D.map_get_closest_point(map, _at(6.0, -27.0, -3.6))
	assert_gt(bed.y, float(f["pad_h"]) - MineShapes.PIT + 2.0, "짐칸 위에도 길찾기 면이 있음")
	assert_false(ZombieSpawner._leads_to(map, bed, player.global_position), "짐칸에서 내려오는 길은 없음")
	for i in 30:
		var z := sp.try_spawn_ring(_at(6.0, -20.0, -3.0), 5.0, 9.0, "walker")
		if z == null:
			continue
		assert_lt(z.global_position.y, cm.gen.height(z.global_position.x, z.global_position.z) + 1.2, "트럭 위에 생기지 않음")
		z.deactivate()


func test_turning_wheel_hurts() -> void:
	await _go(-46.0, -14.0, -6.9)
	var wheel: BucketWheel = null
	for n: Node in cm.find_children("BucketWheel*", "Node3D", true, false):
		wheel = n
	assert_true(wheel != null, "바퀴가 있음")
	if wheel == null:
		return
	var foot := wheel.global_position - Vector3.UP * wheel.radius
	assert_true(wheel.touches(foot), "바퀴 밑")
	assert_false(wheel.touches(wheel.global_transform * Vector3(5.4, -1.8, 2.6)), "통로 끝은 안전")
	assert_eq(wheel.speed, 0.0, "서 있음")
	player.stats.health = 100.0
	player.global_position = wheel.global_transform * Vector3(0.0, -4.0, 1.4)
	wheel._grind()
	assert_almost(player.stats.health, 100.0 - BucketWheel.HURT, 0.5, "닿으면 크게 다침")
	DigWork.add_fuel(sys, f, 5)
	DigWork.toggle(sys, f)
	await process_frames(30)
	assert_gt(wheel.speed, 0.05, "돌기 시작")
