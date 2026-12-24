## v0.76: 동굴(월드 판 14) — 굴 모양의 규칙, 틈 없는 벽, 실제로 걸어 드나들기, 좀비 길, 어둠·온도, 동굴 광석과 화로, 안에서 저장·불러오기.
extends TestCase

const SLOT := "test_caves"
const SEEDS := [20261217, 1, 5]

var cfg: Dictionary
var world: Node3D
var player: Player
var cm: ChunkManager
var f: Dictionary


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]


func after_each() -> void:
	SaveSystem.delete_save(SLOT)
	if is_instance_valid(world):
		world.free()
	world = null


func _open(kind: String) -> void:
	world = load("res://game/world/open_world.tscn").instantiate()
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	sp.enabled = false
	sp.max_alive = 0
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	for e: Dictionary in cm.gen.atlas.caves():
		if e["kind"] == kind:
			f = e


func _at(local: Vector3) -> Vector3:
	return (f["xform"] as Transform3D) * local


func _go(at: Vector3) -> void:
	cm.load_around_now(at, 1)
	player.global_position = at
	player.velocity = Vector3.ZERO
	await physics_frames(5)


func _wait_nav() -> void:
	for i in 1500:
		await get_tree().physics_frame
		if cm.chunks.values().all(func(c: TerrainChunk) -> bool: return c.is_nav_on_map()):
			return


## 길찾기가 알려 준 길을 따라 실제 입력으로 걷는다.
func _walk_to(to: Vector3, what: String) -> bool:
	var path := TestHelpers.floor_path(cm.get_world_3d().navigation_map, player.global_position, to)
	if path.size() < 2 or path[path.size() - 1].distance_to(to) > 1.5:
		assert_true(false, what + ": 길이 없음")
		return false
	for p in path:
		for i in 900:
			var d := p - player.global_position
			if Vector2(d.x, d.z).length() < 0.4:
				break
			player.rotation.y = atan2(-d.x, -d.z)
			player.move_input = Vector2(0, 1)
			await physics_frames(1)
			if i == 899:
				player.move_input = Vector2.ZERO
				assert_true(false, "%s: %s에서 막힘(목표 %s)" % [what, player.global_position, p])
				return false
	player.move_input = Vector2.ZERO
	await physics_frames(5)
	return true


# ---------------------------------------------------------------- 자리와 모양

func test_every_new_island_has_caves_deep_enough_in_the_ground() -> void:
	for s: int in SEEDS:
		var g := TerrainGen.new(cfg, {}, 14, s)
		var seen := {}
		for c: Dictionary in g.atlas.caves():
			var tag := "시드 %d %s: " % [s, c["id"]]
			seen[c["kind"]] = seen.get(c["kind"], 0) + 1
			var cave: Dictionary = c["cave"]
			for r: Dictionary in cave["rooms"]:
				var w := (c["xform"] as Transform3D) * (r["at"] as Vector3)
				assert_gt(g.height(w.x, w.z) - (w.y + float(r["h"])), 1.0, tag + "방 위에 흙이 남음")
				assert_gt(g.height(w.x, w.z), g.island.sea, tag + "바다 밑이 아님")
				assert_false(g.atlas.basement_at(w + Vector3.UP).is_empty(), tag + "방은 지하")
				assert_true(g.atlas.basement_at(Vector3(w.x, g.height(w.x, w.z) + 1.0, w.z)).is_empty(), tag + "그 위의 땅은 지하가 아님")
				assert_true(g.atlas.in_metro(w) == false, tag + "지하철과 떨어짐")
			for sg: Dictionary in cave["segs"]:
				var run: float = sg["len"] - sg["ra"] - sg["rb"]
				assert_true(absf(sg["b"].y - sg["a"].y) <= run * (CaveGen.MAX_SLOPE + 0.01), tag + "걸을 수 있는 비탈")
			for e: Array in cave["ores"] + cave["boxes"]:
				assert_lt(CaveGen.void_at(cave, e[1] + Vector3.UP * 0.8), 0.0, tag + "%s는 벽에 박히지 않음" % e[0])
			for i in (cave["ores"] as Array).size():
				for k in i:
					assert_gt((cave["ores"][i][1] as Vector3).distance_to(cave["ores"][k][1]), 2.0, tag + "광맥끼리 떨어짐")
			for e: Array in cave["posts"]:
				assert_lt(CaveGen.void_at(cave, e[1] + Vector3.UP * 1.0), -0.3, tag + "좀비 자리는 빈 곳")
		for kind: String in ["cave_small", "cave_mine", "cave_deep"]:
			assert_eq(seen.get(kind, 0), int(PlaceGen.kinds()[kind]["count"]), "시드 %d: %s" % [s, kind])
		var old := TerrainGen.new(cfg, {}, 13, s)
		assert_true(old.atlas.caves().is_empty() and not old.atlas.places().any(CaveGen.is_cave), "판 13에는 없음")
		var again := TerrainGen.new(cfg, {}, 14, s)
		assert_eq(str(again.atlas.caves()[0]["cave"]), str(g.atlas.caves()[0]["cave"]), "같은 시드면 같은 굴")


## 굴 안 어디서 보아도 벽이 막고 있고(앞면만), 하늘은 입구로만 보인다.
func test_walls_have_no_gaps() -> void:
	var g := TerrainGen.new(cfg, {}, 14, 1)
	var rng := RandomNumberGenerator.new()
	rng.seed = 3
	for c: Dictionary in g.atlas.caves().slice(0, 4):
		var m := CaveMesh.build(c["cave"])
		var tm := TriangleMesh.new()
		tm.create_from_faces((m["verts"] as PackedVector3Array).slice(0, m["solid"]))
		var open := 0
		var back := 0
		for r: Dictionary in c["cave"]["rooms"]:
			var from: Vector3 = r["at"] + Vector3.UP * 1.7
			for i in 250:
				var d := Vector3(rng.randfn(), rng.randfn(), rng.randfn()).normalized()
				var hit := tm.intersect_ray(from, d)
				if hit.is_empty():
					open += 1
				elif (hit["normal"] as Vector3).dot(d) > 0.0:
					back += 1
		assert_eq(open, 0, "%s: 빈틈" % c["id"])
		assert_eq(back, 0, "%s: 뒷면이 보이는 벽" % c["id"])
		for i in range(0, int(m["solid"]), 3):  # 면의 앞과 법선이 같은 쪽
			var v: PackedVector3Array = m["verts"]
			if (v[i + 2] - v[i]).cross(v[i + 1] - v[i]).dot(m["normals"][i]) < 0.0:
				back += 1
		assert_lt(back, 30, "%s: 뒤집힌 면" % c["id"])


# ---------------------------------------------------------------- 드나들기

func test_walk_through_every_room_and_back_out() -> void:
	_open("cave_mine")
	await _go(_at(Vector3(0, 0.2, 7.0)))
	await _wait_nav()
	assert_false(player.senses.is_underground(), "입구 앞은 땅 위")
	var rooms: Array = f["cave"]["rooms"]
	for i in rooms.size():
		if not await _walk_to(_at(rooms[i]["at"]), "방 %d" % i):
			return
		assert_almost(player.global_position.y, _at(rooms[i]["at"]).y, 0.35, "방 %d 바닥에 섬" % i)
	assert_true(player.senses.is_underground(), "안은 지하")
	assert_true(player.senses.is_sheltered())
	assert_eq(cm.gen.atlas.cave_at(player.global_position).get("id", ""), f["id"])
	if await _walk_to(_at(Vector3(0, 0, 7.0)), "나오기"):
		assert_false(player.senses.is_underground(), "다시 땅 위")
	assert_eq(world.rescued_count, 0, "땅 위로 끌려가지 않음")
	assert_true(player.stats.health >= 99.0, "걷다가 다치지 않음")


func test_dark_cool_and_no_building_inside() -> void:
	_open("cave_deep")
	var room: Dictionary = f["cave"]["rooms"][1]
	var at := _at(room["at"])
	await _go(at + Vector3.UP * 0.2)
	WorldTime.set_hour(13.0)
	assert_almost(Underground.depth(cm.gen, player.global_position), 1.0, 0.01, "한낮에도 어두움")
	assert_almost(player.senses.local_temperature(), float(f["def"]["cave"]["temp_c"]), 0.01)
	await physics_frames(10)
	assert_almost(player.water.depth, 0.0, 0.001, "물에 잠기지 않음")
	assert_true((world.get_node("BuildingSystem") as BuildingSystem).placer.in_facility(at), "안에는 못 지음")
	var top := Vector3(at.x, cm.gen.height(at.x, at.z), at.z)
	assert_false((world.get_node("BuildingSystem") as BuildingSystem).placer.in_facility(top), "굴 위의 땅에는 지을 수 있음")
	assert_eq((world.get_node("ZombieSpawner") as ZombieSpawner).town_multiplier(), 0.0, "떠도는 좀비는 안 생김")


## 자리 잡은 좀비가 굴 속 제 높이에 서 있고, 입구에서 그 자리까지 길이 이어진다.
func test_residents_stand_inside_and_can_reach_the_mouth() -> void:
	_open("cave_small")
	await _go(_at(Vector3(0, 0.2, 7.0)))
	await _wait_nav()
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	sp.enabled = true
	var posts: Array = f["cave"]["posts"]
	FacilitySystem.find(get_tree())._keep_garrison(f, Players.spots())
	await physics_frames(90)
	var found := 0
	for e: Array in posts:
		var w := _at(e[1])
		for z: Node3D in get_tree().get_nodes_in_group("zombies"):
			if z.global_position.distance_to(w) < 2.5 and absf(z.global_position.y - w.y) < 0.6:
				found += 1
				break
		var path := TestHelpers.floor_path(cm.get_world_3d().navigation_map, w, _at(Vector3(0, 0, 7.0)))
		assert_true(path.size() > 1 and path[path.size() - 1].distance_to(_at(Vector3(0, 0, 7.0))) < 1.5, "입구까지 닿는 길")
	assert_eq(found, posts.size(), "모두 굴 바닥에 서 있음")
	# 굴속은 낮에도 어둡다: 밤처럼 빨라지고, 밖으로 끌려 나오면 낮으로 돌아간다
	WorldTime.set_hour(12.0)
	WorldTime.force_weather("fog")
	var z: Zombie = sp.get_active().filter(func(o: Zombie) -> bool: return o.post.begins_with(f["id"]))[0]
	var base := float(z.cfg["chase_speed"])
	assert_true(z.in_dark())
	assert_almost(z.chase_speed(), base * float(z.cfg["night_speed_multiplier"]), 0.01, "굴속")
	assert_almost(z.sight_range(), float(z.cfg["sight_range"]) * float(z.cfg.get("night_sight_multiplier", 0.8)), 0.01, "안개는 굴에 없음")
	FacilitySystem.find(get_tree())._relink()
	assert_true(z.in_dark(), "불러온 뒤에도")
	z.global_position = _at(Vector3(0, 0.5, 9.0))
	assert_false(z.in_dark())
	assert_almost(z.chase_speed(), base, 0.01, "바깥 낮")
	WorldTime.force_weather("clear")


## 굴이 청크 경계를 비스듬히 지나는 곳도 양쪽 방향으로 이어진다(경계 높이가 어긋나 나오는 길만 끊기던 동굴).
func test_path_crosses_chunk_borders_both_ways() -> void:
	world = Node3D.new()
	add_child(world)
	cm = ChunkManager.new()
	world.add_child(cm)
	cm.rebuild_world(14, 7)
	for e: Dictionary in cm.gen.atlas.caves():
		if e["id"] == "p_cave_mine1":
			f = e
	cm.load_around_now(_at(Vector3(-20, 0, -40)), 1)
	await _wait_nav()
	var map := cm.get_world_3d().navigation_map
	var rooms: Array = f["cave"]["rooms"]
	for a: Dictionary in rooms:
		for b: Dictionary in rooms:
			var to := _at(b["at"])
			var path := TestHelpers.floor_path(map, _at(a["at"]), to)
			assert_true(path.size() > 0 and path[path.size() - 1].distance_to(to) < 1.3, "%s → %s" % [a["at"], b["at"]])


# ---------------------------------------------------------------- 광석

func test_cave_ore_is_richer_and_copper_becomes_wire() -> void:
	assert_eq(HarvestDB.validate(), PackedStringArray())
	assert_gt(int(HarvestDB.def("iron_rich")["capacity"]), int(HarvestDB.def("iron")["capacity"]))
	assert_gt(HarvestDB.amount("iron_rich", "iron_pickaxe"), HarvestDB.amount("iron", "iron_pickaxe"))
	assert_eq(HarvestDB.amount("copper", "stone_axe"), 0, "곡괭이가 있어야 함")
	assert_eq(CraftingDB.get_recipe("smelt_copper")["outputs"], {"copper_wire": 1})
	for biome: String in cfg["biomes"]:  # 땅 위에는 없음
		for kind: String in ["copper", "iron_rich"]:
			assert_false((cfg["biomes"][biome]["density"] as Dictionary).has(kind), "%s에 %s" % [biome, kind])


func test_mine_save_and_load_inside() -> void:
	_open("cave_deep")
	var ore: Array = []
	for e: Array in f["cave"]["ores"]:
		if e[0] == "copper":
			ore = e
	var at := _at(ore[1])
	var room: Dictionary = {}
	for r: Dictionary in f["cave"]["rooms"]:
		if room.is_empty() or (r["at"] as Vector3).distance_to(ore[1]) < (room["at"] as Vector3).distance_to(ore[1]):
			room = r
	var stand := at + (_at(room["at"]) - at).normalized() * 1.9
	await _go(stand + Vector3.UP * 0.2)
	await physics_frames(40)
	var node := _ore_near(at)
	assert_true(node != null and node.kind == "copper", "구리 광맥이 제자리에 있음")
	if node == null:
		return
	assert_false(node.is_built_over())
	for e: Dictionary in (node.get_parent() as TerrainChunk)._multimeshes["copper"]:
		assert_eq((e["mmi"] as MultiMeshInstance3D).get_instance_shader_parameter("roofed"), 1.0, "굴속 광맥에는 눈이 쌓이지 않음")
	player.inventory.add_item("iron_pickaxe", 1)
	GameCommands.items.request_equip(player, "iron_pickaxe")
	assert_gt(GameCommands.gather.request_harvest(player, node), 0)
	assert_gt(player.inventory.count_item("copper_ore"), 0)
	var left := node.remaining
	var here := player.global_position
	assert_eq(SaveSystem.save_game(SLOT), OK)
	await _go(_at(Vector3(0, 0.2, 9.0)))
	player.inventory.remove_item("copper_ore", player.inventory.count_item("copper_ore"))
	assert_eq(SaveSystem.load_game(SLOT), OK)
	await physics_frames(60)
	assert_lt(player.global_position.distance_to(here), 0.6, "캐던 자리에서 깨어남")
	assert_true(player.is_on_floor() and player.senses.is_underground(), "굴 바닥에 섬")
	assert_eq(world.rescued_count, 0)
	assert_gt(player.inventory.count_item("copper_ore"), 0)
	var again := _ore_near(at)
	assert_true(again != null and again.remaining == left, "캔 만큼 줄어 있음")


func _ore_near(at: Vector3) -> ResourceNode:
	for n: Node in world.find_children("*", "", true, false):
		if n is ResourceNode and n.global_position.distance_to(at) < 0.6:
			return n
	return null
