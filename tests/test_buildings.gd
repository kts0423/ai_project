extends TestCase

const START_CHUNK := Vector2i(0, -1)

var bcfg: Dictionary
var cfg: Dictionary


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]
	bcfg = DataFiles.load_dict("res://data/buildings.json")


func _player(pos: Vector3) -> Player:
	var p: Player = load(TestHelpers.PLAYER_SCENE).instantiate()
	p.use_device_input = false
	p.position = pos
	add_child(p)
	return p


## 시작 집 청크 하나만 올리고, 길찾기까지 실제로 반영될 때까지 기다린다.
func _start_chunk() -> Dictionary:
	var cm := ChunkManager.new()
	add_child(cm)
	var site: Dictionary = cm.gen.atlas.site_for_chunk(START_CHUNK.x, START_CHUNK.y)
	var c: Vector2 = site["center"]
	cm.load_around_now(Vector3(c.x, 0, c.y), 0)
	var chunk: TerrainChunk = cm.chunks[START_CHUNK]
	var t0 := Time.get_ticks_msec()
	while not chunk.is_nav_synced() and Time.get_ticks_msec() - t0 < 10000:
		await get_tree().physics_frame
	var map := cm.get_world_3d().navigation_map
	# 맵 갱신도 비동기라, 맵에 실제로 들어갈 때까지 실제 시간으로 기다린다
	t0 = Time.get_ticks_msec()
	while not chunk.is_nav_on_map() and Time.get_ticks_msec() - t0 < 5000:
		await get_tree().physics_frame
	return {"cm": cm, "chunk": chunk, "site": site}


func test_loot_data_valid() -> void:
	assert_eq(LootDB.load_errors.size(), 0, "loot.json 오류 없음: %s" % [LootDB.load_errors])
	for t: String in bcfg["types"]:
		for c: Dictionary in bcfg["types"][t]["containers"]:
			assert_true(LootDB.has_container(str(c["kind"])), "%s의 상자 종류 %s 정의됨" % [t, c["kind"]])
	for b: String in bcfg["types_by_biome"]:
		for t: String in bcfg["types_by_biome"][b]:
			assert_true(bcfg["types"].has(t), "바이옴 %s의 건물 %s 정의됨" % [b, t])


func test_loot_roll_deterministic_and_valid() -> void:
	assert_eq(LootDB.roll_for_container("cabinet", 123), LootDB.roll_for_container("cabinet", 123), "같은 시드 = 같은 내용")
	var non_empty := 0
	for s in 300:
		var items := LootDB.roll_for_container("crate", s + 1)
		if not items.is_empty():
			non_empty += 1
		for e: Dictionary in items:
			assert_true(ItemDB.has_item(e["item"]))
			assert_gt(e["qty"], 0)
	# crate의 empty_chance 0.25 → 대략 75% 정도가 내용물이 있어야 함
	assert_gt(non_empty, 180, "내용물 있는 상자 비율")
	assert_lt(non_empty, 290, "빈 상자도 나옴")


func test_start_house_site_flat_pad() -> void:
	var g := TerrainGen.new(cfg)
	var s := g.atlas.site_for_chunk(START_CHUNK.x, START_CHUNK.y)
	assert_eq(s.get("type"), "house", "시작 지점 앞 집")
	var c: Vector2 = s["center"]
	var half: Vector2 = s["half"]
	var m := float(bcfg["pad_margin"])
	for dx in [-1.0, -0.5, 0.0, 0.5, 1.0]:
		for dz in [-1.0, -0.5, 0.0, 0.5, 1.0]:
			# 모서리 대각선 거리도 여유 폭(m) 안에 들도록 0.65배
			var x: float = c.x + dx * (half.x + m * 0.65)
			var z: float = c.y + dz * (half.y + m * 0.65)
			assert_eq(g.height(x, z), s["pad_h"], "부지 안은 평평 (%.1f, %.1f)" % [x, z])
	# 부지 바깥으로 갈수록 자연 지형에 부드럽게 이어짐(0.5m 간격 높이 차 작음)
	var prev := g.height(c.x, c.y)
	for i in 60:
		var h := g.height(c.x + 0.5 * i, c.y + 0.5 * i)
		assert_lt(absf(h - prev), 0.6, "급한 턱 없음")
		prev = h


func test_sites_stay_inside_chunk_and_are_varied() -> void:
	var g := TerrainGen.new(cfg)
	var reach := float(bcfg["pad_margin"]) + float(bcfg["pad_falloff"])
	var types := {}
	var count := 0
	for cz in range(-8, 9):
		for cx in range(-8, 9):
			var s := g.atlas.random_site(cx, cz)  # 마을 밖 부지(마을 필지는 test_roads가 따로 본다)
			if s.is_empty():
				continue
			count += 1
			types[s["type"]] = true
			var o := g.chunk_origin(cx, cz)
			var c: Vector2 = s["center"]
			var half: Vector2 = s["half"]
			assert_true(c.x - half.x - reach >= o.x and c.x + half.x + reach <= o.x + g.chunk_size, "부지 영향 범위가 청크 안 (x) %s" % [Vector2i(cx, cz)])
			assert_true(c.y - half.y - reach >= o.z and c.y + half.y + reach <= o.z + g.chunk_size, "부지 영향 범위가 청크 안 (z) %s" % [Vector2i(cx, cz)])
	print("    [정보] 17x17 청크 중 건물 %d채, 종류 %s" % [count, types.keys()])
	assert_gt(count, 20, "건물이 적당히 있음")
	assert_eq(types.size(), 3, "집·창고·폐허 모두 나옴")


func test_no_resources_on_building_pad() -> void:
	var g := TerrainGen.new(cfg)
	var checked := 0
	for cz in range(-4, 5):
		for cx in range(-4, 5):
			var s := g.atlas.site_for_chunk(cx, cz)
			if s.is_empty():
				continue
			var d := ChunkBuilder.build_chunk(g, cx, cz)
			var o := g.chunk_origin(cx, cz)
			for obj: Dictionary in d["objects"]:
				var p: Vector3 = obj["pos"]
				assert_gt(g.site_distance(s, o.x + p.x, o.z + p.z), float(bcfg["pad_margin"]) + 1.9, "건물 주변에 나무·바위 없음")
			assert_false(d["building"].is_empty(), "부지가 있으면 건물 데이터도 있음")
			checked += 1
	assert_gt(checked, 3)


func test_box_and_prism_faces_point_outward() -> void:
	var xf := Transform3D(Basis(Vector3(0.3, 1, 0.2).normalized(), 0.7), Vector3(3, 1, -2))
	var tris := BuildingGen.box_tris(Vector3(2, 1, 0.5), xf)
	assert_eq(tris.size(), 36)
	for i in range(0, tris.size(), 3):
		var n := (tris[i + 2] - tris[i]).cross(tris[i + 1] - tris[i])
		var mid := (tris[i] + tris[i + 1] + tris[i + 2]) / 3.0
		assert_gt(n.dot(mid - xf.origin), 0.0, "상자 면 %d 바깥 방향" % (i / 3))
	var pr := BuildingGen.prism_tris([Vector2(-3, 2.8), Vector2(3, 2.8), Vector2(0, 4.4)], -0.1, 0.1)
	var centroid := Vector3(0, (2.8 + 2.8 + 4.4) / 3.0, 0)
	for i in range(0, pr.size(), 3):
		var n := (pr[i + 2] - pr[i]).cross(pr[i + 1] - pr[i])
		var mid := (pr[i] + pr[i + 1] + pr[i + 2]) / 3.0
		assert_gt(n.dot(mid - centroid), 0.0, "삼각기둥 면 바깥 방향")


func test_ruin_walls_vary_but_keep_doorway() -> void:
	var t: Dictionary = bcfg["types"]["ruin"]
	var a := BuildingGen.build({"type": "ruin", "seed": 11, "yaw": 0.0, "origin": Vector3.ZERO}, t, "x")
	var b := BuildingGen.build({"type": "ruin", "seed": 12, "yaw": 0.0, "origin": Vector3.ZERO}, t, "x")
	assert_true(a["boxes"] != b["boxes"], "시드마다 무너진 모양이 다름")
	var door_half := float(t["door_width"]) * 0.5
	for bx: Dictionary in a["boxes"]:
		if bx["mat"] != "wall":
			continue
		var p: Vector3 = bx["xform"].origin
		var sz: Vector3 = bx["size"]
		var front := absf(p.z - (float(t["size"][1]) * 0.5 - 0.1)) < 0.01
		if front:
			assert_true(p.x + sz.x * 0.5 <= -door_half + 0.001 or p.x - sz.x * 0.5 >= door_half - 0.001, "문 자리는 막히지 않음")


func test_house_doorway_open_and_walls_solid() -> void:
	var w := await _start_chunk()
	var site: Dictionary = w["site"]
	var c: Vector2 = site["center"]
	var y: float = site["pad_h"] + 1.0
	await physics_frames(2)
	var space := get_viewport().world_3d.direct_space_state
	# 시작 집은 yaw 0: 문이 +Z쪽 가운데
	var through_door := PhysicsRayQueryParameters3D.create(Vector3(c.x, y, c.y + 6), Vector3(c.x, y, c.y), 1)
	assert_true(space.intersect_ray(through_door).is_empty(), "문으로 안이 보임")
	var into_wall := PhysicsRayQueryParameters3D.create(Vector3(c.x - 2.0, y, c.y + 6), Vector3(c.x - 2.0, y, c.y), 1)
	var hit := space.intersect_ray(into_wall)
	assert_false(hit.is_empty(), "문 옆은 벽")
	if not hit.is_empty():
		assert_almost(hit["position"].z, c.y + 3.0, 0.05, "벽 바깥면 위치")
	var roof := PhysicsRayQueryParameters3D.create(Vector3(c.x, y, c.y), Vector3(c.x, y + 20, c.y), 1)
	assert_false(space.intersect_ray(roof).is_empty(), "집 안에서 위로 지붕")


func test_player_walks_in_and_is_sheltered() -> void:
	var w := await _start_chunk()
	var site: Dictionary = w["site"]
	var c: Vector2 = site["center"]
	var p := _player(Vector3(c.x, site["pad_h"] + 0.2, c.y + 8.0))
	await physics_frames(30)
	assert_true(p.is_on_floor(), "집 앞 땅에 섬")
	assert_false(p.senses.is_sheltered(), "밖에서는 하늘이 보임")
	p.move_input = Vector2(0, 1)  # 앞(-Z)으로 걷기 = 문 쪽
	await physics_frames(150)
	p.move_input = Vector2.ZERO
	await physics_frames(20)
	assert_lt(p.global_position.z, c.y + 2.0, "문을 지나 안으로 들어옴 (z=%.2f)" % p.global_position.z)
	assert_gt(p.global_position.z, c.y - 3.0, "뒷벽을 뚫지 않음")
	assert_true(p.is_on_floor(), "실내 바닥에 섬")
	assert_almost(p.global_position.y, site["pad_h"], 0.1, "실내 바닥 높이 = 부지 높이")
	assert_true(p.senses.is_sheltered(), "집 안에서는 비를 피함")


func test_zombie_can_path_into_house() -> void:
	var w := await _start_chunk()
	var site: Dictionary = w["site"]
	var c: Vector2 = site["center"]
	var map: RID = w["cm"].get_world_3d().navigation_map
	var h: float = site["pad_h"]
	var inside := Vector3(c.x - 1.5, h, c.y - 1.0)
	var closest := NavigationServer3D.map_get_closest_point(map, inside)
	assert_lt(Vector2(closest.x, closest.z).distance_to(Vector2(inside.x, inside.z)), 0.6, "실내에 길찾기 영역 있음")
	var from := Vector3(c.x - 6.0, h, c.y + 10.0)
	var path := NavigationServer3D.map_get_path(map, from, inside, true)
	assert_gt(path.size(), 1, "경로 있음")
	if path.size() > 1:
		assert_lt(path[-1].distance_to(closest), 0.3, "실내까지 도착")
		# 문(앞벽, x는 문 폭 안)을 지나는지: 앞벽 z를 지나는 구간의 x가 문 안쪽
		var door_half := 0.8
		var wall_z := c.y + 3.0 - 0.1
		var crossed := false
		for i in path.size() - 1:
			var a: Vector3 = path[i]
			var b: Vector3 = path[i + 1]
			if (a.z - wall_z) * (b.z - wall_z) <= 0.0 and absf(a.z - b.z) > 0.0001:
				var t := (wall_z - a.z) / (b.z - a.z)
				var x := lerpf(a.x, b.x, t)
				assert_lt(absf(x - c.x), door_half, "문으로 들어감 (x=%.2f)" % x)
				crossed = true
		assert_true(crossed, "앞벽을 지나는 경로")
	# 벽 안쪽 점은 길찾기 영역이 아님(벽이 장애물로 들어감)
	var in_wall := Vector3(c.x - 2.0, h, c.y + 2.9)
	var cp := NavigationServer3D.map_get_closest_point(map, in_wall)
	assert_gt(Vector2(cp.x, cp.z).distance_to(Vector2(in_wall.x, in_wall.z)), 0.3, "벽 속은 걸을 수 없음")


func test_loot_search_takes_items_once() -> void:
	var w := await _start_chunk()
	var chunk: TerrainChunk = w["chunk"]
	assert_gt(chunk.containers.size(), 2, "집 안 상자")
	var target: LootContainer = null
	var expected: Array = []
	for lc in chunk.containers:
		expected = LootDB.roll_for_container(lc.kind, lc.loot_seed)
		if not expected.is_empty():
			target = lc
			break
	assert_true(target != null, "내용물 있는 상자가 하나 이상")
	if target == null:
		return
	var p := _player(target.global_position + target.global_basis.z * 1.2 + Vector3.UP * 0.1)
	await physics_frames(10)
	assert_true(target.can_interact())
	assert_true(target.get_interaction_prompt().contains("뒤지기"))
	var got := GameCommands.gather.request_loot(p, target)
	var total := 0
	for e: Dictionary in expected:
		total += int(e["qty"])
		assert_eq(p.inventory.count_item(e["item"]), int(e["qty"]), "%s 받음" % e["item"])
	assert_eq(got, total)
	assert_true(target.is_empty_looted(), "다 비움")
	assert_false(target.can_interact(), "빈 상자는 상호작용 안 됨")
	assert_eq(GameCommands.gather.request_loot(p, target), 0, "두 번째는 없음")


func test_loot_leftover_stays_when_inventory_full() -> void:
	var w := await _start_chunk()
	var chunk: TerrainChunk = w["chunk"]
	var target: LootContainer = null
	for lc in chunk.containers:
		if not LootDB.roll_for_container(lc.kind, lc.loot_seed).is_empty():
			target = lc
			break
	if target == null:
		_fail("내용물 있는 상자 없음")
		return
	var p := _player(target.global_position + target.global_basis.z * 1.2 + Vector3.UP * 0.1)
	await physics_frames(10)
	p.inventory.add_item("stone", ItemDB.get_max_stack("stone") * p.inventory.slots.size())
	assert_eq(GameCommands.gather.request_loot(p, target), 0, "가득 차면 못 가져감")
	assert_true(target.searched, "뒤진 것으로 기록")
	assert_false(target.items.is_empty(), "물건은 상자에 남음")
	assert_true(target.can_interact())
	assert_true(target.get_interaction_prompt().contains("남은 물건"))
	p.inventory.clear()
	assert_gt(GameCommands.gather.request_loot(p, target), 0, "비우고 다시 오면 가져감")
	assert_true(target.is_empty_looted())


func test_far_player_cannot_loot() -> void:
	var w := await _start_chunk()
	var chunk: TerrainChunk = w["chunk"]
	var target: LootContainer = chunk.containers[0]
	var p := _player(target.global_position + Vector3(0, 0.1, 12))
	await physics_frames(5)
	assert_eq(GameCommands.gather.request_loot(p, target), 0, "멀면 거부")
	assert_false(target.searched, "거부되면 상태 그대로")


func test_container_state_survives_unload_and_save() -> void:
	var w := await _start_chunk()
	var cm: ChunkManager = w["cm"]
	var chunk: TerrainChunk = w["chunk"]
	var lc: LootContainer = chunk.containers[0]
	var cid := lc.node_id
	lc.ensure_rolled()
	lc.set_items([])
	var site: Dictionary = w["site"]
	var c: Vector2 = site["center"]
	cm.unload(START_CHUNK)
	await physics_frames(2)
	cm.load_around_now(Vector3(c.x, 0, c.y), 0)
	await physics_frames(2)
	var again: LootContainer = null
	for x in cm.chunks[START_CHUNK].containers:
		if x.node_id == cid:
			again = x
	assert_true(again != null and again.is_empty_looted(), "다시 와도 비어 있음")
	var saved: Dictionary = JSON.parse_string(JSON.stringify(cm.save_state()))
	again.load_state({})
	assert_false(again.searched)
	cm.load_state(saved)
	assert_true(again.is_empty_looted(), "저장/불러오기 후에도 비어 있음")
