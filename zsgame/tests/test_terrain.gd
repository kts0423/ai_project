extends TestCase

var cfg: Dictionary


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]


func test_deterministic_height_and_objects() -> void:
	var a := TerrainGen.new(cfg)
	var b := TerrainGen.new(cfg)
	for p in [Vector2(123.4, -55.0), Vector2(-300, 410), Vector2(1000, 1000)]:
		assert_eq(a.height(p.x, p.y), b.height(p.x, p.y))
	var da := ChunkBuilder.build_chunk(a, 3, -2)
	var db := ChunkBuilder.build_chunk(b, 3, -2)
	assert_eq(da["objects"], db["objects"], "같은 시드 = 같은 배치")
	assert_eq(da["verts"], db["verts"])


func test_spawn_area_flat() -> void:
	var g := TerrainGen.new(cfg)
	for p in [Vector2(0, 0), Vector2(10, -20), Vector2(-25, 5)]:
		assert_almost(g.height(p.x, p.y), 0.0, 0.0001, "시작 지역은 평지")


func test_terrain_has_relief_and_biomes() -> void:
	var g := TerrainGen.new(cfg)
	var lo := 1e9
	var hi := -1e9
	var biomes := {}
	for i in 60:
		for j in 60:
			var x := -1500.0 + i * 50.0
			var z := -1500.0 + j * 50.0
			var h := g.height(x, z)
			lo = minf(lo, h)
			hi = maxf(hi, h)
			biomes[g.biome(x, z)] = true
	assert_gt(hi - lo, 80.0, "높낮이 차 %.1fm" % (hi - lo))
	assert_gt(biomes.size(), 4, "바이옴 5종 넘게 등장: %s" % [biomes.keys()])


func test_chunk_mesh_matches_height_and_faces_up() -> void:
	var g := TerrainGen.new(cfg)
	var d := ChunkBuilder.build_chunk(g, 2, 1)
	var verts: PackedVector3Array = d["verts"]
	var normals: PackedVector3Array = d["normals"]
	assert_eq(verts.size(), g.resolution * g.resolution * 6)
	var origin := g.chunk_origin(2, 1)
	for k in range(0, verts.size(), 97):
		var v := verts[k]
		assert_almost(v.y, g.height(origin.x + v.x, origin.z + v.z), 0.001)
		assert_gt(normals[k].y, 0.0, "법선이 위를 향함")
	# 시계 방향(Godot 앞면) 확인: (b-a)x(c-a)가 아래를 향해야 위에서 볼 때 시계 방향
	var a := verts[0]
	var b := verts[1]
	var c := verts[2]
	assert_lt((b - a).cross(c - a).y, 0.0, "위에서 볼 때 시계 방향 감김")


func test_objects_inside_chunk_and_on_ground() -> void:
	var g := TerrainGen.new(cfg)
	var total := 0
	for c in [Vector2i(3, 0), Vector2i(-4, 2), Vector2i(1, -5)]:
		var d := ChunkBuilder.build_chunk(g, c.x, c.y)
		var o0 := g.chunk_origin(c.x, c.y)
		for o: Dictionary in d["objects"]:
			total += 1
			var p: Vector3 = o["pos"]
			assert_true(p.x >= 0 and p.x <= g.chunk_size and p.z >= 0 and p.z <= g.chunk_size)
			assert_almost(p.y, g.height(o0.x + p.x, o0.z + p.z) - 0.05, 0.001)
	assert_gt(total, 0)


## 작업 스레드 결과를 실제 시간 기준으로 기다린다(--fixed-fps에서는 프레임이 매우 빨리 돌기 때문).
func _wait_streaming(cm: ChunkManager, timeout_ms := 30000) -> void:
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < timeout_ms:
		await get_tree().physics_frame
		cm._finish_one()
		if cm._pending.is_empty() and cm._results.is_empty():
			return


func test_chunk_build_time() -> void:
	var g := TerrainGen.new(cfg)
	var t0 := Time.get_ticks_usec()
	for i in 4:
		ChunkBuilder.build_chunk(g, i + 7, 3)
	var ms := (Time.get_ticks_usec() - t0) / 4000.0
	print("    [성능] 청크 1개 생성(GDScript, 클라우드 CPU 1코어): %.1fms" % ms)
	assert_lt(ms, 2000.0)


func test_streaming_loads_and_unloads() -> void:
	var cm := ChunkManager.new()
	add_child(cm)
	cm.view_radius = 2
	cm.update_streaming(Vector3.ZERO)
	await _wait_streaming(cm)
	var expected := cm.wanted_chunks(Vector3.ZERO).size()
	assert_eq(cm.chunks.size(), expected, "주변 청크 %d개 로드" % expected)
	# 멀리 이동하면 이전 청크는 내려가고 새 청크가 올라온다
	var far := Vector3(64.0 * 10, 0, 0)
	cm.update_streaming(far)
	await _wait_streaming(cm)
	assert_false(cm.chunks.has(Vector2i(0, 0)), "먼 청크 언로드")
	assert_true(cm.chunks.has(cm.gen.chunk_of(far)), "새 위치 청크 로드")
	assert_eq(cm.chunks.size(), expected)


func test_player_stands_on_streamed_terrain() -> void:
	var cm := ChunkManager.new()
	add_child(cm)
	var g := cm.gen
	# 경사가 있는 곳을 찾는다
	var spot := Vector3(200, 0, -200)
	cm.load_around_now(spot, 1)
	var player: Player = load("res://game/player/player.tscn").instantiate()
	player.use_device_input = false
	var h := g.height(spot.x, spot.z)
	player.position = Vector3(spot.x, h + 1.0, spot.z)
	add_child(player)
	await physics_frames(90)
	assert_true(player.is_on_floor(), "지형 위에 섬")
	assert_almost(player.global_position.y, g.height(player.global_position.x, player.global_position.z), 0.35, "지면 높이")


func test_harvest_state_survives_unload_and_save() -> void:
	var cm := ChunkManager.new()
	add_child(cm)
	# 나무가 있는 청크 찾기
	var target: Vector2i
	var found := false
	for x in range(-6, 7):
		for z in range(-6, 7):
			var d := ChunkBuilder.build_chunk(cm.gen, x, z)
			for o: Dictionary in d["objects"]:
				if o["kind"] == "tree":
					target = Vector2i(x, z)
					found = true
					break
			if found:
				break
		if found:
			break
	assert_true(found, "나무 있는 청크")
	var origin := cm.gen.chunk_origin(target.x, target.y) + Vector3(32, 0, 32)
	cm.load_around_now(origin, 0)
	var chunk: TerrainChunk = cm.chunks[target]
	await physics_frames(2)
	var tree: ResourceNode = null
	for r in chunk.resources:
		if r.kind == "tree":
			tree = r
			break
	var tid := tree.node_id
	tree.take_yield(tree.capacity)
	assert_eq(tree.remaining, 0)
	cm.unload(target)
	await physics_frames(2)
	cm.load_around_now(origin, 0)
	await physics_frames(2)
	var again: TerrainChunk = cm.chunks[target]
	var t2: ResourceNode = null
	for r in again.resources:
		if r.node_id == tid:
			t2 = r
	assert_eq(t2.remaining, 0, "언로드 후 다시 와도 베어진 상태")
	var saved: Dictionary = JSON.parse_string(JSON.stringify(cm.save_state()))
	t2.set_remaining(t2.capacity)
	cm.load_state(saved)
	assert_eq(t2.remaining, 0, "저장/불러오기 후에도 유지")


func test_navmesh_connects_across_chunks() -> void:
	var cm := ChunkManager.new()
	add_child(cm)
	cm.load_around_now(Vector3.ZERO, 1)
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 30000:
		await get_tree().physics_frame
		var all_ready := true
		for c in cm.chunks:
			all_ready = all_ready and cm.chunks[c].is_nav_synced()
		if all_ready:
			break
	var map := cm.get_world_3d().navigation_map
	# 맵 갱신도 비동기라, 모든 청크가 맵에 실제로 들어갈 때까지 실제 시간으로 기다린다
	t0 = Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 5000:
		var on_map := true
		for c in cm.chunks:
			on_map = on_map and cm.chunks[c].is_nav_on_map()
		if on_map:
			break
		await get_tree().physics_frame
	var g := cm.gen
	# 시작: 청크 (-1,-1)의 평지. 목적지: 다른 청크들의 지면 위 점(언덕 포함)
	var from := Vector3(-20, 0, -20)
	var targets := [Vector2(20, 20), Vector2(-20, 40), Vector2(40, -20), Vector2(100, 100), Vector2(-50, 110), Vector2(110, -50)]
	var checked := 0
	for t: Vector2 in targets:
		var ground := Vector3(t.x, g.height(t.x, t.y), t.y)
		var closest := NavigationServer3D.map_get_closest_point(map, ground)
		if Vector2(closest.x, closest.z).distance_to(t) > 1.5:
			continue  # 그 지점이 너무 가팔라 걸을 수 없는 곳이면 건너뜀
		var path := NavigationServer3D.map_get_path(map, from, ground, true)
		assert_gt(path.size(), 1, "경로가 있음 -> %s" % ground)
		if path.size() > 1:
			assert_lt(path[-1].distance_to(closest), 0.5, "청크 경계를 넘어 %s까지 (끝점 %s)" % [ground, path[-1]])
			assert_true(g.chunk_of(path[0]) != g.chunk_of(path[-1]), "다른 청크로 가는 경로")
		checked += 1
	assert_gt(checked, 3, "확인한 목적지 수")


func test_nav_bake_time() -> void:
	var g := TerrainGen.new(cfg)
	var cm := ChunkManager.new()
	add_child(cm)
	var d := ChunkBuilder.build_chunk(g, 5, -5)
	var t0 := Time.get_ticks_usec()
	var nm := TerrainChunk.bake_nav(d, cm._nav_template, g.chunk_size)
	var ms := (Time.get_ticks_usec() - t0) / 1000.0
	print("    [성능] 청크 길찾기 메시 굽기: %.1fms, 다각형 %d개" % [ms, nm.get_polygon_count()])
	assert_gt(nm.get_polygon_count(), 0)
