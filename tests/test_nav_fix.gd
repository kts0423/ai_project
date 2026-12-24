## v0.20.1: 길찾기 메시의 겹친 다각형 걷어내기(NavMeshFix). 길찾기 서버의 "edge error" 경고 원인.
extends TestCase

## 걷어내기 전 메시에서 3개 이상이 나눠 가진 가장자리가 나온 청크(-12..12 범위 625개 중 5개, 2026-12-21 월드).
## 월드 생성이 바뀌면 이 목록도 다시 찾아야 한다(tools 없이: count_errors로 훑기).
const KNOWN := [Vector2i(0, -1), Vector2i(-12, -12), Vector2i(6, 1), Vector2i(1, 10), Vector2i(5, 12)]

var cfg: Dictionary
var g: TerrainGen


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]
	for b: String in cfg["biomes"]:  # KNOWN을 찾은 때(광맥이 생기기 전)의 장애물 배치로 재현한다
		cfg["biomes"][b]["density"].erase("iron")
		cfg["biomes"][b]["density"].erase("sulfur")
	g = TerrainGen.new(cfg, {}, 2)  # KNOWN은 판 2 월드에서 찾은 청크


func _template() -> NavigationMesh:
	var cm := ChunkManager.new()
	add_child(cm)
	var t: NavigationMesh = cm._nav_template.duplicate()
	cm.queue_free()
	return t


func test_synthetic_overlap_removes_the_covered_triangle() -> void:
	# 정사각형(0..4)을 두 삼각형 T1, T2가 덮고, 안쪽에 겹친 T3이 같은 아래 변을 같은 방향으로 지난다.
	# 아래 변 바깥의 T0까지 그 변을 3개가 나눠 가진다(서버 경고 1건). T0이 가장 작지만 변의 반대쪽이라 빼면 안 된다.
	var nm := NavigationMesh.new()
	nm.vertices = PackedVector3Array([Vector3(0, 0, 0), Vector3(4, 0, 0), Vector3(4, 0, 4), Vector3(0, 0, 4), Vector3(2, 0, -1), Vector3(1, 0, 2)])
	var t0 := PackedInt32Array([1, 0, 4])
	var t1 := PackedInt32Array([0, 1, 2])
	var t2 := PackedInt32Array([0, 2, 3])
	var t3 := PackedInt32Array([0, 1, 5])
	for p in [t0, t1, t2, t3]:
		nm.add_polygon(p)
	var cell := Vector3(0.025, 0.025, 0.025)
	assert_eq(NavMeshFix.count_errors(nm, Vector3.ZERO, cell), 1)
	assert_true(NavMeshFix.has_errors(nm, Vector3.ZERO, cell))
	assert_eq(NavMeshFix.remove_overlaps(nm, Vector3.ZERO, cell), 1)
	var left: Array = []
	for i in nm.get_polygon_count():
		left.append(nm.get_polygon(i))
	assert_eq(left, [t0, t1, t2], "덮여 있는 작은 겹친 삼각형만 뺌")
	assert_eq(NavMeshFix.count_errors(nm, Vector3.ZERO, cell), 0)
	# 문제가 없으면 그대로
	assert_eq(NavMeshFix.remove_overlaps(nm, Vector3.ZERO, cell), 0)
	assert_eq(nm.get_polygon_count(), 3)


func test_known_chunks_fixed_without_holes() -> void:
	var tmpl := _template()
	var cell := NavMeshFix.merge_cell()
	for c: Vector2i in KNOWN:
		var data := ChunkBuilder.build_chunk(g, c.x, c.y)
		var o := g.chunk_origin(c.x, c.y)
		var raw := TerrainChunk.bake_nav(data, tmpl, g.chunk_size, false)
		var e0 := NavMeshFix.count_errors(raw, o, cell)
		assert_gt(e0, 0, "걷어내기 전 경고 재현 %s" % c)
		var fixed: NavigationMesh = raw.duplicate()
		var n := NavMeshFix.remove_overlaps(fixed, o, cell)
		assert_true(n >= 1 and n <= 2, "%s: 뺀 다각형 %d개" % [c, n])
		assert_eq(fixed.get_polygon_count(), raw.get_polygon_count() - n)
		assert_eq(NavMeshFix.count_errors(fixed, o, cell), 0, "걷어낸 뒤 경고 없음 %s" % c)
		# 뺀 다각형 자리는 남은 다각형이 덮는다(얇은 조각 0.1m² 미만만 허용)
		var hole := _uncovered_area(raw, fixed)
		assert_lt(hole, 0.1, "%s: 빈틈 %.3fm²" % [c, hole])
		assert_eq(NavMeshFix.count_errors(TerrainChunk.bake_nav(data, tmpl, g.chunk_size), o, cell), 0, "bake_nav는 기본으로 걷어냄")


func test_fast_check_agrees_with_full_count() -> void:
	var tmpl := _template()
	var cell := NavMeshFix.merge_cell()
	var list: Array = KNOWN.duplicate()
	for cz in range(-2, 3):
		for cx in range(-2, 3):
			list.append(Vector2i(cx, cz))
	var with_errors := 0
	for c: Vector2i in list:
		var raw := TerrainChunk.bake_nav(ChunkBuilder.build_chunk(g, c.x, c.y), tmpl, g.chunk_size, false)
		var o := g.chunk_origin(c.x, c.y)
		var full := NavMeshFix.count_errors(raw, o, cell)
		assert_eq(NavMeshFix.has_errors(raw, o, cell), full > 0, "빠른 확인 = 전체 계산 %s" % c)
		if full > 0:
			with_errors += 1
		else:
			var copy: NavigationMesh = raw.duplicate()
			assert_eq(NavMeshFix.remove_overlaps(copy, o, cell), 0, "문제없는 청크는 그대로 %s" % c)
			assert_eq(copy.get_polygon_count(), raw.get_polygon_count())
	assert_gt(with_errors, 3, "목록의 청크는 걷어내기 전 문제 있음")


func test_game_chunk_mesh_has_no_overlaps_after_bake_and_rebake() -> void:
	var cm := ChunkManager.new()
	add_child(cm)
	cm.rebuild_world(2)
	var c := Vector2i(0, -1)
	var center := g.chunk_origin(c.x, c.y) + Vector3(32, 0, 32)
	cm.load_around_now(center, 0)
	var chunk: TerrainChunk = cm.chunks.get(c)
	assert_true(chunk != null)
	if chunk == null:
		return
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 20000 and not chunk.is_nav_on_map():
		await get_tree().physics_frame
	assert_true(chunk.is_nav_on_map(), "길찾기 맵에 들어감")
	var map := cm.get_world_3d().navigation_map
	var cell := NavMeshFix.merge_cell(map)
	assert_eq(cell, NavMeshFix.merge_cell(), "맵 값 = 프로젝트 설정으로 계산한 값")
	assert_eq(chunk.nav_overlaps_removed, 1, "처음 구울 때 걷어냄")
	assert_eq(NavMeshFix.count_errors(chunk.nav_region.navigation_mesh, chunk.global_position, cell), 0)
	# 걷어낸 자리 양쪽을 잇는 경로
	var a := Vector3(47.0, 0, -21.0)
	var b := Vector3(57.0, 0, -15.0)
	a.y = g.height(a.x, a.z)
	b.y = g.height(b.x, b.z)
	var path := NavigationServer3D.map_get_path(map, a, b, true)
	assert_gt(path.size(), 1, "경로가 있음")
	if path.size() > 1:
		assert_lt(path[-1].distance_to(NavigationServer3D.map_get_closest_point(map, b)), 0.3, "끝까지 감")
	# 건축물 때문에 다시 구워도 걷어냄
	chunk.rebake_nav([])
	t0 = Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 20000 and chunk.nav_rebaking:
		await get_tree().physics_frame
	assert_eq(chunk.nav_overlaps_removed, 2, "다시 구울 때도 걷어냄")
	assert_eq(NavMeshFix.count_errors(chunk.nav_region.navigation_mesh, chunk.global_position, cell), 0)


## raw에 있고 fixed에 없는 다각형 안쪽 점 중 fixed가 덮지 않는 부분의 넓이(표본 추정).
func _uncovered_area(raw: NavigationMesh, fixed: NavigationMesh) -> float:
	var kept := {}
	for i in fixed.get_polygon_count():
		kept[fixed.get_polygon(i)] = true
	var v := raw.get_vertices()
	var total := 0.0
	for i in raw.get_polygon_count():
		var poly := raw.get_polygon(i)
		if kept.has(poly):
			continue
		var area := NavMeshFix.polygon_area(v, poly)
		var tot := 0
		var bad := 0
		for t in range(1, poly.size() - 1):
			var pa := v[poly[0]]
			var pb := v[poly[t]]
			var pc := v[poly[t + 1]]
			for u in range(1, 6):
				for w in range(1, 6 - u):
					var pt := pa + (pb - pa) * (u / 6.0) + (pc - pa) * (w / 6.0)
					tot += 1
					if not _covered(fixed, pt):
						bad += 1
		total += area * float(bad) / maxf(1.0, tot)
	return total


func _covered(nm: NavigationMesh, pt: Vector3) -> bool:
	var v := nm.get_vertices()
	for i in nm.get_polygon_count():
		var poly := nm.get_polygon(i)
		var pts := PackedVector2Array()
		var y := 0.0
		for idx in poly:
			pts.append(Vector2(v[idx].x, v[idx].z))
			y += v[idx].y
		y /= poly.size()
		if absf(y - pt.y) < 1.0 and Geometry2D.is_point_in_polygon(Vector2(pt.x, pt.z), pts):
			return true
	return false
