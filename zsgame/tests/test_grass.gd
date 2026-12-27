extends TestCase
## 풀 장식(v0.18): 덤불 메시, 배치(땅 높이·도로·부지·비탈), 가까운 청크만 만들기, 설정, 건축물 밑 숨기기.

const X0 := Vector2i(IslandRoads.AXIS, 0)
const C := Vector3(10.0, 0.0, 10.0)  # 시작 근처 평지(청크 (0,0))


## MultiMesh 변환·색은 렌더링 서버에 저장된다. --headless(가짜 렌더링 서버)에선 읽을 수 없어 그 확인은 화면 있는 실행에서만.
func _can_read_instance_data() -> bool:
	return DisplayServer.get_name() != "headless"


func after_each() -> void:
	Settings.set_value("grass", 2)


func _cm() -> ChunkManager:
	var cm := ChunkManager.new()
	add_child(cm)
	return cm


## 덤불의 월드 위치들 [Vector3].
func _world_points(cm: ChunkManager, c: Vector2i, tiles: Array) -> Array:
	var o := cm.gen.chunk_origin(c.x, c.y)
	var out: Array = []
	for t: Dictionary in tiles:
		for p: Vector3 in (t["pos"] as PackedVector3Array):
			out.append(o + p)
	return out


## 화면 지면(2m 격자 삼각형, ChunkBuilder.build_chunk와 같은 감김) 높이를 gen.height로 따로 계산.
func _mesh_h(g: TerrainGen, x: float, z: float) -> float:
	var cell := g.chunk_size / g.resolution
	var i := floorf(x / cell)
	var j := floorf(z / cell)
	var fx := x / cell - i
	var fz := z / cell - j
	var h00 := g.height(i * cell, j * cell)
	var h10 := g.height((i + 1) * cell, j * cell)
	var h01 := g.height(i * cell, (j + 1) * cell)
	var h11 := g.height((i + 1) * cell, (j + 1) * cell)
	if fx >= fz:
		return h00 + (h10 - h00) * fx + (h11 - h10) * fz
	return h00 + (h11 - h01) * fx + (h01 - h00) * fz


func test_clump_mesh_is_light_and_rooted() -> void:
	var m := Grass.clump_mesh()
	assert_eq(m.get_surface_count(), 1)
	var a := m.surface_get_arrays(0)
	var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
	var uv: PackedVector2Array = a[Mesh.ARRAY_TEX_UV]
	var info: PackedVector2Array = a[Mesh.ARRAY_TEX_UV2]
	assert_eq(v.size(), Grass.CARDS * 6, "풀 카드 하나 = 삼각형 둘")
	for i in v.size():
		if info[i].y < 0.5:
			assert_almost(v[i].y, 0.0, 0.0001, "뿌리는 땅(0)")
			assert_almost(uv[i].y, 1.0, 0.0001, "그림 아래쪽이 뿌리")
		else:
			assert_true(v[i].y >= Grass.CARD_HEIGHT * 0.85 and v[i].y <= Grass.CARD_HEIGHT * 1.1, "끝 높이 %.2f" % v[i].y)
		assert_lt(Vector2(v[i].x, v[i].z).length(), Grass.CARD_WIDTH * 0.7, "덤불 반지름 안")
	assert_true(Grass.clump_mesh() == m, "모든 칸이 같은 메시를 씀")


func test_placement_is_deterministic_and_sits_on_ground_mesh() -> void:
	var cm := _cm()
	var g := cm.gen
	var checked := 0
	for c: Vector2i in [Vector2i(0, 0), Vector2i(-2, 1), Vector2i(2, -1), Vector2i(1, 3)]:
		var data := ChunkBuilder.build_chunk(g, c.x, c.y)
		var src: Dictionary = data["grass_src"]
		var a := Grass.place(g, c.x, c.y, src)
		var b := Grass.place(g, c.x, c.y, src)
		assert_eq(a.size(), b.size(), "같은 청크 = 같은 칸 수")
		for k in a.size():
			assert_true(a[k]["buffer"] == b[k]["buffer"], "같은 청크 = 같은 풀")
		var o := g.chunk_origin(c.x, c.y)
		for t: Dictionary in a:
			var center: Vector3 = t["center"]
			var buf: PackedFloat32Array = t["buffer"]
			var pos: PackedVector3Array = t["pos"]
			assert_eq(buf.size(), int(t["count"]) * Grass.STRIDE)
			for i in range(0, pos.size(), 7):
				var p := pos[i]
				var w := o + p
				assert_almost(p.y + Grass.SINK, _mesh_h(g, w.x, w.z), 0.01, "덤불 뿌리 = 화면 지면 높이")
				assert_true(absf(p.x - center.x) <= Grass.TILE * 0.5 + 0.001 and absf(p.z - center.z) <= Grass.TILE * 0.5 + 0.001, "칸 안")
				var xf := Grass.read_transform(buf, i)
				assert_true((xf.origin + center).distance_to(p) < 0.001, "버퍼 위치 = 칸 기준 위치")
				var sc := xf.basis.get_scale()
				assert_true(sc.x >= 0.69 and sc.x <= 1.31, "크기 %.2f" % sc.x)
				checked += 1
	assert_gt(checked, 200, "확인한 덤불 수")


func test_no_grass_on_asphalt_lots_or_steep_ground() -> void:
	var cm := _cm()
	var g := cm.gen
	var rn := g.roads
	var town := g.atlas.town(X0, 0)
	var mid := rn.point(X0, float(town["t0"]) + 40.0)
	var center := g.chunk_of(Vector3(mid.x, 0, mid.y))
	var total := 0
	var near_road := 0
	for dz in range(-1, 2):
		for dx in range(-1, 2):
			var c := center + Vector2i(dx, dz)
			var data := ChunkBuilder.build_chunk(g, c.x, c.y)
			var pts := _world_points(cm, c, Grass.place(g, c.x, c.y, data["grass_src"]))
			var ctx := g.chunk_ctx(c.x, c.y)
			var roads: Array[Vector2i] = ctx["roads"]
			for w: Vector3 in pts:
				total += 1
				if not roads.is_empty():
					var d: float = rn.nearest(roads, w.x, w.z)["d"]
					assert_gt(d, rn.half_width + Grass.ROAD_MARGIN - 0.2, "아스팔트 위에 풀 없음 (%.1f, %.1f)" % [w.x, w.z])
					near_road += 1 if d < rn.half_width + rn.shoulder else 0
				for s: Dictionary in ctx["sites"]:
					assert_gt(g.site_distance(s, w.x, w.z), Grass.SITE_MARGIN - 0.01, "건물·마당 부지에 풀 없음")
	print("    [정보] 첫 마을 둘레 3x3 청크 풀 덤불 %d개(길가 어깨 %d개)" % [total, near_road])
	assert_gt(total, 2000, "마을 둘레에도 풀")
	assert_gt(near_road, 10, "길가 어깨(아스팔트 밖)에는 풀")
	# 가파른 비탈: 서쪽 절반은 평지, 동쪽 절반은 경사 1(법선 y 0.71 < 0.8)인 만든 높이 격자 → 동쪽엔 풀 없음
	var n := 32
	var cell := g.chunk_size / n
	var hs := PackedFloat32Array()
	hs.resize((n + 1) * (n + 1))
	for j in n + 1:
		for i in n + 1:
			hs[j * (n + 1) + i] = 0.0 if i <= n / 2 else (i - n / 2) * cell
	var src := {"hs": hs, "rd": PackedFloat64Array(), "n": n, "cell": cell, "gw": 0, "m": 0, "sites": []}
	var west := 0
	var east := 0
	for t: Dictionary in Grass.place(g, 0, 0, src):
		for p: Vector3 in (t["pos"] as PackedVector3Array):
			if p.x < g.chunk_size * 0.5:
				west += 1
			else:
				east += 1
	print("    [정보] 반은 평지·반은 비탈인 격자: 평지 덤불 %d개, 비탈 덤불 %d개" % [west, east])
	assert_gt(west, 500, "평지엔 풀")
	assert_eq(east, 0, "가파른 비탈엔 풀 없음")


func test_density_follows_biome() -> void:
	var cm := _cm()
	var g := cm.gen
	var per_biome := {"plains": [0, 0], "forest": [0, 0], "hills": [0, 0]}  # [덤불, 칸]
	var steps := int(floor(Grass.TILE / Grass.CELL))
	for cz in range(-4, 5, 2):
		for cx in range(-4, 5, 2):
			var data := ChunkBuilder.build_chunk(g, cx, cz)
			var o := g.chunk_origin(cx, cz)
			for t: Dictionary in Grass.place(g, cx, cz, data["grass_src"]):
				var cen: Vector3 = o + (t["center"] as Vector3)
				var b := g.biome(cen.x, cen.z)
				# 칸 전체가 같은 바이옴이고 도로·부지가 없는 칸만(경계·제외 영향 없이)
				var same := true
				for corner: Vector2 in [Vector2(-7, -7), Vector2(7, -7), Vector2(-7, 7), Vector2(7, 7)]:
					same = same and g.biome(cen.x + corner.x, cen.z + corner.y) == b
				if not same or not g.chunk_ctx(cx, cz)["sites"].is_empty() or not g.chunk_ctx(cx, cz)["roads"].is_empty():
					continue
				per_biome[b][0] += int(t["count"])
				per_biome[b][1] += 1
	for b: String in per_biome:
		var v: Array = per_biome[b]
		if v[1] == 0:
			continue
		var avg: float = float(v[0]) / float(v[1])
		print("    [정보] %s 칸 %d개 평균 덤불 %.0f개(격자 %d칸 x 확률 %.2f = %.0f)" % [b, v[1], avg, steps * steps, Grass.DENSITY[b], steps * steps * Grass.DENSITY[b]])
		# 비탈에서 빠지는 만큼 기대값보다 적을 수 있다
		assert_lt(avg, steps * steps * float(Grass.DENSITY[b]) * 1.08, "%s 밀도 위 한계" % b)
		assert_gt(avg, steps * steps * float(Grass.DENSITY[b]) * (0.6 if b == "hills" else 0.8), "%s 밀도 아래 한계" % b)
	assert_gt(per_biome["plains"][1] + per_biome["forest"][1], 3, "표본 칸")


func test_grass_built_only_near_player_and_dropped_far() -> void:
	var cm := _cm()
	cm.load_around_now(C, 2)
	for c: Vector2i in cm.chunks:
		assert_eq((cm.chunks[c] as TerrainChunk).grass_state, TerrainChunk.GRASS_NONE, "청크를 만들 때는 풀 없음")
	var t0 := Time.get_ticks_usec()
	cm.update_grass(C)
	var want := 0
	for c: Vector2i in cm.chunks:
		if cm._chunk_distance(c, C) <= ChunkManager.GRASS_NEAR:
			want += 1
			assert_eq((cm.chunks[c] as TerrainChunk).grass_state, TerrainChunk.GRASS_REQUESTED)
		else:
			assert_eq((cm.chunks[c] as TerrainChunk).grass_state, TerrainChunk.GRASS_NONE, "먼 청크는 풀 안 만듦")
	var tw := Time.get_ticks_msec()
	while Time.get_ticks_msec() - tw < 20000:
		cm._finish_grass()
		var built := 0
		for c: Vector2i in cm.chunks:
			built += 1 if (cm.chunks[c] as TerrainChunk).grass_state == TerrainChunk.GRASS_BUILT else 0
		if built == want:
			break
		await get_tree().process_frame
	var built_n := 0
	var clumps := 0
	for c: Vector2i in cm.chunks:
		var ch: TerrainChunk = cm.chunks[c]
		if ch.grass_state == TerrainChunk.GRASS_BUILT:
			built_n += 1
			clumps += ch.grass_count()
	print("    [정보] 가까운 청크 %d개 풀 덤불 %d개, 작업 스레드로 %.0fms" % [built_n, clumps, (Time.get_ticks_usec() - t0) / 1000.0])
	assert_eq(built_n, want, "가까운 청크(%d개)는 모두 풀" % want)
	assert_gt(want, 1)
	assert_lt(want, cm.chunks.size(), "먼 청크까지 만들지 않음")
	# 멀리 가면 내림
	var far := C + Vector3(ChunkManager.GRASS_FAR + 200.0, 0, 0)
	cm.update_grass(far)
	for c: Vector2i in cm.chunks:
		var ch: TerrainChunk = cm.chunks[c]
		if cm._chunk_distance(c, far) > ChunkManager.GRASS_FAR:
			assert_eq(ch.grass_state, TerrainChunk.GRASS_NONE, "멀어진 청크 풀 내림")
			assert_eq(ch.grass_tiles.size(), 0)


func test_tiles_are_multimesh_nodes_with_shared_mesh_and_shader() -> void:
	var cm := _cm()
	cm.load_around_now(C, 0)
	var c := cm.gen.chunk_of(C)
	cm.build_grass_now(c)
	var ch: TerrainChunk = cm.chunks[c]
	assert_gt(ch.grass_tiles.size(), 4, "칸 여러 개")
	assert_lt(ch.grass_tiles.size(), 17, "청크당 칸 16개까지")
	for t: Dictionary in ch.grass_tiles:
		var mmi: MultiMeshInstance3D = t["mmi"]
		assert_true(mmi.get_parent() == ch)
		assert_true(mmi.position.distance_to(t["center"]) < 0.001, "칸 노드 = 칸 가운데(보이는 거리 기준)")
		assert_eq(mmi.multimesh.instance_count, t["count"])
		assert_true(mmi.multimesh.mesh == Grass.clump_mesh())
		assert_true(mmi.multimesh.use_colors, "덤불마다 색")
		assert_true(mmi.material_override == Grass.material(), "공유 풀 재질")
		assert_eq((mmi.material_override as ShaderMaterial).shader, Grass.SHADER)
		assert_eq(mmi.cast_shadow, GeometryInstance3D.SHADOW_CASTING_SETTING_OFF, "그림자 없음(성능)")
		assert_almost(mmi.visibility_range_end, Grass.tile_range(int(Settings.get_value("grass"))), 0.001, "먼 칸은 안 그림")
		assert_gt(Grass.tile_range(2), Grass.level_range(2) + Grass.TILE * 0.7, "칸 모서리 풀까지 다 줄어든 뒤 칸이 빠짐")
		if _can_read_instance_data():
			var buf: PackedFloat32Array = t["buffer"]
			for i in range(0, int(t["count"]), 11):
				var got := mmi.multimesh.get_instance_transform(i)
				var want := Grass.read_transform(buf, i)
				assert_true(got.origin.distance_to(want.origin) < 0.001 and got.basis.x.distance_to(want.basis.x) < 0.001 and got.basis.y.distance_to(want.basis.y) < 0.001, "버퍼 배치 = 엔진 변환 배치")
				var col := mmi.multimesh.get_instance_color(i)
				assert_almost(col.g, buf[i * Grass.STRIDE + 13], 0.001, "버퍼 색")
	if not _can_read_instance_data():
		print("    [건너뜀] 헤드리스라 MultiMesh 버퍼 배치 확인은 화면 있는 실행에서만")
	var warm := cm.get_node_or_null("GrassWarmUp") as MultiMeshInstance3D
	assert_true(warm != null and warm.material_override == Grass.material() and warm.multimesh.mesh == Grass.clump_mesh(), "풀 셰이더 미리 준비")
	var code := Grass.SHADER.code
	assert_true(code.contains("fade_end") and code.contains("cull_disabled") and code.contains("TIME"), "줄어들기·양면·바람")


func test_settings_off_low_normal() -> void:
	var cm := _cm()
	cm.load_around_now(C, 0)
	var c := cm.gen.chunk_of(C)
	cm.build_grass_now(c)
	var ch: TerrainChunk = cm.chunks[c]
	Settings.set_value("grass", 1)
	for t: Dictionary in ch.grass_tiles:
		var mm := (t["mmi"] as MultiMeshInstance3D).multimesh
		assert_true((t["mmi"] as Node3D).visible)
		assert_eq(mm.visible_instance_count, int(round(int(t["count"]) * Grass.LEVEL_FRACTION[1])), "적게 = 앞쪽 일부만")
	# "적게"일 때 새로 만드는 청크 풀도 적게
	cm.load_around_now(C + Vector3(0, 0, 64), 0)
	var c3 := cm.gen.chunk_of(C + Vector3(0, 0, 64))
	cm.build_grass_now(c3)
	for t: Dictionary in (cm.chunks[c3] as TerrainChunk).grass_tiles:
		assert_eq((t["mmi"] as MultiMeshInstance3D).multimesh.visible_instance_count, int(round(int(t["count"]) * Grass.LEVEL_FRACTION[1])), "새 청크도 설정대로")
	Settings.set_value("grass", 0)
	for t: Dictionary in ch.grass_tiles:
		assert_false((t["mmi"] as Node3D).visible, "끄기")
	# 끈 상태에서는 새로 풀을 만들지 않음
	cm.load_around_now(C + Vector3(64, 0, 0), 0)
	cm.update_grass(C + Vector3(64, 0, 0))
	var c2 := cm.gen.chunk_of(C + Vector3(64, 0, 0))
	assert_eq((cm.chunks[c2] as TerrainChunk).grass_state, TerrainChunk.GRASS_NONE, "끄면 풀 작업 안 함")
	Settings.set_value("grass", 3)
	for t: Dictionary in ch.grass_tiles:
		assert_true((t["mmi"] as Node3D).visible)
		assert_eq((t["mmi"] as MultiMeshInstance3D).multimesh.visible_instance_count, -1, "많이 = 전부")
	# 섞인 순서: 앞쪽 절반이 칸 전체에 퍼져 있음(한쪽에 몰리지 않음)
	var t0: Dictionary = ch.grass_tiles[0]
	for t: Dictionary in ch.grass_tiles:
		if int(t["count"]) > int(t0["count"]):
			t0 = t
	var pos: PackedVector3Array = t0["pos"]
	var k := int(round(pos.size() * Grass.LEVEL_FRACTION[1]))
	var quads := [0, 0, 0, 0]
	var cen: Vector3 = t0["center"]
	for i in k:
		quads[(1 if pos[i].x > cen.x else 0) + (2 if pos[i].z > cen.z else 0)] += 1
	for q: int in quads:
		assert_gt(q, k * 0.12, "적게에서도 칸 네 귀퉁이에 고르게: %s" % [quads])
	assert_eq(Settings._sanitize("grass", 7), 3)
	assert_eq(Settings._sanitize("grass", -3), 0)


func test_grass_hidden_under_structures_and_back_after_removal() -> void:
	var cm := _cm()
	var bs := BuildingSystem.new()
	add_child(bs)
	cm.load_around_now(C, 1)
	var c := cm.gen.chunk_of(C)
	cm.build_grass_now(c)
	var ch: TerrainChunk = cm.chunks[c]
	var o := cm.gen.chunk_origin(c.x, c.y)
	var before := ch.grass_count()
	var h := cm.gen.height(C.x, C.z) + 0.1
	var pieces: Array = []
	for dx: float in [-1.5, 1.5]:
		for dz: float in [-1.5, 1.5]:
			pieces.append(bs.place("foundation", Transform3D(Basis(), Vector3(C.x + dx, h, C.z + dz)), 1.0))
	await physics_frames(2)
	cm._process_grass_dirty()
	var hidden := 0
	var inside := 0
	var wrong := 0
	for t: Dictionary in ch.grass_tiles:
		var pos: PackedVector3Array = t["pos"]
		var hid: PackedByteArray = t["hidden"]
		for i in pos.size():
			var w := o + pos[i]
			var in_base := absf(w.x - C.x) <= 3.0 + TerrainChunk.GRASS_COVER_MARGIN - 0.01 and absf(w.z - C.z) <= 3.0 + TerrainChunk.GRASS_COVER_MARGIN - 0.01
			var near_edge := absf(absf(w.x - C.x) - 3.0) < 0.4 or absf(absf(w.z - C.z) - 3.0) < 0.4
			inside += 1 if in_base else 0
			hidden += hid[i]
			if (hid[i] == 1) != in_base and not near_edge:
				wrong += 1
			if hid[i] == 1 and _can_read_instance_data():
				var xf := (t["mmi"] as MultiMeshInstance3D).multimesh.get_instance_transform(i)
				assert_almost(xf.basis.get_scale().length(), 0.0, 0.0001, "숨긴 덤불은 크기 0")
	print("    [정보] 6x6m 토대 밑 덤불 %d개 숨김(안쪽 %d개)" % [hidden, inside])
	assert_gt(inside, 10, "토대 자리에 풀이 있었음(시험 의미)")
	assert_eq(wrong, 0, "토대 안만 숨기고 밖은 그대로")
	assert_eq(ch.grass_count(), before, "숨기기는 덤불을 지우지 않음")
	# 토대가 이미 있는 곳에 풀을 새로 만들어도(멀어졌다 돌아옴) 숨김
	ch.clear_grass()
	cm.build_grass_now(c)
	var hidden_again := 0
	for t: Dictionary in ch.grass_tiles:
		for b: int in (t["hidden"] as PackedByteArray):
			hidden_again += b
	assert_eq(hidden_again, hidden, "다시 만든 풀도 토대 밑은 숨김")
	# 2층 높이 상자는 풀을 가리지 않음
	var slab := PieceShapes.box(Vector3(3, 0.2, 3), Vector3(C.x - o.x, h + 3.0, C.z - o.z))
	var high := [{"verts": slab["verts"], "n": slab["n"], "walkable": true}]
	ch.update_grass_cover(high)
	var hidden_high := 0
	for t: Dictionary in ch.grass_tiles:
		for b: int in (t["hidden"] as PackedByteArray):
			hidden_high += b
	assert_eq(hidden_high, 0, "땅에서 3m 위 바닥 밑 풀은 그대로")
	# 철거하면 다시 보임
	for p: StructurePiece in pieces:
		bs.destroy(p)
	await physics_frames(2)
	cm._process_grass_dirty()
	var left := 0
	for t: Dictionary in ch.grass_tiles:
		for b: int in (t["hidden"] as PackedByteArray):
			left += b
	assert_eq(left, 0, "철거 뒤 풀이 다시 보임")
	if not _can_read_instance_data():
		print("    [건너뜀] 헤드리스라 숨긴 덤불 크기 0 확인은 화면 있는 실행에서만")


func test_grass_place_time_per_chunk() -> void:
	var cm := _cm()
	var g := cm.gen
	var data := ChunkBuilder.build_chunk(g, 0, 0)
	var t0 := Time.get_ticks_usec()
	var n := 0
	for k in 3:
		var tiles := Grass.place(g, 0, 0, data["grass_src"])
		for t: Dictionary in tiles:
			n += int(t["count"])
	var ms := (Time.get_ticks_usec() - t0) / 3000.0
	print("    [성능] 풀 배치 청크 1개(GDScript, 작업 스레드에서 실행): %.1fms, 덤불 %d개" % [ms, n / 3])
	assert_lt(ms, 80.0, "청크당 풀 배치 시간")


## 바뀐 자리 둘레의 칸만 다시 봐도 전부 다시 본 것과 같다(v0.75). 짓기·문 여닫기·부수기를 섞어 매번 견준다.
func test_partial_grass_cover_matches_full() -> void:
	var cm := _cm()
	var bs := BuildingSystem.new()
	add_child(bs)
	cm.load_around_now(C, 1)
	var c := cm.gen.chunk_of(C)
	cm.build_grass_now(c)
	var ch: TerrainChunk = cm.chunks[c]
	var o := cm.gen.chunk_origin(c.x, c.y)
	var rng := RandomNumberGenerator.new()
	rng.seed = 75
	await physics_frames(2)
	cm._process_grass_dirty()
	var pieces: Array[StructurePiece] = []
	var seen_hidden := 0
	for step in 36:
		pieces.assign(bs.pieces.values())  # 받침을 잃고 무너진 것은 빼고
		if step % 6 == 5 and pieces.size() > 3:
			bs.destroy(pieces[rng.randi() % pieces.size()])
		elif step % 3 == 2:
			for p in pieces:
				if p.is_door():
					p.set_open(not p.is_open)
		else:
			var at := Vector3(o.x + rng.randf_range(-1.0, 65.0), 0.0, o.z + rng.randf_range(-1.0, 65.0))
			at.y = cm.gen.height(at.x, at.z) + 0.1
			bs.place(["foundation", "door", "wall", "door"][step % 4], Transform3D(Basis(Vector3.UP, rng.randf() * TAU), at), 1.0)
		await physics_frames(1)
		cm._process_grass_dirty()
		var part: Array = ch.grass_tiles.map(func(t: Dictionary) -> PackedByteArray: return t["hidden"])
		ch.update_grass_cover(cm.structure_solids_for(c))
		var wrong := 0
		for i in part.size():
			var whole: PackedByteArray = ch.grass_tiles[i]["hidden"]
			wrong += int(part[i] != whole)
			seen_hidden += whole.count(1)
		assert_eq(wrong, 0, "%d번째 변화 뒤 다른 칸" % step)
	assert_gt(seen_hidden, 100, "가려진 풀이 있었음(시험 의미)")
