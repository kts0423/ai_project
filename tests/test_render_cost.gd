extends TestCase
## 그리기 부담을 줄이는 구조: 구역으로 나눈 먼 땅, 점을 나눠 쓰는 땅, 필요 없는 땅 그림자 빼기, 하늘빛을 가끔만 굽기, 품질별 그림자 겹 수.

var _saved: Dictionary


func before_each() -> void:
	_saved = Settings.values.duplicate()


func after_each() -> void:
	Settings.values = _saved
	Settings.apply()
	WorldTime.time_scale = 1.0


func _gen() -> TerrainGen:
	return TerrainGen.new(DataFiles.load_dict("res://data/world.json")["terrain"])


func test_far_land_sectors_cover_the_island_once() -> void:
	var gen := _gen()
	var isl := gen.island
	var meshes := Horizon._land_meshes(gen, {})
	assert_gt(meshes.size(), 8, "화면 밖 구역을 뺄 수 있게 여러 조각")
	var seen := {}
	var twice := 0
	for m in meshes:
		var a := m.surface_get_arrays(0)
		var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
		var idx: PackedInt32Array = a[Mesh.ARRAY_INDEX]
		for t in range(0, idx.size(), 6):  # 칸마다 삼각형 둘, 첫 점이 칸의 왼쪽 위
			var p := v[idx[t]]
			var k := Vector2i(roundi((p.x - isl.origin.x) / isl.cell), roundi((p.z - isl.origin.y) / isl.cell))
			twice += int(seen.has(k))
			seen[k] = true
			if t % 600 == 0:
				assert_almost(p.y, isl.land[k.y * isl.n + k.x], 0.01, "높이")
				var q := v[idx[t + 2]]
				assert_true(is_equal_approx(q.x - p.x, isl.cell) and is_equal_approx(q.z - p.z, isl.cell), "한 칸 크기")
	var want := 0
	var low := isl.sea - 5.0
	for j in isl.n - 1:
		for i in isl.n - 1:
			var k := j * isl.n + i
			want += int(maxf(maxf(isl.land[k], isl.land[k + 1]), maxf(isl.land[k + isl.n], isl.land[k + isl.n + 1])) >= low)
	assert_eq(twice, 0, "두 번 그리는 칸 없음")
	assert_eq(seen.size(), want, "빠진 칸 없음")


func test_shared_ground_is_the_same_surface() -> void:
	var gen := _gen()
	for c: Vector2i in [Vector2i(0, 0), Vector2i(6, -4)]:
		var d := ChunkBuilder.build_chunk(gen, c.x, c.y)
		var s: Dictionary = d["shared"]
		var idx := TerrainChunk._grid_index(s["n"])
		var verts: PackedVector3Array = d["verts"]
		assert_eq(idx.size(), verts.size())
		var same := true
		var steep := 0.0
		for i in idx.size():
			same = same and s["points"][idx[i]] == verts[i] and s["normals"][idx[i]] == d["normals"][i] and s["colors"][idx[i]] == d["colors"][i] and s["mix"][idx[i]] == d["mix"][i]
		for i in range(0, verts.size(), 3):
			var n := (verts[i + 1] - verts[i]).cross(verts[i + 2] - verts[i]).normalized()
			steep = maxf(steep, Vector2(n.x, n.z).length() / absf(n.y))
		assert_true(same, "충돌 면과 같은 점·색")
		assert_almost(float(d["steepest"]), steep, 0.01, "가장 가파른 기울기")


func test_ground_with_a_basement_keeps_its_shadow() -> void:
	var gen := _gen()
	var found := false
	for f: Dictionary in gen.atlas.facilities():
		if (f["under"] as Dictionary).is_empty():
			continue
		var hole: Rect2 = f["under"]["holes"][0]
		var c := gen.chunk_of_xz(FacilityGen.to_world(f, hole.get_center()))
		var d := ChunkBuilder.build_chunk(gen, c.x, c.y)
		assert_true((d["shared"] as Dictionary).is_empty(), "구멍 난 땅은 잘라 낸 삼각형 그대로")
		assert_true(is_inf(float(d["steepest"])), "지하로 햇빛이 새지 않게 늘 그림자를 던짐")
		found = true
		break
	assert_true(found, "지하가 있는 시설")


func test_flat_ground_casts_only_when_the_sun_is_low() -> void:
	var chunk := TerrainChunk.new()
	chunk._ground = MeshInstance3D.new()
	chunk.add_child(chunk._ground)
	chunk._steepest = 0.3
	chunk.set_ground_shadow(tan(deg_to_rad(60.0)) * 0.9)
	assert_eq(chunk._ground.cast_shadow, GeometryInstance3D.SHADOW_CASTING_SETTING_OFF, "한낮")
	chunk.set_ground_shadow(tan(deg_to_rad(10.0)) * 0.9)
	assert_eq(chunk._ground.cast_shadow, GeometryInstance3D.SHADOW_CASTING_SETTING_ON, "해 질 녘")
	chunk.free()


func test_sky_light_is_baked_only_after_the_sun_moves_far() -> void:
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(10.0)
	WorldTime.force_weather("clear")
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	var ec := world.get_node("EnvironmentController")
	var sun: DirectionalLight3D = world.get_node("Sun")
	ec.apply_now()
	assert_eq(sun.sky_mode, DirectionalLight3D.SKY_MODE_LIGHT_ONLY, "해가 움직여도 엔진이 하늘빛을 다시 굽지 않음")
	assert_false(ec.SKY_SHADER.code.contains("= LIGHT0_"), "하늘 셰이더가 엔진 조명을 읽지 않음")
	assert_false(ec.SKY_SHADER.code.contains("(TIME"), "하늘 셰이더가 TIME을 읽지 않음")
	var bakes := 0
	var last: Vector3 = ec.sky_mat.get_shader_parameter("bake_sun_dir")
	for i in 240:  # 게임 시간 두 시간을 30초씩
		WorldTime.set_hour(10.0 + i / 120.0)
		ec.apply_now()
		var now: Vector3 = ec.sky_mat.get_shader_parameter("bake_sun_dir")
		bakes += int(now != last)
		last = now
		assert_lt(rad_to_deg(sun.global_basis.z.angle_to(now)), ec.BAKE_SUN_STEP + 0.1, "구운 해가 진짜 해에서 멀어지지 않음")
	assert_gt(bakes, 2)
	assert_lt(bakes, 20, "240번 가운데 %d번만 구움" % bakes)
	Settings.set_value("quality", "medium")
	assert_eq(sun.directional_shadow_mode, DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS, "보통은 두 겹")
	Settings.set_value("quality", "high")
	assert_eq(sun.directional_shadow_mode, DirectionalLight3D.SHADOW_PARALLEL_4_SPLITS, "높음은 네 겹 그대로")
	world.queue_free()
	await get_tree().process_frame


func test_far_detailed_trees_cast_no_shadow() -> void:
	assert_gt(TerrainChunk.TREE_SHADOW_REACH, 26.0, "tree_wind.gdshaderinc SHADOW_LOD보다 멀리까지")
	assert_true(FileAccess.get_file_as_string("res://game/art/tree_wind.gdshaderinc").contains("SHADOW_LOD = 26.0"), "셰이더와 같은 거리")
	var chunk := TerrainChunk.new()
	chunk.position = Vector3(64, 0, 0)
	var tree := MultiMeshInstance3D.new()
	chunk.add_child(tree)
	chunk._detailed_trees.append(tree)
	chunk.set_tree_shadow(Vector3(20, 40, 30))
	assert_eq(tree.cast_shadow, GeometryInstance3D.SHADOW_CASTING_SETTING_OFF, "44m 밖")
	chunk.set_tree_shadow(Vector3(40, 0, 30))
	assert_eq(tree.cast_shadow, GeometryInstance3D.SHADOW_CASTING_SETTING_ON, "24m")
	chunk.set_tree_shadow(Vector3(100, 0, 30))
	assert_eq(tree.cast_shadow, GeometryInstance3D.SHADOW_CASTING_SETTING_ON, "안에 서 있음")
	chunk.free()
