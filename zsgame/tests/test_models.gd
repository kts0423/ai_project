## 실제 아트 2단계: CC0 모델(data/models.json, ModelLibrary)로 나무·바위·덤불(Quaternius Ultimate Nature)·고철·돌도끼(Kenney) 표시.
extends TestCase

var arena: Node3D
var player: Player


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	await physics_frames(5)


func test_model_data_valid_and_recorded() -> void:
	var errs := ModelLibrary.validate()
	assert_true(errs.is_empty(), ", ".join(errs))
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	assert_true(ledger.contains("assets/models/kenney_survival/"), "Kenney 모델이 장부에 기록됨")
	assert_true(FileAccess.file_exists("res://assets/models/kenney_survival/License.txt"), "원본 라이선스 파일 동봉")
	assert_true(ledger.contains("assets/models/quaternius_nature/"), "Quaternius 자연 모델이 장부에 기록됨")
	assert_true(FileAccess.file_exists("res://assets/models/quaternius_nature/License.txt"), "원본 라이선스 파일 동봉")
	assert_false(ledger.contains("assets/models/kenney_nature/"), "안 쓰는 Nature Kit은 장부에서 빠짐")


func test_resource_variants_fit_size_and_share_material() -> void:
	var trees := ModelLibrary.resource_variants("tree")
	assert_gt(trees.size(), 1, "나무 모양이 여러 가지")
	for v: Array in trees:
		var box := ModelLibrary.parts_aabb(v)
		assert_gt(box.size.y, 5.5, "나무 높이 %.1fm" % box.size.y)
		assert_almost(box.position.y, 0.0, 0.01, "밑동이 땅(원점)에 닿음")
		# 가지가 한쪽으로 뻗어도 줄기 밑동은 원점(충돌 원기둥 자리)
		var base := _low_vertex_center(v, 0.4)
		assert_lt(Vector2(base.x, base.z).length(), 0.3, "줄기 밑동이 원점에(%.2f, %.2f)" % [base.x, base.z])
		var mesh: Mesh = v[0]["mesh"]
		var tris := (mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX] as PackedVector3Array).size() / 3
		assert_lt(tris, 601, "숲에 수백 그루라 가져올 때 줄인 모양(삼각형 %d)" % tris)
		assert_gt(tris, 200, "너무 줄이지 않음(삼각형 %d)" % tris)
		assert_true(_is_flat_shaded(mesh), "줄여도 각진 음영(면마다 법선)")
	var rocks := ModelLibrary.resource_variants("rock")
	for v: Array in rocks:
		var box := ModelLibrary.parts_aabb(v)
		assert_gt(box.size.y, 0.8)
		assert_lt(box.size.y, 1.4)
	# 같은 팩은 재질 하나를 공유(재질 수·그리기 상태 변경 절약)
	var m1: Material = trees[0][0]["material"]
	var m2: Material = rocks[0][0]["material"]
	assert_true(m1 != null and m1 == m2, "정점 색 재질 공유")
	assert_true(ResourceNode.visual_variants("tree") == trees, "자원이 모델 모양을 씀")
	# 고철 더미는 여러 조각을 모은 모양
	assert_gt(ModelLibrary.resource_variants("scrap")[0].size(), 1)


func test_variant_choice_is_stable() -> void:
	var n := ModelLibrary.resource_variants("tree").size()
	var seen := {}
	for i in 40:
		var id := "c_1_2_%d" % i
		var a := ModelLibrary.variant_index(id, n)
		assert_eq(a, ModelLibrary.variant_index(id, n), "같은 id는 같은 모양")
		seen[a] = true
	assert_eq(seen.size(), n, "여러 모양이 고루 나옴")


func test_chunk_draws_models_and_hides_harvested() -> void:
	var cfg: Dictionary = DataFiles.load_dict("res://data/world.json")["terrain"]
	var gen := TerrainGen.new(cfg)
	var data := {}
	for cx in range(-3, 4):
		for cz in range(-3, 4):
			var d := gen.build_chunk(cx, cz)
			var trees := 0
			for o: Dictionary in d["objects"]:
				trees += 1 if o["kind"] == "tree" else 0
			if trees >= 6:
				data = d
				break
		if not data.is_empty():
			break
	assert_false(data.is_empty(), "나무가 있는 청크")
	var nav := NavigationMesh.new()
	nav.agent_radius = 0.5
	var chunk := TerrainChunk.new()
	chunk.set_meta("chunk_size", gen.chunk_size)
	chunk.setup(data, gen, {}, nav)
	arena.add_child(chunk)
	await physics_frames(2)
	var tree: ResourceNode = null
	for r: ResourceNode in chunk.resources:
		if r.kind == "tree":
			tree = r
			break
	# 이 나무를 그리는 MultiMesh 칸 찾기
	var vi: int = chunk._variant_of[tree.node_id]
	var idx: int = chunk._index_in_kind[tree.node_id]
	var entries: Array = chunk._multimeshes["tree"].filter(func(e: Dictionary) -> bool: return e["variant"] == vi)
	assert_gt(entries.size(), 0)
	var mm: MultiMesh = entries[0]["mmi"].multimesh
	assert_true(mm.mesh == ResourceNode.visual_variants("tree")[vi][0]["mesh"], "모델 메시로 그림")
	assert_true(entries[0]["mmi"].material_override == ModelLibrary.vertex_color_material(), "정점 색 재질 입힘")
	assert_gt(mm.instance_count, idx, "칸 번호가 이 모양 묶음 안")
	# (헤드리스 렌더링 서버는 MultiMesh 변환을 저장하지 않아 그리는 변환 계산을 직접 확인)
	var xf := chunk.part_transform(tree, entries[0])
	assert_gt(xf.basis.get_scale().y, 3.0, "보이는 상태, 모델 배율 적용")
	assert_lt(xf.origin.distance_to(tree.global_position - chunk.global_position), 0.15, "자원 위치에 그림(모델 가운데 맞춤 오차만)")
	# 충돌 크기도 같은 배율
	var shape := (tree.get_child(0) as CollisionShape3D).shape as CylinderShape3D
	assert_almost(shape.radius, 0.4 * tree.size_scale, 0.001, "충돌 반지름이 크기 배율을 따름")
	tree.take_yield(tree.remaining)
	assert_lt(chunk.part_transform(tree, entries[0]).basis.get_scale().y, 0.001, "다 베면 숨김")
	TerrainChunk.wait_all_bakes()


func test_held_axe_model_and_fallback_bar() -> void:
	player.set_equipped("stone_axe")
	var held := player.weapon_view.get_children().filter(func(c: Node) -> bool: return c.name.begins_with("Held"))
	assert_gt(held.size(), 0, "돌도끼는 모델로 표시")
	assert_true(player.weapon_view.mesh == null, "기본 막대는 숨김")
	var box := ModelLibrary.parts_aabb(ModelLibrary.held_parts("stone_axe"))
	assert_gt(box.size.z, 0.4, "앞으로 뻗은 길이 %.2f" % box.size.z)
	assert_lt(box.size.z, 0.8)
	# 모델 파일이 없는 쇠파이프·나무 몽둥이는 설정의 원기둥(색 막대 대신)
	for id in ["pipe", "wood_club"]:
		player.set_equipped(id)
		var prim := player.weapon_view.get_children().filter(func(c: Node) -> bool: return c.name.begins_with("Held"))
		assert_eq(prim.size(), 1, "%s 원기둥 하나" % id)
		assert_true(prim[0].mesh is CylinderMesh, "%s 원기둥" % id)
		assert_lt((prim[0].mesh as CylinderMesh).radial_segments, 13, "원기둥 분할 수를 직접 줄임")
		assert_true(player.weapon_view.mesh == null, "기본 막대는 숨김")
	# 손 모델 설정이 없는 물건은 예전처럼 색칠한 막대
	player.set_equipped("scrap_metal")
	assert_eq(player.weapon_view.get_children().filter(func(c: Node) -> bool: return c.name.begins_with("Held")).size(), 0, "모델 조각 정리")
	assert_true(player.weapon_view.mesh != null, "모델 없는 물건은 막대로")
	player.set_equipped("")
	assert_false(player.weapon_view.visible)


func test_bush_uses_recolored_nature_model() -> void:
	var bushes := ModelLibrary.resource_variants("bush")
	assert_gt(bushes.size(), 1, "덤불 모양 여러 가지")
	assert_true(bushes[0][0]["mesh"] == ModelLibrary.file_parts("quaternius_nature/BushBerries_1.fbx")[0]["mesh"], "모델 파일의 메시를 복사하지 않고 공유")
	var recolor := ModelLibrary.recolor_map("quaternius_nature")
	for v: Array in bushes:
		for p: Dictionary in v:
			var m: Mesh = p["mesh"]
			assert_eq(m.get_surface_count(), 1, "잎·줄기를 한 면으로 합침(그리기 호출 1번)")
			assert_true(p["material"] == ModelLibrary.vertex_color_material(), "공유 정점 색 재질")
	# 가져올 때 구운 색이 지금 설정과 같아야 한다(설정만 바꾸고 다시 가져오지 않으면 실패)
	var cols: PackedColorArray = (bushes[0][0]["mesh"] as Mesh).surface_get_arrays(0)[Mesh.ARRAY_COLOR]
	var want := {}
	for k: String in recolor:
		want[Color.html(str(recolor[k])).to_html()] = true
	var seen := {}
	for c in cols:
		seen[c.to_html()] = true
	assert_true(seen.has(Color.html(str(recolor["Green"])).to_html()), "잎을 게임 색감(어두운 녹색)으로 다시 칠함")
	assert_true(seen.has(Color.html(str(recolor["Berry"])).to_html()), "열매가 보임(딸 수 있는 덤불)")
	for h: String in seen:
		assert_true(want.has(h), "구운 색 %s가 recolor 설정에 있음(설정을 바꿨으면 glb 다시 가져오기)" % h)
	var box := ModelLibrary.parts_aabb(bushes[0])
	assert_gt(box.size.x, 1.0, "덤불 폭 %.2fm" % box.size.x)
	assert_lt(box.size.y, 1.2, "덤불 높이 %.2fm" % box.size.y)
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	assert_true(ledger.contains("assets/models/quaternius_nature/"), "Ultimate Nature Pack이 장부에 기록됨")


func test_loot_containers_use_fitted_models_and_darken_when_empty() -> void:
	for kind: String in ["cabinet", "fridge", "wardrobe", "medcabinet", "toolbox", "crate"]:
		var size: Vector3 = LootDB.container_def(kind)["size"]
		var parts := ModelLibrary.container_parts(kind, size)
		assert_false(parts.is_empty(), "%s 모델 있음" % kind)
		var box := ModelLibrary.parts_aabb(parts)
		assert_true(box.size.is_equal_approx(size), "%s 크기를 상자에 맞춤 %s / %s" % [kind, box.size, size])
		assert_almost(box.position.y, 0.0, 0.001, "%s 바닥에 놓임" % kind)
	var a := LootContainer.new()
	a.kind = "cabinet"
	a.node_id = "t_a"
	arena.add_child(a)
	var b := LootContainer.new()
	b.kind = "cabinet"
	b.node_id = "t_b"
	b.position = Vector3(3, 0, 0)
	arena.add_child(b)
	assert_eq(a._model_meshes.size(), ModelLibrary.container_parts("cabinet", a.size).size())
	assert_true(a._model_meshes[0].mesh == b._model_meshes[0].mesh, "같은 종류는 메시·재질 공유")
	var full_mat := a._model_meshes[0].material_override as StandardMaterial3D
	a.searched = true
	a.set_items([])
	assert_true(a.is_empty_looted())
	var empty_mat := a._model_meshes[0].material_override as StandardMaterial3D
	assert_lt(empty_mat.albedo_color.get_luminance(), full_mat.albedo_color.get_luminance() - 0.05, "다 뒤진 상자는 어둡게")
	assert_true(b._model_meshes[0].material_override == full_mat, "다른 상자는 그대로")
	assert_true(a._model_meshes[0].mesh == b._model_meshes[0].mesh, "어둡게 해도 메시는 공유")
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	assert_true(ledger.contains("assets/models/kenney_furniture/"), "Furniture Kit이 장부에 기록됨")
	assert_true(FileAccess.file_exists("res://assets/models/kenney_furniture/License.txt"))


## 조각들에서 높이 h 아래 정점들의 평균 위치(줄기 밑동 위치 확인용).
func _low_vertex_center(parts: Array, h: float) -> Vector3:
	var sum := Vector3.ZERO
	var n := 0
	for p: Dictionary in parts:
		var xf: Transform3D = p["xform"]
		for v in ((p["mesh"] as Mesh).surface_get_arrays(0)[Mesh.ARRAY_VERTEX] as PackedVector3Array):
			var w := xf * v
			if w.y < h:
				sum += w
				n += 1
	return sum / maxi(n, 1)


## 정점 법선이 그 삼각형의 면 법선과 같은지(인덱스 없는 메시).
func _is_flat_shaded(mesh: Mesh) -> bool:
	var a := mesh.surface_get_arrays(0)
	var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
	var nn: PackedVector3Array = a[Mesh.ARRAY_NORMAL]
	if v.size() % 3 != 0 or nn.size() != v.size():
		return false
	for t in range(0, v.size(), 3):
		var fn := (v[t + 2] - v[t]).cross(v[t + 1] - v[t]).normalized()
		for k in 3:
			if nn[t + k].dot(fn) < 0.99:
				return false
	return true
