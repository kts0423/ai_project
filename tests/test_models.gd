## 실제 아트 2단계: CC0 모델(data/models.json, ModelLibrary)로 나무·덤불(TreeMesh)·바위·광맥(OreMesh)·고철·손 물건 표시.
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
	for dir: String in ["textures/nature", "models/nature", "textures/hands", "textures/held", "models/held", "textures/props", "models/props"]:
		for f in DirAccess.get_files_at("res://assets/" + dir):
			if not f.ends_with(".import"):
				assert_true(ledger.contains(f), "%s/%s가 장부에 기록됨" % [dir, f])
	assert_false(ledger.contains("assets/models/kenney"), "안 쓰는 모델 팩은 장부에서 빠짐")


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
		var tris := 0
		for part: Dictionary in v:
			tris += _tri_count(part["mesh"])
		assert_lt(tris, 1500, "숲에 수백 그루라 삼각형을 아낌(%d)" % tris)
		assert_gt(tris, 200, "너무 성기지 않음(%d)" % tris)
		assert_eq(v.size(), 2, "줄기와 잎 두 조각")
		assert_true(v[1]["material"] == TreeMesh.leaf_material(), "잎 재질은 모든 나무가 공유")
	var rocks := ModelLibrary.resource_variants("rock")
	for v: Array in rocks:
		var box := ModelLibrary.parts_aabb(v)
		assert_gt(box.size.y, 0.8)
		assert_lt(box.size.y, 1.4)
		assert_lt(_tri_count(v[0]["mesh"]), 901, "스캔한 바위를 줄여서 씀")
		var center := _low_vertex_center(v, 0.3)
		assert_lt(Vector2(center.x, center.z).length(), 0.5, "바위가 원점 둘레에 놓임")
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
			var d := ChunkBuilder.build_chunk(gen, cx, cz)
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
	assert_true(entries[0]["mmi"].material_override == ResourceNode.visual_variants("tree")[vi][0]["material"], "나무 재질 입힘")
	assert_gt(mm.instance_count, idx, "칸 번호가 이 모양 묶음 안")
	# (헤드리스 렌더링 서버는 MultiMesh 변환을 저장하지 않아 그리는 변환 계산을 직접 확인)
	var xf := chunk.part_transform(tree, entries[0])
	assert_almost(xf.basis.get_scale().y, tree.size_scale, 0.01, "보이는 상태, 크기 배율 적용")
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
	# 쇠파이프·나무 몽둥이도 사진 재질 모델
	for id in ["pipe", "wood_club"]:
		player.set_equipped(id)
		var shown := player.weapon_view.get_children().filter(func(c: Node) -> bool: return c.name.begins_with("Held"))
		assert_eq(shown.size(), 1, "%s 메시 하나" % id)
		assert_true((shown[0].mesh as Mesh).surface_get_material(0).albedo_texture != null, "%s 사진 재질" % id)
		assert_true(player.weapon_view.mesh == null, "기본 막대는 숨김")
	# 손 모델 설정이 없는 물건은 예전처럼 색칠한 막대
	player.set_equipped("scrap_metal")
	assert_eq(player.weapon_view.get_children().filter(func(c: Node) -> bool: return c.name.begins_with("Held")).size(), 0, "모델 조각 정리")
	assert_true(player.weapon_view.mesh != null, "모델 없는 물건은 막대로")
	player.set_equipped("")
	assert_false(player.weapon_view.visible)


func test_bush_is_leafy_and_low() -> void:
	var bushes := ModelLibrary.resource_variants("bush")
	assert_gt(bushes.size(), 1, "덤불 모양 여러 가지")
	for v: Array in bushes:
		var box := ModelLibrary.parts_aabb(v)
		assert_gt(box.size.x, 0.9, "덤불 폭 %.2fm" % box.size.x)
		assert_lt(box.size.y, 1.6, "덤불 높이 %.2fm" % box.size.y)
		assert_true(v.any(func(p: Dictionary) -> bool: return p["material"] == TreeMesh.leaf_material()), "잎·열매 카드가 있음")
	assert_true(ModelLibrary.resource_far("bush", 0) == null, "덤불은 먼 그림이 없음")


## 멀리서는 나무 대신 그림 카드 두 장. 청크마다 모양별로 하나씩 있고, 다 벤 나무는 같이 숨는다.
func test_far_tree_cards_match_real_trees() -> void:
	var trees := ModelLibrary.resource_variants("tree")
	assert_lt(trees.size(), TreeMesh.FAR_GRID.x * TreeMesh.FAR_GRID.y + 1, "그림 칸 수 안")
	for vi in trees.size():
		var far := ModelLibrary.resource_far("tree", vi)
		assert_lt(_tri_count(far), 5, "그림 카드 두 장")
		var box := ModelLibrary.parts_aabb(trees[vi])
		var side := TreeMesh.far_side(trees[vi])
		assert_almost(far.get_aabb().size.y, side, 0.01)
		assert_gt(side + 0.001, box.end.y, "그림이 나무 전체를 담음")
		assert_lt(side, maxf(box.size.y, maxf(box.size.x, box.size.z)) * 1.3, "빈자리가 너무 크지 않음")


## 껍질과 바위는 한쪽 면만 그리므로 앞면이 바깥을 봐야 한다(뒤집히면 줄기 안쪽이 보임).
func test_bark_and_rock_faces_point_outward() -> void:
	for v: Array in ModelLibrary.resource_variants("tree") + ModelLibrary.resource_variants("rock"):
		var a := (v[0]["mesh"] as Mesh).surface_get_arrays(0)
		var pv: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
		var pn: PackedVector3Array = a[Mesh.ARRAY_NORMAL]
		var ix: PackedInt32Array = PackedInt32Array(range(pv.size())) if a[Mesh.ARRAY_INDEX] == null else a[Mesh.ARRAY_INDEX]
		var wrong := 0
		for t in range(0, ix.size(), 3):
			var face := (pv[ix[t + 2]] - pv[ix[t]]).cross(pv[ix[t + 1]] - pv[ix[t]])
			wrong += 1 if face.dot(pn[ix[t]] + pn[ix[t + 1]] + pn[ix[t + 2]]) < 0.0 else 0
		assert_lt(wrong, ix.size() / 3 / 20 + 1, "뒤집힌 면 %d개" % wrong)


## 밑동을 자를 때 낮은 가지의 잎은 통째로 위쪽에 붙고, 자른 면은 줄기 굵기만 하다.
func test_tree_cut_keeps_leaves_off_the_stump() -> void:
	for vi in ModelLibrary.resource_variants("tree").size():
		var cut := ResourceNode.cut_meshes("tree", vi)
		var box: AABB = (cut["bottom"] as Mesh).get_aabb()
		assert_lt(maxf(box.size.x, box.size.z), 1.2, "그루터기 폭 %.2f" % box.size.x)
		var top: ArrayMesh = cut["top"]
		var cap := top.get_surface_count() - 1
		var flat := AABB()
		for p in (top.surface_get_arrays(cap)[Mesh.ARRAY_VERTEX] as PackedVector3Array):
			flat = flat.expand(p)
		assert_lt(maxf(flat.size.x, flat.size.z), 1.0, "자른 면 폭 %.2f" % flat.size.x)


func test_ore_nodes_show_their_ore() -> void:
	for kind: String in OreMesh.LOOK:
		var list := ResourceNode.visual_variants(kind)
		assert_eq(list.size(), 3, "%s 모양 세 가지" % kind)
		for v: Array in list:
			var mesh: Mesh = v[0]["mesh"]
			assert_eq(mesh.get_surface_count(), 2, "바위와 박힌 광석")
			var rock: ShaderMaterial = mesh.surface_get_material(0)
			assert_gt(float(rock.get_shader_parameter("ore_amount")), 0.1, "겉면에 광석이 드러남")
			var ore: PackedVector3Array = mesh.surface_get_arrays(1)[Mesh.ARRAY_VERTEX]
			assert_gt(ore.size(), 300, "%s 광석 덩이가 여럿" % kind)
			var box := mesh.get_aabb()
			assert_gt(box.end.y, 1.0, "광맥 높이 %.2f" % box.end.y)
			assert_lt(box.end.y, 1.6)
	var plain: ShaderMaterial = ResourceNode.visual_variants("rock")[0][0]["material"]
	assert_true(plain.get_shader_parameter("ore_amount") == null, "보통 바위에는 광석이 없음")


## 섬 전체 배경 나무: 바다·눈산 비탈에는 없고, 나무 모양 번호가 맞다.
func test_horizon_trees_stand_on_land() -> void:
	var cfg: Dictionary = DataFiles.load_dict("res://data/world.json")["terrain"]
	var gen := TerrainGen.new(cfg)
	var trees := {}
	Horizon._land_meshes(gen, trees)
	var kinds := 0
	for k: String in TreeMesh.FAR_KINDS:
		kinds += ModelLibrary.resource_variants(k).size()
	var total := 0
	for key: Vector2i in trees:
		var buf: PackedFloat32Array = trees[key]
		assert_eq(buf.size() % 16, 0)
		total += buf.size() / 16
		for i in range(0, buf.size(), 16 * 40):
			assert_gt(buf[i + 7], gen.island.sea, "물 위에 서지 않음")
			assert_true(buf[i + 12] >= 0.0 and buf[i + 12] < kinds, "모양 번호")
			assert_lt(absf(buf[i + 3]), Horizon.TREE_SECTOR * 0.5 + 16.0, "구역 안 자리")
	assert_gt(total, 5000, "섬에 숲이 보임(%d그루)" % total)
	assert_lt(total, 60000, "너무 많지 않음(%d그루)" % total)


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
	assert_true(a._model_meshes[0].material_override == null, "처음에는 메시에 든 재질 그대로")
	var full_mat := a._model_meshes[0].mesh.surface_get_material(0) as StandardMaterial3D
	a.searched = true
	a.set_items([])
	assert_true(a.is_empty_looted())
	var empty_mat := a._model_meshes[0].material_override as StandardMaterial3D
	assert_lt(empty_mat.albedo_color.get_luminance(), full_mat.albedo_color.get_luminance() - 0.05, "다 뒤진 상자는 어둡게")
	assert_true(b._model_meshes[0].material_override == null, "다른 상자는 그대로")
	assert_true(a._model_meshes[0].mesh == b._model_meshes[0].mesh, "어둡게 해도 메시는 공유")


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
func _tri_count(mesh: Mesh) -> int:
	var n := 0
	for si in mesh.get_surface_count():
		var a := mesh.surface_get_arrays(si)
		var ix: Variant = a[Mesh.ARRAY_INDEX]
		n += ((ix as PackedInt32Array).size() if ix != null else (a[Mesh.ARRAY_VERTEX] as PackedVector3Array).size()) / 3
	return n


## 직접 만든 메시(스캔 소품·손 물건)는 재질과 거리별 단계가 들어 있고 삼각형 한도를 지킨다.
func test_built_meshes_have_materials_and_limits() -> void:
	for dir: String in ["props", "held"]:
		for f in ResourceLoader.list_directory("res://assets/models/%s" % dir):
			if not f.ends_with(".res"):
				continue
			var m := load("res://assets/models/%s/%s" % [dir, f]) as Mesh
			var tris := 0
			for i in m.get_surface_count():
				var mat := m.surface_get_material(i) as StandardMaterial3D
				assert_true(mat != null and mat.albedo_texture != null and mat.normal_enabled, "%s/%s 면 %d 사진 재질" % [dir, f, i])
				tris += m.surface_get_array_index_len(i) / 3
			assert_lt(tris, 5300 if dir == "props" else 9500, "%s/%s 삼각형 %d" % [dir, f, tris])
	var chest := load("res://assets/models/props/tool_chest.res") as Mesh
	assert_lt(chest.get_aabb().size.y, 0.45, "공구함 뚜껑은 닫혀 있음")
	assert_lt(chest.get_aabb().position.y, 0.001, "바닥이 원점")
