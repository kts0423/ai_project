## 실제 아트 1단계: Poly Haven(CC0) 텍스처 표면(data/materials.json, SurfaceMaterials).
extends TestCase

var arena: Node3D
var ground: StaticBody3D
var player: Player
var bs: BuildingSystem


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	ground = arena.get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	player.global_position = Vector3(0, 0.3, 4)
	await physics_frames(20)


func _place(type: String, aim: Dictionary) -> StructurePiece:
	var ev := bs.placer.evaluate(type, aim, player.global_position, player.rotation.y, 0)
	if not ev["ok"]:
		_fail("%s 배치 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"])


func _tex_path(p: StructurePiece) -> String:
	var mi: MeshInstance3D = p._meshes[0]
	var m := mi.get_active_material(0) as SurfaceMat
	return m.albedo_texture.resource_path if m != null and m.albedo_texture != null else ""


func test_surface_data_valid_and_recorded() -> void:
	var errs := SurfaceMaterials.validate()
	assert_true(errs.is_empty(), ", ".join(errs))
	# 건물·건축 등급이 쓰는 표면은 모두 정의되어 있어야 함
	var bcfg: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://data/buildings.json"))
	var used := 0
	for t: String in bcfg["types"]:
		var texs: Dictionary = bcfg["types"][t].get("textures", {})
		assert_false(texs.is_empty(), "건물 %s에 텍스처 지정" % t)
		for part: String in texs:
			assert_true(SurfaceMaterials.has_surface(texs[part]), "%s.%s → %s 정의됨" % [t, part, texs[part]])
			used += 1
	assert_gt(used, 0)
	for tier: String in ["twig", "wood", "stone", "metal", "steel"]:
		assert_true(SurfaceMaterials.has_surface(StructureDB.tier_surface(tier)), "등급 %s 표면" % tier)
		assert_true(SurfaceMaterials.has_surface(StructureDB.tier_trim(tier)), "등급 %s 테두리" % tier)
	# 받은 텍스처 파일은 모두 에셋 장부에 출처와 함께 있어야 함
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	for f in DirAccess.get_files_at("res://assets/textures/polyhaven"):
		if f.ends_with(".import"):
			continue
		assert_true(ledger.contains(f), "장부에 기록: " + f)


func test_materials_shared_and_triplanar() -> void:
	var a := SurfaceMaterials.get_material("planks")
	var b := SurfaceMaterials.get_material("planks")
	assert_true(a != null and a == b, "같은 표면은 재질 하나를 공유")
	assert_true(a.shader == SurfaceMat.PLAIN, "부품을 돌려도 무늬가 같이 돔(물체 기준)")
	assert_almost(float(a.get_shader_parameter("tiles")), 1.0 / 1.8, 0.001, "실제 크기 1.8m 타일")
	assert_true(SurfaceMaterials.get_material("없는것") == null)
	var dark := SurfaceMaterials.get_material("planks", 0.4)
	assert_lt(dark.albedo_color.v, a.albedo_color.v, "부서지면 어둡게")
	var t := SurfaceMaterials.terrain_material()
	assert_true(t == SurfaceMaterials.terrain_material(), "지면 재질은 청크끼리 공유")
	for key: String in ["ground_color", "ground_shape"]:
		var tex: TextureLayered = t.get_shader_parameter(key)
		assert_true(tex != null and tex.get_layers() == 7, "사진 재질 일곱 장: %s" % key)


func test_structure_texture_follows_tier_and_damage() -> void:
	var f := _place("foundation", {"collider": ground, "position": Vector3(0, 0, 0), "normal": Vector3.UP})
	await physics_frames(2)
	var w := _place("wall", {"collider": f, "position": Vector3(0, 0.1, 1.3), "normal": Vector3.UP})
	assert_true(_tex_path(f).contains("weathered_brown_planks"), "나무 = 판자 텍스처")
	player.inventory.add_item("stone", 30)
	player.inventory.add_item("metal_plate", 4)
	assert_true(GameCommands.build.request_upgrade(player, w))
	assert_true(_tex_path(w).contains("rustic_stone_wall"), "돌 = 돌벽 텍스처")
	assert_true(GameCommands.build.request_upgrade(player, w))
	assert_true(_tex_path(w).contains("rusty_metal_sheet"), "철 = 철판 텍스처")
	var before := (w._meshes[0].get_active_material(0) as SurfaceMat).albedo_color.v
	w.apply_damage(w.max_hp() * 0.6)
	var after := (w._meshes[0].get_active_material(0) as SurfaceMat).albedo_color.v
	assert_lt(after, before, "부서지면 어두워짐")


func test_generated_buildings_use_textures() -> void:
	var bcfg: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://data/buildings.json"))
	var b := BuildingGen.build({"type": "house", "seed": 3, "yaw": 0.4, "origin": Vector3.ZERO}, bcfg["types"]["house"], "t")
	for part: String in b["mesh"]:
		assert_true(str(b["mesh"][part]["texture"]) != "", "부분 %s 텍스처" % part)
	var chunk := TerrainChunk.new()
	chunk._build_building(b, {})
	arena.add_child(chunk)
	var mi: MeshInstance3D = chunk.building.get_node("Mesh")
	var textured := 0
	for i in mi.mesh.get_surface_count():
		var m := mi.mesh.surface_get_material(i) as SurfaceMat
		if m != null and m.albedo_texture != null:
			textured += 1
	assert_eq(textured, mi.mesh.get_surface_count(), "건물 모든 면이 텍스처 재질")


## 색을 입힌 겉면은 같은 색끼리 공유하고, 화면 효과를 끄면 요철만 꺼진다.
func test_coated_surfaces_share_and_relief_switches() -> void:
	var a := SurfaceMaterials.coated("paint", Color.RED)
	assert_true(a == SurfaceMaterials.coated("paint", Color.RED), "같은 색은 하나")
	assert_true(a != SurfaceMaterials.coated("timber", Color.RED), "겉면이 다르면 다른 재질")
	for kind: String in SurfaceMaterials.COATS:
		assert_true(SurfaceMaterials.coated(kind, Color.WHITE).normal_texture != null, "%s 요철 그림" % kind)
	var wall := SurfaceMaterials.get_material("stone_wall")
	SurfaceMaterials.set_relief(true)
	assert_true(wall.normal_enabled and a.normal_enabled)
	SurfaceMaterials.set_relief(false)
	assert_false(wall.normal_enabled or a.normal_enabled, "끔")
	assert_true(wall.albedo_texture != null, "사진 무늬는 그대로")
	assert_false(SurfaceMaterials.coated("paint", Color("123456")).normal_enabled, "나중에 만든 재질도 설정을 따름")
	SurfaceMaterials.set_relief(true)


func test_worn_surface_keeps_its_values() -> void:
	var paint := load("res://assets/materials/paint.tres") as SurfaceMat
	assert_true(paint != null and paint.shader == SurfaceMat.TINTED, "모델 재질도 같은 겉면")
	assert_true(paint.get_shader_parameter("photo") is Texture2D and paint.get_shader_parameter("wear_map") == SurfaceMat.WEAR)
	assert_almost(paint.get_shader_parameter("stain"), 0.55, 0.001, "저장한 낡은 모습")
	var c := paint.copy()
	c.albedo_color = Color.RED
	c.set_wear({"stain": 0.1})
	assert_true(paint.albedo_color != Color.RED and is_equal_approx(paint.get_shader_parameter("stain"), 0.55), "복사본을 고쳐도 원본은 그대로")
	assert_eq(c.meters, paint.meters)
	assert_almost(c.get_shader_parameter("cracks"), SurfaceMat.PLAIN_WEAR["cracks"], 0.001, "적지 않은 값은 보통값")
	var held := paint.held()
	assert_true(held.is_held() and held.uses_vertex_color())
	var sign := ModelLibrary.palette_material("quaternius_town")
	assert_true(sign.shader == SurfaceMat.PALETTE and sign.copy().palette == sign.palette, "색 칸 소품")
