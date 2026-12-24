## 기지 꾸미기(v0.67): 페인트 붓, 겉면과 색, 페인트 통, 저장.
extends TestCase

var arena: Node3D
var player: Player
var bs: BuildingSystem
var bm: BuildMode


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	bm = player.build
	bs = BuildingSystem.new()
	arena.add_child(bs)
	arena.add_child(FactorySystem.new())
	player.global_position = Vector3(0, 0.05, 6)
	await physics_frames(3)


func _wall(x: float, tier := "wood", type := "wall") -> StructurePiece:
	return bs.place(type, Transform3D(Basis(), Vector3(x, 0, 2)), 1.0, tier, 0, true)


func _main(p: StructurePiece) -> StandardMaterial3D:
	return p._meshes[0].get_surface_override_material(0)


func test_data_is_valid() -> void:
	assert_eq(", ".join(DecorDB.validate()), "")
	assert_gt(DecorDB.start_colors().size(), 3)
	assert_gt(DecorDB.color_ids().size(), DecorDB.start_colors().size(), "탐험으로 배울 색이 남아 있음")
	for t: String in ["wood", "stone", "metal", "steel"]:
		assert_gt(DecorDB.finishes_for(t).size(), 1, "등급마다 고를 겉면 " + t)
	assert_eq(TechDB.unlocked_by("recipes", "paint_brush"), "furnishing")


## 칠한 뒤의 평균 색 = 고른 색: 그림 평균이 실제 그림과 맞는지까지 본다.
func test_painted_average_is_the_chosen_color() -> void:
	for tier: String in ["wood", "stone", "metal", "steel"]:
		for f: String in [""] + DecorDB.finishes_for(tier):
			var file := DecorDB.paint_file(DecorDB.surface_of(f, tier))
			var img: Image = (load(file) as Texture2D).get_image().duplicate()
			if img.is_compressed():
				img.decompress()
			img.convert(Image.FORMAT_RGBF)
			var sum := Vector3.ZERO
			var n := 0
			for y in range(0, img.get_height(), 16):
				for x in range(0, img.get_width(), 16):
					var c := img.get_pixel(x, y).srgb_to_linear()
					sum += Vector3(c.r, c.g, c.b)
					n += 1
			var tint := DecorDB.paint_tint("teal", file).srgb_to_linear()
			var got := Color(sum.x / n * tint.r, sum.y / n * tint.g, sum.z / n * tint.b).linear_to_srgb()
			var want := DecorDB.color("teal")
			assert_lt(maxf(absf(got.r - want.r), maxf(absf(got.g - want.g), absf(got.b - want.b))), 0.05, "%s %s: %s ≠ %s" % [tier, f, got, want])


func test_paint_and_finish_change_only_the_face() -> void:
	var w := _wall(0)
	var plain := _main(w)
	var trim := w._meshes[0].get_surface_override_material(1)
	assert_eq(GameCommands.build.request_paint(player, w, "white"), 1)
	assert_eq(w.color, "white")
	assert_false(_main(w) == plain)
	assert_true(w._meshes[0].get_surface_override_material(1) == trim, "테두리는 등급 그대로")
	assert_eq(GameCommands.build.request_paint(player, w, "white"), 0, "같은 색이면 바뀐 것 없음")
	assert_eq(GameCommands.build.request_paint(player, w, null, "plaster"), 1)
	assert_eq(w.color, "white", "겉면만 바꾸면 색은 그대로")
	var w2 := _wall(3)
	w2.set_decor("plaster", "white")
	assert_true(_main(w) == _main(w2), "같은 꾸밈은 재질 하나를 함께 씀(그리기 부담)")
	assert_true(w._meshes[0].mesh == w2._meshes[0].mesh)
	assert_eq(GameCommands.build.request_paint(player, w, null, "corrugated"), 0, "나무에는 골판이 없음")
	assert_eq(GameCommands.build.request_paint(player, w, "", ""), 1)
	assert_true(_main(w) == plain, "벗기면 처음 재질로")


func test_finish_drops_when_upgraded_tier_lacks_it() -> void:
	var w := _wall(0)
	w.set_decor("fine_boards", "white")
	w.set_tier("stone")
	assert_eq(w.finish, "", "돌에는 고운 널이 없음")
	assert_eq(w.color, "white", "색은 남음")
	w.set_decor("plaster", "white")
	w.set_tier("steel")
	assert_eq(w.finish, "plaster")


func test_wooden_door_can_be_painted() -> void:
	assert_eq(GameCommands.build.request_paint(player, _wall(0, "wood", "door"), "white"), 1)


func test_cannot_paint_twig_or_generator() -> void:
	assert_eq(GameCommands.build.request_paint(player, _wall(0, "twig"), "white"), 0)
	var gen := bs.place("generator", Transform3D(Basis(), Vector3(0, 0, 3)), 1.0, "", 0, true)
	assert_eq(GameCommands.build.request_paint(player, gen, "white"), 0)


func test_area_paints_connected_same_kind() -> void:
	var walls: Array = [_wall(0), _wall(3), _wall(6)]
	var far := _wall(15)
	var floor_piece := _wall(0, "wood", "floor")
	assert_eq(GameCommands.build.request_paint(player, walls[0], "white", null, true), 3)
	assert_eq(far.color, "", "떨어진 벽은 그대로")
	assert_eq(floor_piece.color, "", "다른 종류는 그대로")


func test_furniture_paint_shares_baked_mesh() -> void:
	for type: String in ["storage", "storage_big", "shelf", "stove", "chair", "table", "rug", "sofa", "planter", "bed"]:
		var a := bs.place(type, Transform3D(Basis(), Vector3(-2, 0, 3)), 1.0, "", 0, true)
		var b := bs.place(type, Transform3D(Basis(), Vector3(2, 0, 3)), 1.0, "", 0, true)
		var look := a.get_node_or_null("HomeLook") as MeshInstance3D
		var before: Variant = look.mesh if look != null else a._paint_part.material_override
		assert_eq(GameCommands.build.request_paint(player, a, "olive"), 1, type)
		b.set_decor("", "olive")
		var after: Variant = look.mesh if look != null else a._paint_part.material_override
		assert_false(after == before, "색이 바뀜 " + type)
		assert_true(after == ((b.get_node("HomeLook") as MeshInstance3D).mesh if look != null else b._paint_part.material_override), "같은 색은 함께 씀 " + type)
		GameCommands.build.request_paint(player, a, "")
		assert_true((look.mesh if look != null else a._paint_part.material_override) == before, "벗기면 처음 모습 " + type)
		bs.destroy(a)
		bs.destroy(b)


func test_save_keeps_decor_and_old_save_loads() -> void:
	var w := _wall(0, "stone")
	var chair := bs.place("chair", Transform3D(Basis(), Vector3(0, 0, 4)), 1.0, "", 0, true)
	var plain_state := w.save_state()
	assert_false(plain_state.has("color") or plain_state.has("finish"), "안 꾸민 부품의 저장은 예전 그대로")
	w.set_decor("tiles", "white")
	chair.set_decor("", "brown")
	var ids := [w.piece_id, chair.piece_id]
	var state: Dictionary = JSON.parse_string(JSON.stringify(bs.save_state()))
	bs.load_state(state)
	assert_eq([bs.get_piece(ids[0]).finish, bs.get_piece(ids[0]).color, bs.get_piece(ids[1]).color], ["tiles", "white", "brown"])
	await physics_frames(1)
	assert_true((bs.get_piece(ids[1]).get_node("HomeLook") as MeshInstance3D).mesh == HomeLook._baked["chair|brown"])
	for e: Dictionary in state["pieces"]:
		e.erase("color")
		e["finish"] = "없는 것"
	bs.load_state(state)
	assert_eq([bs.get_piece(ids[0]).finish, bs.get_piece(ids[0]).color], ["", ""])


func test_paint_can_teaches_a_new_color() -> void:
	player.tech.start_new()
	var w := _wall(0)
	assert_eq(GameCommands.build.request_paint(player, w, "red"), 0, "모르는 색")
	var unknown := player.tech.unknown_paints().size()
	assert_eq(unknown, DecorDB.color_ids().size() - DecorDB.start_colors().size())
	player.inventory.add_item("paint_can", 5)
	player.inventory.add_item("paint_can", 5)
	for i in unknown:
		assert_eq(GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("paint_can")), "paint")
	assert_eq(player.tech.unknown_paints().size(), 0, "통마다 새 색")
	assert_eq(GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("paint_can")), "", "다 알면 쓰지 않음")
	assert_eq(player.inventory.count_item("paint_can"), 10 - unknown)
	assert_eq(GameCommands.build.request_paint(player, w, "red"), 1)
	var t := TechState.new()
	t.from_dict(JSON.parse_string(JSON.stringify(player.tech.to_dict())))
	assert_true(t.knows_paint("red"))
	var old := player.tech.to_dict()
	old.erase("paints")
	t.from_dict(old)
	assert_true(t.knows_paint("white") and not t.knows_paint("red"), "예전 저장은 처음 색만")


func test_brush_tool_flow() -> void:
	var w := _wall(0)
	player.global_position = Vector3(0, 0.05, 5)
	player.rotation.y = 0.0
	player.inventory.add_item("paint_brush", 1)
	assert_eq(GameCommands.items.request_equip(player, "paint_brush"), "equipped")
	assert_eq(bm.mode, BuildMode.Mode.BRUSH)
	await physics_frames(3)
	assert_true(bm.target_piece == w)
	bm.open_menu()
	assert_eq(bm.menu.items.size(), DecorDB.color_ids().size() + 1)
	bm.menu.point_at(bm.menu.find("color:sand"))
	assert_true(bm.menu.choose())
	assert_eq(bm.brush_color, "sand")
	assert_true(bm.brush_hit())
	assert_eq(w.color, "sand")
	bm.brush_finishes = true
	bm.open_menu()
	assert_eq(bm.menu.items.size(), DecorDB.finishes_for("wood").size() + 1)
	bm.menu.point_at(bm.menu.find("finish:plaster"))
	assert_true(bm.menu.choose())
	assert_eq([w.finish, w.color], ["plaster", "sand"])
	assert_true("\n".join(bm.status_lines()).contains("모래색"))
	assert_true("\n".join(bm.status_lines()).contains("회벽"))
