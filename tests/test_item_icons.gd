extends TestCase
## 아이템 아이콘(v0.14): 모든 아이템에 그림이 있고, 인벤토리 격자·제작 창·기계 창에 아이콘이 보이는지.

var arena: Node3D
var player: Player
var ground: StaticBody3D
var bs: BuildingSystem
var fs: FactorySystem


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	ground = arena.get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	player.global_position = Vector3(0, 0.05, 12)
	await physics_frames(10)


func after_each() -> void:
	EventBus.ui_blocking_changed.emit(false)


func _opaque_share(img: Image) -> float:
	var n := 0
	for y in img.get_height():
		for x in img.get_width():
			if img.get_pixel(x, y).a > 0.5:
				n += 1
	return float(n) / float(img.get_width() * img.get_height())


func test_every_item_has_a_distinct_icon() -> void:
	var seen := {}
	for id in ItemDB.get_all_ids():
		var tex := ItemDB.get_icon(id)
		assert_true(tex != null, "아이콘 없음: " + id)
		var img := ItemDB.get_icon_image(id)
		if tex == null or img == null:
			continue
		assert_eq(tex.get_size(), Vector2(64, 64), id)
		assert_eq(img.get_size(), Vector2i(64, 64), id)
		var share := _opaque_share(img)
		assert_true(share > 0.08 and share < 0.9, "%s 그림이 차지하는 비율 %.2f" % [id, share])
		assert_lt(img.get_pixel(0, 0).a, 0.05, "%s 바탕은 투명" % id)
		var key := img.get_data().hex_encode().sha256_text()
		assert_false(seen.has(key), "%s 아이콘이 %s와 똑같음" % [id, seen.get(key, "")])
		seen[key] = id
	assert_true(ItemDB.get_icon("없는_아이템") == null)


func test_icon_tool_covers_every_item_and_is_recorded() -> void:
	var tool: GDScript = load("res://tools/gen_item_icons.gd")
	var icons: Dictionary = tool.get_script_constant_map()["ICONS"]
	var ids := ItemDB.get_all_ids()
	for id in ids:
		assert_true(icons.has(id), "아이콘 도구에 설정 없음: " + id)
	for id: String in icons:
		assert_true(ids.has(id), "없는 아이템 설정: " + id)
	# 아이콘은 CPU 그림(Image)으로 가져온다: 칸 그림 합성에 GPU 되읽기가 필요 없게
	for id in ids:
		var imp := FileAccess.get_file_as_string("res://assets/icons/items/%s.png.import" % id)
		assert_true(imp.contains('importer="image"'), "%s.png는 Image로 가져오기" % id)
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	assert_true(ledger.contains("assets/icons/items/*.png") and ledger.contains("tools/gen_item_icons.tscn"), "장부에 아이콘 기록")


func test_inventory_grid_shows_icons_and_counts() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(1)
	player.inventory.reserved = 0  # 넣은 순서대로 앞 칸부터
	player.inventory.add_item("wood", 12)
	player.inventory.add_item("bandage", 1)
	player.inventory.add_item("knife", 1)
	hud.set_inventory_open(true)
	var list: ItemList = hud.bag.inv_list
	assert_eq(list.max_columns, 6, "6칸씩 격자")
	assert_eq(list.icon_mode, ItemList.ICON_MODE_TOP)
	assert_eq(list.item_count, player.inventory.slot_count)
	assert_eq(list.get_item_icon(0), hud.bag.slot_texture("wood"), "나무 칸 그림")
	assert_true(list.get_item_icon(0) != hud.bag.slot_texture(""), "빈 칸과 다름")
	assert_eq(list.get_item_text(0), "x12", "개수")
	assert_eq(list.get_item_text(1).strip_edges(), "", "1개는 개수 안 씀")
	assert_eq(list.get_item_text(2), "100%", "무기·도구는 개수 대신 내구도")
	assert_eq(list.get_item_icon(5), hud.bag.slot_texture(""), "빈 칸도 칸 그림")
	assert_true(list.get_item_tooltip(0).contains("나무") and list.get_item_tooltip(0).contains("x12"), list.get_item_tooltip(0))
	assert_false(list.is_item_tooltip_enabled(5), "빈 칸은 말풍선 없음")
	# 칸 그림 = 테두리 + 아이템 아이콘(가운데 픽셀이 빈 칸과 다름)
	var a: Image = hud.bag.slot_texture("wood").get_image()
	var e: Image = hud.bag.slot_texture("").get_image()
	assert_eq(a.get_size(), Vector2i(56, 56))
	assert_true(a.get_pixel(28, 28) != e.get_pixel(28, 28), "칸 가운데에 아이콘")
	assert_eq(hud.bag._inv_detail.text, "", "고르기 전엔 이름 없음")
	list.select(0)
	list.item_selected.emit(0)
	assert_true(hud.bag._inv_detail.text.begins_with("나무  x12"), "고른 칸 이름")
	player.inventory.add_item("wood", 3)
	assert_eq(list.get_item_text(0), "x15", "열린 채로 갱신")
	assert_true(hud.bag._inv_detail.text.begins_with("나무  x15"), "고른 칸 유지")
	assert_eq(ItemDB.get_icon_image("wood").get_size(), Vector2i(64, 64), "칸 그림을 만들어도 원래 아이콘은 그대로")
	hud.set_inventory_open(false)


func test_crafting_and_machine_lists_show_icons() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(1)
	hud.set_crafting_open(true)
	var cl: ItemList = hud._craft_list
	assert_gt(cl.item_count, 5)
	for i in cl.item_count:
		var rid := str(cl.get_item_metadata(i))
		var out: String = CraftingDB.get_recipe(rid)["outputs"].keys()[0]
		assert_eq(cl.get_item_icon(i), ItemDB.get_icon(out), "제작 목록 아이콘 = 만들어지는 아이템 " + rid)
	hud.set_crafting_open(false)
	var ev := bs.placer.evaluate("campfire", {"collider": ground, "position": Vector3(-2, 0, 9), "normal": Vector3.UP}, Vector3(0, 0.3, 12), 0.0)
	assert_true(ev["ok"], str(ev.get("reason", "")))
	var piece: StructurePiece = bs.place("campfire", ev["xform"], ev["depth"], "", 0, ev["grounded"])
	await physics_frames(2)
	player.inventory.add_item("wood", 4)
	hud.desk.open_machine(piece)
	var ml: ItemList = hud.desk._mach_list
	var with_item := 0
	for i in ml.item_count:
		var a: Dictionary = hud.desk._mach_actions[i]
		if a.has("item"):
			with_item += 1
			assert_eq(ml.get_item_icon(i), ItemDB.get_icon(str(a["item"])), str(a["label"]))
		else:
			assert_true(ml.get_item_icon(i) == null, "아이템 없는 동작은 아이콘 없음: " + str(a["label"]))
	assert_gt(with_item, 0, "넣기 동작에 아이콘")
	hud.desk.close_machine()
