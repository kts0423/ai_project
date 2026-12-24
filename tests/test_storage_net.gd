## 창고 정리(v0.67): 갈래, 나눠 넣기, 보관함끼리 정리, 모아 보기, 가방 정리, 보관함 창.
extends TestCase

var arena: Node3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	player.global_position = Vector3(0, 0.05, 3)
	await physics_frames(3)


func _box(x: float, items := {}, keeps := [], type := "storage") -> FactorySim.Machine:
	var p := bs.place(type, Transform3D(Basis(), Vector3(x, 0, 1)), 1.0, "", 0, true)
	var m := fs.sim.get_machine(p.piece_id)
	for k: String in items:
		fs.sim.insert(m, k, items[k])
	for g: String in keeps:
		m.keeps[g] = true
	return m


func _bag(items: Dictionary) -> void:  # 빠른 칸 뒤부터
	var i := Inventory.HOTBAR_SLOTS
	for k: String in items:
		player.inventory.slots[i] = {"id": k, "count": items[k]}
		if ItemDB.has_durability(k):
			player.inventory.slots[i]["dur"] = 7
		i += 1
	player.inventory.changed.emit()


func test_every_item_has_a_group() -> void:
	for id in ItemDB.get_all_ids():
		assert_true(ItemGroups.IDS.has(ItemGroups.of(id)), id)
	assert_eq([ItemGroups.of("wood"), ItemGroups.of("water_bottle"), ItemGroups.of("ammo"), ItemGroups.of("hammer"), ItemGroups.of("paint_can")], ["material", "food", "ammo", "weapon", "other"])


func test_put_away_goes_to_the_right_box() -> void:
	var plain := _box(0, {"stone": 5})
	var food := _box(2, {}, ["food"])
	var guns := _box(4, {}, ["weapon", "ammo"])
	var far := _box(60, {"cloth": 5})
	player.inventory.slots[0] = {"id": "berries", "count": 3}
	_bag({"stone": 20, "canned_food": 4, "knife": 1, "cloth": 6, "berries": 2})
	var r := GameCommands.machines.request_put_away(player, fs.machine_piece(plain.id))
	assert_eq(r, {"kinds": 3, "stores": 3, "left": 1})
	assert_eq([plain.inputs, food.inputs, guns.inputs], [{"stone": 25}, {"canned_food": 4}, {"knife": 1}])
	assert_eq(guns.wear, {"knife": [7]}, "닳은 정도 그대로")
	assert_eq(far.inputs, {"cloth": 5}, "먼 보관함은 안 씀")
	assert_eq([player.inventory.count_item("cloth"), player.inventory.count_item("berries")], [6, 5], "갈 곳 없는 것과 빠른 칸 종류는 가방에")


func test_put_away_overflows_to_next_box() -> void:
	var a := _box(0, {"wood": 290}, ["material"])
	var b := _box(2, {}, ["material"])
	_bag({"wood": 50})
	GameCommands.machines.request_put_away(player, fs.machine_piece(a.id))
	assert_eq([a.inputs["wood"], b.inputs["wood"]], [300, 40])


func test_tidy_gathers_and_settles() -> void:
	var a := _box(0, {"stone": 5, "canned_food": 3, "wood": 10})
	var b := _box(2, {"stone": 50, "knife": 1})
	var food := _box(4, {"wood": 7, "cloth": 2}, ["food"])
	b.wear = {"knife": [3]}
	var before := StorageNet.totals(StorageNet.near(fs.sim, a.pos))
	assert_gt(GameCommands.machines.request_tidy(player, fs.machine_piece(a.id)), 0)
	assert_eq(food.inputs, {"canned_food": 3}, "맡은 갈래만 남음")
	assert_eq(b.inputs["stone"], 55, "많이 든 곳으로 모음")
	assert_false(a.inputs.has("stone"))
	assert_eq(a.inputs["wood"], 17)
	assert_eq(b.wear, {"knife": [3]})
	assert_eq(StorageNet.totals(StorageNet.near(fs.sim, a.pos)), before, "없어지거나 늘지 않음")
	assert_eq(GameCommands.machines.request_tidy(player, fs.machine_piece(a.id)), 0, "두 번째는 옮길 것 없음")


func test_tidy_random_keeps_everything() -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = 5
	var ids := ItemDB.get_all_ids()
	for round_i in 12:
		var boxes: Array = []
		for i in 5:
			var m := _box(i * 2.0)
			boxes.append(m)
			for k in 14:
				fs.sim.insert(m, ids[rng.randi() % ids.size()], rng.randi_range(1, 60))
			for g: String in ItemGroups.IDS:
				if rng.randf() < 0.2:
					m.keeps[g] = true
		var stores := StorageNet.near(fs.sim, Vector3(0, 0, 1))
		var before := StorageNet.totals(stores)
		StorageNet.tidy(fs.sim, stores)
		assert_eq(StorageNet.totals(stores), before)
		for m: FactorySim.Machine in boxes:
			assert_true(FactorySim._total(m.inputs) <= 300, "넘치지 않음")
			bs.destroy(fs.machine_piece(m.id))


func test_take_around_and_reach() -> void:
	var a := _box(0, {"wood": 30})
	var b := _box(8, {"wood": 50})
	assert_eq(GameCommands.machines.request_take_around(player, fs.machine_piece(a.id), "wood", 60), 60)
	assert_eq(int(a.inputs.get("wood", 0)) + int(b.inputs.get("wood", 0)), 20)
	assert_eq(GameCommands.machines.request_take_around(player, fs.machine_piece(b.id), "wood"), 0, "손이 닿는 보관함에서만")


func test_caretaker_is_not_a_store() -> void:
	var c := _box(0, {}, [], "caretaker")
	assert_false(StorageNet.is_store(c))
	assert_false(GameCommands.machines.request_store_group(player, fs.machine_piece(c.id), "food"))


func test_groups_saved_with_sign() -> void:
	var a := _box(0)
	var piece := fs.machine_piece(a.id)
	assert_true(GameCommands.machines.request_store_group(player, piece, "food"))
	assert_true(GameCommands.machines.request_store_group(player, piece, "medical"))
	assert_eq(piece.fittings.board.text, "음식, 의료")
	assert_true(fs.panel.short_status(a.id).contains("음식"))
	var st: Dictionary = JSON.parse_string(JSON.stringify(fs.save_state()))
	GameCommands.machines.request_store_group(player, piece, "food")
	GameCommands.machines.request_store_group(player, piece, "medical")
	assert_true(piece.fittings.board == null)
	assert_false(FactorySave.machine_state(fs.sim, a).has("keeps"), "안 정한 보관함의 저장은 예전 그대로")
	fs.load_state(st)
	assert_eq(fs.sim.get_machine(a.id).keeps, {"food": true, "medical": true})
	assert_eq(fs.machine_piece(a.id).fittings.board.text, "음식, 의료")


func test_sort_bag() -> void:
	var inv := player.inventory
	inv.clear()
	inv.slots[0] = {"id": "stone", "count": 1}
	var put := [["canned_food", 4], ["wood", 60], null, ["bandage", 2], ["wood", 70], ["knife", 1, 9], ["canned_food", 8], ["knife", 1, 50]]
	for i in put.size():
		if put[i] != null:
			inv.slots[6 + i] = {"id": put[i][0], "count": put[i][1]}
			if put[i].size() > 2:
				inv.slots[6 + i]["dur"] = put[i][2]
	GameCommands.items.request_sort_bag(player)
	var got: Array = []
	for i in range(6, inv.slot_count):
		if inv.slots[i] != null:
			got.append([inv.slots[i]["id"], inv.slots[i]["count"], int(inv.slots[i].get("dur", 0))])
	assert_eq(got, [["wood", 100, 0], ["wood", 30, 0], ["canned_food", 10, 0], ["canned_food", 2, 0], ["bandage", 2, 0], ["knife", 1, 9], ["knife", 1, 50]])
	assert_eq(inv.slots[0], {"id": "stone", "count": 1}, "빠른 칸은 그대로")
	assert_true(inv.slots[13] == null, "앞에서부터 채움")


func test_storage_window() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(1)
	var a := _box(0, {"wood": 30, "canned_food": 3})
	var b := _box(2, {"wood": 5})
	_bag({"stone": 9})
	hud.desk.open_machine(fs.machine_piece(a.id))
	var sp: StoragePanel = hud.desk.storage_panel
	assert_true(hud.machine_open and sp.visible and not hud.desk.mach_panel.visible)
	assert_eq([sp.store_list.item_count, sp.bag_list.item_count], [2, 1])
	sp.store_list.item_clicked.emit(0, Vector2.ZERO, MOUSE_BUTTON_RIGHT)
	assert_eq(int(a.inputs["wood"]), 15, "우클릭 = 절반")
	sp.bag_list.item_activated.emit(0)
	assert_eq(FactorySim._total(a.inputs) + player.inventory.count_item("stone") + player.inventory.count_item("wood"), 42)
	sp.chips["food"].pressed.emit()
	assert_eq(sp.store_list.item_count, 1, "음식만 보기")
	sp.chips[""].pressed.emit()
	sp._edit.button_pressed = true
	sp.chips["food"].pressed.emit()
	assert_eq(a.keeps, {"food": true})
	sp._edit.button_pressed = false
	sp.buttons["around"].button_pressed = true
	assert_eq(sp.held_count("wood"), int(a.inputs.get("wood", 0)) + 5, "모아 보기")
	sp.buttons["tidy"].pressed.emit()
	assert_false(a.inputs.has("wood"), "맡지 않은 물건은 다른 보관함으로")
	assert_gt(int(b.inputs["wood"]), 5)
	hud.desk.close_machine()
	assert_false(sp.visible)
	var gen := bs.place("generator", Transform3D(Basis(), Vector3(-2, 0, 1)), 1.0, "", 0, true)
	hud.desk.open_machine(gen)
	assert_true(hud.desk.mach_panel.visible and not sp.visible, "다른 기계는 예전 창")
	hud.desk.close_machine()
