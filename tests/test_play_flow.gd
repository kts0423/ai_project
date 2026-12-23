## v0.64: 새 게임부터 첫 기지까지 이어서 하며 찾은 문제들.
extends TestCase

var arena: Node3D
var player: Player
var hud: Node


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	hud = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(2)


func after_each() -> void:
	WorldTime.reset()
	arena.free()


func _tap(code: Key) -> void:
	for down in [true, false]:
		var e := InputEventKey.new()
		e.physical_keycode = code
		e.keycode = code
		e.pressed = down
		get_viewport().push_input(e)
		await process_frames(1)


func test_panels_close_with_the_key_that_opened_them() -> void:
	player.inventory.add_item("cloth", 3)
	await _tap(KEY_TAB)
	assert_true(hud.inventory_open, "Tab으로 열림")
	await _tap(KEY_TAB)
	assert_false(hud.inventory_open, "Tab으로 닫힘")
	await _tap(KEY_C)
	assert_true(hud.crafting_open, "C로 열림")
	await _tap(KEY_C)
	assert_false(hud.crafting_open, "C로 닫힘")
	await _tap(KEY_C)
	await _tap(KEY_TAB)
	assert_true(hud.inventory_open and not hud.crafting_open, "제작 창에서 Tab은 인벤토리로")
	await _tap(KEY_C)
	assert_true(hud.crafting_open and not hud.inventory_open, "인벤토리에서 C는 제작 창으로")


func test_letters_do_not_move_list_selection() -> void:
	hud.set_crafting_open(true)
	hud._craft_list.select(0)
	var e := InputEventKey.new()
	e.physical_keycode = KEY_S
	e.keycode = KEY_S
	e.unicode = 0x73
	e.pressed = true
	get_viewport().push_input(e)
	await process_frames(1)
	assert_eq(Array(hud._craft_list.get_selected_items()), [0])


func test_craftable_recipes_come_first_and_rows_stay_put() -> void:
	player.tech.start_new()
	player.inventory.add_item("wood", 13)
	hud.set_crafting_open(true)
	var l: ItemList = hud._craft_list
	var seen := 0
	for i in l.item_count:
		var id := str(l.get_item_metadata(i))
		var locked := not str(player.tech.lock_reason("recipes", id)).is_empty()
		var rank := 2 if locked else (0 if CraftingDB.has_inputs(player.inventory, id) else 1)
		assert_true(rank >= seen, "순서: " + l.get_item_text(i))
		seen = rank
	var before := range(l.item_count).map(func(i: int) -> Variant: return l.get_item_metadata(i))
	var club := before.find("wood_club")
	l.select(club)
	hud._on_recipe_activated(club)
	hud._on_recipe_activated(club)
	assert_eq(player.inventory.count_item("wood_club"), 2, "같은 줄을 이어서 만듦")
	assert_eq(range(l.item_count).map(func(i: int) -> Variant: return l.get_item_metadata(i)), before, "열어 둔 동안 줄이 움직이지 않음")
	assert_eq(Array(l.get_selected_items()), [club], "고른 줄 유지")


func test_radial_menu_clears_the_middle() -> void:
	player.objectives.start_new()
	player.build.set_active(true)
	player.build.open_menu()
	await process_frames(2)
	for c: Control in [hud._prompt, hud._objective_box, hud._equip_label, hud.hotbar, hud._help]:
		assert_false(c.visible, "메뉴와 겹치지 않게 숨김: " + c.name)
	player.build.menu.close()
	await process_frames(2)
	assert_true(hud.hotbar.visible and hud._prompt.visible and hud._objective_box.visible)


func test_help_breaks_between_items() -> void:
	var lines: PackedStringArray = hud.get_help_text().split("\n")
	assert_eq(lines.size(), 2)
	assert_true(lines[1].contains("Esc") and not lines[0].ends_with("·"), hud.get_help_text())


func test_bleeding_stops_by_itself() -> void:
	var s := player.stats
	s.take_damage(5.0, true)
	var stop := float(s.cfg["bleeding"]["stops_after_sec"])
	s.tick(stop * 0.5, false)
	s.take_damage(1.0, true)
	s.tick(stop * 0.75, false)
	assert_true(s.bleeding, "다시 물리면 처음부터")
	var kept := SurvivalStats.new()
	kept.from_dict(s.to_dict())
	assert_almost(kept.bleed_left, s.bleed_left, 0.01, "저장")
	s.tick(stop * 0.3, false)
	assert_false(s.bleeding, "붕대가 없어도 멎음")
	assert_false(s.dead)


func test_first_bleed_tells_how_to_stop() -> void:
	var notes: Array = []
	var cb := func(t: String) -> void: notes.append(t)
	EventBus.notification.connect(cb)
	player.apply_damage(5.0, true)
	player.apply_damage(5.0, true)
	EventBus.notification.disconnect(cb)
	assert_eq(notes.filter(func(t: String) -> bool: return t.contains("붕대")).size(), 1, str(notes))


func test_loading_does_not_finish_goals_of_the_old_game() -> void:
	player.objectives.start_new()
	player.inventory.add_item("wood", 40)
	player.inventory.add_item("stone", 40)
	player.inventory.add_item("stone_axe", 1)
	var full := player.save_state()
	player.inventory.from_dict({"slots": []})
	player.objectives.start_new()
	var notes: Array = []
	var cb := func(t: String) -> void: notes.append(t)
	EventBus.notification.connect(cb)
	player.load_state(full)
	EventBus.notification.disconnect(cb)
	assert_eq(notes, [], "불러오는 동안 목표 완료 알림 없음")
	assert_eq(player.objectives.current()["id"], full["objectives"]["id"])


func test_new_game_starts_on_the_first_morning() -> void:
	WorldTime.day = 5
	WorldTime.set_hour(22.0)
	var w := Node3D.new()
	w.set_script(load("res://game/world/open_world.gd"))
	w.start_new_game()
	w.free()
	assert_eq(WorldTime.day, 1)
	assert_almost(WorldTime.hour, float(WorldTime.cfg["time"]["start_hour"]), 0.05)


func test_first_houses_give_enough_cloth_for_a_bed() -> void:
	# 옷장 셋이면 침대 천을 대략 모을 수 있어야 한다(첫날 밤 전에 침대)
	var total := 0
	for i in 600:
		for e: Dictionary in LootDB.roll_for_container("wardrobe", i * 7919):
			if e["item"] == "cloth":
				total += int(e["qty"])
	var need := int(StructureDB.cost("bed", "machine")["cloth"])
	assert_gt(total / 600.0 * 3.0, need * 0.75, "옷장 하나 평균 %.1f" % (total / 600.0))


## 길찾기가 준비되기 전에 잰 칸이 "못 쓰는 칸"으로 굳으면 과학자가 그 자리에서 영영 엄폐하지 못한다.
func test_cover_cells_wait_for_navigation() -> void:
	var cm := ChunkManager.new()
	cm.add_to_group("chunk_manager")
	cm.set_physics_process(false)
	cm.set_process(false)
	add_child(cm)
	var map := CoverMap.new(get_tree())
	map.request(Vector3(1000, 0, 1000), 3.0)
	map.step(get_viewport().world_3d.direct_space_state, 500)
	assert_eq(map.pending(), 0)
	assert_true(map.cells.is_empty(), "준비되지 않은 칸은 적지 않음 → 나중에 다시 잼")
	cm.queue_free()
	await get_tree().process_frame


func test_first_dusk_tells_how_to_pass_the_night() -> void:
	var a := TestHelpers.make_nav_arena(self)
	var p := a["player"] as Player
	await physics_frames(2)
	var got: Array[String] = []
	var note := func(t: String) -> void: got.append(t)
	EventBus.notification.connect(note)
	WorldTime.reset()
	p._on_hour_changed(12)
	assert_eq(got.size(), 0)
	p._on_hour_changed(18)
	assert_eq(got.size(), 1, "첫날 해 질 녘에 알림")
	p.inventory.add_item("flashlight", 1)
	p._on_hour_changed(18)
	assert_eq(got.size(), 1, "손전등이 있으면 알리지 않음")
	EventBus.notification.disconnect(note)
	a["root"].queue_free()


func test_storage_takes_the_whole_bag_at_once() -> void:
	var inv := Inventory.new(24, ItemDB)
	inv.reserved = Inventory.HOTBAR_SLOTS
	inv.add_item("stone_axe", 1)
	for id: String in ["wood", "stone", "cloth"]:
		inv.add_item(id, 10)
	var sim := FactorySim.new()
	var m := sim.add_machine(1, "storage", Vector3.ZERO)
	var bag := sim.bag_items_for(m, inv)
	assert_eq(bag.size(), 3, str(bag))
	assert_false(bag.has("stone_axe"), "빠른 칸 물건은 남김")
