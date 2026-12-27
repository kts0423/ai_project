## 창 크기·글자 크기·소리 자막, 가방 나누기, 제작 창의 찾기·별표·개수, 기술 나무.
extends TestCase

var world: Node3D
var player: Player
var hud: Node


func before_each() -> void:
	world = load("res://game/world/test_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	hud = world.get_node("HUD")
	await physics_frames(20)


func after_each() -> void:
	Settings.favorites.clear()
	Settings.reset_to_defaults()
	EventBus.ui_blocking_changed.emit(false)


func _empty_bag() -> void:
	player.inventory.slots.fill(null)


func _key(code: int) -> InputEventKey:
	var e := InputEventKey.new()
	e.keycode = code
	e.physical_keycode = code
	e.pressed = true
	return e


func _press_button(at: Node, text: String) -> bool:
	for b: Button in at.find_children("*", "Button", true, false):
		if b.text == text and b.is_visible_in_tree() and not b.disabled:
			b.pressed.emit()
			return true
	return false


func _amount_box() -> AmountBox:
	for c in hud.canvas.get_children():
		if c is AmountBox and not c.is_queued_for_deletion():
			return c
	return null


# ---------------------------------------------------------------- 설정

func test_window_sizes_fit_the_monitor() -> void:
	var small := Settings.sizes_for(Vector2i(1366, 728), Vector2i(1280, 720))
	assert_true(small.has(Vector2i(1280, 720)), "지금 크기는 늘 있음")
	assert_false(small.has(Vector2i(1920, 1080)), "모니터보다 큰 창은 없음")
	var hd := Settings.sizes_for(Vector2i(1920, 1032), Vector2i(1111, 666))
	assert_true(hd.has(Vector2i(1600, 900)) and hd.has(Vector2i(1111, 666)), "끌어서 맞춘 크기도 보임")
	assert_false(hd.has(Vector2i(1920, 1080)), "제목 줄이 화면 밖으로 나가는 크기")
	assert_eq(Settings.fit_size(Vector2i(2560, 1440), Vector2i(1920, 1032)), Vector2i(1904, 992))
	assert_eq(Settings.fit_size(Vector2i(100, 100), Vector2i(1920, 1032)), Settings.MIN_WINDOW)


func test_window_settings_save_and_old_file_moves() -> void:
	Settings.set_value("window_mode", "fullscreen")
	Settings.set_value("window_size", Vector2i(1600, 900))
	Settings.set_value("ui_scale", 1.2)
	Settings.set_favorite("bandage", true)
	assert_eq(float(Settings.get_value("ui_scale")), 1.15, "가까운 단계로")
	assert_eq(Settings.save_file(), OK)
	Settings.values = Settings.DEFAULTS.duplicate()
	Settings.favorites.clear()
	assert_eq(Settings.load_file(), OK)
	assert_eq(Settings.get_value("window_mode"), "fullscreen")
	assert_eq(Settings.get_value("window_size"), Vector2i(1600, 900))
	assert_eq(Array(Settings.favorites), ["bandage"])
	var cf := ConfigFile.new()
	cf.set_value("settings", "fullscreen", true)
	cf.set_value("settings", "effects", 2)
	cf.save(Settings.path)
	Settings.values = Settings.DEFAULTS.duplicate()
	Settings.load_file()
	assert_eq(Settings.get_value("window_mode"), "borderless", "예전의 전체 화면")
	DirAccess.remove_absolute(ProjectSettings.globalize_path(Settings.path))


func test_size_list_is_locked_unless_windowed() -> void:
	var panel := SettingsPanel.new()
	add_child(panel)
	panel.open()
	var o := panel.control_for("window_size") as OptionButton
	assert_false(o.disabled)
	assert_eq(o.get_item_metadata(o.selected), Vector2i(1280, 720))
	Settings.set_value("window_mode", "borderless")
	assert_true(o.disabled)
	panel.queue_free()


## 글자를 가장 크게 해도 모든 창이 화면 안에 있고, 위쪽 표시들이 겹치지 않는다.
func test_everything_fits_at_every_text_size() -> void:
	player.tech.start_new()
	for f: float in Settings.UI_SCALES:
		Settings.set_value("ui_scale", f)
		await process_frames(3)
		var view := Rect2(Vector2.ZERO, hud.canvas.size).grow(0.5)
		var checks := {
			"가방": [func() -> void: hud.set_inventory_open(true), [hud.bag.inv_panel, hud.bag.gear_panel]],
			"제작": [func() -> void: hud.set_crafting_open(true), [hud._craft_panel]],
			"연구": [func() -> void: hud._craft_panel.show_tab(true), [hud._craft_panel]],
		}
		for k: String in checks:
			(checks[k][0] as Callable).call()
			await process_frames(3)
			for c: Control in checks[k][1]:
				assert_true(view.encloses(c.get_global_rect()), "%s %.2f배: %s / %s" % [k, f, c.get_global_rect(), view])
				assert_gt(c.scale.x * f, minf(f, 1.0) - 0.01, "%s %.2f배: 보통 크기보다 작아지지 않음(%.2f)" % [k, f, c.scale.x])
			if k == "가방":
				assert_false(hud.bag.inv_panel.get_global_rect().intersects(hud.vitals._bars["health"].get_global_rect()), "%.2f배: 가방이 수치를 안 가림" % f)
				assert_false(hud.bag.inv_panel.get_global_rect().intersects(hud.bag.gear_panel.get_global_rect()))
		hud.set_crafting_open(false)
		hud.show_notification("알림")
		await process_frames(3)
		assert_false((hud._notify_box as Control).get_global_rect().intersects((hud.compass as Control).get_global_rect()), "%.2f배: 알림과 나침반" % f)
		assert_false((hud._objective_box as Control).get_global_rect().intersects((hud.compass as Control).get_global_rect()), "%.2f배: 목표와 나침반" % f)
		assert_false((hud._help as Control).get_global_rect().intersects(hud.vitals._bars["health"].get_global_rect()), "%.2f배: 조작 안내와 수치" % f)
		var fit := FitBox.new()
		fit.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
		hud.canvas.add_child(fit)
		var sp := SettingsPanel.new()
		fit.add_child(sp)
		await process_frames(3)
		for i in SettingsPanel.TABS.size():
			sp.show_tab(i)
			await process_frames(2)
			assert_true(view.encloses(sp.get_global_rect()), "설정 %d쪽 %.2f배 %s" % [i, f, sp.get_global_rect()])
		fit.queue_free()


func test_settings_rows_stay_above_the_buttons() -> void:
	for lang: String in ["ko", "en"]:
		Settings.set_value("language", lang)
		var sp := SettingsPanel.new()
		add_child(sp)
		sp.open()
		for i in SettingsPanel.TABS.size():
			sp.show_tab(i)
			await process_frames(3)
			assert_true(sp._pages[i].get_combined_minimum_size().y <= SettingsPanel.PAGE_H, "%s %d쪽 높이 %.0f" % [lang, i, sp._pages[i].get_combined_minimum_size().y])
		sp.queue_free()


# ---------------------------------------------------------------- 소리 자막

func test_captions_point_to_the_sound() -> void:
	var cap: SoundCaptions = hud.captions
	var cam := get_viewport().get_camera_3d()
	var at := cam.global_position
	Sfx.play("groan", at + cam.global_basis.x * 8.0)
	assert_true(cap.lines().is_empty(), "처음에는 꺼짐")
	Settings.set_value("captions", true)
	Sfx.play("groan", at + cam.global_basis.x * 8.0)
	assert_eq(Array(cap.lines()), ["좀비 신음"])
	assert_almost(cap.rows[0]["arrow"].angle, PI * 0.5, 0.05, "오른쪽")
	Sfx.play("groan", at + cam.global_basis.x * 6.0)
	assert_eq(cap.rows.size(), 1, "같은 쪽의 같은 소리는 한 줄")
	Sfx.play("groan", at - cam.global_basis.x * 6.0)
	assert_eq(cap.rows.size(), 2, "다른 쪽은 따로")
	assert_almost(cap.rows[1]["arrow"].angle, -PI * 0.5, 0.05, "왼쪽")
	Sfx.play("pistol_shot", at - cam.global_basis.z * 0.5)
	Sfx.play("groan", at + cam.global_basis.x * 500.0)
	Sfx.say("bash", at + cam.global_basis.x * 500.0)
	assert_eq(cap.rows.size(), 2, "내 총소리와 안 들리는 소리는 안 나옴")
	Sfx.play_ui("raid_horn")
	assert_eq(cap.lines()[2], "습격 경보")
	assert_false(cap.rows[2]["arrow"].visible, "방향 없는 소리")
	await process_frames(int(SoundCaptions.SHOW_SEC * 60.0) + 30)
	assert_true(cap.rows.is_empty(), "잠시 뒤 사라짐")


func test_captions_name_real_sounds() -> void:
	var own := ["bash", "guard_run"]  # 뜻이 따로 있는 자막
	for id: String in Sfx.cfg["captions"]:
		assert_true(own.has(id) or Sfx.has_sound(id), id)
		assert_false(Sfx.caption(id).is_empty())


# ---------------------------------------------------------------- 가방 나누기

func test_split_keeps_every_item() -> void:
	_empty_bag()
	var inv := player.inventory
	inv.slots[7] = {"id": "wood", "count": 10}
	assert_eq(GameCommands.items.request_split_slot(player, 7, 4), Inventory.HOTBAR_SLOTS, "빠른 칸 말고 가방 첫 빈칸")
	assert_eq([inv.get_slot(7)["count"], inv.get_slot(6)["count"]], [6, 4])
	assert_eq(GameCommands.items.request_split_slot(player, 7, 2, 6), 6, "같은 물건 위에는 더함")
	assert_eq([inv.get_slot(7)["count"], inv.get_slot(6)["count"]], [4, 6])
	for bad: Array in [[7, 4, -1], [7, 0, -1], [7, 2, 7], [7, 2, 999], [3, 1, -1]]:
		assert_eq(GameCommands.items.request_split_slot(player, bad[0], bad[1], bad[2]), -1, str(bad))
	inv.slots[8] = {"id": "stone", "count": 3}
	assert_eq(GameCommands.items.request_split_slot(player, 7, 2, 8), -1, "다른 물건 위에는 못 놓음")
	inv.slots[6]["count"] = ItemDB.get_max_stack("wood") - 1
	GameCommands.items.request_split_slot(player, 7, 3, 6)
	assert_eq(inv.get_slot(7)["count"], 3, "묶음 한도까지만")
	for i in inv.slot_count:
		if inv.slots[i] == null:
			inv.slots[i] = {"id": "stone", "count": 1}
	assert_eq(GameCommands.items.request_split_slot(player, 7, 1), -1, "빈칸 없음")
	assert_eq(inv.get_slot(7)["count"], 3)


func test_split_window_in_the_bag() -> void:
	_empty_bag()
	player.inventory.slots[6] = {"id": "wood", "count": 30}
	hud.set_inventory_open(true)
	hud.bag.inv_list.select(6)
	hud.bag._refresh_inv_detail()
	assert_false(hud.bag._split_button.disabled)
	hud._unhandled_input(_key(KEY_R))
	var box := _amount_box()
	assert_true(box != null, "R로 나누기 창")
	assert_eq(box.amount, 15, "절반에서 시작")
	for code: int in [KEY_1, KEY_2]:
		box._input(_key(code))
	assert_eq(box.amount, 12, "숫자로 고르기")
	assert_true(_press_button(box, "빈칸으로 나누기"))
	assert_eq([player.inventory.get_slot(6)["count"], player.inventory.get_slot(7)["count"]], [18, 12])
	hud.bag.ask_split()
	assert_true(_press_button(_amount_box(), "이만큼 버리기"))
	assert_eq(player.inventory.count_item("wood"), 24, "새로 떼어 고른 묶음 12의 절반을 버림")
	hud.bag._drop_on_slot({"slot": 6, "id": "wood", "qty": 9}, 9)
	assert_eq(player.inventory.get_slot(9)["count"], 9, "절반 끌기")
	hud.bag.inv_list.select(6)
	hud.bag.ask_split()
	hud.set_inventory_open(false)
	assert_true(_amount_box() == null, "가방을 닫으면 함께 닫힘")


# ---------------------------------------------------------------- 제작 창

func test_search_by_name_material_and_first_sounds() -> void:
	assert_true(CraftPanel.matches("bandage", "붕"))
	assert_true(CraftPanel.matches("bandage", "ㅂㄷ"), "첫소리")
	assert_true(CraftPanel.matches("bandage", "천"), "재료 이름")
	assert_true(CraftPanel.matches("stone_axe", " 돌 도끼 "), "띄어쓰기 무시")
	assert_false(CraftPanel.matches("bandage", "도끼"))
	hud.set_crafting_open(true)
	var cp: CraftPanel = hud._craft_panel
	var all := cp.recipes.item_count
	cp.search.text = "붕대"
	cp.search.text_changed.emit("붕대")
	assert_true(cp.recipes.item_count >= 1 and cp.recipes.item_count < all)
	assert_eq(cp._picked(), "bandage")
	cp.search.text = "없는물건"
	cp.search.text_changed.emit("없는물건")
	assert_eq(cp.recipes.item_count, 0)
	cp._on_go()  # 고른 것이 없어도 탈 없음
	hud.set_crafting_open(false)
	hud.set_crafting_open(true)
	assert_eq(cp.recipes.item_count, all, "다시 열면 처음부터")


## 찾는 칸에 글자를 쓰는 동안 그 글자가 창을 닫지 않는다.
func test_typing_in_search_does_not_close_the_window() -> void:
	hud.set_crafting_open(true)
	hud._craft_panel.search.grab_focus()
	await process_frames(1)
	var e := _key(KEY_C)
	e.unicode = 0x63
	get_viewport().push_input(e)
	await process_frames(1)
	assert_true(hud.crafting_open)
	assert_eq(hud._craft_panel.search.text, "c")


func test_amount_and_materials() -> void:
	_empty_bag()
	player.inventory.add_item("cloth", 9)
	hud.set_crafting_open(true)
	var cp: CraftPanel = hud._craft_panel
	cp.search.text = "붕대"
	cp._refilter()
	var need := int(CraftingDB.get_recipe("bandage")["inputs"]["cloth"])
	var most := 9 / need
	assert_true(_press_button(cp, "최대"))
	assert_eq(cp.times, most)
	assert_true(cp._go.text.ends_with("×%d" % most), cp._go.text)
	cp.set_times(2)
	var before := player.inventory.count_item("bandage")
	var signals: Array = [0]
	var count := func() -> void: signals[0] += 1
	player.inventory.changed.connect(count)
	cp._go.pressed.emit()
	player.inventory.changed.disconnect(count)
	var per := int(CraftingDB.get_recipe("bandage")["outputs"]["bandage"])
	assert_eq(player.inventory.count_item("bandage") - before, 2 * per)
	assert_eq(player.inventory.count_item("cloth"), 9 - 2 * need)
	assert_eq(signals[0], 1, "여럿을 만들어도 화면은 한 번만 새로 씀")
	assert_true(cp.times <= maxi(1, (9 - 2 * need) / need), "남은 재료에 맞춰 줄어듦")


func test_favorites_come_first() -> void:
	hud.set_crafting_open(true)
	var cp: CraftPanel = hud._craft_panel
	var last := cp.recipes.item_count - 1
	var id := str(cp.recipes.get_item_metadata(last))
	cp.recipes.select(last)
	cp.toggle_star()
	assert_true(Settings.favorites.has(id))
	assert_eq(str(cp.recipes.get_item_metadata(last)), id, "열어 둔 동안 줄은 그대로")
	hud.set_crafting_open(false)
	hud.set_crafting_open(true)
	assert_eq(str(cp.recipes.get_item_metadata(0)), id, "다음에 열면 맨 위")
	cp._on_chip(CraftPanel.STARRED)
	assert_eq(cp.recipes.item_count, 1)
	cp.toggle_star()
	assert_eq(cp.recipes.item_count, 0)
	assert_false(Settings.favorites.has(id))


# ---------------------------------------------------------------- 기술 나무

func test_tree_has_every_tech_and_no_overlap() -> void:
	assert_eq(Array(TechDB.validate()), [])
	player.tech.start_new()
	hud.set_crafting_open(true)
	hud._craft_panel.show_tab(true)
	await process_frames(2)
	var tree: TechTree = hud._research_list
	var seen: Array[Rect2] = []
	for id: String in tree.states:
		var b := tree.button_of(id)
		var r := Rect2(b.position, b.size)
		for other in seen:
			assert_false(r.intersects(other), id)
		seen.append(r)
	Settings.set_value("ui_scale", 1.3)
	hud.set_crafting_open(false)
	hud.set_crafting_open(true)
	hud._craft_panel.show_tab(true)
	hud._craft_panel.focus_list()
	await process_frames(5)
	assert_true(tree.get_global_rect().encloses(tree.button_of(tree.picked).get_global_rect()), "크게 봐도 처음 고른 연구가 보임")
	assert_eq(tree.scroll_horizontal, 0)
	Settings.set_value("ui_scale", 1.0)
	assert_eq(tree.states.size(), TechDB.order.size() - 1 + BlueprintDB.all().size())
	assert_eq(tree.states["fire"], TechTree.SHORT)
	assert_eq(tree.states["mining"], TechTree.BLOCKED)
	assert_eq(tree.way_to("deep_mining").keys().filter(func(k: String) -> bool: return tree.states.has(k)).size(), 6, "깊은 채광까지: 자신, 전기, 채광, 불, 금속, 무기")
	player.tech.unlock("fire")
	hud._refresh_crafting()
	assert_eq(tree.states["fire"], TechTree.DONE)
	assert_eq(tree.states["mining"], TechTree.SHORT)
	tree.button_of("mining").grab_focus()
	assert_eq(tree.picked, "mining")
	assert_eq(hud._craft_panel._name.text, "채광과 제련")
	var asked: Array = []
	tree.activated.connect(func(id: String) -> void: asked.append(id))
	tree._on_node_input(_key(KEY_ENTER), "mining")
	assert_eq(asked, ["mining"])
