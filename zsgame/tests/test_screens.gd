## 시작 메뉴부터 사망 화면까지: 저장 칸 관리, 되묻는 창, 설정 탭, 제작 창, 끌어 옮기기, 지도 표식, 불러오는 화면.
extends TestCase

const SLOTS := ["quicksave", "autosave", "save_1", "save_2", "kept_1", "kept_2"]

var world: Node3D
var player: Player
var hud: Node
var _run_id := ""
var _play_sec := 0.0


func before_each() -> void:
	_run_id = SaveSystem.run_id
	_play_sec = SaveSystem.play_sec
	_clear_saves()
	world = load("res://game/world/test_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	hud = world.get_node("HUD")
	await physics_frames(20)


func after_each() -> void:
	_clear_saves()
	SaveSystem.run_id = _run_id
	SaveSystem.play_sec = _play_sec
	Settings.reset_to_defaults()
	EventBus.ui_blocking_changed.emit(false)


func _clear_saves() -> void:
	for s: String in SLOTS:
		SaveSystem.delete_save(s)


func _press(action: String) -> InputEventAction:
	var e := InputEventAction.new()
	e.action = action
	e.pressed = true
	return e


func _find_box(at: Node) -> ConfirmBox:
	for c in at.get_children():
		if c is ConfirmBox and not c.is_queued_for_deletion():
			return c
	return null


func _press_button(at: Node, text: String) -> bool:
	for b: Button in at.find_children("*", "Button", true, false):
		if b.text == text and b.is_visible_in_tree() and not b.disabled:
			b.pressed.emit()
			return true
	return false


# ---------------------------------------------------------------- 저장

func test_new_run_keeps_the_old_save() -> void:
	SaveSystem.begin_run()
	var first := SaveSystem.run_id
	SaveSystem.play_sec = 4000.0
	SaveSystem.save_game(SaveSystem.AUTOSAVE_SLOT, true)
	SaveSystem.save_game(SaveSystem.AUTOSAVE_SLOT, true)
	assert_false(SaveSystem.has_save("kept_1"), "같은 판은 그냥 덮어씀")
	SaveSystem.begin_run()
	assert_true(SaveSystem.run_id != first)
	assert_eq(SaveSystem.play_sec, 0.0, "새 판은 0부터")
	SaveSystem.save_game(SaveSystem.AUTOSAVE_SLOT, true)
	assert_true(SaveSystem.has_save("kept_1"), "앞 판의 저장을 남겨 둠")
	assert_eq(SaveSystem.info("kept_1")["run"], first)
	assert_almost(SaveSystem.info("kept_1")["play_sec"], 4000.0, 1.0)
	assert_true(SaveSystem.describe("kept_1").contains("1시간 6분"), SaveSystem.describe("kept_1"))
	assert_eq(SaveSystem.info(SaveSystem.AUTOSAVE_SLOT)["run"], SaveSystem.run_id)
	assert_eq(SaveSystem.load_game("kept_1"), OK)
	assert_eq(SaveSystem.run_id, first, "불러오면 그 판을 이어감")


func test_broken_save_is_listed_but_not_loaded() -> void:
	SaveSystem.save_game("save_1")
	var f := FileAccess.open(SaveSystem.get_save_path("save_2"), FileAccess.WRITE)
	f.store_string("{ 깨진 글")
	f.close()
	assert_true(SaveSystem.slots().has("save_2"))
	assert_eq(SaveSystem.latest_slot(), "save_1", "못 읽는 저장은 이어하기에서 뺌")
	var panel := SavesPanel.new(false)
	add_child(panel)
	panel.open(hud.get_child(0))
	assert_true((panel.rows["save_2"] as Button).disabled)
	assert_false((panel.rows["save_1"] as Button).disabled)


func test_pause_menu_saves_asks_and_deletes() -> void:
	var pm: Node = world.get_node_or_null("PauseMenu")
	if pm == null:
		pm = load("res://game/ui/pause_menu.gd").new()
		world.add_child(pm)
	pm.open()
	pm._open_saves()
	assert_true(_press_button(pm.saves, "새 칸에 저장"))
	assert_true(SaveSystem.has_save("save_1"))
	var asked: Array = []
	for c in pm.saves.load_requested.get_connections():  # 장면을 바꾸지 않고 요청만 본다
		pm.saves.load_requested.disconnect(c["callable"])
	pm.saves.load_requested.connect(func(s: String) -> void: asked.append(s))
	(pm.saves.rows["save_1"] as Button).pressed.emit()
	var box := _find_box(pm.saves._dialogs)
	assert_true(box != null, "놀던 중에는 되물음")
	assert_true(asked.is_empty())
	assert_eq(get_viewport().gui_get_focus_owner(), box._cancel, "취소에 커서")
	box._input(_press("ui_cancel"))
	assert_true(asked.is_empty(), "취소하면 그대로")
	await process_frames(2)
	(pm.saves.rows["save_1"] as Button).pressed.emit()
	assert_true(_press_button(_find_box(pm.saves._dialogs), "불러오기"))
	assert_eq(asked, ["save_1"])
	await process_frames(2)
	assert_true(_press_button(pm.saves, "지우기"))
	assert_true(SaveSystem.has_save("save_1"), "묻기 전에는 안 지움")
	assert_true(_press_button(_find_box(pm.saves._dialogs), "지우기"))
	assert_false(SaveSystem.has_save("save_1"))
	pm.close()
	get_tree().paused = false


# ---------------------------------------------------------------- 설정

func test_settings_tabs_and_page_reset() -> void:
	var panel := SettingsPanel.new()
	add_child(panel)
	panel.open()
	Settings.set_value("brightness", 1.3)
	Settings.set_value("invert_y", true)
	assert_eq(player.look_up_sign, -1.0, "바로 적용")
	panel.show_tab(2)
	assert_true(_press_button(panel, "이 쪽 기본값"))
	assert_eq(float(Settings.get_value("brightness")), 1.0)
	assert_true(bool(Settings.get_value("invert_y")), "다른 쪽의 값은 그대로")
	Settings.set_value("brightness", 99.0)
	assert_eq(float(Settings.get_value("brightness")), Settings.BRIGHTNESS_RANGE.y, "범위 안으로")


func test_crouch_toggle_setting() -> void:
	Settings.set_value("crouch_toggle", true)
	assert_false(player._hold_crouch)
	Settings.set_value("crouch_toggle", false)
	assert_true(player._hold_crouch)


func test_mouse_side_button_can_be_a_key() -> void:
	var panel := SettingsPanel.new()
	add_child(panel)
	panel.open()
	panel.show_tab(SettingsPanel.KEYS)
	panel.start_wait("toggle_map")
	var e := InputEventMouseButton.new()
	e.button_index = MOUSE_BUTTON_XBUTTON1
	e.pressed = true
	panel._input(e)
	assert_eq(panel.key_button("toggle_map").text, "마우스 뒤로")
	assert_true(InputMap.event_is_action(e, "toggle_map"), "실제 입력에 붙음")
	panel.start_wait("toggle_map")
	var left := InputEventMouseButton.new()
	left.button_index = MOUSE_BUTTON_LEFT
	left.pressed = true
	panel._input(left)
	assert_false(InputMap.event_is_action(left, "toggle_map"), "왼쪽 단추는 공격으로 고정")


# ---------------------------------------------------------------- 제작·가방

func test_craft_window_filters_and_makes_many() -> void:
	player.inventory.add_item("cloth", 20)
	hud.set_crafting_open(true)
	var cp: CraftPanel = hud._craft_panel
	var all := cp.recipes.item_count
	cp._on_chip("medical")
	assert_true(cp.recipes.item_count > 0 and cp.recipes.item_count < all, "%d / %d" % [cp.recipes.item_count, all])
	var before := player.inventory.count_item("bandage")
	cp.recipes.select(range(cp.recipes.item_count).filter(func(i: int) -> bool: return cp.recipes.get_item_metadata(i) == "bandage")[0])
	cp.show_detail()
	var cloth := player.inventory.count_item("cloth")
	cp.set_times(5)
	assert_true(_press_button(cp, "만들기 ×5"))
	var made := player.inventory.count_item("bandage") - before
	assert_true(made >= 5 and player.inventory.count_item("cloth") < cloth, "붕대 %d" % made)
	hud.set_crafting_open(false)


func test_drag_moves_and_throws_out() -> void:
	for i in player.inventory.slots.size():
		player.inventory.slots[i] = null
	player.inventory.add_item("wood", 5)
	hud.set_inventory_open(true)
	await process_frames(1)
	var from: int = range(player.inventory.slots.size()).filter(func(i: int) -> bool: return player.inventory.get_slot(i) != null)[0]
	var d := {"slot": from, "id": "wood"}
	hud.bag._drop_on_slot(d, 3)
	assert_true(from != 3 and player.inventory.get_slot(from) == null and player.inventory.get_slot(3)["count"] == 5)
	hud.bag._drop_on_slot(d, 4)
	assert_true(player.inventory.get_slot(4) == null, "이미 비운 칸은 무시")
	assert_true(hud.bag.outside.visible)
	hud.bag._throw_out(3)
	assert_eq(player.inventory.count_item("wood"), 0, "창 밖으로 끌면 버림")
	hud.set_inventory_open(false)
	assert_false(hud.bag.outside.visible, "닫으면 화면을 막지 않음")


# ---------------------------------------------------------------- 사망·지도·불러오기

func test_death_screen_tells_why() -> void:
	player.apply_damage(9999.0, false, false, "bite")
	await process_frames(3)
	assert_eq(player.waking.death_cause(), "물어뜯겨 쓰러졌습니다")
	assert_true(hud.death.is_death_screen_visible())
	var text := "\n".join(PackedStringArray(hud.death.death_overlay.find_children("*", "Label", true, false).map(func(l: Label) -> String: return l.text)))
	assert_true(text.contains("물어뜯겨"), text)


func test_starving_is_named() -> void:
	player.stats.hunger = 0.0
	player.stats.thirst = 100.0
	player.stats.health = 0.01
	for i in 600:
		if player.stats.dead:
			break
		await physics_frames(1)
	assert_true(player.stats.dead)
	assert_eq(player.waking.death_cause(), "굶주려 쓰러졌습니다")


func test_map_pin_survives_a_save() -> void:
	player.map_pin = Vector2(120, -340)
	SaveSystem.save_game("save_1")
	player.map_pin = Vector2.INF
	assert_eq(SaveSystem.load_game("save_1"), OK)
	assert_eq(player.map_pin, Vector2(120, -340))
	player.map_pin = Vector2.INF
	SaveSystem.save_game("save_1")
	player.map_pin = Vector2.ONE
	SaveSystem.load_game("save_1")
	assert_false(player.has_map_pin())


func test_loading_tips_translate_and_name_real_keys() -> void:
	for t: String in LoadingScreen.TIPS:
		var rx := RegEx.create_from_string("\\{(\\w+)\\}")
		for m in rx.search_all(t):
			assert_true(InputMap.has_action(m.get_string(1)), m.get_string(1))
