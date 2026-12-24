## Phase 7: 설정·시작 메뉴·일시정지 메뉴·저장 슬롯.
extends TestCase

const TEST_CFG := "user://unit_test_settings.cfg"
var world: Node3D
var player: Player
var hud: Node
var pause: PauseMenu


func before_each() -> void:
	world = load("res://game/world/test_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	hud = world.get_node("HUD")
	pause = PauseMenu.new()
	world.add_child(pause)
	await physics_frames(30)


func after_each() -> void:
	get_tree().paused = false
	Settings.path = Settings.PATH
	if FileAccess.file_exists(TEST_CFG):
		DirAccess.remove_absolute(TEST_CFG)
	EventBus.ui_blocking_changed.emit(false)


func test_settings_sanitize_and_roundtrip() -> void:
	Settings.set_value("mouse_sensitivity", 99.0)
	assert_almost(float(Settings.get_value("mouse_sensitivity")), Settings.SENSITIVITY_RANGE.y, 0.001, "감도 상한")
	Settings.set_value("view_radius", 9)
	assert_eq(Settings.get_value("view_radius"), Settings.VIEW_RADIUS_RANGE.y, "시야 거리 상한")
	Settings.set_value("max_fps", 45)
	assert_eq(Settings.get_value("max_fps"), 0, "목록에 없는 FPS 제한은 제한 없음")
	Settings.set_value("sfx_volume", -1.0)
	assert_almost(float(Settings.get_value("sfx_volume")), 0.0, 0.001)
	Settings.path = TEST_CFG
	Settings.set_value("sfx_volume", 0.4)
	Settings.set_value("view_bob", false)
	assert_eq(Settings.save_file(), OK)
	Settings.reset_to_defaults()
	assert_eq(Settings.get_value("view_bob"), true)
	assert_eq(Settings.load_file(), OK)
	assert_almost(float(Settings.get_value("sfx_volume")), 0.4, 0.001, "파일에서 다시 읽음")
	assert_eq(Settings.get_value("view_bob"), false)


func test_settings_apply_to_game() -> void:
	Settings.set_value("sfx_volume", 0.5)
	assert_almost(Sfx.get_volume("SFX"), 0.5, 0.01, "효과음 버스 음량")
	Settings.set_value("mouse_sensitivity", 2.0)
	assert_almost(player.mouse_sensitivity, Player.BASE_MOUSE_SENSITIVITY * 2.0, 0.000001, "감도 배율")
	Settings.set_value("view_bob", false)
	assert_false(player.sight.view_bob, "시점 흔들림 끔")
	Settings.set_value("max_fps", 30)
	assert_eq(Engine.max_fps, 30)
	Settings.reset_to_defaults()
	assert_eq(Engine.max_fps, 0)
	assert_true(player.sight.view_bob)


func test_settings_panel_controls_change_values() -> void:
	var sp := SettingsPanel.new()
	add_child(sp)
	await get_tree().process_frame
	(sp.control_for("ambient_volume") as HSlider).value = 0.3
	assert_almost(float(Settings.get_value("ambient_volume")), 0.3, 0.001, "슬라이더")
	(sp.control_for("shadows") as CheckBox).button_pressed = false
	assert_eq(Settings.get_value("shadows"), false, "체크 상자")
	var o := sp.control_for("view_radius") as OptionButton
	o.select(0)
	o.item_selected.emit(0)
	assert_eq(Settings.get_value("view_radius"), 2, "선택 상자")
	Settings.reset_to_defaults()
	sp.refresh()
	assert_almost((sp.control_for("ambient_volume") as HSlider).value, 1.0, 0.001, "기본값 다시 표시")
	sp.queue_free()


func test_escape_opens_pause_and_freezes_game() -> void:
	var ev := InputEventAction.new()
	ev.action = "release_mouse"
	ev.pressed = true
	hud._unhandled_input(ev)
	assert_true(pause.is_open, "Esc로 일시정지 메뉴")
	assert_true(get_tree().paused, "게임 멈춤")
	assert_true(player.ui_blocking, "조작 막힘")
	var t0 := WorldTime.hour
	WorldTime.time_scale = 100.0
	await physics_frames(10)
	assert_almost(WorldTime.hour, t0, 0.0001, "멈춘 동안 시간이 안 감")
	WorldTime.time_scale = 0.0
	pause._unhandled_input(ev)
	assert_false(pause.is_open, "Esc로 닫힘")
	assert_false(get_tree().paused)
	assert_false(player.ui_blocking)


func test_pause_menu_save_and_settings() -> void:
	SaveSystem.delete_save(SaveSystem.QUICK_SLOT)
	pause.open()
	var save_btn: Button = pause._menu.get_child(2)
	save_btn.pressed.emit()
	assert_true(SaveSystem.has_save(SaveSystem.QUICK_SLOT), "메뉴에서 저장")
	assert_true(pause._info.text.contains("빠른 저장"), pause._info.text)
	var settings_btn: Button = pause._menu.get_child(4)
	settings_btn.pressed.emit()
	assert_true(pause.settings.visible, "설정 열림")
	assert_false(pause._menu.visible)
	pause.close()
	assert_false(pause.settings.visible, "닫으면 설정도 닫힘")
	assert_false(get_tree().paused)
	SaveSystem.delete_save(SaveSystem.QUICK_SLOT)


func test_latest_slot_picks_newest() -> void:
	SaveSystem.delete_save(SaveSystem.QUICK_SLOT)
	SaveSystem.delete_save(SaveSystem.AUTOSAVE_SLOT)
	assert_eq(SaveSystem.latest_slot(), "", "저장 없음")
	assert_eq(SaveSystem.save_game(SaveSystem.AUTOSAVE_SLOT, true), OK)
	assert_eq(SaveSystem.latest_slot(), SaveSystem.AUTOSAVE_SLOT)
	# 빠른 저장 시각을 1초 뒤로 고쳐 써서 더 최근으로 만든다
	var data := SaveSystem.build_save_data()
	data["saved_at_unix"] = SaveSystem.saved_at(SaveSystem.AUTOSAVE_SLOT) + 1
	SaveSystem._write_atomic(SaveSystem.get_save_path(SaveSystem.QUICK_SLOT), JSON.stringify(data))
	assert_eq(SaveSystem.latest_slot(), SaveSystem.QUICK_SLOT, "더 최근 저장")
	SaveSystem.delete_save(SaveSystem.QUICK_SLOT)
	SaveSystem.delete_save(SaveSystem.AUTOSAVE_SLOT)


func test_main_menu_continue_only_with_save() -> void:
	SaveSystem.delete_save(SaveSystem.QUICK_SLOT)
	SaveSystem.delete_save(SaveSystem.AUTOSAVE_SLOT)
	var menu: Control = load("res://game/ui/main_menu.tscn").instantiate()
	add_child(menu)
	assert_true(menu.continue_button.disabled, "저장 없으면 이어하기 불가")
	menu.queue_free()
	SaveSystem.save_game(SaveSystem.QUICK_SLOT)
	var menu2: Control = load("res://game/ui/main_menu.tscn").instantiate()
	add_child(menu2)
	assert_false(menu2.continue_button.disabled, "저장 있으면 이어하기")
	assert_true(menu2._continue_info.text.contains("일째"), menu2._continue_info.text)
	menu2._on_settings()
	assert_true(menu2.settings.visible)
	menu2.queue_free()
	SaveSystem.delete_save(SaveSystem.QUICK_SLOT)


## 장착 줄은 글자가 길어도(총 + 예비 탄 + 재장전 중 + 내구도, 영어) 화면 오른쪽 밖으로 나가지 않는다.
func test_equip_label_stays_on_screen() -> void:
	Settings.set_value("language", "en")
	player.inventory.add_item("shotgun", 1)
	player.inventory.add_item("shotgun_shell", 24)
	GameCommands.items.request_equip(player, "shotgun")
	GameCommands.combat.request_reload(player)
	hud.refresh_equip_label()
	await get_tree().process_frame
	var r: Rect2 = hud._equip_label.get_global_rect()
	var w: float = hud._equip_label.get_viewport_rect().size.x
	assert_true(r.size.x > 300.0, "기본 폭보다 긴 글자로 확인해야 함: %.0f" % r.size.x)
	assert_true(r.end.x <= w - 15.0, "오른쪽 끝 %.0f, 화면 폭 %.0f" % [r.end.x, w])
	Settings.set_value("language", "ko")
