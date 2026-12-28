extends TestCase
## 키 설정 바꾸기·게임패드 입력·바뀐 키를 따르는 안내 문구.

var arena: Node3D
var player: Player


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	await physics_frames(10)


func after_each() -> void:
	InputSetup.on_pad = false
	Settings.reset_keys()
	Settings.set_value("stick_sensitivity", 1.0)
	for a in InputMap.get_actions():
		Input.action_release(a)
	EventBus.ui_blocking_changed.emit(false)


func _has_pad_axis(action: String, axis: int, dir: float) -> bool:
	for ev in InputMap.action_get_events(action):
		if ev is InputEventJoypadMotion and ev.axis == axis and signf(ev.axis_value) == signf(dir):
			return true
	return false


func _has_pad_button(action: String, button: int) -> bool:
	for ev in InputMap.action_get_events(action):
		if ev is InputEventJoypadButton and ev.button_index == button:
			return true
	return false


func _keys(action: String) -> Array[int]:
	var out: Array[int] = []
	for ev in InputMap.action_get_events(action):
		if ev is InputEventKey:
			out.append(ev.physical_keycode)
	return out


func _key_event(code: int, pressed := true) -> InputEventKey:
	var ev := InputEventKey.new()
	ev.physical_keycode = code
	ev.pressed = pressed
	return ev


func test_gamepad_defaults() -> void:
	assert_true(_has_pad_axis("move_forward", JOY_AXIS_LEFT_Y, -1.0), "왼쪽 스틱 앞")
	assert_true(_has_pad_axis("move_right", JOY_AXIS_LEFT_X, 1.0), "왼쪽 스틱 오른쪽")
	assert_true(_has_pad_axis("look_up", JOY_AXIS_RIGHT_Y, -1.0), "오른쪽 스틱 시점")
	assert_true(_has_pad_axis("attack", JOY_AXIS_TRIGGER_RIGHT, 1.0), "RT 공격")
	assert_true(_has_pad_button("jump", JOY_BUTTON_A))
	assert_true(_has_pad_button("interact", JOY_BUTTON_X))
	assert_true(_has_pad_button("reload", JOY_BUTTON_Y))
	assert_true(_has_pad_button("release_mouse", JOY_BUTTON_START), "Start = 메뉴")
	assert_true(_has_pad_button("toggle_inventory", JOY_BUTTON_BACK))
	assert_true(_has_pad_button("respawn", JOY_BUTTON_A))
	# 메뉴 조작(Godot 기본 ui_* 액션): A 선택, B 닫기, 십자키 이동
	assert_true(_has_pad_button("ui_accept", JOY_BUTTON_A), "ui_accept = A")
	assert_true(_has_pad_button("ui_cancel", JOY_BUTTON_B), "ui_cancel = B")
	assert_true(_has_pad_button("ui_down", JOY_BUTTON_DPAD_DOWN), "ui_down = 십자키")
	assert_almost(InputMap.action_get_deadzone("look_left"), InputSetup.DEADZONE, 0.001, "스틱 데드존")
	assert_eq(_keys("move_forward"), [KEY_W] as Array[int], "키보드 기본 그대로")
	var mouse_ok := false
	for ev in InputMap.action_get_events("attack"):
		mouse_ok = mouse_ok or (ev is InputEventMouseButton and ev.button_index == MOUSE_BUTTON_LEFT)
	assert_true(mouse_ok, "왼쪽 클릭 공격 유지")


func test_left_stick_moves_player() -> void:
	player.use_device_input = true
	var start := player.global_position
	var ev := InputEventJoypadMotion.new()
	ev.axis = JOY_AXIS_LEFT_Y
	ev.axis_value = -1.0
	Input.parse_input_event(ev)
	await physics_frames(30)
	assert_true(Input.is_action_pressed("move_forward"), "스틱 앞 = move_forward")
	ev.axis_value = 0.0
	Input.parse_input_event(ev)
	player.use_device_input = false
	var moved := player.global_position - start
	assert_gt(Vector2(moved.x, moved.z).length(), 1.0, "앞으로 움직임 %s" % moved)


func test_right_stick_turns_view() -> void:
	player.rotation.y = 0.0
	player.apply_stick_look(Vector2(1, 0), 0.5)
	assert_almost(player.rotation.y, -Player.BASE_STICK_SPEED * 0.5, 0.001, "끝까지 밀면 최대 속도")
	player.rotation.y = 0.0
	player.apply_stick_look(Vector2(0.5, 0), 0.5)
	assert_almost(player.rotation.y, -Player.BASE_STICK_SPEED * 0.5 * 0.25, 0.001, "절반이면 1/4(제곱 곡선)")
	player.head.rotation.x = 0.0
	player.apply_stick_look(Vector2(0, -1), 0.1)
	assert_gt(player.head.rotation.x, 0.0, "위로 밀면 위를 봄")
	Settings.set_value("stick_sensitivity", 2.0)
	assert_almost(player.stick_speed, Player.BASE_STICK_SPEED * 2.0, 0.001, "설정 감도 반영")
	# 실제 입력 이벤트로도
	player.use_device_input = true
	player.rotation.y = 0.0
	var ev := InputEventJoypadMotion.new()
	ev.axis = JOY_AXIS_RIGHT_X
	ev.axis_value = 1.0
	Input.parse_input_event(ev)
	await process_frames(5)
	ev.axis_value = 0.0
	Input.parse_input_event(ev)
	player.use_device_input = false
	assert_lt(player.rotation.y, -0.01, "오른쪽 스틱으로 회전")


func test_trigger_attacks_without_mouse_capture() -> void:
	player.use_device_input = true
	assert_true(Input.mouse_mode != Input.MOUSE_MODE_CAPTURED, "시험 환경은 마우스가 안 잡혀 있음")
	var click := InputEventMouseButton.new()
	click.button_index = MOUSE_BUTTON_LEFT
	click.pressed = true
	player._unhandled_input(click)
	assert_false(player.arms.is_striking(), "마우스가 안 잡혔을 때 클릭은 공격 아님(창 클릭)")
	var rt := InputEventJoypadMotion.new()
	rt.axis = JOY_AXIS_TRIGGER_RIGHT
	rt.axis_value = 1.0
	player._unhandled_input(rt)
	player.use_device_input = false
	assert_true(player.arms.is_striking(), "RT는 바로 휘두르기")


func test_rebind_key_and_restore() -> void:
	assert_true(Settings.set_key("interact", KEY_F))
	assert_eq(_keys("interact"), [KEY_F] as Array[int], "E 대신 F")
	assert_true(_has_pad_button("interact", JOY_BUTTON_X), "패드 배치는 그대로")
	assert_eq(Settings.key_overrides, {"interact": KEY_F})
	assert_true(Settings.set_key("toggle_inventory", KEY_K))
	assert_eq(_keys("toggle_inventory"), [KEY_K] as Array[int], "기본 키 두 개(Tab·I)를 하나로 대신")
	assert_true(Settings.set_key("interact", KEY_E))
	assert_false(Settings.key_overrides.has("interact"), "기본 키로 되돌리면 기록 지움")
	assert_false(Settings.set_key("release_mouse", KEY_P), "Esc 메뉴는 못 바꿈")
	assert_false(Settings.set_key("jump", KEY_ESCAPE), "Esc는 못 씀")
	assert_eq(_keys("jump"), [KEY_SPACE] as Array[int])
	Settings.reset_keys()
	assert_eq(_keys("toggle_inventory"), [KEY_TAB, KEY_I] as Array[int], "키 기본값")
	# 바꾼 키가 실제 입력에 쓰인다
	Settings.set_key("move_forward", KEY_UP)
	player.use_device_input = true
	var start := player.global_position
	Input.parse_input_event(_key_event(KEY_UP))
	await physics_frames(30)
	Input.parse_input_event(_key_event(KEY_UP, false))
	player.use_device_input = false
	var moved := player.global_position - start
	assert_gt(Vector2(moved.x, moved.z).length(), 1.0, "↑로 앞으로")


func test_key_overrides_saved_and_loaded() -> void:
	var keep := Settings.path
	Settings.path = "user://test_settings_keys.cfg"
	Settings.set_key("jump", KEY_J)
	Settings.set_key("reload", KEY_Q)
	assert_eq(Settings.save_file(), OK)
	Settings.reset_keys()
	assert_eq(_keys("jump"), [KEY_SPACE] as Array[int])
	# 손으로 고친 잘못된 값은 무시
	var cf := ConfigFile.new()
	cf.load(Settings.path)
	cf.set_value("keys", "release_mouse", KEY_P)
	cf.set_value("keys", "nope", KEY_P)
	cf.set_value("keys", "sprint", KEY_ESCAPE)
	cf.save(Settings.path)
	assert_eq(Settings.load_file(), OK)
	Settings.apply()
	assert_eq(Settings.key_overrides, {"jump": KEY_J, "reload": KEY_Q})
	assert_eq(_keys("jump"), [KEY_J] as Array[int], "불러온 키 반영")
	assert_eq(_keys("release_mouse"), [KEY_ESCAPE] as Array[int])
	DirAccess.remove_absolute(ProjectSettings.globalize_path(Settings.path))
	Settings.path = keep


func test_conflict_detection() -> void:
	Settings.set_key("jump", KEY_E)
	var c := InputSetup.conflicts("jump", KEY_E)
	assert_true(c.has("줍기·뒤지기·열기"), "점프·줍기 겹침 %s" % [c])
	assert_true(InputSetup.conflicts("reload", KEY_R).is_empty(), "재장전·회전 R은 원래 같이 씀(건축 모드에서 재장전 꺼짐)")


func test_settings_panel_key_page() -> void:
	var panel := SettingsPanel.new()
	arena.add_child(panel)
	await process_frames(1)
	panel.show_keys()
	assert_true(panel.is_keys_page())
	assert_eq(panel.key_button("interact").text, "E")
	assert_eq(panel.key_button("toggle_inventory").text, "Tab / I")
	panel.key_button("interact").pressed.emit()
	assert_eq(panel.waiting_action, "interact")
	assert_eq(panel.key_button("interact").text, "새 키를 누르세요…")
	panel._input(_key_event(KEY_ESCAPE))
	assert_eq(panel.waiting_action, "", "Esc 취소")
	assert_eq(_keys("interact"), [KEY_E] as Array[int], "취소하면 그대로")
	panel.start_wait("interact")
	panel._input(_key_event(KEY_SPACE))
	assert_eq(_keys("interact"), [KEY_SPACE] as Array[int], "새 키")
	assert_eq(panel.key_button("interact").text, "Space")
	assert_true(panel.key_warning_text().contains("점프"), "겹침 경고: " + panel.key_warning_text())
	panel.close_panel()
	assert_false(panel.visible, "키 쪽에서도 한 번에 닫힘")
	panel.control_for("stick_sensitivity")
	assert_true(panel.control_for("stick_sensitivity") is HSlider, "패드 감도 슬라이더")
	panel.queue_free()


func test_hints_follow_rebound_keys() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	var bs := BuildingSystem.new()
	arena.add_child(bs)
	await process_frames(1)
	assert_true(hud.get_help_text().begins_with("WASD 이동"), hud.get_help_text())
	Settings.set_key("move_forward", KEY_UP)
	Settings.set_key("interact", KEY_F)
	Settings.set_key("toggle_crafting", KEY_V)
	Settings.set_key("rotate_piece", KEY_Q)
	assert_true(hud.get_help_text().begins_with("UpASD 이동"), hud.get_help_text())
	assert_true(hud.get_help_text().contains("F 줍기") and hud.get_help_text().contains("V 제작"), hud.get_help_text())
	EventBus.interaction_focus_changed.emit("[E] 문 열기")
	assert_eq(hud._prompt.text, "[F] 문 열기", "상호작용 안내 키")
	assert_true((hud._craft_panel.find_child("CraftingHint", true, false) as Label).text.contains("V·Esc 닫기"))
	player.tech.start_new()
	player.objectives.start_new()
	assert_true(player.objectives.display_text().contains("좌클릭"), player.objectives.display_text())
	player.objectives.step = 5
	assert_true(player.objectives.display_text().contains("바라보고 F"), player.objectives.display_text())
	player.build.set_active(true)
	var lines := "\n".join(player.build.status_lines())
	assert_true(lines.contains("Q 회전"), lines)
	player.build.set_active(false)
	assert_false(FileAccess.get_file_as_string("res://data/objectives.json").contains("바라보고 E"), "목표 안내는 {키} 자리표시 사용")


func test_pad_b_closes_panels() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(1)
	hud.set_crafting_open(true)
	var b := InputEventJoypadButton.new()
	b.button_index = JOY_BUTTON_B
	b.pressed = true
	hud._unhandled_input(b)
	assert_false(hud.crafting_open, "B로 제작 창 닫기")
	hud.set_inventory_open(true)
	hud._unhandled_input(b)
	assert_false(hud.inventory_open, "B로 인벤토리 닫기")


func test_game_icon_set_and_recorded() -> void:
	assert_eq(ProjectSettings.get_setting("application/config/icon"), "res://assets/icon/icon.png", "창 아이콘")
	assert_true(ResourceLoader.exists("res://assets/icon/icon.png"))
	var tex: Texture2D = load("res://assets/icon/icon.png")
	assert_eq(tex.get_width(), 512)
	var presets := FileAccess.get_file_as_string("res://export_presets.cfg")
	assert_true(presets.contains('application/icon="res://assets/icon/icon.ico"'), "실행 파일 아이콘")
	assert_true(presets.contains("application/modify_resources=true"), "실행 파일 리소스(아이콘·버전) 쓰기")
	var ico := FileAccess.get_file_as_bytes("res://assets/icon/icon.ico")
	assert_eq(ico.decode_u16(2), 1, "ICO 형식")
	assert_eq(ico.decode_u16(4), 6, "16~256 여섯 크기")
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	assert_true(ledger.contains("tools/gen_icon.py"), "장부에 자체 제작 아이콘")
	var ver: String = ProjectSettings.get_setting("application/config/version")
	assert_true(presets.contains('application/file_version="%s.0"' % ver), "실행 파일 버전 = 프로젝트 버전 %s" % ver)


func test_tests_never_touch_real_settings_file() -> void:
	assert_true(Settings.path != Settings.PATH, "시험 중 설정 파일은 따로: %s" % Settings.path)


func _pad(button: int, down := true) -> InputEventJoypadButton:
	var b := InputEventJoypadButton.new()
	b.button_index = button as JoyButton
	b.pressed = down
	return b


## 패드만으로 지도·건축 망치·버리기·빠른 칸·동료 부르기까지 된다. 십자키는 건축 도구를 들었을 때와 창에서는 그쪽이 먼저다.
func test_pad_reaches_everything() -> void:
	arena.add_child(ChunkManager.new())  # 지도가 있는 섬
	arena.add_child(load("res://game/world/dynamic_pickups.gd").new())
	var hud: Hud = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	arena.add_child(BuildingSystem.new())
	await process_frames(1)
	player.use_device_input = true
	hud._unhandled_input(_pad(JOY_BUTTON_DPAD_RIGHT))
	assert_true(hud.map_open, "십자 오른쪽 = 지도")
	hud._unhandled_input(_pad(JOY_BUTTON_B))
	assert_false(hud.map_open, "B로 지도 닫기")
	hud._unhandled_input(_pad(JOY_BUTTON_DPAD_LEFT))
	assert_gt(hud.crew._held, -0.5, "십자 왼쪽 = 동료 부르기")
	hud._unhandled_input(_pad(JOY_BUTTON_DPAD_LEFT, false))
	assert_lt(hud.crew._held, 0.0)
	for id: String in ["building_plan", "hammer"]:
		player.inventory.add_item(id, 1)
	player.build._unhandled_input(_pad(JOY_BUTTON_DPAD_DOWN))
	assert_eq(player.build.mode, BuildMode.Mode.PLAN, "한 번: 설계도")
	hud._unhandled_input(_pad(JOY_BUTTON_DPAD_RIGHT))
	hud._unhandled_input(_pad(JOY_BUTTON_DPAD_LEFT))
	assert_false(hud.map_open or hud.crew._held >= 0.0, "설계도를 들면 십자키는 회전·목록")
	player.build._unhandled_input(_pad(JOY_BUTTON_DPAD_DOWN))
	assert_eq(player.build.mode, BuildMode.Mode.HAMMER, "두 번: 망치")
	player.build._unhandled_input(_pad(JOY_BUTTON_DPAD_DOWN))
	assert_eq(player.build.mode, BuildMode.Mode.OFF, "세 번: 넣기")
	player.inventory.remove_item("building_plan", 1)
	player.build._unhandled_input(_pad(JOY_BUTTON_DPAD_DOWN))
	assert_eq(player.build.mode, BuildMode.Mode.HAMMER, "설계도가 없으면 바로 망치")
	player.build._unhandled_input(_pad(JOY_BUTTON_DPAD_DOWN))

	player.inventory.add_item("wood", 7)
	hud.set_inventory_open(true)
	var from := range(player.inventory.slot_count).filter(func(i: int) -> bool: return (player.inventory.get_slot(i) if player.inventory.get_slot(i) != null else {}).get("id", "") == "wood")[0] as int
	hud.bag.inv_list.select(from)
	hud._unhandled_input(_pad(JOY_BUTTON_RIGHT_SHOULDER))
	assert_eq(player.inventory.get_slot(0)["id"], "wood", "RB: 첫 빠른 칸으로")
	hud._unhandled_input(_pad(JOY_BUTTON_RIGHT_SHOULDER))
	assert_eq(player.inventory.get_slot(1)["id"], "wood", "RB: 다음 빠른 칸으로")
	hud._unhandled_input(_pad(JOY_BUTTON_X))
	assert_eq(player.inventory.count_item("wood"), 0, "X: 고른 것 버리기")
	hud._unhandled_input(_pad(JOY_BUTTON_DPAD_RIGHT))
	assert_true(hud.inventory_open and not hud.map_open, "창에서 십자키는 고르기")


func test_hints_follow_the_device_in_hand() -> void:
	var hud: Hud = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(1)
	hud._on_focus_changed("[E] 문 열기")
	hud._input(_pad(JOY_BUTTON_A))
	assert_eq(hud._prompt.text, "[X] 문 열기", "패드를 잡으면 바라보던 것의 단추도 바뀜")
	hud._on_focus_changed("[좌클릭] 나무 베기 (남은 양 3)")
	assert_eq(hud._prompt.text, "[RT] 나무 베기 (남은 양 3)")
	player.tech.start_new()
	player.objectives.start_new()
	assert_true(player.objectives.display_text().contains("RT") and not player.objectives.display_text().contains("좌클릭"), player.objectives.display_text())
	assert_true(hud.get_help_text().contains("십자 오른쪽 지도"), hud.get_help_text())
	assert_eq(InputSetup.device_words("Right-click to split · wheel"), "LT to split · LB/RB")
	var drift := InputEventJoypadMotion.new()
	drift.axis = JOY_AXIS_LEFT_X
	drift.axis_value = 0.12
	var key := InputEventKey.new()
	key.physical_keycode = KEY_W
	key.pressed = true
	hud._input(key)
	assert_eq(hud._prompt.text, "[좌클릭] 나무 베기 (남은 양 3)", "키보드로 돌아옴")
	hud._input(drift)
	assert_false(InputSetup.on_pad, "스틱이 살짝 흔들린 것은 세지 않음")
	assert_true(hud.get_help_text().begins_with("WASD"))


## 창이 열려 있으면 알림은 창 밖의 빈 곳에만 나오고, 숨은 것은 창을 닫으면 나온다.
func test_notes_stay_off_open_panels() -> void:
	arena.add_child(ChunkManager.new())  # 지도가 있는 섬
	arena.add_child(load("res://game/world/dynamic_pickups.gd").new())
	var hud: Hud = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(2)
	player.tech.start_new()
	for i in 4:
		hud.show_notification("알림 %d: 샘의 침대가 없어져 일을 멈췄습니다. 빈 침대를 놓아 주세요. 그리고 조금 더 긴 글" % i)
	await process_frames(2)
	assert_eq(hud.notes.get_children().filter(func(l: Label) -> bool: return l.visible).size(), 4, "평소에는 모두 보임")
	var shown := func() -> Array: return hud.notes.get_children().filter(func(l: Label) -> bool: return l.visible)
	for open: Array in [["가방", func() -> void: hud.set_inventory_open(true), hud.bag.gear_panel], ["제작", func() -> void: hud.set_crafting_open(true), hud._craft_panel], ["지도", func() -> void: hud.set_map_open(true), hud.map_screen]]:
		(open[1] as Callable).call()
		await process_frames(3)
		var list: Array = shown.call()
		assert_gt(list.size(), 0, "%s: 새 알림은 보임" % open[0])
		for l: Label in list:
			assert_false(l.get_global_rect().intersects((open[2] as Control).get_global_rect()), "%s 창과 알림: %s / %s" % [open[0], l.get_global_rect(), (open[2] as Control).get_global_rect()])
	hud.set_map_open(false)
	hud.set_crafting_open(true, true)
	await process_frames(3)
	assert_eq(shown.call().size(), 1, "기술 나무: 제목 줄에 한 줄")
	assert_eq((shown.call()[0] as Label).get_line_count(), 1)
	assert_true((shown.call()[0] as Label).text.begins_with("알림 3"), "가장 새것")
	hud.set_crafting_open(false)
	await process_frames(2)
	assert_eq(shown.call().size(), 4, "닫으면 숨었던 것도 나옴")
