extends TestCase
## v0.25 그래픽 품질 단계(낮음·보통·높음·사용자 지정), 3D 해상도 배율·FSR, 저사양 GPU 첫 실행 자동 "낮음".

const TEST_CFG := "user://unit_test_quality.cfg"
var _saved_values: Dictionary
var _saved_checked: bool
var _saved_applied: bool


func before_each() -> void:
	_saved_values = Settings.values.duplicate()
	_saved_checked = Settings.auto_quality_checked
	_saved_applied = Settings.auto_quality_applied
	Settings.path = TEST_CFG
	Settings.reset_to_defaults()


func after_each() -> void:
	Settings.values = _saved_values
	Settings.auto_quality_checked = _saved_checked
	Settings.auto_quality_applied = _saved_applied
	Settings.path = "user://settings_test_run.cfg"
	Settings.apply()
	if FileAccess.file_exists(TEST_CFG):
		DirAccess.remove_absolute(TEST_CFG)


func test_defaults_are_high_like_before() -> void:
	assert_eq(Settings.quality(), "high", "기본값 = 높음(예전 기본과 같음)")
	assert_eq(Settings.get_value("quality"), "high")
	assert_almost(float(Settings.get_value("render_scale")), 1.0, 0.0001)
	assert_eq(Settings.get_value("shadows"), true)
	assert_eq(Settings.get_value("view_radius"), 3)
	assert_eq(Settings.get_value("grass"), 3)
	assert_eq(Settings.get_value("effects"), 2)
	Settings.apply_quality("low")
	Settings.reset_to_defaults()
	assert_almost(float(Settings.get_value("render_scale")), 1.0, 0.0001, "기본값 되돌리기는 3D 해상도도")
	assert_eq(Settings.quality(), "high")


func test_presets_set_values_and_custom_detection() -> void:
	Settings.apply_quality("low")
	assert_eq(Settings.get_value("shadows"), false)
	assert_eq(Settings.get_value("view_radius"), 2)
	assert_eq(Settings.get_value("grass"), 1)
	assert_eq(Settings.get_value("effects"), 0)
	assert_almost(float(Settings.get_value("render_scale")), 0.75, 0.0001)
	assert_eq(Settings.quality(), "low")
	Settings.set_value("quality", "medium")
	assert_eq(Settings.get_value("shadows"), true)
	assert_eq(Settings.get_value("grass"), 2)
	assert_eq(Settings.get_value("effects"), 1)
	assert_almost(float(Settings.get_value("render_scale")), 0.85, 0.0001)
	assert_eq(Settings.quality(), "medium")
	Settings.set_value("shadows", false)
	assert_eq(Settings.quality(), "custom", "하나만 바꾸면 사용자 지정")
	Settings.set_value("quality", "custom")
	assert_eq(Settings.get_value("shadows"), false, "사용자 지정을 골라도 값은 그대로")
	Settings.set_value("quality", "nope")
	assert_eq(Settings.quality(), "custom", "모르는 이름은 무시")
	Settings.set_value("quality", "high")
	assert_eq(Settings.quality(), "high")
	assert_eq(Settings.get_value("shadows"), true)


func test_render_scale_snaps_and_reaches_viewport() -> void:
	Settings.set_value("render_scale", 0.7)
	assert_almost(float(Settings.get_value("render_scale")), 0.75, 0.0001, "가까운 선택지로")
	Settings.set_value("render_scale", 0.1)
	assert_almost(float(Settings.get_value("render_scale")), 0.6, 0.0001, "가장 낮은 선택지")
	Settings.set_value("render_scale", 5.0)
	assert_almost(float(Settings.get_value("render_scale")), 1.0, 0.0001, "1보다 크게(과표본)는 안 함")
	Settings.set_value("render_scale", 0.75)
	var vp := get_tree().root
	assert_almost(vp.scaling_3d_scale, 0.75, 0.0001, "화면(뷰포트) 3D 배율에 반영")
	var forward := RenderingServer.get_current_rendering_method() == "forward_plus"
	assert_eq(Settings.uses_fsr(), forward, "FSR은 Forward+에서만")
	assert_eq(vp.scaling_3d_mode, Viewport.SCALING_3D_MODE_FSR if forward else Viewport.SCALING_3D_MODE_BILINEAR)
	Settings.set_value("fsr", false)
	assert_false(Settings.uses_fsr())
	assert_eq(vp.scaling_3d_mode, Viewport.SCALING_3D_MODE_BILINEAR, "FSR 끄면 단순 확대")
	Settings.set_value("fsr", true)
	Settings.set_value("render_scale", 1.0)
	assert_false(Settings.uses_fsr(), "100%면 확대 안 함")
	assert_almost(vp.scaling_3d_scale, 1.0, 0.0001)


func test_low_end_gpu_detection() -> void:
	assert_true(Settings.is_low_end_gpu(RenderingDevice.DEVICE_TYPE_INTEGRATED_GPU, "Intel(R) Iris(R) Xe Graphics"), "내장 그래픽")
	assert_true(Settings.is_low_end_gpu(RenderingDevice.DEVICE_TYPE_CPU, "llvmpipe"), "소프트웨어 렌더러")
	assert_false(Settings.is_low_end_gpu(RenderingDevice.DEVICE_TYPE_DISCRETE_GPU, "NVIDIA GeForce RTX 3060"), "외장 그래픽")
	assert_false(Settings.is_low_end_gpu(RenderingDevice.DEVICE_TYPE_DISCRETE_GPU, "Intel(R) Arc(TM) A770 Graphics"), "인텔 외장")
	assert_true(Settings.is_low_end_gpu(RenderingDevice.DEVICE_TYPE_OTHER, "Intel(R) Iris(R) Xe Graphics"), "종류를 모르면(OpenGL) 이름으로")
	assert_false(Settings.is_low_end_gpu(RenderingDevice.DEVICE_TYPE_OTHER, "Intel(R) Arc(TM) A750"), "Arc는 외장")
	assert_false(Settings.is_low_end_gpu(RenderingDevice.DEVICE_TYPE_OTHER, "AMD Radeon RX 6600"))
	assert_true(Settings.is_low_end_gpu(RenderingDevice.DEVICE_TYPE_INTEGRATED_GPU, "AMD Radeon(TM) Graphics"), "AMD 내장도 종류로")
	assert_false(Settings.is_low_end_gpu(RenderingDevice.DEVICE_TYPE_DISCRETE_GPU, "Intel(R) Iris(R) Xe MAX Graphics"), "종류가 외장이면 이름이 Intel이어도 외장")


func test_start_quality_by_adapter() -> void:
	var igpu := RenderingDevice.DEVICE_TYPE_INTEGRATED_GPU
	for n: String in ["Intel(R) Iris(R) Xe Graphics", "Intel(R) Arc(TM) Graphics", "AMD Radeon 780M Graphics"]:
		assert_eq(Settings.start_quality(igpu, n), "medium", n)
	for n: String in ["Intel(R) UHD Graphics 620", "Intel(R) Iris(R) Plus Graphics", "AMD Radeon(TM) Graphics"]:
		assert_eq(Settings.start_quality(igpu, n), "low", n)
	assert_eq(Settings.start_quality(RenderingDevice.DEVICE_TYPE_CPU, "llvmpipe"), "low")
	assert_eq(Settings.start_quality(RenderingDevice.DEVICE_TYPE_DISCRETE_GPU, "NVIDIA GeForce RTX 4060"), "high")


func test_auto_quality_once_on_low_end_with_default_graphics() -> void:
	Settings.auto_quality_checked = false
	assert_true(Settings._auto_quality(RenderingDevice.DEVICE_TYPE_INTEGRATED_GPU, "Intel(R) Iris(R) Xe Graphics"), "내장 그래픽 + 기본값 → 단계 낮춤")
	assert_eq(Settings.quality(), "medium")
	assert_true(Settings.auto_quality_applied)
	assert_true(Settings.auto_quality_checked)
	# 한 번만: 사용자가 높음으로 되돌리면 다시 낮추지 않는다
	Settings.set_value("quality", "high")
	assert_false(Settings._auto_quality(RenderingDevice.DEVICE_TYPE_INTEGRATED_GPU, "Intel(R) Iris(R) Xe Graphics"))
	assert_eq(Settings.quality(), "high")
	# 파일에 판단 기록이 남아 다음 실행에도 다시 안 함
	var fresh_checked := Settings.auto_quality_checked
	Settings.auto_quality_checked = false
	assert_eq(Settings.load_file(), OK)
	assert_true(Settings.auto_quality_checked and fresh_checked, "settings.cfg [meta] auto_quality")


func test_auto_quality_keeps_custom_and_discrete() -> void:
	Settings.auto_quality_checked = false
	Settings.set_value("grass", 1)
	assert_eq(Settings.quality(), "custom")
	assert_false(Settings._auto_quality(RenderingDevice.DEVICE_TYPE_INTEGRATED_GPU, "Intel(R) UHD Graphics"), "직접 바꾼 값은 그대로")
	assert_eq(Settings.get_value("grass"), 1)
	assert_true(Settings.auto_quality_checked)
	Settings.reset_to_defaults()
	Settings.auto_quality_checked = false
	assert_false(Settings._auto_quality(RenderingDevice.DEVICE_TYPE_DISCRETE_GPU, "NVIDIA GeForce RTX 4060"), "외장 그래픽은 높음 유지")
	assert_eq(Settings.quality(), "high")
	assert_false(Settings.auto_quality_applied)


func test_settings_panel_quality_and_scale_controls() -> void:
	var sp := SettingsPanel.new()
	add_child(sp)
	await get_tree().process_frame
	var q := sp.control_for("quality") as OptionButton
	var rs := sp.control_for("render_scale") as OptionButton
	assert_true(q != null and rs != null and sp.control_for("fsr") is CheckBox, "품질·3D 해상도·FSR 칸")
	assert_eq(q.get_item_metadata(q.selected), "high", "처음엔 높음 표시")
	q.select(0)
	q.item_selected.emit(0)
	assert_eq(Settings.quality(), "low", "낮음 고르기")
	assert_almost(float(rs.get_item_metadata(rs.selected)), 0.75, 0.0001, "3D 해상도 칸도 75%로 다시 표시")
	assert_false((sp.control_for("shadows") as CheckBox).button_pressed, "그림자 칸도 꺼짐 표시")
	(sp.control_for("shadows") as CheckBox).button_pressed = true
	assert_eq(q.get_item_metadata(q.selected), "custom", "하나 바꾸면 사용자 지정 표시")
	rs.select(1)
	rs.item_selected.emit(1)
	assert_almost(float(Settings.get_value("render_scale")), 0.85, 0.0001)
	sp.queue_free()


func test_hud_info_shows_3d_resolution() -> void:
	var world: Node3D = load("res://game/world/test_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	await physics_frames(3)
	var hud: Node = world.get_node("HUD")
	Settings.set_value("render_scale", 0.6)
	hud.debug_visible = true
	await process_frames(2)
	var text: String = hud._debug.text
	assert_true(text.contains("3D 해상도 60%"), text)
	assert_true(text.contains("FSR") if Settings.uses_fsr() else text.contains("단순 확대"), text)
	world.queue_free()
	await process_frames(1)


func test_main_menu_notes_auto_low_quality() -> void:
	Settings.auto_quality_applied = true
	Settings.apply_quality("low")
	var menu: Control = load("res://game/ui/main_menu.tscn").instantiate()
	add_child(menu)
	var note := menu.find_child("AutoQualityNote", true, false) as Label
	assert_true(note != null and note.text.contains("낮음"), "자동으로 낮췄다고 알림")
	menu.queue_free()
	Settings.apply_quality("medium")
	menu = load("res://game/ui/main_menu.tscn").instantiate()
	add_child(menu)
	note = menu.find_child("AutoQualityNote", true, false) as Label
	assert_true(note != null and note.text.contains("보통"), "보통으로 시작했다고 알림")
	menu.queue_free()
	Settings.auto_quality_applied = false
	var menu2: Control = load("res://game/ui/main_menu.tscn").instantiate()
	add_child(menu2)
	assert_true(menu2.find_child("AutoQualityNote", true, false) == null, "평소엔 알림 없음")
	menu2.queue_free()
	await process_frames(1)


## v0.49까지의 설정 파일: 저장된 값이 예전 단계와 같으면 같은 이름의 새 단계로, 직접 고른 값은 그대로.
func test_old_settings_file_moves_to_new_presets() -> void:
	for q: String in Settings.OLD_PRESETS:
		var cf := ConfigFile.new()
		for k: String in Settings.OLD_PRESETS[q]:
			cf.set_value("settings", k, Settings.OLD_PRESETS[q][k])
		assert_eq(cf.save(TEST_CFG), OK)
		Settings.reset_to_defaults()
		assert_eq(Settings.load_file(), OK)
		assert_eq(Settings.quality(), q, "예전 %s = 새 %s" % [q, q])
	var own := ConfigFile.new()
	own.set_value("settings", "shadows", false)
	own.set_value("settings", "grass", 0)
	assert_eq(own.save(TEST_CFG), OK)
	Settings.reset_to_defaults()
	assert_eq(Settings.load_file(), OK)
	assert_eq(Settings.get_value("grass"), 0, "직접 끈 풀은 그대로")
	assert_eq(Settings.get_value("effects"), 0, "그림자를 껐다면 화면 효과도 끔")
