## v0.28: 시험용 기능(F7 즉시 습격, 시작할 때 F3 정보)은 개발 실행이나 `-- --dev`일 때만.
extends TestCase

var arena: Node3D
var director: RaidDirector


func before_each() -> void:
	DevMode.forced = null
	var a := TestHelpers.make_nav_arena(self, [], 60.0)
	arena = a["root"]
	a["spawner"].enabled = false
	director = RaidDirector.new()
	director.enabled = false
	arena.add_child(director)
	WorldTime.day = 1
	WorldTime.set_hour(10.0)
	await physics_frames(3)


func after_each() -> void:
	DevMode.forced = null


func _key(code: int) -> InputEventKey:
	var ev := InputEventKey.new()
	ev.physical_keycode = code
	ev.pressed = true
	return ev


func test_decide_by_export_and_args() -> void:
	assert_true(DevMode.decide(false, PackedStringArray()), "에디터·시험 실행은 켜짐")
	assert_false(DevMode.decide(true, PackedStringArray()), "내보낸 게임은 꺼짐")
	assert_true(DevMode.decide(true, PackedStringArray(["--dev"])), "내보낸 게임 + --dev는 켜짐")
	assert_false(DevMode.decide(true, PackedStringArray(["--selfcheck", "--lang=en"])), "다른 실행 옵션으로는 안 켜짐")
	assert_false(DevMode.decide(true, PackedStringArray(["--developer"])), "비슷한 이름도 안 켜짐")


func test_tests_run_in_dev_mode() -> void:
	assert_false(OS.has_feature("template"), "자동 시험은 내보내지 않은 실행")
	assert_true(DevMode.enabled(), "그래서 시험에서는 켜짐")
	DevMode.forced = false
	assert_false(DevMode.enabled(), "forced로 끌 수 있음")


func test_f7_ignored_when_off() -> void:
	DevMode.forced = false
	director._unhandled_input(_key(KEY_F7))
	await physics_frames(2)
	assert_false(director.active, "출시 실행에서는 F7로 습격이 시작되지 않음")
	assert_eq(director.waves_spawned, 0)


func test_f7_starts_raid_when_on() -> void:
	DevMode.forced = true
	director._unhandled_input(_key(KEY_F7))
	await physics_frames(2)
	assert_true(director.active, "개발 실행에서는 F7로 바로 습격")


func test_hud_info_hidden_at_start_when_off() -> void:
	DevMode.forced = false
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(1)
	assert_false(hud.debug_visible, "출시 실행: F3 정보 숨긴 채 시작")
	assert_false(hud._debug.visible)
	hud._unhandled_input(_key(KEY_F3))
	assert_true(hud.debug_visible and hud._debug.visible, "F3으로는 여전히 켤 수 있음")
	await process_frames(2)
	assert_true(str(hud._debug.text).begins_with("FPS "), str(hud._debug.text))
	hud.queue_free()


func test_hud_info_shown_at_start_when_on() -> void:
	DevMode.forced = true
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(1)
	assert_true(hud.debug_visible and hud._debug.visible, "개발 실행: F3 정보 보이며 시작")
	hud.queue_free()


func test_dev_launcher_passes_dev_flag() -> void:
	var bat := FileAccess.get_file_as_string("res://tools/dist/run_dev.bat")
	assert_true(bat.contains("ZSGame.exe\" -- --dev"), bat)
	var steam := FileAccess.get_file_as_string("res://tools/steam/stage_windows.sh")
	assert_false(steam.contains("run_dev.bat"), "Steam 배포 파일에는 시험용 실행 파일을 넣지 않음")
