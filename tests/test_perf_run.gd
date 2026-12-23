extends TestCase
## 성능 측정(PerfRun·DrawCuts): 실행 옵션, 사용자의 설정을 건드리지 않기, 요소를 뺐다가 그대로 되돌리기, 재는 자리.

var _saved: Dictionary
var _path := ""


func before_each() -> void:
	_saved = Settings.values.duplicate()
	_path = Settings.path


func after_each() -> void:
	Settings.path = _path
	Settings.values = _saved
	Settings.apply()


func test_not_requested_in_a_normal_run() -> void:
	assert_false(PerfRun.requested(), "옵션 없이는 돌지 않는다")


func test_scratch_file_keeps_user_settings_file() -> void:
	Settings.set_value("fov", 88.0)
	Settings.use_scratch_file()
	assert_true(Settings.path != _path and Settings.path != Settings.PATH, "다른 파일에 쓴다")
	assert_almost(float(Settings.get_value("fov")), float(Settings.DEFAULTS["fov"]), 0.001, "기본값에서 잰다")


func test_medians() -> void:
	var rows := [PackedFloat32Array([1, 2, 3, 4]), PackedFloat32Array([9, 2, 1, 4]), PackedFloat32Array([5, 8, 2, 4])]
	assert_eq(PerfRun._medians(rows), [5.0, 2.0, 2.0, 4.0])
	assert_eq(PerfRun._medians([]), [0.0, 0.0, 0.0, 0.0], "잰 것이 없어도 멈추지 않는다")


func test_cuts_are_undone() -> void:
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	world.set("autosave_sec", 0.0)
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	await physics_frames(3)
	var env: Environment = world.get_node("EnvironmentController").env
	var was := [env.background_mode, env.glow_enabled, get_viewport().scaling_3d_scale, get_viewport().disable_3d, bool(Settings.get_value("shadows"))]
	var cm: Node = world.get_node("ChunkManager")
	var shown := func() -> int: return cm.find_children("*", "Node3D", true, false).filter(func(n: Node) -> bool: return (n as Node3D).visible).size()
	var count: int = shown.call()
	for cut: String in PerfRun.CUTS:
		var undo := DrawCuts.apply(world, cut)
		if cut in ["ground", "far_land"]:
			assert_lt(shown.call(), count, "%s를 숨겼다" % cut)
		undo.call()
	assert_eq(shown.call(), count, "숨긴 것을 모두 되돌렸다")
	assert_eq([env.background_mode, env.glow_enabled, get_viewport().scaling_3d_scale, get_viewport().disable_3d, bool(Settings.get_value("shadows"))], was, "설정도 그대로")
	for spot: Array in PerfRun.SPOTS:
		var at := DrawCuts.stand(cm.gen, Vector3.ZERO, spot[0])
		assert_gt((at[0] as Vector3).y, cm.gen.island.sea - 1.0, "%s: 물속이 아님" % spot[0])
	world.queue_free()
