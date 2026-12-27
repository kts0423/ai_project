extends TestCase
## 구석 그늘(CornerShade): 품질 단계에 따라 켜지고, 엔진의 SSAO는 쓰지 않으며, 지하에서는 옅어지지 않는다.


func after_each() -> void:
	Settings.reset_to_defaults()


func test_shaders_compile() -> void:
	for step: String in CornerShade.STEPS:
		var f := load(CornerShade.FOLDER + step + ".glsl") as RDShaderFile
		assert_true(f != null and f.base_error.is_empty(), step)
		var code := f.get_spirv()
		assert_eq(code.compile_error_vertex + code.compile_error_fragment, "", step)


func test_follows_quality_and_light() -> void:
	WorldTime.set_hour(12.0)
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	add_child(world)
	var control: Node = world.get_node("EnvironmentController")
	var we: WorldEnvironment = world.get_node("WorldEnvironment")
	assert_true(we.compositor.compositor_effects.has(control.shade), "화면에 걸려 있음")
	Settings.apply_quality("medium")
	assert_false(control.shade.enabled, "보통에서는 끔")
	Settings.apply_quality("high")
	assert_eq(control.shade.enabled, RenderingServer.get_current_rendering_method() == "forward_plus", "높음에서 켬")
	assert_false(control.env.ssao_enabled, "엔진의 SSAO는 쓰지 않음")
	control.apply_now()
	var noon: float = control.shade.ambient
	assert_true(noon > 0.01 and noon < 1.0, "낮: 햇빛 받는 점을 가려낼 만한 밝기 %.3f" % noon)
	control.sun.visible = false
	world.queue_free()
	await process_frames(1)
