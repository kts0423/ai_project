## 화면 한 장을 그리는 데 드는 시간을 품질 단계마다 잰다(개발용, 게임에 포함 안 됨). 같은 자리·시각·날씨.
## 실행: godot --path . --resolution 960x540 res://tools/bench_look.tscn -- [--q=low,medium,high] [--frames=12]
extends Node


func _ready() -> void:
	var qs: PackedStringArray = ["low", "medium", "high"]
	var frames := 12
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--q="):
			qs = arg.substr(4).split(",")
		elif arg.begins_with("--frames="):
			frames = int(arg.substr(9))
	Settings.reset_to_defaults()
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(10.0)
	WorldTime.force_weather("clear")
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	var player: Player = world.get_node("Player")
	player.use_device_input = false
	player.rotation.y = deg_to_rad(150)
	var vp := get_viewport().get_viewport_rid()
	RenderingServer.viewport_set_measure_render_time(vp, true)
	for q in qs:
		Settings.set_value("quality", q)
		for i in 100:
			await get_tree().physics_frame
		while world._grass_near_built() == 0:
			await get_tree().process_frame
		var sum := 0.0
		for i in frames + 2:
			await get_tree().process_frame
			await RenderingServer.frame_post_draw
			if i >= 2:
				sum += RenderingServer.viewport_get_measured_render_time_gpu(vp)
		print("bench %s gpu_ms=%.1f draws=%d prims=%d" % [q, sum / frames, Performance.get_monitor(Performance.RENDER_TOTAL_DRAW_CALLS_IN_FRAME), Performance.get_monitor(Performance.RENDER_TOTAL_PRIMITIVES_IN_FRAME)])
	get_tree().quit()
