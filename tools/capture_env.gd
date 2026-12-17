## 낮/밤·날씨 화면 확인용 캡처(개발용).
extends Node

var out_dir := "user://captures"


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	var world: Node = load("res://game/world/test_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	var player: Player = world.get_node("Player")
	player.use_device_input = false
	player.global_position = Vector3(8, 0.1, 0)
	player.rotation.y = deg_to_rad(-90)
	var ctl := world.get_node("EnvironmentController")
	for spec in [[7.0, "clear"], [12.0, "clear"], [18.6, "clear"], [23.0, "clear"], [12.0, "fog"], [15.0, "rain"]]:
		WorldTime.set_hour(spec[0])
		WorldTime.force_weather(spec[1])
		ctl.apply_now()
		await _frames(40)
		await _shot("env_%04.1f_%s" % [spec[0], spec[1]])
	print("CAPTURE_DONE")
	get_tree().quit(0)


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _shot(name: String) -> void:
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out_dir, name])
