## 렌더링 확인용 스크린샷 도구(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture.tscn -- --out=/경로
extends Node

var out_dir := "user://captures"


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	var world: Node = load("res://game/world/test_world.tscn").instantiate()
	add_child(world)
	var player: Player = world.get_node("Player")
	player.use_device_input = false
	var hud: CanvasLayer = world.get_node("HUD")
	await _frames(90)
	await _shot("01_start")
	# 나무 쪽으로 돌아서 바라보기
	var target: Node3D = world.get_node("Pickups/p_wood_1")
	var to := target.global_position - player.global_position
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = -0.55
	player.move_input = Vector2(0, 1)
	for i in 240:
		await get_tree().physics_frame
		if player.get_focused() == target:
			break
	player.move_input = Vector2.ZERO
	await _frames(10)
	await _shot("02_focus_pickup")
	player.try_interact()
	await _frames(10)
	await _shot("03_after_pickup")
	hud.set_inventory_open(true)
	await _frames(10)
	await _shot("04_inventory")
	hud.set_inventory_open(false)
	player.rotation.y = deg_to_rad(200)
	player.head.rotation.x = -0.1
	await _frames(30)
	await _shot("05_world_view")
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	get_tree().quit(0)


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _shot(name: String) -> void:
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png("%s/%s.png" % [out_dir, name])
