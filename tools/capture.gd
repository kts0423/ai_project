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
	world.get_node("ZombieSpawner").enabled = false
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
	hud.set_inventory_open(true)
	await _frames(10)
	await _shot("03_inventory")
	hud.set_inventory_open(false)
	# 숲 쪽 바라보기 + 좀비 3종 배치
	player.global_position = Vector3(8, 0.1, 0)
	player.rotation.y = deg_to_rad(-90)
	player.head.rotation.x = -0.05
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	var zs := [sp.spawn("walker", Vector3(14, 0.05, -2)), sp.spawn("runner", Vector3(17, 0.05, 2)), sp.spawn("brute", Vector3(20, 0.05, -1))]
	for z: Zombie in zs:
		z.face(player.global_position)
		z.set_physics_process(false)
	player.inventory.add_item("pipe", 1)
	GameCommands.items.request_equip(player, "pipe")
	player.stats.health = 64.0
	player.stats.hunger = 71.0
	player.stats.thirst = 38.0
	player.stats.stamina = 55.0
	player.stats.bleeding = true
	await _frames(30)
	await _shot("04_zombies")
	player.inventory.add_item("wood", 10)
	player.inventory.add_item("stone", 3)
	player.inventory.add_item("cloth", 2)
	hud.set_crafting_open(true)
	await _frames(10)
	await _shot("05_crafting")
	hud.set_crafting_open(false)
	player.apply_damage(500.0)
	await _frames(10)
	await _shot("06_death")
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	get_tree().quit(0)


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _shot(name: String) -> void:
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png("%s/%s.png" % [out_dir, name])
