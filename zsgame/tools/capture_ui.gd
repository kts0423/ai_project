## 메뉴·효과·애니메이션 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_ui.tscn -- --out=/경로
extends Node

var out_dir := "user://captures"


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(15.0)
	WorldTime.force_weather("clear")
	var menu: Control = load("res://game/ui/main_menu.tscn").instantiate()
	add_child(menu)
	await _frames(10)
	await _shot("ui_01_main_menu")
	menu._on_settings()
	await _frames(5)
	await _shot("ui_02_settings")
	menu.settings.show_keys()
	Settings.reset_keys()  # 개발 PC 설정과 무관하게 기본 키에서
	Settings.set_key("jump", KEY_E)  # 겹침 경고 표시 확인용
	menu.settings.start_wait("interact")
	await _frames(5)
	await _shot("ui_02b_settings_keys")
	Settings.reset_keys()
	menu.settings.show_main()
	menu.queue_free()
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	(world.get_node("RaidDirector") as RaidDirector).enabled = false
	add_child(world)
	var player: Player = world.get_node("Player")
	player.use_device_input = false
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0)
	world.get_node("EnvironmentController").apply_now()
	await _frames(120)
	var pm: PauseMenu = world.get_node("PauseMenu")
	pm.open()
	await _frames(5)
	await _shot("ui_03_pause")
	pm.close()
	# 좀비 걷는 모습 + 맞을 때 피
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	var base := player.global_position
	var zs: Array = []
	for i in 3:
		var z := sp.spawn(["walker", "runner", "bloater"][i], base + Vector3(-2.5 + i * 2.5, 0.1, -7.0), 500 + i)
		z.go_investigate(base + Vector3(0, 0, -1.0))
		zs.append(z)
	player.rotation.y = 0.0
	player.head.rotation.x = -0.12
	for i in 40:
		await get_tree().physics_frame
	await _shot("ui_04_zombies_walking")
	# 옆에서 본 모습(팔을 앞으로 뻗고 걷는지)
	for z: Zombie in zs:
		z.visible = false
		z.set_physics_process(false)
	var side := sp.spawn("walker", base + Vector3(-3.5, 0.1, -6.0), 510)
	side.go_investigate(base + Vector3(14.0, 0, -6.0))  # 플레이어가 시야각 밖(옆)에 있게 가로질러 감
	for i in 45:
		await get_tree().physics_frame
	await _shot("ui_04b_zombie_side")
	side.deactivate()
	for z: Zombie in zs:
		z.visible = true
		z.set_physics_process(true)
	# 효과는 느린 화면으로 찍는다(소프트웨어 렌더러는 한 프레임이 길어 입자가 금방 사라짐)
	Engine.time_scale = 0.05
	var front: Zombie = zs[0]
	front.global_position = base + Vector3(0.5, 0.1, -1.4)
	front.set_physics_process(false)
	player.rotation.y = atan2(-0.5, 1.4)
	await _frames(2)
	print("HIT ", player.try_attack())
	await _frames(2)
	await _shot("ui_05_hit_blood")
	# 지으면 먼지
	player.inventory.add_item("wood", 40)
	var q := PhysicsRayQueryParameters3D.create(base + Vector3(4.5, 20, -1), base + Vector3(4.5, -20, -1), 1)
	var hit := world.get_world_3d().direct_space_state.intersect_ray(q)
	var res := GameCommands.build.request_place(player, "foundation", hit)
	print("PLACE ", res.get("ok"), " ", res.get("reason"))
	player.rotation.y = atan2(-4.5, 1.0)
	await _frames(4)
	await _shot("ui_06_build_dust")
	# 자폭꾼 폭발
	var b: Zombie = zs[2]
	for z: Zombie in zs:
		if z != b:
			z.deactivate()
	b.global_position = base + Vector3(0, 0.1, -9.0)
	player.rotation.y = 0.0
	player.head.rotation.x = 0.0
	b.explode()
	await _frames(3)
	await _shot("ui_07_explosion")
	Engine.time_scale = 1.0
	print("FX ", Fx.burst_count, " SFX ", Sfx.play_count)
	print("CAPTURE_DONE")
	Sfx.quit_game(0)


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _shot(name: String) -> void:
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out_dir, name])
	print("shot ", name)
