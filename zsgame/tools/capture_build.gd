## 건축 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_build.tscn -- --out=/경로
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var bs: BuildingSystem


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(11.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	bs = world.get_node("BuildingSystem")
	world.get_node("EnvironmentController").apply_now()
	await _frames(120)
	player.inventory.add_item("wood", 400)
	player.inventory.add_item("stone", 200)
	player.inventory.add_item("scrap_metal", 120)
	# 1) 미리보기(초록)
	player.global_position = Vector3(-6.5, 0.05, -2.0)
	player.rotation.y = deg_to_rad(20)
	player.head.rotation.x = -0.42
	player.build.set_active(true)
	player.build.select(0)
	await _frames(20)
	await _shot("bd_01_ghost_ok")
	# 2) 기지 짓기: 2x2 토대, 벽, 문, 창문, 바닥(3칸), 계단
	var c0 := Vector3(-9.0, 0, -9.0)
	var f00 := _found(c0)
	var f10 := _snap("foundation", f00, f00.global_position + Vector3(1.4, 0, 0))
	var f01 := _snap("foundation", f00, f00.global_position + Vector3(0, 0, 1.4))
	var f11 := _snap("foundation", f10, f10.global_position + Vector3(0, 0, 1.4))
	var outside := c0 + Vector3(1.5, 0, 1.5)
	var walls: Array[StructurePiece] = []
	for spec: Array in [[f01, Vector3(0, 0, 1.4), "doorway"], [f11, Vector3(0, 0, 1.4), "window"],
			[f00, Vector3(0, 0, -1.4), "wall"], [f10, Vector3(0, 0, -1.4), "wall"],
			[f00, Vector3(-1.4, 0, 0), "wall"], [f01, Vector3(-1.4, 0, 0), "window"],
			[f10, Vector3(1.4, 0, 0), "wall"], [f11, Vector3(1.4, 0, 0), "wall"]]:
		var f: StructurePiece = spec[0]
		var away: Vector3 = (f.global_position + spec[1] - outside).normalized() * 20.0
		walls.append(_snap(spec[2], f, f.global_position + spec[1] + Vector3(0, 0.1, 0), outside + away))
	var door := _snap("door", walls[0], walls[0].global_position + Vector3(0.1, 1.0, 0), walls[0].global_position + Vector3(0, 0, 6))
	_snap("stairs", f10, f10.global_position + Vector3(0, 0.05, 0), f10.global_position + Vector3(0, 0, 8))
	for w in [walls[2], walls[4], walls[5]]:
		_snap("floor", w, w.global_position + Vector3(0, 3.0, 0) + (outside - w.global_position).normalized() * 0.8)
	for i in walls.size():
		if i % 2 == 0:
			GameCommands.build.request_upgrade(player, walls[i]) if player.global_position.distance_to(walls[i].global_position) < 7 else walls[i].set_tier("stone")
	walls[2].set_tier("metal")
	walls[3].set_tier("metal")
	door.set_tier("metal")
	player.global_position = Vector3(-2.0, 0.05, 0.5)
	await _frames(2)
	_place_free("spikes", Vector3(-7.5, 0, -2.5), 0.0)
	_place_free("spikes", Vector3(-11.0, 0, -3.5), 0.4)
	player.build.set_active(false)
	player.global_position = Vector3(-2.0, 0.05, 0.5)
	_look_at(Vector3(-7.5, 1.6, -7.5), -0.05)
	await _frames(40)
	await _shot("bd_02_base_outside")
	# 3) 문 열고 안에서
	door.set_open(true)
	player.global_position = door.global_position + Vector3(0.6, 0.15, 2.5)
	_look_at(Vector3(-7.5, 1.4, -9.0), -0.1)
	await _frames(30)
	await _shot("bd_03_door_open")
	player.global_position = Vector3(-9.0, 0.2, -7.2)
	_look_at(Vector3(-6.0, 1.5, -9.5), 0.15)
	await _frames(30)
	await _shot("bd_04_inside_stairs")
	# 4) 미리보기(빨강): 집과 겹치는 자리에 토대
	player.build.set_active(true)
	player.build.select(StructureDB.menu.find("foundation"))
	player.global_position = Vector3(-3.0, 0.05, 1.0)
	_look_at(Vector3(-4.0, 0.0, -3.4), 0.0)
	await _frames(20)
	print("GHOST5 ", player.build.last_eval.get("ok"), " ", player.build.last_eval.get("reason"))
	await _shot("bd_05_ghost_blocked")
	player.build.set_active(false)
	# 5) 밤: 좀비가 벽을 부숨
	door.set_open(false)
	WorldTime.set_hour(22.0)
	world.get_node("EnvironmentController").apply_now()
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	player.global_position = Vector3(-9.0, 0.2, -9.5)
	var zs: Array = []
	for i in 3:
		var z := sp.spawn(["walker", "brute", "walker"][i], Vector3(-10.5 + i * 2.0, 0.1, -16.0), 100 + i)
		z.hear_noise(player.global_position, 60.0)
		zs.append(z)
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 60000:
		await get_tree().physics_frame
		var bashing := 0
		for z: Zombie in zs:
			if z.bash_target != null:
				bashing += 1
		if bashing >= 2:
			break
	await _frames(40)
	player.global_position = Vector3(-14.0, 0.05, -15.0)
	_look_at(Vector3(-8.0, 1.0, -11.0), -0.05)
	await _frames(20)
	await _shot("bd_06_night_zombies_bash")
	var hp_line := ""
	for w in walls:
		hp_line += "%s %.0f/%.0f; " % [w.display_name(), w.hp, w.max_hp()]
	print("WALLS ", hp_line)
	for z: Zombie in zs:
		print("ZOMBIE ", z.type_id, " state=", z.state, " bash_hits=", z.bash_hits, " pos=", z.global_position)
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	get_tree().quit(0)


func _ray_down(x: float, z: float) -> Dictionary:
	var q := PhysicsRayQueryParameters3D.create(Vector3(x, 60, z), Vector3(x, -60, z), 1)
	return world.get_world_3d().direct_space_state.intersect_ray(q)


func _found(pos: Vector3) -> StructurePiece:
	return _eval_place("foundation", _ray_down(pos.x, pos.z), pos + Vector3(0, 0, 8))


func _place_free(type: String, pos: Vector3, yaw: float) -> StructurePiece:
	var ev := bs.placer.evaluate(type, _ray_down(pos.x, pos.z), pos + Vector3(0, 0, 5), yaw)
	if not ev["ok"]:
		push_warning("%s 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"])


func _snap(type: String, parent: StructurePiece, hit: Vector3, viewer := Vector3.INF) -> StructurePiece:
	var v := viewer if viewer != Vector3.INF else parent.global_position + Vector3(0, 0, 8)
	return _eval_place(type, {"collider": parent, "position": hit, "normal": Vector3.UP}, v)


func _eval_place(type: String, aim: Dictionary, viewer: Vector3) -> StructurePiece:
	var ev := bs.placer.evaluate(type, aim, viewer, 0.0)
	if not ev["ok"]:
		push_warning("%s 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"])


func _look_at(target: Vector3, pitch_extra: float) -> void:
	var to := target - player.get_eye_position()
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length()) + pitch_extra


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _shot(name: String) -> void:
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out_dir, name])
	print("shot ", name)
