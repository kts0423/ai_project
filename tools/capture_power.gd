## 전력 저장(풍력 발전기·배터리·전등·자동문 장치) 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_power.tscn -- --out=/경로 [--lang=en]
## 1) 낮의 작은 기지 2) 배터리 창 3) 풍력 발전기 창 4) 밤, 전등과 열린 자동문
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var cm: ChunkManager
var bs: BuildingSystem
var fs: FactorySystem
var hud: Node


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(14.0)
	WorldTime.force_weather("cloudy")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	(world.get_node("RaidDirector") as RaidDirector).enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	bs = world.get_node("BuildingSystem")
	fs = world.get_node("FactorySystem")
	hud = world.get_node("HUD")
	world.get_node("EnvironmentController").apply_now()
	await _frames(20)
	var base := Vector3(-8.0, 0.0, 8.0)
	cm.load_around_now(base, 1)
	await _frames(10)
	var floor_piece := _put("foundation", base, 0.0)
	if floor_piece == null:
		Sfx.quit_game(1)
		return
	var xf := floor_piece.global_transform
	for side in 4:  # 문 쪽(+Z)만 문틀, 나머지는 벽
		var turn := Transform3D(Basis(Vector3.UP, PI * 0.5 * side), Vector3.ZERO)
		bs.place("doorway" if side == 0 else "wall", xf * turn * Transform3D(Basis.IDENTITY, Vector3(0, 0, 1.5)), 1.0, "wood", 0, false)
	var door := bs.place("door", xf * Transform3D(Basis.IDENTITY, Vector3(0, 0, 1.5)), 1.0, "wood", 0, false)
	bs.place("door_opener", xf * Transform3D(Basis(Vector3.UP, PI), Vector3(-1.05, 0, 0.9)), 1.0, "", 0, false)
	var lamp_in := bs.place("light", xf * Transform3D(Basis.IDENTITY, Vector3(0.9, 0, -0.9)), 1.0, "", 0, false)
	var bat := _put("battery", base + Vector3(2.9, 0, 1.4), 0.0)
	var tur := _put("wind_turbine", base + Vector3(3.6, 0, -1.6), 0.0)
	var lamp := _put("light", base + Vector3(-2.6, 0, 2.6), 0.0)
	if bat == null or tur == null or lamp == null or lamp_in == null:
		Sfx.quit_game(1)
		return
	fs.sim.get_machine(bat.piece_id).charge = 3400.0
	_place(base + Vector3(-0.6, 0, 9.0), base + Vector3(0.8, 0.2, 0), 0.12)
	await _settle(40)
	await _shot("pw_01_day")
	_place(base + Vector3(2.4, 0, 4.0), base + Vector3(3.0, 0.2, 0), -0.15)
	await _frames(20)
	for e: Array in [[bat, "pw_02_battery_window"], [tur, "pw_03_turbine_window"]]:
		hud.desk.open_machine(e[0])
		await _frames(4)
		await _shot(e[1])
		hud.desk.close_machine()
	WorldTime.set_hour(23.0)
	world.get_node("EnvironmentController").apply_now()
	_place(base + Vector3(-0.4, 0, 3.9), base + Vector3(0.0, 0.2, 0), -0.02)
	await _frames(40)
	await _shot("pw_04_night_door")
	_place(base + Vector3(-0.6, 0, 9.0), base + Vector3(0.8, 0.2, 0), 0.05)
	await _frames(30)
	await _shot("pw_05_night")
	print("[power] door=%s battery=%s lamp=%s turbine=%s" % [door.is_open, fs.sim.get_machine(bat.piece_id).status, fs.sim.get_machine(lamp.piece_id).status, fs.sim.get_machine(tur.piece_id).status])
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	Sfx.quit_game(0)


## 땅 위에 기계를 놓는다(바로 위에서 내려 쏜 광선으로 땅을 찾음).
func _put(type: String, at: Vector3, yaw: float) -> StructurePiece:
	var space := player.get_world_3d().direct_space_state
	var q := PhysicsRayQueryParameters3D.create(at + Vector3.UP * 60.0, at + Vector3.DOWN * 60.0, 1)
	var hit := space.intersect_ray(q)
	if hit.is_empty():
		return null
	var aim := {"collider": hit["collider"], "position": hit["position"], "normal": hit["normal"]}
	var ev := bs.placer.evaluate(type, aim, hit["position"] + Vector3(0, 1.6, 5.0), yaw)
	if not ev["ok"]:
		print("[power] %s: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])


func _place(pos: Vector3, look_at_pos: Vector3, pitch: float) -> void:
	cm.load_around_now(pos, 1)
	pos.y = cm.gen.height(pos.x, pos.z)
	player.global_position = pos + Vector3.UP * 0.05
	player.velocity = Vector3.ZERO
	var to := look_at_pos - pos
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = pitch


func _settle(min_frames := 90) -> void:
	await _frames(min_frames)
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 30000:
		var all := true
		for w in cm.wanted_chunks(player.global_position):
			all = all and cm.chunks.has(w)
		if all:
			break
		await get_tree().process_frame
	await _frames(10)


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _shot(name: String) -> void:
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png("%s/%s.png" % [out_dir, name])
