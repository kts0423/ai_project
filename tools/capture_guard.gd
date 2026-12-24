## 전기 방어·자원 분류기 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_guard.tscn -- --out=/경로 [--lang=en]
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
	WorldTime.force_weather("clear")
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
	for i in 3:
		_put("electric_fence", base + Vector3(-2.5 + i * 2.5, 0, 0), 0.0)
	var al := _put("alarm", base + Vector3(-4.4, 0, 0.6), 0.0)
	var se := _put("sensor", base + Vector3(4.2, 0, 0.3), 0.0)
	var gen := _put("generator", base + Vector3(5.6, 0, 3.0), 0.0)
	var so := _put("sorter", base + Vector3(1.2, 0, 4.2), 0.0)
	var boxes: Array = []
	for p: Vector3 in [Vector3(-3.4, 0, 4.2), Vector3(1.2, 0, 8.0), Vector3(-2.0, 0, 7.4)]:
		boxes.append(_put("storage", base + p, 0.0))
	if al == null or se == null or gen == null or so == null or boxes.has(null):
		Sfx.quit_game(1)
		return
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 40)
	fs.create_link(boxes[0], so)
	var to_a := fs.create_link(so, boxes[1])
	fs.create_link(so, boxes[2])
	fs.sim.insert(fs.sim.get_machine(boxes[0].piece_id), "scrap_metal", 60)
	fs.sim.insert(fs.sim.get_machine(boxes[0].piece_id), "stone", 60)
	fs.sim.set_pick(fs.sim.links[to_a], "scrap_metal")
	_place(base + Vector3(0.4, 0, 12.5), base + Vector3(0.2, 0, 3.0), -0.06)
	await _settle(40)
	await _shot("gd_01_base")
	_place(base + Vector3(2.6, 0, 6.4), base + Vector3(1.2, 0, 4.2), -0.2)
	await _frames(20)
	hud.desk.open_machine(so)
	await _frames(4)
	await _shot("gd_02_sorter_window")
	hud.desk.close_machine()
	WorldTime.set_hour(22.5)
	world.get_node("EnvironmentController").apply_now()
	var sp := world.get_node("ZombieSpawner") as ZombieSpawner
	for x: float in [-2.2, 0.3, 1.6]:
		var z := sp.spawn("walker", base + Vector3(x, 0.1, -0.62), 9)
		z.face(z.global_position + Vector3(0, 0, 3))
	_place(base + Vector3(-1.6, 0, 3.6), base + Vector3(-0.6, 0, -1.0), 0.02)
	for i in 40:
		await get_tree().process_frame
		if fs.guards.shocks >= 3 and fs.sim.get_machine(al.piece_id).status == "ringing":
			break
	await _shot("gd_03_shock_night")
	print("[guard] shocks=%d alarm=%s fence=%s" % [fs.guards.shocks, fs.sim.get_machine(al.piece_id).status, fs.sim.get_machine(se.piece_id).status])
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
		print("[guard] %s: %s" % [type, ev["reason"]])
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
