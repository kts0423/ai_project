## 조준경·골절 표시·야행꾼 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_hunt.tscn -- --out=/경로 [--lang=en]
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
	var sp := world.get_node("ZombieSpawner") as ZombieSpawner
	# 낮: 저격총으로 멀리 있는 좀비를 본다
	var road := Vector3(14.0, 0.0, -58.0)
	_place(road, road + Vector3(-40.0, 0, 0), 0.0)
	await _settle(40)
	var far := road + Vector3(-34.0, 0, 0.6)
	far.y = cm.gen.height(far.x, far.z) + 0.1
	var target := sp.spawn("walker", far, 9)
	target.think_left = 1e6
	target.idle_left = 1e6
	player.inventory.add_item("sniper_rifle", 1)
	player.inventory.add_item("rifle_ammo", 12)
	player.set_equipped("sniper_rifle")
	player.arms.set_mag("sniper_rifle", 4)
	await _frames(30)
	await _shot("ht_01_hip")
	player.aiming.held = true
	await _frames(40)
	var to := far + Vector3.UP * 1.1 - player.get_eye_position()
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length())
	await _frames(2)
	await _shot("ht_02_scope")
	player.set_equipped("")
	player.stats.fracture("leg")
	player.stats.fracture("arm")
	player.stats.splint()
	player.stats.bleeding = true
	# 밤: 전등 곁과 어둠 속의 야행꾼
	WorldTime.set_hour(23.0)
	world.get_node("EnvironmentController").apply_now()
	var base := Vector3(-8.0, 0.0, 8.0)
	_place(base + Vector3(0, 0, 5.0), base, -0.05)
	await _settle(40)
	for x: float in [-1.6, 0.0, 1.5]:
		var at := base + Vector3(x, 0, 0.8 - absf(x))
		at.y = cm.gen.height(at.x, at.z) + 0.1
		var z := sp.spawn("walker" if x > 1.0 else "stalker", at, 9)
		z.face(player.global_position + Vector3(x * 0.5, 0, 0))
		z.think_left = 1e6
		z.idle_left = 1e6
	await _frames(30)
	await _shot("ht_03_dark")
	var lamp := _put("light", base + Vector3(-3.0, 0, 1.5), 0.0)
	var gen := _put("generator", base + Vector3(-5.5, 0, 1.5), 0.0)
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 40)
	await _frames(90)
	await _shot("ht_04_lamp")
	print("[hunt] lamp=%s lit=%s" % [fs.sim.get_machine(lamp.piece_id).status, sp.get_active().map(func(z: Zombie) -> bool: return z.skills.lit)])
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
