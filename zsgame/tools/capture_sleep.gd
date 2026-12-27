## 잠·감염·내구도(v0.29) 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_sleep.tscn -- --out=/경로 [--lang=en]
## 1) 침대 앞, HUD에 감염·피로 줄과 손에 든 무기 내구도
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
		elif arg.begins_with("--lang="):
			Settings.set_value("language", arg.substr(7))
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(15.0)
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
	await _frames(30)
	var base := Vector3(-8.0, 0.0, 8.0)
	cm.load_around_now(base, 1)
	await _frames(20)
	var bed := _put("bed", base, 0.0)
	var box := _put("storage", base + Vector3(1.6, 0, 0.6), 0.0)
	if bed == null or box == null:
		print("[sleep] 배치 실패")
		Sfx.quit_game(1)
		return
	player.inventory.add_item("pipe", 1, [61])
	GameCommands.items.request_equip(player, "pipe")
	player.stats.infection = 31.0
	player.stats.fatigue = 72.0
	_place(base + Vector3(-0.4, 0, 3.0), base + Vector3(0, 0.3, 0), -0.42)  # 지은 사람 쪽(발치)에서
	await _settle(60)
	player.interact_ray.force_raycast_update()
	await _frames(5)
	await _shot("sl_01_bed_hud")
	print("[sleep] prompt=%s cond=%s equip=%s" % [hud.get_prompt_text(), hud.vitals.get_condition_text(), hud._equip_label.text])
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
		print("[sleep] %s: %s" % [type, ev["reason"]])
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
