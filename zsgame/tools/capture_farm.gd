## 기지 자급(빗물 받이·텃밭) 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_farm.tscn -- --out=/경로 [--lang=en]
## 1) 비 오는 날 빗물 받이·텃밭(자라는 중) 2) 텃밭 창 3) 빗물 받이 창 4) 맑은 날 다 자란 텃밭·거둘 감자, 반쯤 찬 통 5) 지붕 아래 빗물 받이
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
	WorldTime.force_weather("rain")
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
	var col := _put("rain_collector", base, 0.0)
	var gar := _put("garden", base + Vector3(2.4, 0, -0.4), 0.0)
	var fire := _put("campfire", base + Vector3(-2.0, 0, 0.4), 0.0)
	if col == null or gar == null or fire == null:
		print("[farm] 배치 실패")
		Sfx.quit_game(1)
		return
	var mg := fs.sim.get_machine(gar.piece_id)
	var mc := fs.sim.get_machine(col.piece_id)
	fs.sim.insert(mg, "potato", 2)
	fs.sim.insert(mg, "rain_water", 1)
	player.inventory.add_item("potato", 3)
	player.inventory.add_item("rain_water", 2)
	await _frames(5)
	mg.progress = 300.0
	mc.outputs["rain_water"] = 3
	_place(base + Vector3(0.6, 0, 4.6), base + Vector3(0.9, 0.2, -0.2), -0.32)
	await _settle(60)
	await _shot("fm_01_rain_garden_collector")
	hud.desk.open_machine(gar)
	await _frames(5)
	await _shot("fm_02_garden_window")
	hud.desk.close_machine()
	hud.desk.open_machine(col)
	await _frames(5)
	await _shot("fm_03_collector_window")
	hud.desk.close_machine()
	# 4) 맑은 날, 다 자라 거둔 감자, 반쯤 찬 통
	WorldTime.force_weather("clear")
	world.get_node("EnvironmentController").apply_now()
	mg.progress = 700.0
	mg.outputs["potato"] = 4
	mg.fuel_left = 0.0
	mc.outputs["rain_water"] = 5
	await _frames(int(FactorySystem.FARM_LOOK_SEC * 60.0) + 10)
	await _shot("fm_04_grown_and_harvest")
	# 5) 지붕(토대 4개 위 바닥 대신 단순 판) 아래 빗물 받이
	WorldTime.force_weather("rain")
	world.get_node("EnvironmentController").apply_now()
	var roof := StaticBody3D.new()
	roof.collision_layer = 16
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(2.4, 0.15, 2.4)
	cs.shape = box
	roof.add_child(cs)
	var mi := MeshInstance3D.new()
	var bm := BoxMesh.new()
	bm.size = box.size
	mi.mesh = bm
	roof.add_child(mi)
	world.add_child(roof)
	roof.global_position = col.global_position + Vector3(0, 2.6, 0)
	await _frames(3)
	fs.ground.update_cover()
	await _frames(5)
	hud.desk.open_machine(col)
	await _frames(5)
	await _shot("fm_05_collector_covered")
	hud.desk.close_machine()
	print("[farm] collector=%s garden=%s covered=%s" % [mc.status, mg.status, mc.covered])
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
		print("[farm] %s: %s" % [type, ev["reason"]])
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
