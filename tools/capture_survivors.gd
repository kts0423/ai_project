## 생존자 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_survivors.tscn -- --out=/경로 [--lang=en]
## 1) 첫 마을 생존자를 걸어서 다가가며 본 모습 2) 가까이(손 흔들기) 3) 교환 창 4) 다가온 좀비를 쏘는 모습 5) 네 모델 나란히
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var cm: ChunkManager
var free_cam: Camera3D


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(10.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	(world.get_node("RaidDirector") as RaidDirector).enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	free_cam = Camera3D.new()
	free_cam.far = 600.0
	add_child(free_cam)
	world.get_node("EnvironmentController").apply_now()
	await _frames(30)
	var sv: Survivor = await _first_survivor()
	if sv == null:
		print("[survivors] 생존자 없음")
		Sfx.quit_game(1)
		return
	var fwd := -sv.global_transform.basis.z
	var side := sv.global_transform.basis.x
	print("[survivors] %s at %s role=%s character=%s" % [sv.display_name(), sv.global_position, sv.role, sv.character])
	# 1) 도로 쪽 12m에서
	_place(sv.global_position + fwd * 12.0 + side * 3.0, sv.global_position + Vector3.UP * 1.2, -0.05)
	await _settle(60)
	await _shot("sv_01_approach")
	# 2) 가까이(3m) - 손 흔들기
	_place(sv.global_position + fwd * 3.0, sv.global_position + Vector3.UP * 1.4, -0.1)
	await _frames(25)
	await _shot("sv_02_close_wave")
	# 2-1) 문 옆의 손 펌프
	for w: Node3D in get_tree().get_nodes_in_group(WaterPump.GROUP):
		if w.global_position.distance_to(sv.global_position) < 12.0:
			_place(w.global_position + w.global_basis.z * 2.1 + w.global_basis.x * 0.9, w.global_position + Vector3.UP * 0.7, -0.35)
			(w as WaterPump).pump()
			await _frames(14)
			await _shot("sv_02_pump")
	# 3) 교환 창
	await _frames(90)
	GameCommands.people.request_talk(player, sv)
	player.inventory.add_item("scrap_metal", 10)
	player.inventory.add_item("cloth", 8)
	player.inventory.add_item("canned_food", 3)
	await _frames(10)
	(world.get_node("HUD")).desk.refresh_machine()
	await _frames(5)
	await _shot("sv_03_trade_window")
	(world.get_node("HUD")).desk.close_machine()
	# 4) 좀비가 다가오면 쏜다(옆에서 본 모습)
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	var zpos := sv.global_position + fwd * 10.0 + side * 4.0
	zpos.y = cm.gen.height(zpos.x, zpos.z) + 0.1
	var z := sp.try_spawn_ring(zpos, 0.5, 2.0, "walker")
	if z != null:
		z.go_investigate(sv.global_position)
	_place(sv.global_position + side * 7.0 + fwd * 2.0, sv.global_position + fwd * 5.0 + Vector3.UP, -0.05)
	var shots0 := sv.shots
	var t0 := Time.get_ticks_msec()
	while sv.shots == shots0 and Time.get_ticks_msec() - t0 < 8000:
		await get_tree().physics_frame
	await RenderingServer.frame_post_draw
	await _shot("sv_04_defend")
	print("[survivors] zombie=%s shots=%d zombie_hp=%.0f" % [z != null, sv.shots, z.health if z != null else -1.0])
	# 5) 네 모델 나란히(빈 땅에)
	var base := player.global_position + Vector3(0, 0, 0)
	var row: Array = []
	var ids := SurvivorDB.characters()
	# 마을 도로 위(트인 곳)
	var town := cm.gen.atlas.first_town()
	var ap := cm.gen.roads.point(Vector2i(0, 0), float(town["t0"]) + 20.0)
	var anchor := Vector3(ap.x, cm.gen.height(ap.x, ap.y), ap.y)
	cm.load_around_now(anchor, 1)
	for i in ids.size():
		var s := Survivor.new()
		s.setup("cap_%d" % i, 0, Vector2(0, 1))
		s.character = ids[i]
		s.role = "trader"
		var p := anchor + Vector3((i - 1.5) * 1.6, 0.0, 0.0)
		p.y = cm.gen.height(p.x, p.z)
		s.position = p
		add_child(s)
		row.append(s)
	_place(anchor + Vector3(0, 0, 5.0), anchor + Vector3.UP * 1.0, -0.12)
	await _frames(40)
	await _shot("sv_05_lineup")
	print("[survivors] base=%s" % base)
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	Sfx.quit_game(0)


func _first_survivor() -> Survivor:
	var g := cm.gen
	var town := g.atlas.first_town()
	var s: Dictionary = town.get("survivor", {})
	if s.is_empty():
		return null
	var sp: Vector2 = s["pos"]
	var at := Vector3(sp.x, g.height(sp.x, sp.y), sp.y)
	cm.load_around_now(at, 1)
	for i in 30:
		for n in get_tree().get_nodes_in_group(Survivor.GROUP):
			if (n as Survivor).key == str(s["key"]):
				return n
		await get_tree().process_frame
	return null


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
