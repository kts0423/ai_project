## 오픈월드 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_open.tscn -- --out=/경로
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var cm: ChunkManager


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
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	world.get_node("EnvironmentController").apply_now()
	await _settle()
	await _shot("ow_01_start")
	# 시작 집 문 앞 → 안
	var site: Dictionary = cm.gen.atlas.site_for_chunk(0, -1)
	var c: Vector2 = site["center"]
	_place(Vector3(c.x + 1.5, site["pad_h"], c.y + 7.5), Vector3(c.x, site["pad_h"] + 1.2, c.y), -0.05)
	await _settle(30)
	await _shot("ow_02_house_front")
	var chunk: TerrainChunk = cm.chunks[Vector2i(0, -1)]
	var target: LootContainer = null
	for lc in chunk.containers:
		if lc.kind == "cabinet":
			target = lc
	if target != null:
		var tp := target.global_position
		_place(tp + target.global_basis.z * 1.3, tp + Vector3(0, 0.45, 0), -0.5)
		await _settle(20)
		await _shot("ow_03_inside_focus")
		player.try_interact()
		await _settle(10)
		await _shot("ow_04_looted")
	# 숲·언덕·다른 건물
	var found := {}
	for r in 12:
		for cz in range(-r, r + 1):
			for cx in range(-r, r + 1):
				if maxi(absi(cx), absi(cz)) != r:
					continue
				var s := cm.gen.atlas.site_for_chunk(cx, cz)
				if not s.is_empty() and not found.has(s["type"]):
					found[s["type"]] = s
				var o := cm.gen.chunk_origin(cx, cz) + Vector3(32, 0, 32)
				var b := cm.gen.biome(o.x, o.z)
				if not found.has("biome_" + b) and s.is_empty():
					found["biome_" + b] = o
	for t: String in ["shed", "ruin"]:
		if found.has(t):
			var s: Dictionary = found[t]
			var sc: Vector2 = s["center"]
			var fwd := Basis(Vector3.UP, s["yaw"]) * Vector3(0, 0, 1)
			var eye := Vector3(sc.x, 0, sc.y) + fwd * 9.0 + fwd.cross(Vector3.UP) * 3.0
			eye.y = cm.gen.height(eye.x, eye.z)
			_place(eye, Vector3(sc.x, s["pad_h"] + 1.2, sc.y), -0.05)
			await _settle(40)
			await _shot("ow_05_%s" % t)
	for b: String in ["forest", "hills", "plains"]:
		if found.has("biome_" + b):
			var o: Vector3 = found["biome_" + b]
			o.y = cm.gen.height(o.x, o.z)
			_place(o, o + Vector3(0, 1.2, -20), 0.0)
			player.rotation.y = deg_to_rad(30)
			await _settle(40)
			await _shot("ow_06_%s" % b)
	# 밤의 집
	_place(Vector3(c.x + 2.0, site["pad_h"], c.y + 9.0), Vector3(c.x, site["pad_h"] + 1.2, c.y), -0.05)
	WorldTime.set_hour(21.5)
	world.get_node("EnvironmentController").apply_now()
	await _settle(40)
	await _shot("ow_07_night_house")
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	get_tree().quit(0)


func _place(pos: Vector3, look_at_pos: Vector3, pitch: float) -> void:
	cm.load_around_now(pos, 1)
	player.global_position = pos + Vector3.UP * 0.05
	player.velocity = Vector3.ZERO
	var to := look_at_pos - pos
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = pitch


## 스트리밍·길찾기 굽기가 끝날 때까지 기다린다(실제 시간 최대 30초).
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
	print("shot ", name)
