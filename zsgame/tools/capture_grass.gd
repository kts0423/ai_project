## 풀 장식 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_grass.tscn -- --out=/경로 [--grass=0|1|2]
extends Node

var out_dir := "user://captures"
var level := 2
var world: Node3D
var player: Player
var cm: ChunkManager
var free_cam: Camera3D


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg.begins_with("--grass="):
			level = int(arg.substr(8))
	DirAccess.make_dir_recursive_absolute(out_dir)
	Settings.set_value("grass", level)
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
	free_cam = Camera3D.new()
	free_cam.far = 600.0
	add_child(free_cam)
	var g := cm.gen
	var rn := g.roads
	var sfx := "" if level == 2 else "_level%d" % level
	# 1) 시작 지점, 집 반대쪽 들판
	_place(Vector3(4, g.height(4, 8), 8), Vector3(30, g.height(30, 40) + 1.0, 40), -0.08)
	await _settle()
	print("[grass] start chunks with grass=%d clumps=%d" % [_built(), _clumps()])
	await _shot("gr_01_start_field" + sfx)
	if level != 2:
		_quit()
		return
	# 2) 숲 속
	var fp := Vector3(96, 0, -32)
	_place(Vector3(fp.x, g.height(fp.x, fp.z), fp.z), Vector3(fp.x + 20, g.height(fp.x + 20, fp.z + 10) + 1.0, fp.z + 10), -0.05)
	await _settle()
	await _shot("gr_02_forest")
	# 3) 마을 길가(아스팔트에는 풀 없음)
	var town := g.town(Vector2i(0, 0), 0)
	var p := rn.point(Vector2i(0, 0), float(town["t0"]) - 30.0)
	var a := rn.point(Vector2i(0, 0), float(town["t0"]) + 10.0)
	_place(Vector3(p.x, g.height(p.x, p.y), p.y), Vector3(a.x, g.height(a.x, a.y) + 1.0, a.y), -0.12)
	await _settle()
	await _shot("gr_03_roadside")
	# 4) 위에서 비스듬히: 멀어질수록 풀이 줄어드는 모양
	var sp := player.global_position
	_cam(sp + Vector3(0, 9, 14), sp + Vector3(0, 0, -20))
	await _frames(20)
	await _shot("gr_04_fade_above")
	_cam_off()
	# 5) 토대 위(밑 풀 숨김)
	var bs: BuildingSystem = world.get_node("BuildingSystem")
	var c0 := Vector3(10, 0, 10)
	var h := g.height(c0.x, c0.z) + 0.1
	for dx: float in [-1.5, 1.5]:
		for dz: float in [-1.5, 1.5]:
			bs.place("foundation", Transform3D(Basis(), Vector3(c0.x + dx, h, c0.z + dz)), 1.0)
	_place(Vector3(c0.x - 2, g.height(c0.x - 2, c0.z + 8), c0.z + 8), c0, -0.2)
	await _settle()
	await _frames(10)
	_cam(c0 + Vector3(-5, 4.5, 6), c0)
	await _frames(10)
	await _shot("gr_05_foundation")
	_cam_off()
	# 6) 밤
	WorldTime.set_hour(22.0)
	world.get_node("EnvironmentController").apply_now()
	_place(Vector3(4, g.height(4, 8), 8), Vector3(30, g.height(30, 40) + 1.0, 40), -0.08)
	await _settle()
	await _shot("gr_06_night_field")
	_quit()


func _quit() -> void:
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	get_tree().quit(0)


func _built() -> int:
	var n := 0
	for c: Vector2i in cm.chunks:
		n += 1 if (cm.chunks[c] as TerrainChunk).grass_state == TerrainChunk.GRASS_BUILT else 0
	return n


func _clumps() -> int:
	var n := 0
	for c: Vector2i in cm.chunks:
		n += (cm.chunks[c] as TerrainChunk).grass_count()
	return n


func _cam(pos: Vector3, at: Vector3) -> void:
	free_cam.global_position = pos
	free_cam.look_at(at)
	free_cam.make_current()


func _cam_off() -> void:
	free_cam.clear_current()
	player.camera.make_current()


func _place(pos: Vector3, look_at_pos: Vector3, pitch: float) -> void:
	cm.load_around_now(pos, 1)
	player.global_position = pos + Vector3.UP * 0.05
	player.velocity = Vector3.ZERO
	var to := look_at_pos - pos
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = pitch


## 스트리밍과 가까운 청크 풀이 다 만들어질 때까지(실제 시간 최대 30초).
func _settle(min_frames := 60) -> void:
	await _frames(min_frames)
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 30000:
		var all := true
		for w in cm.wanted_chunks(player.global_position):
			all = all and cm.chunks.has(w)
		if all and level > 0:
			for c: Vector2i in cm.chunks:
				if cm._chunk_distance(c, player.global_position) <= ChunkManager.GRASS_NEAR and (cm.chunks[c] as TerrainChunk).grass_state != TerrainChunk.GRASS_BUILT:
					all = false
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
