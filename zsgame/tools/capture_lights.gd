## 가로등 밤 불빛 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_lights.tscn -- --out=/경로
## 낮 가까이 사진은 v0.16 방식(덮어쓰기 재질)과 새 방식을 같은 화면으로 두 번 찍어 픽셀을 비교한다(낮 모습 그대로인지).
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var cm: ChunkManager
var sl: StreetLights
var free_cam: Camera3D


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(22.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	sl = world.get_node("StreetLights")
	free_cam = Camera3D.new()
	free_cam.far = 600.0
	add_child(free_cam)
	var g := cm.gen
	var rn := g.roads
	var town := g.atlas.first_town()
	var road: Vector2i = town["road"]
	var t0: float = town["t0"]
	# 1) 밤 거리(눈높이, 도로를 따라)
	_env()
	var pn := rn.point(road, t0 + 8.0)
	var an := rn.point(road, t0 + 60.0)
	_place(Vector3(pn.x, g.height(pn.x, pn.y), pn.y), Vector3(an.x, g.height(an.x, an.y) + 2.0, an.y), -0.05)
	await _settle(60)
	print("[lights] lit=%d on=%.2f lamps_near=%d" % [sl.lit_lamps().size(), sl.on, _lamp_count()])
	await _shot("lt_01_night_street")
	# 2) 밤 거리 반대 방향
	var bn := rn.point(road, t0 + 70.0)
	_place(Vector3(bn.x, g.height(bn.x, bn.y), bn.y), Vector3(pn.x, g.height(pn.x, pn.y) + 2.0, pn.y), -0.05)
	await _settle(40)
	await _shot("lt_02_night_street_back")
	# 3) 밤 거리 위에서 비스듬히(빛 웅덩이 모양)
	var mid := rn.point(road, t0 + 36.0)
	var nrm := rn.normal(road, t0 + 36.0)
	var h := g.height(mid.x, mid.y)
	_cam(Vector3(mid.x, h, mid.y) + Vector3(nrm.x, 0, nrm.y) * 14.0 + Vector3(0, 11, 0), Vector3(mid.x, h, mid.y))
	await _frames(20)
	await _shot("lt_03_night_above")
	_cam_off()
	# 4) 해 질 녘(18시)
	WorldTime.set_hour(18.0)
	_env()
	_place(Vector3(pn.x, g.height(pn.x, pn.y), pn.y), Vector3(an.x, g.height(an.x, an.y) + 2.0, an.y), -0.05)
	await _settle(30)
	await _shot("lt_04_dusk_18h")
	# 5) 낮 가로등 가까이: 새 방식 / 예전 방식(덮어쓰기 재질) 비교
	WorldTime.set_hour(12.0)
	_env()
	var lamp := _nearest_lamp(Vector3(mid.x, h, mid.y))
	var lw: Vector3 = lamp["world"]
	_cam(lw + Vector3(2.5, -2.2, 2.5), lw)
	await _frames(30)
	await _shot("lt_05_day_lamp_new")
	var mesh: Mesh = (lamp["mmi"] as MultiMeshInstance3D).multimesh.mesh
	var pal := ModelLibrary.palette_material("quaternius_town")
	for c: Vector2i in cm.chunks:
		for n in (cm.chunks[c] as TerrainChunk).get_children():
			if n is MultiMeshInstance3D and (n as MultiMeshInstance3D).multimesh.mesh == mesh:
				(n as MultiMeshInstance3D).material_override = pal
	await _frames(10)
	await _shot("lt_06_day_lamp_old")
	# 6) 밤 가로등 가까이(갓 발광)
	for c: Vector2i in cm.chunks:
		for n in (cm.chunks[c] as TerrainChunk).get_children():
			if n is MultiMeshInstance3D and (n as MultiMeshInstance3D).multimesh.mesh == mesh:
				(n as MultiMeshInstance3D).material_override = null
	WorldTime.set_hour(22.0)
	_env()
	sl.refresh()
	await _frames(10)
	print("[lights] close lamp state=%d" % lamp["state"])
	await _shot("lt_07_night_lamp_close")
	_cam_off()
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	get_tree().quit(0)


func _env() -> void:
	world.get_node("EnvironmentController").apply_now()


func _lamp_count() -> int:
	var n := 0
	for c in get_tree().get_nodes_in_group(StreetLights.GROUP):
		n += (c as TerrainChunk).lamps.size()
	return n


func _nearest_lamp(p: Vector3) -> Dictionary:
	var best: Dictionary = {}
	var bd := 1e9
	for c in get_tree().get_nodes_in_group(StreetLights.GROUP):
		for lamp: Dictionary in (c as TerrainChunk).lamps:
			var w := (c as TerrainChunk).to_global(lamp["local"])
			if lamp["state"] != StreetLights.BROKEN and w.distance_to(p) < bd:
				bd = w.distance_to(p)
				best = lamp
				best["world"] = w
	return best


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
