## 도로·마을·버려진 차량 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_town.tscn -- --out=/경로 [--lang=en]
extends Node

var out_dir := "user://captures"
var only: PackedStringArray = []  # 비어 있으면 모두(entrance, aerial, vehicle, store, garage, yard, crossroad, night)
var world: Node3D
var player: Player
var cm: ChunkManager
var free_cam: Camera3D


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--only="):
			only = arg.substr(7).split(",")
		elif arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(10.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	get_viewport().disable_3d = true
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	world.get_node("EnvironmentController").apply_now()
	free_cam = Camera3D.new()
	free_cam.far = 600.0
	add_child(free_cam)
	var g := cm.gen
	var rn := g.roads
	var town := g.atlas.first_town()
	var road: Vector2i = town["road"]
	await _settle()
	# 1) 시작 지점에서 도로 쪽(집 뒤)
	_place(Vector3(-6, g.height(-6, 6), 6), Vector3(30, 1.0, -62), -0.02)
	await _settle(30)
	if only.is_empty():
		await _shot("tw_01_start_to_road")
	# 2) 마을 입구에서 도로를 따라
	var t0: float = town["t0"]
	var p := rn.point(road, t0 - 14.0)
	var ahead := rn.point(road, t0 + 30.0)
	_place(Vector3(p.x, g.height(p.x, p.y), p.y) + _side(rn, road, t0 - 14.0, 1.6), Vector3(ahead.x, g.height(ahead.x, ahead.y) + 1.5, ahead.y), -0.02)
	await _settle(40)
	if _want("entrance"):
		await _shot("tw_02_town_entrance")
	# 3) 마을 위에서 내려다보기
	if _want("aerial"):
		var mid := rn.point(road, (float(town["t0"]) + float(town["t1"])) * 0.5)
		_place(Vector3(mid.x, g.height(mid.x, mid.y), mid.y), Vector3(mid.x + 10, 0, mid.y), 0.0)
		await _settle(40)
		# 안개 때문에 높이 올라가면 하얗게 바래므로 낮고 가깝게
		_cam(Vector3(mid.x - 38, g.height(mid.x, mid.y) + 20, mid.y + 32), Vector3(mid.x + 6, g.height(mid.x, mid.y), mid.y - 4))
		await _frames(20)
		await _shot("tw_03_town_aerial")
		_cam_off()
	# 4) 버려진 차량 앞(상호작용 안내)
	if _want("vehicle"):
		var v: Dictionary = town["vehicles"][0] if not (town["vehicles"] as Array).is_empty() else {}
		if not v.is_empty():
			var vp: Vector2 = v["pos"]
			var yaw: float = v["yaw"]
			var side := Vector2(cos(yaw), -sin(yaw))
			var eye := vp + side * 2.6 + Vector2(sin(yaw), cos(yaw)) * 1.0
			_place(Vector3(eye.x, g.height(eye.x, eye.y), eye.y), Vector3(vp.x, g.height(vp.x, vp.y) + 0.9, vp.y), -0.25)
			await _settle(40)
			await _shot("tw_04_vehicle")
			_cam(Vector3(vp.x + 7, g.height(vp.x, vp.y) + 3.5, vp.y + 7), Vector3(vp.x, g.height(vp.x, vp.y) + 0.8, vp.y))
			await _frames(10)
			await _shot("tw_05_vehicle_close")
			_cam_off()
	# 5) 상점·차고·마당
	for type: String in ["store", "garage", "yard"]:
		var lot := _find_lot(type)
		if lot.is_empty() or not _want(type):
			continue
		var lc: Vector2 = lot["center"]
		var fwd := Vector2(sin(lot["yaw"]), cos(lot["yaw"]))
		var eye := lc + fwd * (float(lot["lhalf"].y) + 9.0) + Vector2(fwd.y, -fwd.x) * 4.0
		_place(Vector3(eye.x, g.height(eye.x, eye.y), eye.y), Vector3(lc.x, float(lot["pad_h"]) + 1.4, lc.y), -0.02)
		await _settle(40)
		await _shot("tw_06_%s" % type)
		if type == "store":
			var inside := lc + fwd * (float(lot["lhalf"].y) - 1.0)
			_place(Vector3(inside.x, float(lot["pad_h"]), inside.y), Vector3(lc.x, float(lot["pad_h"]) + 1.0, lc.y) - Vector3(fwd.x, 0, fwd.y) * 3.0, -0.15)
			await _settle(20)
			await _shot("tw_07_store_inside")
	# 6) 시작 근처 교차로
	if _want("crossroad"):
		var cross_x := rn.center(Vector2i(1, 0), -62.0)
		var cz := rn.center(Vector2i(0, 0), cross_x)
		_place(Vector3(cross_x + 2, g.height(cross_x + 2, cz + 2), cz + 2), Vector3(cross_x, 0, cz), 0.0)
		await _settle(40)
		_cam(Vector3(cross_x + 25, g.height(cross_x, cz) + 18, cz + 25), Vector3(cross_x, g.height(cross_x, cz), cz))
		await _frames(10)
		await _shot("tw_08_crossroad")
		_cam_off()
	# 7) 밤의 마을 거리
	if not _want("night"):
		get_tree().quit()
		return
	WorldTime.set_hour(21.5)
	world.get_node("EnvironmentController").apply_now()
	var pn := rn.point(road, float(town["t0"]) + 20.0)
	var an := rn.point(road, float(town["t0"]) + 60.0)
	_place(Vector3(pn.x, g.height(pn.x, pn.y), pn.y), Vector3(an.x, g.height(an.x, an.y) + 1.5, an.y), -0.02)
	await _settle(30)
	await _shot("tw_09_night_street")
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	get_tree().quit(0)


func _side(rn: RoadNet, road: Vector2i, t: float, d: float) -> Vector3:
	var n := rn.normal(road, t)
	return Vector3(n.x, 0, n.y) * d


func _find_lot(type: String) -> Dictionary:
	var g := cm.gen
	for t in g.atlas.all_towns():
		for lot: Dictionary in t["lots"]:
			if lot["type"] == type:
				return lot
	return {}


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


func _want(shot: String) -> bool:
	return only.is_empty() or only.has(shot)


func _shot(name: String) -> void:
	get_viewport().disable_3d = false  # 기다리는 동안은 그리지 않아 빠르다
	for i in 6:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png("%s/%s.png" % [out_dir, name])
	get_viewport().disable_3d = true
