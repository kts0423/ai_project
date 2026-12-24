## 벌목기·양수기·정수기 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_water.tscn -- --out=/경로 [--lang=en]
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
	# 첫 강의 하류 강가: 양수기 → 정수기 → 보관함, 옆에 벌목기 → 발전기
	var isl := cm.gen.island
	var line := isl.rivers.lines[0]
	var k := line.pts.size() - 30
	while k > 0 and not (line.h[k] > isl.sea + 0.3 and line.depth[k] > 1.0):
		k -= 1
	var out2 := line.tan[k].orthogonal()  # 강에서 뭍으로
	var along := line.tan[k]
	var at := func(away: float, side: float) -> Vector3:
		var p: Vector2 = line.pts[k] + out2 * (line.half_w[k] + away) + along * side
		return Vector3(p.x, cm.gen.height(p.x, p.y), p.y)
	_place(at.call(13.0, 6.0), at.call(3.0, 0.5), -0.12)
	await _frames(10)
	var pu := _put("pump", at.call(2.5, 0.0), 0.0)
	var pf := _put("purifier", at.call(7.0, 0.0), 0.0)
	var box := _put("storage", at.call(11.0, 0.0), 0.0)
	var gen := _put("generator", at.call(5.5, 3.2), 0.0)
	var pole := _put("power_pole", at.call(5.0, 1.6), 0.0)
	var lg := _forest_logger()
	print("[water] ", [pu, pf, box, gen, pole, lg].map(func(p: StructurePiece) -> bool: return p != null))
	if [pu, pf, box, gen, pole, lg].has(null):
		Sfx.quit_game(1)
		return
	fs.sim.set_recipe(fs.sim.get_machine(pf.piece_id), "purify_river")
	fs.sim.insert(fs.sim.get_machine(pf.piece_id), "charcoal", 10)
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 5)
	fs.create_link(pu, pf)
	fs.create_link(pf, box)
	fs.ground.update_cover()
	for i in 1800:
		fs.advance(1.0 / 15.0)
	print("[water] pump=%s purifier=%s logger=%s(%.2f) box=%s gen=%s" % [fs.sim.get_machine(pu.piece_id).status, fs.sim.get_machine(pf.piece_id).status, fs.sim.get_machine(lg.piece_id).status, fs.sim.get_machine(lg.piece_id).site, fs.sim.get_machine(box.piece_id).inputs, fs.sim.get_machine(gen.piece_id).inputs])
	_place(at.call(13.0, 6.0), at.call(3.0, 0.5), -0.12)
	await _settle(40)
	await _shot("ww_01_riverside")
	_place(at.call(8.0, 2.2), at.call(6.5, 0.0), -0.1)
	await _frames(10)
	hud.desk.open_machine(pf)
	await _frames(4)
	await _shot("ww_02_purifier_window")
	hud.desk.close_machine()
	_place(lg.global_position + Vector3(-1.5, 0, -5.0), lg.global_position, 0.05)
	await _frames(30)
	hud.desk.open_machine(lg)
	await _frames(4)
	await _shot("ww_03_logger_forest")
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	Sfx.quit_game(0)


## 나무가 가장 빽빽한 곳에 벌목기와 전용 발전기를 놓는다.
func _forest_logger() -> StructurePiece:
	var trees: Array[Vector3] = []
	for n: ResourceNode in get_tree().get_nodes_in_group("resource_nodes"):
		if n.kind == "tree":
			trees.append(n.global_position)
	var best := Vector3.ZERO
	var most := -1
	for t in trees:
		var near := trees.filter(func(o: Vector3) -> bool: return o.distance_to(t) < 11.0).size()
		if near > most:
			most = near
			best = t
	print("[water] trees=%d around=%d" % [trees.size(), most])
	for i in 12:
		var p := best + Vector3(3.0, 0, 0).rotated(Vector3.UP, i * TAU / 12.0)
		var lg := _put("logger", p, 0.0)
		if lg != null:
			var g := _put("generator", lg.global_position + Vector3(2.6, 0, 0), 0.0)
			if g == null:
				g = _put("generator", lg.global_position + Vector3(-2.6, 0, 0), 0.0)
			if g != null:
				fs.sim.insert(fs.sim.get_machine(g.piece_id), "wood", 5)
				fs.create_link(lg, g)
			return lg
	return null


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
		print("[water] %s: %s" % [type, ev["reason"]])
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
