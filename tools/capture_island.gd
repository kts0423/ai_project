## 섬 월드(판 3) 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . --resolution 1280x720 res://tools/capture_island.tscn -- --out=/경로 [--only=start,beach,bridge,road,peak,air,map,swim] [--seed=N] [--lang=en]
extends Node

var out := "user://"
var only: PackedStringArray = []
var world: Node3D
var player: Player
var cm: ChunkManager
var cam := Camera3D.new()


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7).split(",")
		elif a.begins_with("--seed="):
			SaveSystem.pending_new_game = true
			SaveSystem.pending_seed = int(a.substr(7))
		elif a.begins_with("--lang="):
			Settings.set_value("language", a.substr(7))
	DirAccess.make_dir_recursive_absolute(out)
	DevMode.forced = false
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(10.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	cam.fov = 70.0
	cam.far = 4800.0
	add_child(cam)
	var isl := cm.gen.island
	if _want("start"):
		await _look(Vector3(0, 0, 0), Vector3(0, 10, -200), 1.7)
		await _shot("isl_start")
	if _want("beach"):
		var z := 0.0
		while isl.shape(-40.0, z) > isl.sea + 0.6:
			z += 1.0
		await _look(Vector3(-40, 0, z - 6), Vector3(40, -4, z + 60), 1.7)
		await _shot("isl_beach")
		await _look(Vector3(-40, 0, z - 3), Vector3(20, 6, z - 300), 1.7)
		await _shot("isl_beach_inland")
	if _want("bridge"):
		var i := 0
		for l in isl.roads.lines:
			for k in l.pts.size():
				if l.ground[k] == 0.0:
					var side := l.tan[k].orthogonal()
					var p := l.pts[k] + side * 26.0 - l.tan[k] * 14.0
					await _look(Vector3(p.x, 0, p.y), Vector3(l.pts[k].x, l.h[k] - 1.0, l.pts[k].y), 2.6)
					await _shot("isl_bridge_%d" % i)
					if i == 0:
						var q := l.pts[k] - l.tan[k] * 26.0
						await _look(Vector3(q.x, 0, q.y), Vector3(l.pts[k].x, l.h[k] + 0.8, l.pts[k].y), 1.7)
						await _shot("isl_bridge_on")
					i += 1
					break
			if i >= 2:
				break
	if _want("river"):
		var l := isl.rivers.lines[isl.rivers.lines.size() - 1]
		var k := int(l.pts.size() * 0.45)
		var p := l.pts[k] + l.tan[k].orthogonal() * 9.0
		await _look(Vector3(p.x, 0, p.y), Vector3(l.pts[k + 14].x, l.h[k + 14], l.pts[k + 14].y), 2.4)
		await _shot("isl_river")
	if _want("road"):
		var l := isl.roads.lines[isl.roads.lines.size() - 1]
		var top := 0
		for k in l.pts.size():
			top = k if l.h[k] > l.h[top] else top
		var a := l.pts[maxi(top - 8, 0)]
		await _look(Vector3(a.x, 0, a.y), Vector3(l.pts[mini(top + 10, l.pts.size() - 1)].x, l.h[mini(top + 10, l.pts.size() - 1)] + 1.0, l.pts[mini(top + 10, l.pts.size() - 1)].y), 1.7)
		await _shot("isl_pass")
	if _want("peak"):
		var best := 0
		for k in isl.land.size():
			best = k if isl.land[k] > isl.land[best] else best
		var p := isl.origin + Vector2(best % isl.n, best / isl.n) * isl.cell
		await _look(Vector3(p.x, 0, p.y), Vector3(0, 0, 0), 3.0)
		await _shot("isl_peak")
	if _want("map"):
		player.visible = true
		(world.get_node("HUD") as CanvasLayer).visible = true
		player.camera.current = true
		var hud := world.get_node("HUD")
		hud.set_map_open(true)
		hud.map_screen.view.finish_now()
		hud.map_screen.refresh()
		for i in 4:
			await get_tree().process_frame
		await _shot("isl_map")
		hud.set_map_open(false)
	if _want("swim"):
		(world.get_node("HUD") as CanvasLayer).visible = true
		var z := 0.0
		while isl.shape(-40.0, z) > isl.sea - 3.0:
			z += 1.0
		await _look(Vector3(-40, 0, z), Vector3(-40, 0, 0), 1.7)
		(world.get_node("HUD") as CanvasLayer).visible = true
		player.visible = true
		player.camera.current = true
		player.rotation.y = 0.35
		for i in 180:
			await get_tree().physics_frame
		await _shot("isl_swim")
		print("swim depth %.2f swimming %s y %.2f eye %.2f sea %.2f" % [player.water.depth, player.water.swimming, player.global_position.y, player.get_eye_position().y, isl.sea])
	if _want("menu"):
		var layer := CanvasLayer.new()
		layer.layer = 50
		add_child(layer)
		var menu: Control = load("res://game/ui/main_menu.tscn").instantiate()
		layer.add_child(menu)
		menu._on_new_game()
		menu.new_game.set_seed(12345)
		menu.new_game.view.finish_now()
		for i in 4:
			await get_tree().process_frame
		await _shot("isl_new_game")
		layer.queue_free()
	if _want("air"):
		await _look(Vector3(0, 0, 60), Vector3(0, 0, -900), 150.0)
		await _shot("isl_air")
	get_tree().quit()


func _want(n: String) -> bool:
	return only.is_empty() or only.has(n)


func _look(at: Vector3, target: Vector3, eye: float) -> void:
	at.y = cm.gen.height(at.x, at.z)
	player.global_position = at + Vector3.UP * 0.1
	cm.load_around_now(at, 1)
	cam.global_position = at + Vector3.UP * eye
	cam.look_at(target)
	cam.current = true
	player.visible = false
	var hud := world.get_node("HUD") as CanvasLayer
	hud.visible = false
	for i in 150:
		await get_tree().physics_frame
		if i > 20 and cm._pending.is_empty() and cm._collision_queue.is_empty():
			break
	for i in 6:
		await get_tree().process_frame


func _shot(n: String) -> void:
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out, n])
	print("shot ", n)
