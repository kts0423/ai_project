## 실제 월드에서 동물 확인(개발용, 게임에 포함 안 됨).
## 헤드리스 점검: godot --headless --fixed-fps 60 --path . res://tools/capture_wild.tscn -- --live(동물이 스스로 나오는지) | --ride(말을 몰고 들판을 달림) [--seed=N] [--sec=N]
## 화면: godot --path . --resolution 1280x720 res://tools/capture_wild.tscn -- --out=/경로 [--only=horse,wolf,bear,hen,ride] [--hour=10]
extends Node

const SCENES := {
	"horse": ["plains", [["horse", 0.0, 6.5, 1.9], ["horse", 3.4, 10.0, -0.7], ["horse", -4.6, 12.5, 2.6]]],
	"wolf": ["forest", [["wolf", -0.8, 3.4, 0.7], ["wolf", 1.3, 4.6, -0.6], ["wolf", -2.6, 6.4, 0.9]]],
	"bear": ["forest", [["bear", 0.2, 5.2, 0.45]]],
	"hen": ["forest", [["chicken", -0.5, 2.1, 1.2], ["chicken", 0.4, 2.5, -1.9], ["chicken", 1.0, 3.1, 2.6], ["chicken", -1.3, 3.3, 0.3]]],
	"ride": ["plains", []],
}

var out := "/tmp/cap"
var world: Node
var player: Player
var cm: ChunkManager
var sys: AnimalSystem


func _ready() -> void:
	var only: PackedStringArray = []
	var mode := ""
	var sec := 60.0
	var hour := 10.0
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7).split(",")
		elif a.begins_with("--hour="):
			hour = float(a.substr(7))
		elif a.begins_with("--sec="):
			sec = float(a.substr(6))
		elif a.begins_with("--seed="):
			SaveSystem.pending_new_game = true
			SaveSystem.pending_seed = int(a.substr(7))
		elif a in ["--live", "--ride"]:
			mode = a
	DevMode.forced = false
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(hour)
	WorldTime.force_weather("clear")
	WorldTime.day = 3
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = mode == "--live"
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0)
	cm = world.get_node("ChunkManager")
	sys = world.get_node("Animals")
	sys.enabled = mode == "--live"
	if mode == "--live":
		await _live(sec)
	elif mode == "--ride":
		await _go(_find("plains"))
		await _ride(sec)
	else:
		(world.get_node("HUD") as CanvasLayer).visible = false
		for n: String in SCENES:
			if only.is_empty() or only.has(n):
				await _shot(n)
	Sfx.quit_game(0)


## 그 바이옴의 평평하고 트인 땅.
func _find(biome: String) -> Vector3:
	var g := cm.gen
	var rng := RandomNumberGenerator.new()
	rng.seed = 5
	for i in 20000:
		var x := rng.randf_range(-1700, 1700)
		var z := rng.randf_range(-1700, 1700)
		if g.biome(x, z) != biome or not sys.is_wild_place(g, Vector3(x, g.height(x, z), z)):
			continue
		var h := g.height(x, z)
		var ok := true
		for d: Vector2 in [Vector2(12, 0), Vector2(-12, 0), Vector2(0, 12), Vector2(0, -12), Vector2(0, -26)]:
			ok = ok and absf(g.height(x + d.x, z + d.y) - h) < 1.2 and g.water_depth(x + d.x, z + d.y) <= 0.0
		if ok:
			return Vector3(x, h, z)
	return Vector3.ZERO


func _go(at: Vector3) -> void:
	player.global_position = at + Vector3.UP * 0.2
	player.velocity = Vector3.ZERO
	cm.load_around_now(at, 1)
	get_viewport().disable_3d = true
	for i in 260:
		await get_tree().physics_frame
		if i > 20 and cm._pending.is_empty() and cm._collision_queue.is_empty() and cm._grass_queue.is_empty():
			break


## 바이옴마다 sec초씩 서서 무엇이 나오고 무엇을 하는지 본다.
func _live(sec: float) -> void:
	for biome: String in ["plains", "forest", "hills"]:
		var at := _find(biome)
		await _go(at)
		sys._wait.clear()
		var seen := {}
		var states := {}
		var stuck := 0
		var under := 0
		var t0 := Time.get_ticks_usec()
		for i in int(sec * 60.0):
			await get_tree().physics_frame
			if i % 30 != 0:
				continue
			for a in sys.active():
				seen["%s#%d" % [a.type_id, a.get_index()]] = true
				var k := "%s %s" % [a.type_id, Animal.State.keys()[a.state]]
				states[k] = int(states.get(k, 0)) + 1
				if a.global_position.y < cm.gen.height(a.global_position.x, a.global_position.z) - 0.6:
					under += 1
				if a._speed > 1.0 and a.velocity.length() > 1.0 and a.get_real_velocity().length() < 0.2:
					stuck += 1
		print("live %s %s seen=%d %s stuck=%d under=%d ms/frame=%.2f" % [biome, at.round(), seen.size(), states, stuck, under, (Time.get_ticks_usec() - t0) / 1000.0 / (sec * 60.0)])
		for a in sys.active():
			a.deactivate()


## 말을 몰고 sec초 달린다: 거리, 막힌 시간, 땅 밑으로 빠졌는지.
func _ride(sec: float) -> void:
	var h := sys.spawn("horse", sys.ground_at(player.global_position + Vector3(2, 0, 0)) + Vector3.UP * 0.1, 0, 7)
	h.ride.saddled = true
	h.figure.refresh_model()
	for i in 10:
		await get_tree().physics_frame
	print("mounted ", h.ride.mount(player))
	var went := 0.0
	var blocked := 0
	var under := 0
	var slow := 0
	var last := h.global_position
	var turn := 0.0
	for i in int(sec * 60.0):
		if i % 90 == 0:
			turn = 0.0
		if h.ride.v < 1.5 and i > 120:  # 막히면 옆으로 튼다
			blocked += 1
			turn = 1.0
		player.move_input = Vector2(turn, 1)
		player.sprint_input = h.ride.stamina > 40.0
		var t0 := Time.get_ticks_usec()
		await get_tree().physics_frame
		if Time.get_ticks_usec() - t0 > 16700:
			slow += 1
		went += Vector2(h.global_position.x - last.x, h.global_position.z - last.z).length()
		last = h.global_position
		if last.y < cm.gen.height(last.x, last.z) - 0.6:
			under += 1
		if player.seat.mount == null:
			print("fell off at ", i / 60.0)
			break
	print("ride %.0fm in %.0fs blocked=%.1fs under=%d slow_frames=%d health=%.0f fed=%.0f stamina=%.0f at %s" % [went, sec, blocked / 60.0, under, slow, h.health, h.ride.fed, h.ride.stamina, last.round()])


func _shot(n: String) -> void:
	for a in sys.active():
		a.deactivate()
	await _go(_find(SCENES[n][0]))
	player.rotation.y = 0.0
	player.head.rotation.x = -0.12
	var here := player.global_position
	if n == "ride":
		(world.get_node("HUD") as CanvasLayer).visible = true
		var h := sys.spawn("horse", sys.ground_at(here) + Vector3.UP * 0.1, 0, 7, "horse_a")
		h.ride.saddled = true
		h.figure.refresh_model()
		h.rotation.y = 0.0
		h.ride.mount(player)
		player.move_input = Vector2(0, 1)
		player.sprint_input = true
		for i in 100:
			await get_tree().physics_frame
	for e: Array in SCENES[n][1]:
		var a := sys.spawn(e[0], sys.ground_at(here + Vector3(e[1], 0, -e[2])) + Vector3.UP * 0.05, 1, int(e[2] * 100.0))
		a.set_physics_process(true)
		a.rotation.y = PI + float(e[3])
		a._yaw_to = a.rotation.y
		a._think_left = 1000.0
		a._rest_left = 1000.0
		a._eating = e[0] in ["horse", "chicken"] and int(e[2] * 10.0) % 2 == 0
		if n == "wolf" and e[2] < 6.0:
			a.figure.start_oneshot("call")
	for i in 40:
		await get_tree().physics_frame
	sys._update_detail(player.global_position)
	get_viewport().disable_3d = false
	for i in 4:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/wild_%s.png" % [out, n])
	print("shot ", n)
	if player.seat.mount != null:
		player.seat.mount.ride.dismount()
	player.move_input = Vector2.ZERO
	player.sprint_input = false
