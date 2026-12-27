## 동굴 배치·모양 조사(개발용): 시드마다 놓인 수, 깊이·방·광맥 수와 계산·메시 시간을 적는다. 인자: --seeds=1,2,3
## --walk를 붙이면 실제 월드를 띄워 동굴마다 플레이어가 입구에서 모든 방을 돌고 나온다(좀비 없음). --only=id면 그 동굴만.
extends Node


const FrameCost := preload("res://tools/frame_cost.gd")

var only := ""
var _cost := FrameCost.new()
var _tick := 0
var _walking := false


func _ready() -> void:
	var seeds := PackedStringArray(["20261217", "1", "3"])
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--seeds="):
			seeds = a.substr(8).split(",")
		elif a.begins_with("--only="):
			only = a.substr(7)
	if OS.get_cmdline_user_args().has("--walk"):
		for sd in seeds:
			await _walk(int(sd))
		Sfx.quit_game(0)
		return
	var cfg: Dictionary = DataFiles.load_dict("res://data/world.json")["terrain"]
	for sd in seeds:
		var g := TerrainGen.new(cfg, {}, TerrainGen.LATEST_WORLD, int(sd))
		g.atlas.facilities()
		g.atlas.metro()
		var t := Time.get_ticks_msec()
		g.atlas.places()
		print("시드 %s: 볼거리 %d곳 %dms, 동굴 %d곳" % [sd, g.atlas.places().size(), Time.get_ticks_msec() - t, g.atlas.caves().size()])
		for f: Dictionary in g.atlas.caves():
			var c: Dictionary = f["cave"]
			t = Time.get_ticks_msec()
			var m := CaveMesh.build(c)
			var ores := {}
			for e: Array in c["ores"]:
				ores[e[0]] = int(ores.get(e[0], 0)) + 1
			print("  %s %dm 깊이 %.1f 방 %d 굴 %.0fm 삼각형 %d %dms 네모 %s 광맥 %s 상자 %d 좀비 %d" % [f["id"], (f["center"] as Vector2).length(), -float(c["low"]), (c["rooms"] as Array).size(),
				(c["segs"] as Array).reduce(func(s: float, e: Dictionary) -> float: return s + float(e["len"]), 0.0), (m["verts"] as PackedVector3Array).size() / 3, Time.get_ticks_msec() - t, (c["rect"] as Rect2).size.round(), ores, (c["boxes"] as Array).size(), (c["posts"] as Array).size()])
	get_tree().quit()


## 프레임이 쓴 시간. 한 프레임을 실제 시간(1/60초)에 맞춰, 땅 만드는 작업 스레드가 게임에서와 같은 시간을 쓰게 한다.
func _process(_delta: float) -> void:
	if not _walking:  # 길을 묻고 기다리는 동안은 도구의 몫이라 뺀다
		_tick = 0
		return
	var used := Time.get_ticks_usec() - _tick
	if _tick > 0:
		_cost.add(used)
		if used < 16667:
			OS.delay_usec(16667 - used)
	_tick = Time.get_ticks_usec()


func _walk(sd: int) -> void:
	SaveSystem.pending_new_game = true
	SaveSystem.pending_seed = sd
	DevMode.forced = false
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	var p: Player = world.get_node("Player")
	p.use_device_input = false
	var cm: ChunkManager = world.get_node("ChunkManager")
	for f: Dictionary in cm.gen.atlas.caves():
		if only != "" and f["id"] != only:
			continue
		var xf: Transform3D = f["xform"]
		var door := xf * Vector3(0, 0.1, 7.0)
		cm.load_around_now(door, 1)
		p.global_position = door + Vector3.UP * 0.2
		p.velocity = Vector3.ZERO
		p.stats.health = 100.0
		var stops: Array = (f["cave"]["rooms"] as Array).map(func(r: Dictionary) -> Vector3: return xf * (r["at"] as Vector3))
		stops.append(door)
		var bad := PackedStringArray()
		var steps := 0
		_cost.start()
		for i in stops.size():
			for again in 4:  # 길찾기 한도 때문에 먼 길은 나눠서 온다
				for k in 1200:  # 화면 없이 빨리 돌리면 길 굽기가 걸음을 못 따라온다
					await get_tree().physics_frame
					if k > 5 and cm._pending.is_empty() and cm.chunks.values().all(func(c: TerrainChunk) -> bool: return c.is_nav_on_map()):
						break
				var path := TestHelpers.floor_path(cm.get_world_3d().navigation_map, p.global_position, stops[i])
				_walking = true
				for q in path:
					var k := 0
					while Vector2(q.x - p.global_position.x, q.z - p.global_position.z).length() > 0.4 and k < 600:
						k += 1
						steps += 1
						p.rotation.y = atan2(p.global_position.x - q.x, p.global_position.z - q.z)
						p.move_input = Vector2(0, 1)
						await get_tree().physics_frame
				_walking = false
				if p.global_position.distance_to(stops[i]) < 1.5:
					break
				print("  다시 %d번 %s 길 %d점 남은 %.1f" % [i, p.global_position, path.size(), path[path.size() - 1].distance_to(stops[i]) if not path.is_empty() else -1.0])
			if p.global_position.distance_to(stops[i]) > 1.5:
				bad.append("%d번에서 %.1fm" % [i, p.global_position.distance_to(stops[i])])
		p.move_input = Vector2.ZERO
		_cost.report("%s" % f["id"])
		print("걷기 시드 %d %s: 방 %d곳, %.0f초, 체력 %.0f, 구조 %d, %s" % [sd, f["id"], stops.size() - 1, steps / 60.0, p.stats.health, world.rescued_count, "모두 닿고 나옴" if bad.is_empty() else "막힘 " + ", ".join(bad)])
	world.free()
	SaveSystem.pending_new_game = false
