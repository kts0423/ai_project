## 이동 중 끊김 측정(개발용, 게임에 포함 안 됨): 플레이어를 정해진 길로 일정 속도로 옮기며
## 청크 완성·내리기·풀·길찾기 마무리의 메인 스레드 시간(TerrainChunk.prof)과 물리 프레임 시간을 잰다.
## 실행: godot --headless --path . res://tools/bench_stream.tscn [-- --speed=8 --frames=6000 --split=0 --spread=0(예전 방식 비교) --facility|--kind=시설|--metro(열차를 몰고 순환선을 달림)]
## (헤드리스는 그리기 비용 없이 CPU 쪽만. 화면 있는 실행은 xvfb.)
## --fixed-fps 60을 붙이면 쉬지 않고 돌아 작업 스레드와 메인 스레드가 CPU를 다투는 최악 경우가 되고,
## 빼면 실제처럼 1초 60프레임으로 쉬어 가며 돈다. 어느 쪽이든 busy(메인 스레드 처리 시간)를 함께 본다.
extends Node

var speed := 8.0
var max_frames := 6000
var split := true
var spread := true
## 지나갈 점들(x, z): 시작 → 첫 마을(동쪽) → 도로 따라 더 동쪽 → 북쪽 숲 → 서쪽
const PATH := [Vector2(0, 0), Vector2(210, -50), Vector2(520, -60), Vector2(520, -420), Vector2(120, -420)]
## --facility: 마을 대신 군사시설 정문으로 들어가 뒤로 나가는 길
var through_facility := false
var path: Array = PATH
var world: Node3D
var player: Player
var cm: ChunkManager
var _frame_us: Array[int] = []
## 프레임마다 메인 스레드가 실제로 일한 시간(µs): 물리 단계 시작 → 이 노드의 _process(가장 마지막 순서)
## 뒤 미룬 호출까지. 헤드리스에서는 frame_post_draw가 오지 않아 이렇게 잰다.
var _busy_us: Array[int] = []
var _slow_busy: Array = []
var _t_start := 0
var _before_busy: Dictionary = {}
## 가장 느린 프레임들: [µs, 그 프레임에 돈 단계들]
var _slow: Array = []


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--speed="):
			speed = float(arg.substr(8))
		elif arg.begins_with("--frames="):
			max_frames = int(arg.substr(9))
		elif arg.begins_with("--split="):
			split = arg.substr(8) != "0"
		elif arg.begins_with("--spread="):
			spread = arg.substr(9) != "0"
		elif arg == "--facility" or arg.begins_with("--kind="):
			through_facility = true
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(12.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	player.set_physics_process(false)
	cm = world.get_node("ChunkManager")
	cm.split_finish = split
	cm.spread_free = spread
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0)
	if through_facility:
		var f: Dictionary = cm.gen.atlas.facilities()[2 if OS.get_cmdline_user_args().has("--lab") else (1 if OS.get_cmdline_user_args().has("--plant") else 0)]
		for e: Dictionary in cm.gen.atlas.facilities():
			if OS.get_cmdline_user_args().has("--kind=" + str(e["kind"])):
				f = e
		path = [Vector2(0, 210), Vector2(0, 60), Vector2(0, -60), Vector2(0, -210)].map(func(p: Vector2) -> Vector2: return FacilityGen.to_world(f, p))
		player.global_position = Vector3(path[0].x, cm.gen.height(path[0].x, path[0].y) + 1.0, path[0].y)
		cm.load_around_now(player.global_position, 1)
	var ride: MetroSystem = null
	if OS.get_cmdline_user_args().has("--metro"):
		ride = world.get_node("Metro")
		ride.ensure_ready()
		cm.load_around_now(ride.train.global_position, 1)
		player.global_position = ride.train.global_position
	for i in 240:
		await get_tree().physics_frame
	if ride != null:
		player.set_physics_process(true)
		ride.fuel = 30.0
		ride.board(player, 1.0)
		player.move_input = Vector2(0, 1)
	var dark := 0
	TerrainChunk.profile = true
	TerrainChunk.prof.clear()
	process_priority = 1 << 30
	var seg := 0
	var pos: Vector2 = path[0]
	var last := Time.get_ticks_usec()
	var frames := 0
	while ride != null and frames < max_frames:
		var ran := _counts()
		await get_tree().physics_frame
		var t := Time.get_ticks_usec()
		_t_start = t
		_before_busy = _counts()
		_frame_us.append(t - last)
		if t - last > 8000:
			_slow.append([t - last, _ran_since(ran)])
		last = t
		frames += 1
		if cm.chunk_at(ride.map.pose(ride.t + 60.0).origin) == null:
			dark += 1
	if ride != null:
		print("[stream] metro: %.0fm at up to %.1fm/s, frames without the chunk 60m ahead: %d" % [ride.v * frames / 60.0, ride.v, dark])
		_report(frames)
		get_tree().quit()
		return
	while seg < path.size() - 1 and frames < max_frames:
		var target: Vector2 = path[seg + 1]
		var step := speed / 60.0
		if pos.distance_to(target) <= step:
			pos = target
			seg += 1
		else:
			pos += (target - pos).normalized() * step
		player.global_position = Vector3(pos.x, cm.gen.height(pos.x, pos.y) + 1.0, pos.y)
		var before := _counts()
		await get_tree().physics_frame
		var now := Time.get_ticks_usec()
		_t_start = now
		_before_busy = _counts()
		_frame_us.append(now - last)
		if now - last > 8000:
			_slow.append([now - last, _ran_since(before)])
		last = now
		frames += 1
	_report(frames)
	get_tree().quit()


func _process(_delta: float) -> void:
	if _t_start != 0:
		_on_frame_end.call_deferred()


func _on_frame_end() -> void:
	if _t_start == 0:
		return
	var busy := Time.get_ticks_usec() - _t_start
	_t_start = 0
	_busy_us.append(busy)
	if busy > 4000:
		_slow_busy.append([busy, _ran_since(_before_busy)])


func _counts() -> Dictionary:
	var d := {}
	for k: String in TerrainChunk.prof:
		d[k] = int(TerrainChunk.prof[k][2])
	return d


func _ran_since(before: Dictionary) -> String:
	var out: PackedStringArray = []
	for k: String in TerrainChunk.prof:
		if k.begins_with("TOTAL_") and int(TerrainChunk.prof[k][2]) > int(before.get(k, 0)):
			out.append(k.substr(6))
	return ",".join(out) if not out.is_empty() else "-"


func _report(frames: int) -> void:
	var sorted := _frame_us.duplicate()
	sorted.sort()
	var n := sorted.size()
	var over := func(ms: float) -> int: return sorted.filter(func(u: int) -> bool: return u > ms * 1000.0).size()
	print("[stream] spread=%s" % spread)
	print("[stream] split=%s frames=%d speed=%.1f chunks_loaded=%d unloaded=%d frame_avg=%.2fms p99=%.2fms max=%.2fms over16=%d over33=%d" % [
		split, frames, speed, cm.loaded_count_total, cm.unloaded_count_total,
		sorted.reduce(func(a: int, b: int) -> int: return a + b, 0) / 1000.0 / maxi(1, n),
		sorted[int(n * 0.99)] / 1000.0, sorted[n - 1] / 1000.0, over.call(16.7), over.call(33.3)])
	var bs := _busy_us.duplicate()
	bs.sort()
	var bn := bs.size()
	print("[stream] busy avg=%.2fms p99=%.2fms max=%.2fms over8=%d over16=%d" % [
		bs.reduce(func(a: int, b: int) -> int: return a + b, 0) / 1000.0 / maxi(1, bn),
		bs[int(bn * 0.99)] / 1000.0, bs[bn - 1] / 1000.0,
		bs.filter(func(u: int) -> bool: return u > 8000).size(), bs.filter(func(u: int) -> bool: return u > 16700).size()])
	_slow_busy.sort_custom(func(a: Array, b: Array) -> bool: return a[0] > b[0])
	for e: Array in _slow_busy.slice(0, 10):
		print("[stream] busy frame %.2fms: %s" % [e[0] / 1000.0, e[1]])
	_slow.sort_custom(func(a: Array, b: Array) -> bool: return a[0] > b[0])
	for e: Array in _slow.slice(0, 12):
		print("[stream] slow frame %.2fms: %s" % [e[0] / 1000.0, e[1]])
	var keys := TerrainChunk.prof.keys()
	keys.sort()
	for k: String in keys:
		var e: Array = TerrainChunk.prof[k]
		print("[stream] %-20s n=%4d avg=%7.2fms max=%7.2fms" % [k, e[2], e[0] / 1000.0 / maxi(1, e[2]), e[1] / 1000.0])
