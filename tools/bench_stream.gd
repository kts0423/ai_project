## 이동 중 끊김 측정(개발용, 게임에 포함 안 됨): 플레이어를 정해진 길로 일정 속도로 옮기며
## 청크 완성·내리기·풀·길찾기 마무리의 메인 스레드 시간(TerrainChunk.prof)과 물리 프레임 시간을 잰다.
## 실행: godot --headless --path . res://tools/bench_stream.tscn [-- --speed=8 --frames=6000 --split=0(예전 방식 비교)]
## (헤드리스는 그리기 비용 없이 CPU 쪽만. 화면 있는 실행은 xvfb.)
extends Node

var speed := 8.0
var max_frames := 6000
var split := true
## 지나갈 점들(x, z): 시작 → 첫 마을(동쪽) → 도로 따라 더 동쪽 → 북쪽 숲 → 서쪽
const PATH := [Vector2(0, 0), Vector2(210, -50), Vector2(520, -60), Vector2(520, -420), Vector2(120, -420)]
var world: Node3D
var player: Player
var cm: ChunkManager
var _frame_us: Array[int] = []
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
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0)
	for i in 240:
		await get_tree().physics_frame
	TerrainChunk.profile = true
	TerrainChunk.prof.clear()
	var seg := 0
	var pos := PATH[0]
	var last := Time.get_ticks_usec()
	var frames := 0
	while seg < PATH.size() - 1 and frames < max_frames:
		var target: Vector2 = PATH[seg + 1]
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
		_frame_us.append(now - last)
		if now - last > 8000:
			_slow.append([now - last, _ran_since(before)])
		last = now
		frames += 1
	_report(frames)
	get_tree().quit()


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
	print("[stream] split=%s frames=%d speed=%.1f chunks_loaded=%d unloaded=%d frame_avg=%.2fms p99=%.2fms max=%.2fms over16=%d over33=%d" % [
		split, frames, speed, cm.loaded_count_total, cm.unloaded_count_total,
		sorted.reduce(func(a: int, b: int) -> int: return a + b, 0) / 1000.0 / maxi(1, n),
		sorted[int(n * 0.99)] / 1000.0, sorted[n - 1] / 1000.0, over.call(16.7), over.call(33.3)])
	_slow.sort_custom(func(a: Array, b: Array) -> bool: return a[0] > b[0])
	for e: Array in _slow.slice(0, 12):
		print("[stream] slow frame %.2fms: %s" % [e[0] / 1000.0, e[1]])
	var keys := TerrainChunk.prof.keys()
	keys.sort()
	for k: String in keys:
		var e: Array = TerrainChunk.prof[k]
		print("[stream] %-20s n=%4d avg=%7.2fms max=%7.2fms" % [k, e[2], e[0] / 1000.0 / maxi(1, e[2]), e[1] / 1000.0])
