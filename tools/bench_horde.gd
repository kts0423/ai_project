## 호드 렌더링·처리 측정(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/bench_horde.tscn -- --count=120 [--at=x,z] [--frames=600] [--lod=1.0] [--hour=22] [--yaw=-90] [--specials=1] [--quality=low|medium|high] [--scale=0.75] [--fsr=0]
## (--at: 시작 위치, 예: 숲 96,-32 / 첫 마을 거리 103,-53. --lod: 메시 LOD 기준 픽셀. --hour: 시각(밤 가로등 측정). --yaw: 바라볼 방향(도))
## --specials=1: 최종 습격 비율로 산성꾼·철갑꾼을 섞고 폭군 2마리를 더한다(끄면 v0.30과 같은 구성).
## 오픈월드 시작 지점에서 좀비 count마리를 6~70m 둘레에 만들고(습격 좀비처럼 다가옴) 600프레임을 잰다.
## CPU만 볼 때: godot --headless --fixed-fps 60 --path . res://tools/bench_horde.tscn -- --count=70
## → tick_avg·p95·max = 물리 프레임 하나에 메인 스레드가 쓴 시간(좀비 처리 + 물리·길찾기 서버). 16.7ms를 넘으면 60FPS가 안 된다.
extends Node

var count := 120
var frames := 600
var at := Vector2.INF
var hour := 10.0
var yaw := 0.0
var specials := false
var world: Node3D
var player: Player
var cm: ChunkManager
var _times: Array[float] = []
var _last_us := 0
var _ticks: Array[float] = []
var _tick_start := 0


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--count="):
			count = int(arg.substr(8))
		elif arg.begins_with("--frames="):
			frames = int(arg.substr(9))
		elif arg.begins_with("--lod="):
			get_viewport().mesh_lod_threshold = float(arg.substr(6))
		elif arg.begins_with("--at="):
			var xz := arg.substr(5).split(",")
			at = Vector2(float(xz[0]), float(xz[1]))
		elif arg.begins_with("--specials="):
			specials = arg.substr(11) != "0"
		elif arg.begins_with("--hour="):
			hour = float(arg.substr(7))
		elif arg.begins_with("--yaw="):
			yaw = deg_to_rad(float(arg.substr(6)))
		elif arg.begins_with("--quality="):
			Settings.set_value("quality", arg.substr(10))
		elif arg.begins_with("--scale="):
			Settings.set_value("render_scale", float(arg.substr(8)))
		elif arg.begins_with("--fsr="):
			Settings.set_value("fsr", arg.substr(6) != "0")
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(hour)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	(world.get_node("RaidDirector") as RaidDirector).enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	if at != Vector2.INF:
		var y: float = cm.gen.height(at.x, at.y) + 1.0
		player.global_position = Vector3(at.x, y, at.y)
	player.rotation.y = yaw
	world.get_node("EnvironmentController").apply_now()
	var vp := get_viewport().get_viewport_rid()
	RenderingServer.viewport_set_measure_render_time(vp, true)
	await _frames(120)
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 30000:
		var all := true
		for w in cm.wanted_chunks(player.global_position):
			all = all and cm.chunks.has(w) and cm.chunks[w].is_nav_on_map()
		if all:
			break
		await get_tree().process_frame
	while Time.get_ticks_msec() - t0 < 30000 and _grass_pending():
		await get_tree().process_frame
	await _frames(30)
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	sp._rng.seed = 99
	sp.hard_cap = maxi(count, sp.hard_cap)
	var made := 0
	for i in count * 3:
		if made >= count:
			break
		var type: String = ["walker", "walker", "runner", "brute", "bloater", "screamer"][i % 6]
		if specials and made < 2:
			type = "tyrant"
		elif specials and i % 14 in [0, 1]:  # 둘 다 7%쯤
			type = ["spitter", "armored"][i % 14]
		var z := sp.try_spawn_ring(player.global_position, 6.0, 70.0, type)
		if z != null:
			z.hunting = true
			z.go_investigate(player.global_position)
			made += 1
	await _frames(30)
	var draw := 0.0
	var objs := 0.0
	var prims := 0.0
	var phys := 0.0
	var cpu_r := 0.0
	var gpu_r := 0.0
	var n := frames
	get_tree().physics_frame.connect(_on_physics_frame)
	get_tree().process_frame.connect(_close_tick)
	_last_us = Time.get_ticks_usec()
	for i in n:
		await get_tree().process_frame
		var now := Time.get_ticks_usec()
		_times.append((now - _last_us) / 1000.0)
		_last_us = now
		draw += Performance.get_monitor(Performance.RENDER_TOTAL_DRAW_CALLS_IN_FRAME)
		objs += Performance.get_monitor(Performance.RENDER_TOTAL_OBJECTS_IN_FRAME)
		prims += Performance.get_monitor(Performance.RENDER_TOTAL_PRIMITIVES_IN_FRAME)
		phys += Performance.get_monitor(Performance.TIME_PHYSICS_PROCESS) * 1000.0
		cpu_r += RenderingServer.viewport_get_measured_render_time_cpu(vp) + RenderingServer.get_frame_setup_time_cpu()
		gpu_r += RenderingServer.viewport_get_measured_render_time_gpu(vp)
	get_tree().physics_frame.disconnect(_on_physics_frame)
	_times.sort()
	_ticks.sort()
	var avg := 0.0
	for t in _times:
		avg += t
	avg /= _times.size()
	var sl := world.get_node_or_null("StreetLights") as StreetLights
	var lit := sl.lit_lamps().size() if sl != null else -1
	print("[bench] hour=%.1f street_lights=%d grass_clumps=%d" % [WorldTime.hour, lit, _grass_clumps()])
	print("[bench] quality=%s render_scale=%.2f fsr=%s shadows=%s view_radius=%d grass=%d" % [Settings.quality(), float(Settings.get_value("render_scale")), Settings.uses_fsr(), Settings.get_value("shadows"), int(Settings.get_value("view_radius")), int(Settings.get_value("grass"))])
	print("[bench] renderer=%s zombies=%d alive=%d frame_avg=%.2fms p95=%.2fms draw_calls=%.0f objects=%.0f primitives=%.0f physics=%.2fms render_cpu=%.2fms render_gpu=%.2fms" % [
		RenderingServer.get_current_rendering_method(), made, sp.active_count(), avg, _times[int(_times.size() * 0.95)],
		draw / n, objs / n, prims / n, phys / n, cpu_r / n, gpu_r / n])
	var tick_avg := 0.0
	for t in _ticks:
		tick_avg += t / _ticks.size()
	print("[bench] ticks=%d tick_avg=%.2fms tick_p50=%.2fms tick_p95=%.2fms tick_max=%.2fms over_16.7ms=%d" % [
		_ticks.size(), tick_avg, _ticks[_ticks.size() / 2], _ticks[int(_ticks.size() * 0.95)], _ticks[-1],
		_ticks.filter(func(t: float) -> bool: return t > 16.7).size()])
	Sfx.quit_game(0)


## 물리 프레임 시작 → 다음 물리 프레임이나 그리기 프레임 시작까지가 물리 프레임 하나의 시간.
func _on_physics_frame() -> void:
	_close_tick()
	_tick_start = Time.get_ticks_usec()
	player.stats.health = 1e6  # 측정 중 죽지 않게(죽으면 좀비가 흩어진다)


func _close_tick() -> void:
	if _tick_start != 0:
		_ticks.append((Time.get_ticks_usec() - _tick_start) / 1000.0)
	_tick_start = 0


func _frames(k: int) -> void:
	for i in k:
		await get_tree().process_frame


## 풀이 있는 판에서는 가까운 청크 풀이 다 만들어질 때까지 기다린다(풀 없는 예전 판과 같은 파일로 비교하려고 이름으로 확인).
func _grass_pending() -> bool:
	for c: Vector2i in cm.chunks:
		var ch: Node = cm.chunks[c]
		if "grass_state" in ch and int(ch.get("grass_state")) == 1:
			return true
	return false


func _grass_clumps() -> int:
	var total := 0
	for c: Vector2i in cm.chunks:
		var ch: Node = cm.chunks[c]
		if ch.has_method("grass_count"):
			total += int(ch.call("grass_count"))
	return total
