## 성능 측정: `-- --perf=full`(또는 quick)로 켜면 시작 메뉴 대신 돈다(run_perf_test.bat).
## 정해진 자리에서 화면을 한 바퀴 돌리고, 달리고, 요소를 하나씩 빼 보며 프레임 시간을 재서 글 파일로 남긴다.
## 사용자의 설정과 저장은 읽지도 쓰지도 않는다. Esc로 그만둔다.
##   --perf-tag=이름(결과에 적을 실행 방식)  --perf-out=/경로/파일  --perf-window(전체 화면으로 바꾸지 않음)  --perf-fps=60(프레임 제한)
##   --perf-only=town,cut_city,sprint(이것만: 자리, cut_자리 = 요소별 재기, 달리기)
class_name PerfRun
extends Node

const ARG := "--perf="
const FILE := "ZSGame_perf.txt"
## 자리마다 [이름, 시각, 품질들]. 높음을 기준으로 재고, 무거운 상황만 보통·낮음도 잰다.
## horde = 들판에서 좀비 HORDE마리에 둘러싸임, base = 부품 195개·기계 44대·생존자 4명이 있는 큰 기지(data/perf_base.json, tools/soak로 만듦)
const SPOTS := [["field", 10.0, ["high"]], ["forest", 10.0, ["high", "medium"]], ["taiga", 10.0, ["high"]], ["scrub", 13.0, ["high"]], ["town", 10.0, ["high", "medium"]], ["city", 15.0, ["high", "medium"]],
	["town", 23.0, ["high"]], ["horde", 10.0, ["high", "medium", "low"]], ["base", 10.0, ["high", "medium", "low"]], ["base", 22.0, ["high"]]]
const QUICK_SPOTS := [["field", 10.0, ["high"]], ["forest", 10.0, ["high"]], ["city", 15.0, ["high"]]]
const COMPARE := ["forest", "city", "base"]
const HORDE := 40
const BASE := "res://data/perf_base.json"
## 앞쪽은 아직 정하지 않은 값(바꾸면 얼마나 빨라지는지), 뒤쪽은 요소를 통째로 뺀 것
const CUTS := ["engine_ssao", "shade", "atlas2048", "fxaa", "glow", "sky", "fog", "adjust", "sun_shadow", "tree_shadow", "screen_aa",
	"grass", "ground", "far_land", "buildings", "props", "half_scale", "hud"]
const TURN_SEC := 6.0
const WARM_SEC := 20.0  # 켠 직후에는 드라이버가 셰이더를 다듬는 동안 느리게 그린다(들판이 50으로 나오던 이유). 그동안은 재지 않는다
const CUT_SEC := 0.8
const CUT_ROUNDS := 2
const RUN_SEC := 14.0

var mode := "full"
var tag := "default"
var out_path := ""
var windowed := false
var cap := 0
var only: PackedStringArray = []
var world: Node3D
var player: Player
var cm: ChunkManager
var lines: PackedStringArray = []
var _horde: Array[Zombie] = []
var _base_ready := false
var _base_at := Vector3.ZERO
var _pipes := 0  # 지금까지 준비한 그리기 파이프라인 수
var _pipes_from := 0
var _hitches: PackedStringArray = []
var _label := Label.new()
var _vp: RID
var _begin := 0  # 이번 프레임의 스크립트·물리가 시작된 때(µs)
var _script_us := 0
var _last := 0
var _recording := false
var _rows: Array[PackedFloat32Array] = []  # [프레임, 스크립트·물리, 그리기 준비(CPU), 그리기(GPU)] ms


static func requested() -> bool:
	for a in OS.get_cmdline_user_args():
		if a.begins_with(ARG):
			return true
	return false


func _ready() -> void:
	name = "PerfRun"
	process_mode = Node.PROCESS_MODE_ALWAYS
	process_priority = 1000000  # 다른 모든 스크립트 뒤
	for a in OS.get_cmdline_user_args():
		if a.begins_with(ARG):
			mode = a.trim_prefix(ARG)
		elif a.begins_with("--perf-tag="):
			tag = a.trim_prefix("--perf-tag=")
		elif a.begins_with("--perf-out="):
			out_path = a.trim_prefix("--perf-out=")
		elif a.begins_with("--perf-fps="):
			cap = int(a.trim_prefix("--perf-fps="))
		elif a.begins_with("--perf-only="):
			only = a.trim_prefix("--perf-only=").split(",")
		elif a == "--perf-window":
			windowed = true
	if out_path.is_empty():
		out_path = OS.get_executable_path().get_base_dir().path_join(FILE)
	_vp = get_viewport().get_viewport_rid()
	RenderingServer.viewport_set_measure_render_time(_vp, true)
	get_tree().physics_frame.connect(_mark_begin)
	get_tree().process_frame.connect(_mark_begin)
	_build_label()
	_run.call_deferred()


func _unhandled_key_input(event: InputEvent) -> void:
	if event.is_pressed() and (event as InputEventKey).keycode == KEY_ESCAPE:
		_write("Esc로 그만둠")
		get_tree().quit()


func _mark_begin() -> void:
	if _begin == 0:
		_begin = Time.get_ticks_usec()


func _process(_delta: float) -> void:
	_script_us = Time.get_ticks_usec() - _begin
	_begin = 0
	var now := Time.get_ticks_usec()
	if _recording and _last > 0:
		_rows.append(PackedFloat32Array([(now - _last) / 1000.0, _script_us / 1000.0,
			RenderingServer.viewport_get_measured_render_time_cpu(_vp) + RenderingServer.get_frame_setup_time_cpu(),
			RenderingServer.viewport_get_measured_render_time_gpu(_vp)]))
		var pipes := _pipelines()
		if now - _last > 60000 and _hitches.size() < 6:
			_hitches.append("%.0fms(새 파이프라인 %d, 스크립트 %.0fms)" % [(now - _last) / 1000.0, pipes - _pipes, _script_us / 1000.0])
		_pipes = pipes
	_last = now


## 처음 그리는 모양마다 드라이버가 셰이더를 준비한다. 화면이 그것을 기다리면 멈칫한다.
static func _pipelines() -> int:
	var n := 0
	for k: int in [RenderingServer.RENDERING_INFO_PIPELINE_COMPILATIONS_CANVAS, RenderingServer.RENDERING_INFO_PIPELINE_COMPILATIONS_MESH,
			RenderingServer.RENDERING_INFO_PIPELINE_COMPILATIONS_SURFACE, RenderingServer.RENDERING_INFO_PIPELINE_COMPILATIONS_DRAW]:
		n += RenderingServer.get_rendering_info(k)
	return n


func _run() -> void:
	Settings.use_scratch_file()
	if not windowed:
		Settings.values["window_mode"] = "borderless"
	Settings.values["vsync"] = false
	Settings.values["max_fps"] = cap
	Settings.apply()
	WorldTime.reset()
	WorldTime.force_weather("clear")
	SaveSystem.pending_new_game = false
	SaveSystem.pending_load_slot = ""
	world = load("res://game/world/open_world.tscn").instantiate()
	world.set("autosave_sec", 0.0)
	get_tree().root.add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0)
	await get_tree().create_timer(1.0).timeout
	_header()
	var spots: Array = SPOTS if mode == "full" else QUICK_SPOTS
	if not only.is_empty():
		spots = spots.filter(func(e: Array) -> bool: return only.has(e[0]))
	_say("셰이더를 준비하는 중")
	Settings.set_value("quality", "high")
	await get_tree().create_timer(WARM_SEC).timeout
	for i in spots.size():
		await _go(spots[i][0], spots[i][1])
		for q: String in spots[i][2]:
			_say("%d/%d  %s · %s" % [i + 1, spots.size(), spots[i][0], q])
			Settings.set_value("quality", q)
			await _settle()
			await _turn()
			_row("%s %02d시 %s" % [spots[i][0], int(spots[i][1]), q])
	if mode == "full":
		for spot: String in COMPARE:
			if only.is_empty() or only.has("cut_" + spot):
				await _go(spot, 10.0)
				await _compare(spot, "high")
		if only.is_empty() or only.has("sprint"):
			await _sprint("high")
			await _sprint("low")
	_write("끝")
	_say("측정이 끝났습니다. 잠시 뒤 닫힙니다.")
	await get_tree().create_timer(1.0).timeout
	get_tree().quit()


func _header() -> void:
	var size := get_window().size
	lines.append("")
	lines.append("===== %s · %s · v%s =====" % [Time.get_datetime_string_from_system(false, true), tag, ProjectSettings.get_setting("application/config/version", "?")])
	lines.append("GPU %s | %s / %s | %s" % [RenderingServer.get_video_adapter_name(), RenderingServer.get_current_rendering_method(),
		RenderingServer.get_current_rendering_driver_name(), RenderingServer.get_video_adapter_api_version()])
	lines.append("드라이버 %s" % ", ".join(OS.get_video_adapter_driver_info()))
	lines.append("CPU %s (%d) | 메모리 %.1fGB | %s %s" % [OS.get_processor_name(), OS.get_processor_count(),
		float(OS.get_memory_info()["physical"]) / 1073741824.0, OS.get_name(), OS.get_version()])
	lines.append("화면 %dx%d, 모니터 %dx%d %.0fHz | 전원 %s" % [size.x, size.y, DisplayServer.screen_get_size().x, DisplayServer.screen_get_size().y,
		DisplayServer.screen_get_refresh_rate(), _power()])
	lines.append("ms: 프레임 평균(느린 1%) | 스크립트·물리 | 그리기 준비 CPU | 그리기 GPU || 물체 / 삼각형 / 그리기 호출")


func _power() -> String:
	# 배터리로 돌면 노트북이 스스로 느려지므로 함께 적는다
	if OS.has_feature("windows"):
		var out: Array = []
		if OS.execute("powershell", ["-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus; (Get-CimInstance Win32_Battery).EstimatedChargeRemaining; (powercfg /getactivescheme)"], out) == 0 and not out.is_empty():
			return str(out[0]).strip_edges().replace("\r", "").replace("\n", " / ") + " (1 = 배터리, 2 = 충전기)"
	return "모름"


func _go(spot: String, hour: float) -> void:
	for z in _horde:
		if is_instance_valid(z) and z.is_active():
			z.deactivate()
	_horde.clear()
	var at := _load_base() if spot == "base" else DrawCuts.stand(cm.gen, Vector3.ZERO, "field" if spot == "horde" else spot)
	WorldTime.set_hour(hour)
	WorldTime.force_weather("clear")
	WorldTime.time_scale = 1.0
	player.velocity = Vector3.ZERO
	player.move_input = Vector2.ZERO
	player.global_position = at[0]
	player.rotation.y = at[1]
	player.head.rotation.x = -0.04
	cm.load_around_now(player.global_position, 1)
	await get_tree().process_frame
	if spot == "horde":
		var spawner: ZombieSpawner = world.get_node("ZombieSpawner")
		for i in HORDE:
			var a := TAU * i / HORDE
			var p := player.global_position + Vector3(cos(a), 0.0, sin(a)) * (9.0 + 3.0 * (i % 5))
			p.y = cm.gen.height(p.x, p.z) + 0.1
			_horde.append(spawner.spawn("walker", p, i + 1))


## 큰 기지를 불러와 마당에 선다(저장 파일은 만들지 않는다).
func _load_base() -> Array:
	if not _base_ready:
		_base_ready = SaveSystem.apply_save_data(JSON.parse_string(FileAccess.get_file_as_string(BASE))) == OK
		_base_at = player.global_position
	return [_base_at, 0.0]


## 청크와 풀이 다 올라오고 셰이더 준비가 끝날 때까지 기다린다.
func _settle() -> void:
	var calm := 0
	var t := Time.get_ticks_msec()
	while calm < 45 and Time.get_ticks_msec() - t < 25000:
		await get_tree().physics_frame
		var busy := not cm._pending.is_empty() or not cm._collision_queue.is_empty()
		for c: Vector2i in cm.chunks:
			busy = busy or cm.chunks[c].grass_state == TerrainChunk.GRASS_REQUESTED
		calm = 0 if busy else calm + 1
	# 한 바퀴를 빠르게 먼저 보아 처음 나오는 모양의 준비 시간이 재는 값에 섞이지 않게 한다
	for i in 24:
		player.rotation.y += TAU / 24.0
		await get_tree().process_frame


func _start() -> void:
	_rows.clear()
	_hitches.clear()
	_pipes = _pipelines()
	_pipes_from = _pipes
	_last = 0
	_recording = true


func _turn() -> void:
	var from := player.rotation.y
	_start()
	var t := 0.0
	while t < TURN_SEC:
		await get_tree().process_frame
		t += get_process_delta_time()
		player.rotation.y = from + TAU * t / TURN_SEC
	_recording = false
	player.rotation.y = from


## 요소를 하나씩 빼며 되풀이해 재고, 다 그린 때와의 차이를 적는다.
func _compare(spot: String, q: String) -> void:
	Settings.set_value("quality", q)
	await _settle()
	WorldTime.time_scale = 0.0
	world.get_node("ZombieSpawner").enabled = false
	var got := {"all": []}
	for r in CUT_ROUNDS:
		for cut: String in CUTS:
			_say("%s %s  %d/%d  %s" % [spot, q, r + 1, CUT_ROUNDS, cut])
			for one: String in ["all", cut]:
				var undo := DrawCuts.apply(world, one) if one != "all" else Callable()
				for i in 6:
					await get_tree().process_frame
				_start()
				await get_tree().create_timer(CUT_SEC * (1.0 if one != "all" else 0.4)).timeout
				_recording = false
				if undo.is_valid():
					undo.call()
				if not got.has(one):
					got[one] = []
				got[one].append_array(_rows.duplicate())
	var base := _medians(got["all"])
	lines.append("[%s %s 요소별] 전부: 프레임 %.2f 스크립트 %.2f 준비 %.2f GPU %.2f" % [spot, q, base[0], base[1], base[2], base[3]])
	for cut: String in CUTS:
		var m := _medians(got[cut])
		lines.append("  -%-14s 프레임 %+.2f  스크립트 %+.2f  준비 %+.2f  GPU %+.2f" % [cut, m[0] - base[0], m[1] - base[1], m[2] - base[2], m[3] - base[3]])
	_write()
	WorldTime.time_scale = 1.0
	world.get_node("ZombieSpawner").enabled = true


## 들판에서 마을까지 달리며 새 땅이 올라올 때의 멈칫을 잰다.
func _sprint(q: String) -> void:
	Settings.set_value("quality", q)
	await _go("field", 10.0)
	await _settle()
	_say("달리기")
	var from := Vector2(player.global_position.x, player.global_position.z)
	var town := DrawCuts.stand(cm.gen, player.global_position, "town")
	var dir := (Vector2(town[0].x, town[0].z) - from).normalized()
	player.set_physics_process(false)
	player.rotation.y = atan2(-dir.x, -dir.y)
	_start()
	var t := 0.0
	while t < RUN_SEC:
		await get_tree().physics_frame
		t += get_physics_process_delta_time()
		var p := from + dir * t * 9.0
		player.global_position = Vector3(p.x, cm.gen.height(p.x, p.y) + 0.1, p.y)
	_recording = false
	player.set_physics_process(true)
	_row("달리기 %s" % q)


func _row(title: String) -> void:
	if _rows.is_empty():
		return
	var n := _rows.size()
	var frame: Array = _rows.map(func(r: PackedFloat32Array) -> float: return r[0])
	frame.sort()
	var sum := [0.0, 0.0, 0.0, 0.0]
	for r in _rows:
		for k in 4:
			sum[k] += r[k]
	var slow: Array = frame.slice(maxi(0, n - maxi(1, n / 100)))
	var slow_ms: float = slow.reduce(func(a: float, b: float) -> float: return a + b, 0.0) / slow.size()
	var info: Array = [RenderingServer.VIEWPORT_RENDER_INFO_OBJECTS_IN_FRAME, RenderingServer.VIEWPORT_RENDER_INFO_PRIMITIVES_IN_FRAME, RenderingServer.VIEWPORT_RENDER_INFO_DRAW_CALLS_IN_FRAME].map(
		func(k: int) -> int: return RenderingServer.viewport_get_render_info(_vp, RenderingServer.VIEWPORT_RENDER_INFO_TYPE_VISIBLE, k) + RenderingServer.viewport_get_render_info(_vp, RenderingServer.VIEWPORT_RENDER_INFO_TYPE_SHADOW, k))
	var over := _rows.filter(func(r: PackedFloat32Array) -> bool: return r[0] > 1000.0 / 60.0).size()
	lines.append("%-18s FPS %6.1f (느린 1%% %5.1f, 60 미만 %3d%%) | %.2f (%.2f) | %.2f | %.2f | %.2f || %d / %d / %d" % [title, 1000.0 * n / sum[0], 1000.0 / slow_ms, roundi(100.0 * over / n),
		sum[0] / n, slow_ms, sum[1] / n, sum[2] / n, sum[3] / n, info[0], info[1], info[2]])
	if _pipes > _pipes_from:
		lines.append("  재는 동안 새로 준비한 파이프라인 %d" % (_pipes - _pipes_from))
	if not _hitches.is_empty():
		lines.append("  멈칫: " + ", ".join(_hitches))
	_write()


static func _medians(rows: Array) -> Array:
	var out: Array = []
	for k in 4:
		var v: Array = rows.map(func(r: PackedFloat32Array) -> float: return r[k])
		v.sort()
		out.append(v[v.size() / 2] if not v.is_empty() else 0.0)
	return out


## 지금까지의 줄을 파일 끝에 붙인다(중간에 꺼져도 남도록 그때그때).
func _write(last := "") -> void:
	if not last.is_empty():
		lines.append(last)
	var f: FileAccess = null
	for p: String in [out_path, "user://" + FILE]:  # 실행 파일 옆에 못 쓰면 사용자 폴더에
		f = FileAccess.open(p, FileAccess.READ_WRITE) if FileAccess.file_exists(p) else FileAccess.open(p, FileAccess.WRITE)
		if f != null:
			break
	if f == null:
		return
	if f.get_length() == 0:
		f.store_string("\ufeff")  # 메모장이 한글을 바로 읽게
	f.seek_end()
	for l in lines:
		print(l)
		f.store_string(l + "\r\n")
	lines.clear()


func _build_label() -> void:
	var layer := CanvasLayer.new()
	layer.layer = 120
	add_child(layer)
	_label.position = Vector2(20, 20)
	_label.add_theme_constant_override("outline_size", 6)
	_label.add_theme_color_override("font_outline_color", Color.BLACK)
	layer.add_child(_label)
	_say("준비하는 중")


func _say(what: String) -> void:
	_label.text = "성능 측정 중 (그만두기 Esc)\n" + what
