## 장면마다 무엇을 그리는 데 얼마나 드는지 잰다(개발용, 게임에 포함 안 됨). 같은 자리·시각·날씨에서 요소를 하나씩 빼며 비교한다.
## 실행: godot --path . --resolution 960x540 res://tools/bench_draw.tscn -- [--spots=field,forest,town,city] [--q=low,medium,high]
##   [--cuts=grass,near_trees,far_cards,horizon_trees,far_land,ground,buildings,props,sun_shadow,effects] [--frames=1] [--seconds=30(장면·품질마다 되풀이해 재는 시간)] [--shot=/폴더]
##   --fly=높이(m): 소형 헬기를 몰고 그 자리 위에 떠서 앞을 조금 내려다본다
##   자리 base = 측정용 큰 기지(--yaw=바라볼 방향(도))
## 출력: 화면에 보이는 물체·삼각형·그리기 호출(카메라 + 그림자), GPU 시간(중앙값). --frames=0이면 시간은 재지 않는다.
extends Node

var args := {"spots": "field,forest,town,city", "q": "low,medium,high", "cuts": "", "frames": "1", "seconds": "30", "shot": "", "hour": "10", "weather": "clear", "yaw": "0", "fly": "0"}
var world: Node3D
var player: Player
var cm: ChunkManager
var vp: RID
var heli: Heli


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=")
		if kv.size() == 2:
			args[kv[0]] = kv[1]
	Settings.reset_to_defaults()
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(float(args["hour"]))
	WorldTime.force_weather(str(args["weather"]))
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	(world.get_node("HUD") as CanvasLayer).visible = false
	cm = world.get_node("ChunkManager")
	vp = get_viewport().get_viewport_rid()
	Engine.max_physics_steps_per_frame = 1
	RenderingServer.viewport_set_measure_render_time(vp, true)
	for spot: String in str(args["spots"]).split(",", false):
		var yaw := _go(spot)
		for q: String in str(args["q"]).split(",", false):
			Settings.set_value("quality", q)
			world.get_node("EnvironmentController").set_process(true)
			await _settle(yaw)
			var rows: PackedStringArray = ["all"]
			rows.append_array(str(args["cuts"]).split(",", false))
			var times := {}
			if int(args["frames"]) > 0:
				for i in 12:
					await get_tree().process_frame
			var stop := Time.get_ticks_msec() + int(float(args["seconds"]) * 1000.0)
			for r in 1000:
				if r > (0 if int(args["frames"]) == 0 else 2) and (int(args["frames"]) == 0 or Time.get_ticks_msec() > stop):
					break  # 번갈아 재서 컴퓨터가 느려졌다 빨라지는 영향을 줄인다
				for cut in rows:
					var undo := DrawCuts.apply(world, cut)
					var info := await _measure()
					undo.call()
					if not times.has(cut):
						times[cut] = [info, []]
					if r > 0 or int(args["frames"]) == 0:  # 첫 바퀴는 셰이더 준비가 섞여 버린다
						times[cut][1].append_array(info["ms"])
			for cut in rows:
				var info: Dictionary = times[cut][0]
				var ms: Array = times[cut][1]
				ms.sort()
				print("draw %-7s %-6s %-13s gpu_ms=%6.1f (n=%d)  view: obj=%d prims=%d calls=%d  shadow: obj=%d prims=%d calls=%d" % [spot, q, cut,
					ms[ms.size() / 2] if not ms.is_empty() else 0.0, ms.size(), info["v"][0], info["v"][1], info["v"][2], info["s"][0], info["s"][1], info["s"][2]])
			if not str(args["shot"]).is_empty():
				DirAccess.make_dir_recursive_absolute(args["shot"])
				await _stop_wind()  # 두 판의 그림을 점마다 견줄 수 있게
				await RenderingServer.frame_post_draw
				get_viewport().get_texture().get_image().save_png("%s/%s_%s.png" % [args["shot"], spot, q])
				for cut in str(args["cuts"]).split(",", false):  # 하나씩 바꾼 그림(점마다 견주기용)
					var undo := DrawCuts.apply(world, cut)
					for i in 3:
						await get_tree().process_frame
					await RenderingServer.frame_post_draw
					get_viewport().get_texture().get_image().save_png("%s/%s_%s_%s.png" % [args["shot"], spot, q, cut])
					undo.call()
	get_tree().quit()


func _stop_wind() -> void:
	player.process_mode = Node.PROCESS_MODE_DISABLED  # 서 있는 자리와 손 흔들림도 그대로
	world.get_node("EnvironmentController").set_process(false)
	Grass.material().set_shader_parameter("wind", 0.0)
	for n: Node in cm.find_children("MM_*", "MultiMeshInstance3D", true, false):
		if (n as MultiMeshInstance3D).material_override is ShaderMaterial:
			((n as MultiMeshInstance3D).material_override as ShaderMaterial).set_shader_parameter("wind", 0.0)
	RenderingServer.global_shader_parameter_set("cloud_shift", Vector2.ZERO)
	for i in 3:
		await get_tree().process_frame


func _measure() -> Dictionary:
	var ms: Array = []
	for i in int(args["frames"]) + 2:
		await get_tree().process_frame
		await RenderingServer.frame_post_draw
		if i >= 2:
			ms.append(RenderingServer.viewport_get_measured_render_time_gpu(vp))
	var out := {"ms": ms}
	for t: Array in [["v", RenderingServer.VIEWPORT_RENDER_INFO_TYPE_VISIBLE], ["s", RenderingServer.VIEWPORT_RENDER_INFO_TYPE_SHADOW]]:
		out[t[0]] = [RenderingServer.viewport_get_render_info(vp, t[1], RenderingServer.VIEWPORT_RENDER_INFO_OBJECTS_IN_FRAME),
			RenderingServer.viewport_get_render_info(vp, t[1], RenderingServer.VIEWPORT_RENDER_INFO_PRIMITIVES_IN_FRAME),
			RenderingServer.viewport_get_render_info(vp, t[1], RenderingServer.VIEWPORT_RENDER_INFO_DRAW_CALLS_IN_FRAME)]
	return out


## 자리로 옮기고 바라볼 방향(라디안)을 준다.
func _go(spot: String) -> float:
	if spot == "base":  # 측정용 큰 기지(perf_run 과 같은 저장)
		SaveSystem.apply_save_data(JSON.parse_string(FileAccess.get_file_as_string(PerfRun.BASE)))
		WorldTime.time_scale = 0.0
		WorldTime.set_hour(float(args["hour"]))
		return deg_to_rad(float(args["yaw"]))
	var at := DrawCuts.stand(cm.gen, player.global_position, spot)
	player.global_position = at[0]
	if float(args["fly"]) > 0.0:
		cm.load_around_now(at[0], 1)
		if heli == null:
			heli = VehicleSystem.find(get_tree()).add_vehicle("heli_light", Transform3D(Basis.IDENTITY, at[0])) as Heli
			heli.parts = (heli.def["parts"] as Dictionary).duplicate()
			heli.fuel = float(heli.def["tank"])
			heli.hp = heli.max_hp()
		heli.process_mode = Node.PROCESS_MODE_DISABLED  # 바람에 밀리지 않고 한자리에서 잰다
		heli.global_transform = Transform3D(Basis(Vector3.UP, float(at[1]) + PI) * Basis(Vector3.RIGHT, 0.2), (at[0] as Vector3) + Vector3.UP * float(args["fly"]))
		if player.seat.driving == null:
			heli.board(player)
		heli.air().rotor = 1.0
		(heli.view as HeliView).fly(0.02, 1.0, Vector2.ZERO, 0.0, 0.0)
	return at[1]


func _settle(yaw: float) -> void:
	get_viewport().disable_3d = true
	player.process_mode = Node.PROCESS_MODE_INHERIT
	player.velocity = Vector3.ZERO
	player.rotation.y = yaw
	player.head.rotation.x = -0.04
	cm.load_around_now(player.global_position, 1)
	var calm := 0
	while calm < 20:
		await get_tree().physics_frame
		var busy := not cm._pending.is_empty() or not cm._collision_queue.is_empty()
		for c: Vector2i in cm.chunks:
			busy = busy or cm.chunks[c].grass_state == TerrainChunk.GRASS_REQUESTED
		calm = 0 if busy else calm + 1
	world.get_node("EnvironmentController").apply_now()
	get_viewport().disable_3d = false
