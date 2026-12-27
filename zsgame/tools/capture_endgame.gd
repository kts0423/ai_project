## 최종 목표·엔딩 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_endgame.tscn -- --out=/경로 [--lang=en]
## 1) 무전기·발전기와 최종 목표 줄 2) 무전기 창 3) 구조 요청 직후 4) 신호탄 연기 5) 엔딩 화면
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var cm: ChunkManager
var bs: BuildingSystem
var fs: FactorySystem
var hud: Node


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS  # 엔딩 화면이 게임을 멈춰도 계속 찍는다
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(16.5)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	(world.get_node("RaidDirector") as RaidDirector).enabled = false
	add_child(world)
	(world.get_node("Endgame") as Endgame).autosave_on_rescue = false
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	bs = world.get_node("BuildingSystem")
	fs = world.get_node("FactorySystem")
	hud = world.get_node("HUD")
	world.get_node("EnvironmentController").apply_now()
	await _frames(30)
	# 첫 목표는 다 한 상태(최종 목표 줄이 보이게)
	player.objectives.active = true
	player.objectives.step = Objectives.list().size()
	var base := Vector3(-8.0, 0.0, 8.0)
	cm.load_around_now(base, 1)
	await _frames(20)
	var radio := _put("radio", base, 0.0)
	var gen := _put("generator", base + Vector3(2.6, 0, 0), 0.0)
	if radio == null or gen == null:
		print("[endgame] 배치 실패")
		Sfx.quit_game(1)
		return
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 30)
	_place(base + Vector3(1.0, 0, 4.2), base + Vector3(0.8, 1.0, 0), -0.12)
	await _settle(60)
	EventBus.objective_changed.emit()
	await _frames(5)
	await _shot("eg_01_radio_call_goal")
	# 2) 무전기 창
	hud.desk.open_machine(radio)
	await _frames(5)
	await _shot("eg_02_radio_window")
	hud.desk.close_machine()
	# 3) 구조 요청(마지막 습격 시작)
	(world.get_node("RaidDirector") as RaidDirector).enabled = true
	var r := GameCommands.machines.request_call_rescue(player, radio)
	print("[endgame] call=%s" % [r])
	await _frames(8)
	await _shot("eg_03_rescue_called")
	# 4) 신호탄(구조 직전) - 조금 떨어져서
	var eg := world.get_node("Endgame") as Endgame
	for z in (world.get_node("ZombieSpawner") as ZombieSpawner).get_active():
		z.take_damage(9999.0)
	(world.get_node("RaidDirector") as RaidDirector).enabled = false
	eg.left = float(eg.cfg["flare_sec"]) - 1.0
	_place(base + Vector3(-4.0, 0, 16.0), base + Vector3(1.2, 4.0, 0), 0.12)
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 40000 and (eg._flare == null or (eg._flare.get_node("Smoke") as CPUParticles3D).get("emitting") != true):
		await get_tree().process_frame
	# 연기가 피어오를 때까지(게임 시간 약 6초)
	var game_t := 0.0
	while game_t < 6.0:
		await get_tree().process_frame
		game_t += get_process_delta_time()
	await _shot("eg_04_signal_flare")
	# 5) 엔딩
	eg.left = 0.05
	t0 = Time.get_ticks_msec()
	while not eg.rescued and Time.get_ticks_msec() - t0 < 20000:
		await get_tree().process_frame
	await _frames(5)
	await _shot("eg_05_ending")
	print("[endgame] rescued=%s stats=%s" % [eg.rescued, eg.final_stats])
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	get_tree().paused = false
	Sfx.quit_game(0)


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
		print("[endgame] %s: %s" % [type, ev["reason"]])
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
