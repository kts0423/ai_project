## 습격 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_raid.tscn -- --out=/경로
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var rd: RaidDirector
var sp: ZombieSpawner
var kills := {}
var script_kills := 0


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.day = 5
	WorldTime.set_hour(16.5)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	bs = world.get_node("BuildingSystem")
	fs = world.get_node("FactorySystem")
	rd = world.get_node("RaidDirector")
	sp = world.get_node("ZombieSpawner")
	EventBus.zombie_killed.connect(func(t: String, _p: Vector3) -> void: kills[t] = int(kills.get(t, 0)) + 1)
	world.get_node("EnvironmentController").apply_now()
	# 캡처 중 플레이어가 죽지 않게 매 물리 프레임 체력을 채운다
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0)
	await _frames(120)
	await _wait_nav()
	player.global_position = Vector3(0, 0.1, 0)
	await _frames(5)
	# 작은 기지: 포탑 2대 + 발전기, 앞쪽에 철 가시 울타리
	var gen := _put("generator", Vector3(0, 0, 5))
	var t1 := _put("turret", Vector3(-2.6, 0, 5))
	var t2 := _put("turret", Vector3(2.6, 0, 5))
	var spikes := _put("spikes", Vector3(0, 0, 13))
	if spikes != null:
		spikes.set_tier("metal")
	await _frames(3)
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 40)
	for t: StructurePiece in [t1, t2]:
		if t != null:
			fs.sim.insert(fs.sim.get_machine(t.piece_id), "ammo", 100)
	# 1) 17시 예고
	WorldTime.set_hour(17.5)
	world.get_node("EnvironmentController").apply_now()
	_look_at(Vector3(0, 1.0, 20), 0.0)
	await _frames(10)
	await _shot("raid_01_warning")
	print("HUD_CLOCK ", world.get_node("HUD").get_clock_text())
	# 2) 21시 시작: 첫 웨이브
	WorldTime.set_hour(21.1)
	world.get_node("EnvironmentController").apply_now()
	await _frames(5)
	await _frames(3)
	print("POWER ", fs.panel.short_status(t1.piece_id) if t1 != null else "no turret")
	print("RAID active=", rd.active, " waves=", rd.waves_total, " size=", rd.wave_size, " spawned=", rd.spawned_total)
	await _physics(900)  # 게임 15초: 다가오는 중
	_look_at(_crowd_center(), 0.0)
	await _frames(5)
	await _shot("raid_02_wave_approach")
	print("HUD_CLOCK ", world.get_node("HUD").get_clock_text())
	# 3) 자폭꾼: 플레이어 앞 벽에 막혀 터지는 순간
	var f := _put("foundation", Vector3(-32, 0, -4))
	await _frames(3)
	var wall: StructurePiece = null
	if f != null:
		var ev := bs.placer.evaluate("wall", {"collider": f, "position": f.global_position + Vector3(0, 0.1, -1.3), "normal": Vector3.UP}, f.global_position + Vector3(0, 0.3, 6), 0.0)
		if ev["ok"]:
			wall = bs.place("wall", ev["xform"], ev["depth"])
	player.global_position = Vector3(-32, 0.4, 4.0)
	var b := sp.spawn("bloater", Vector3(-32, 0.1, -12), 901)
	b.hunting = true
	b.go_investigate(player.global_position)
	_look_at(Vector3(-32, 1.0, -8), 0.0)
	var wall_hp0 := wall.hp if wall != null else 0.0
	var t0 := Time.get_ticks_msec()
	while not b.exploded and Time.get_ticks_msec() - t0 < 90000:
		await get_tree().process_frame
	await _shot("raid_03_bloater_blast")
	print("BLOATER exploded=", b.exploded, " wall_hp ", wall_hp0, " -> ", wall.hp if is_instance_valid(wall) else -1.0)
	# 4) 비명꾼이 소리 질러 좀비를 부름
	var before := sp.active_count()
	player.global_position = Vector3(10, 0.1, 0)
	var s := sp.spawn("screamer", Vector3(10, 0.1, -12), 902)
	s.hunting = true
	s.face(player.global_position)
	s.think_left = 0.0
	_look_at(s.global_position + Vector3(0, 1.0, 0), 0.0)
	await _physics(10)
	await _frames(3)
	await _shot("raid_04_screamer")
	print("SCREAMER screams=", s.screams, " zombies ", before, " -> ", sp.active_count())
	# 5) 남은 웨이브를 기다린 뒤 결과
	player.global_position = Vector3(0, 0.1, 0)
	var t3 := Time.get_ticks_msec()
	var since_last_wave := 0
	while rd.active and Time.get_ticks_msec() - t3 < 300000:
		await _physics(60)
		since_last_wave = since_last_wave + 60 if rd.waves_spawned >= rd.waves_total else 0
		# 마지막 웨이브 뒤 게임 60초가 지나도 남은 먼 좀비만 정리(캡처 시간 단축)
		if rd.alive_raiders() > 0 and since_last_wave > 3600:
			# 끝을 보려고 남은 습격 좀비를 정리(캡처 시간 단축)
			for z in sp.get_active():
				if z.hunting and z.global_position.distance_to(player.global_position) > 25.0:
					z.take_damage(9999.0)
					script_kills += 1
	_look_at(Vector3(0, 1.0, 15), 0.0)
	await _frames(10)
	await _shot("raid_05_after")
	print("RAID_END active=", rd.active, " result=", rd.last_result, " waves_spawned=", rd.waves_spawned, "/", rd.waves_total, " spawned_total=", rd.spawned_total, " turret_shots=", fs.turrets.shots_fired, " kills=", kills, " player_hp=", player.stats.health, " removed_by_capture=", script_kills)
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	get_tree().quit(0)


func _crowd_center() -> Vector3:
	var best := Vector3(0, 1, 20)
	var best_n := -1
	for k in 8:
		var a := TAU * k / 8.0
		var dir := Vector3(cos(a), 0, sin(a))
		var n := 0
		for z in sp.get_active():
			var to := z.global_position - player.global_position
			to.y = 0
			if to.length() > 0.1 and to.normalized().dot(dir) > 0.85:
				n += 1
		if n > best_n:
			best_n = n
			best = player.global_position + dir * 20.0 + Vector3.UP
	return best


func _wait_nav() -> void:
	var cm: ChunkManager = world.get_node("ChunkManager")
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 30000:
		var all := true
		for w in cm.wanted_chunks(player.global_position):
			all = all and cm.chunks.has(w) and cm.chunks[w].is_nav_on_map()
		if all:
			return
		await get_tree().process_frame


func _put(type: String, pos: Vector3) -> StructurePiece:
	var q := PhysicsRayQueryParameters3D.create(Vector3(pos.x, 60, pos.z), Vector3(pos.x, -60, pos.z), 1)
	var hit := world.get_world_3d().direct_space_state.intersect_ray(q)
	var ev := bs.placer.evaluate(type, hit, pos + Vector3(0, 0, -6), 0.0)
	if not ev["ok"]:
		push_warning("%s 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev.get("grounded", false))


func _look_at(target: Vector3, pitch_extra: float) -> void:
	var to := target - player.get_eye_position()
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length()) + pitch_extra


func _physics(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _shot(name: String) -> void:
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out_dir, name])
	print("shot ", name)
