## 자동화 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_factory.tscn -- --out=/경로
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(11.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	get_viewport().disable_3d = true
	player = world.get_node("Player")
	player.use_device_input = false
	bs = world.get_node("BuildingSystem")
	fs = world.get_node("FactorySystem")
	world.get_node("EnvironmentController").apply_now()
	await _frames(120)
	player.global_position = Vector3(0, 0.1, 0)
	await _frames(5)
	# 공장: 채굴기 → 보관함 → 제련기 → 자동 제작기 → 포탑, 보관함 → 자동 제작기(돌)
	var drill := _put("drill", Vector3(6, 0, 12))
	var store := _put("storage", Vector3(2.5, 0, 12))
	var smelter := _put("smelter", Vector3(-1, 0, 12))
	var asm := _put("assembler", Vector3(-1, 0, 15.5))
	var turret := _put("turret", Vector3(-5, 0, 15.5))
	var gen := _put("generator", Vector3(3, 0, 16))
	_put("power_pole", Vector3(1, 0, 9))
	_put("solar_panel", Vector3(6.5, 0, 16.5))
	await _frames(3)
	for pair: Array in [[drill, store], [store, smelter], [smelter, asm], [store, asm], [asm, turret]]:
		var ev := fs.evaluate_link(pair[0], pair[1])
		if not ev["ok"]:
			push_warning("컨베이어 실패 %s→%s: %s" % [pair[0].display_name(), pair[1].display_name(), ev["reason"]])
			continue
		fs.create_link(pair[0], pair[1])
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 30)
	fs.sim.insert(fs.sim.get_machine(store.piece_id), "scrap_metal", 20)
	fs.sim.insert(fs.sim.get_machine(store.piece_id), "stone", 10)
	# 90초 미리 돌려 둔다
	for i in 900:
		fs.sim.tick(0.1, 1.0)
	await _frames(10)
	_report()
	# 1) 전체(약간 높은 곳에서)
	player.global_position = Vector3(-6.0, 4.5, 4.0)
	player.velocity = Vector3.ZERO
	_look_at(Vector3(1.5, 0.5, 13.0), 0.0)
	await _frames(2)
	await _shot("fac_01_overview")
	# 2) 컨베이어 가까이
	player.global_position = Vector3(4.2, 0.1, 9.0)
	_look_at(Vector3(2.0, 0.5, 12.0), -0.05)
	await _frames(20)
	await _shot("fac_02_conveyor_close")
	if OS.get_cmdline_user_args().has("--short"):
		get_tree().quit()
		return
	# 3) 기계 창
	player.global_position = Vector3(-1.0, 0.1, 18.8)
	_look_at(asm.global_position + Vector3(0, 0.8, 0), 0.0)
	await _frames(5)
	GameCommands.machines.request_open_machine(player, asm)
	await _frames(10)
	await _shot("fac_03_machine_panel")
	world.get_node("HUD").desk.close_machine()
	# 4) 컨베이어 미리보기
	player.inventory.add_item("scrap_metal", 20)
	player.global_position = Vector3(10.5, 0.1, 18.5)
	player.build.set_active(true)
	player.build.select_type("conveyor")
	player.build.link_from = store
	var extra := _put("storage", Vector3(7.0, 0, 21.0))
	await _frames(3)
	_look_at(extra.global_position + Vector3(0, 0.5, 0), 0.0)
	await _frames(10)
	print("GHOST4 ", player.build.last_eval.get("ok"), " ", player.build.last_eval.get("reason"))
	await _shot("fac_04_conveyor_ghost")
	player.build.set_active(false)
	# 5) 밤: 포탑이 좀비를 쏨
	WorldTime.set_hour(22.0)
	world.get_node("EnvironmentController").apply_now()
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	player.global_position = Vector3(-1.0, 0.1, 13.8)
	var zs: Array = []
	for i in 3:
		var z := sp.spawn("walker", Vector3(-9.0 + i * 2.5, 0.1, 27.0), 300 + i)
		z.hear_noise(player.global_position, 40.0)
		zs.append(z)
	_look_at(Vector3(-5.0, 1.0, 24.0), 0.05)
	player.global_position = Vector3(-2.5, 0.1, 12.0)
	_look_at(Vector3(-5.5, 1.2, 22.0), 0.05)
	var shots0 := fs.turrets.shots_fired
	var t0 := Time.get_ticks_msec()
	var saw_flash := false
	var tur_piece: StructurePiece = turret
	while Time.get_ticks_msec() - t0 < 60000:
		await get_tree().process_frame
		if tur_piece.muzzle_flash.visible:
			saw_flash = true
			break
	await _shot("fac_05_night_turret")
	print("TURRET shots=", fs.turrets.shots_fired - shots0, " flash_in_shot=", saw_flash, " ammo_left=", fs.sim.get_machine(turret.piece_id).inputs.get("ammo", 0))
	var t1 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t1 < 40000:
		var alive := 0
		for z: Zombie in zs:
			if not z.is_dead() and z.is_active():
				alive += 1
		if alive == 0:
			break
		await get_tree().process_frame
	for z: Zombie in zs:
		print("ZOMBIE dead_or_gone=", z.is_dead() or not z.is_active(), " hp=", z.health, " pos=", z.global_position)
	print("TURRET total shots=", fs.turrets.shots_fired - shots0)
	await _frames(5)
	await _shot("fac_06_night_after")
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	get_tree().quit(0)


func _report() -> void:
	for id: int in fs.sim.machines:
		var m: FactorySim.Machine = fs.sim.machines[id]
		print("MACHINE %s status=%s in=%s out=%s" % [m.type, m.status, m.inputs, m.outputs])
	for lid: int in fs.sim.links:
		print("LINK %d items=%d" % [lid, fs.sim.links[lid].items.size()])
	print("NETWORKS ", fs.sim.networks.size(), " edges=", fs.sim.power_edges.size())


func _put(type: String, pos: Vector3) -> StructurePiece:
	var q := PhysicsRayQueryParameters3D.create(Vector3(pos.x, 60, pos.z), Vector3(pos.x, -60, pos.z), 1)
	var hit := world.get_world_3d().direct_space_state.intersect_ray(q)
	var ev := bs.placer.evaluate(type, hit, pos + Vector3(0, 0, -6), 0.0)
	if not ev["ok"]:
		push_warning("%s 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])


func _look_at(target: Vector3, pitch_extra: float) -> void:
	var to := target - player.get_eye_position()
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length()) + pitch_extra


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _shot(name: String) -> void:
	get_viewport().disable_3d = false  # 기다리는 동안은 그리지 않아 빠르다
	for i in 6:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out_dir, name])
	get_viewport().disable_3d = true
	print("shot ", name)
