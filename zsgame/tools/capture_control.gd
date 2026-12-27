## 전기 스위치·타이머·배터리 계기·전력 분배기 확인용 캡처와 그리기·계산 비용(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_control.tscn -- --out=/경로 [--only=look|ui] [--lang=en]
extends "res://tools/capture_guard.gd"


var only := ""


func _ready() -> void:
	get_viewport().disable_3d = true  # 기다리는 동안은 그리지 않아 빠르다
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg.begins_with("--lang="):
			Settings.set_value("language", arg.substr(7))
		elif arg.begins_with("--only="):
			only = arg.substr(7)
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(14.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	(world.get_node("RaidDirector") as RaidDirector).enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	bs = world.get_node("BuildingSystem")
	fs = world.get_node("FactorySystem")
	hud = world.get_node("HUD")
	world.get_node("EnvironmentController").apply_now()
	await _frames(20)
	var base := Vector3(-8.0, 0.0, 8.0)
	cm.load_around_now(base, 1)
	await _frames(10)
	var p := {}
	for e: Array in [["gen", "generator", Vector3(5.0, 0, 2.6)], ["bat", "battery", Vector3(3.2, 0, 2.8)], ["l1", "light", Vector3(-3.4, 0, -3.0)], ["l2", "light", Vector3(-1.6, 0, -3.4)], ["l3", "light", Vector3(1.4, 0, -3.4)], ["dr", "drill", Vector3(5.2, 0, -0.4)], ["tu", "turret", Vector3(-4.6, 0, 0.6)]]:
		p[e[0]] = _put(e[1], base + e[2], 0.0)
	_place(base + Vector3(0.1, 0, 3.2), base, -0.14)
	await _settle(30)
	if only != "ui":
		await _count("장치 없음")
	for e: Array in [["sw", "power_switch", Vector3(-1.5, 0, 0)], ["ti", "power_timer", Vector3(-0.6, 0, 0)], ["ga", "battery_gauge", Vector3(0.3, 0, 0)], ["sp", "power_splitter", Vector3(1.4, 0, 0)]]:
		p[e[0]] = _put(e[1], base + e[2], 0.0)
	var sorter := _put("sorter", base + Vector3(-2.0, 0, 7.0), 0.0)
	var box := _put("storage", base + Vector3(1.6, 0, 7.0), 0.0)
	if p.values().has(null) or sorter == null or box == null:
		Sfx.quit_game(1)
		return
	await _frames(4)
	var m := func(k: String) -> FactorySim.Machine: return fs.sim.get_machine(p[k].piece_id)
	m.call("bat").charge = 2400.0
	fs.sim.insert(m.call("gen"), "wood", 40)
	fs.sim.insert(m.call("tu"), "ammo", 40)
	PowerControl.set_targets(fs.sim, m.call("sw"), [p["l1"].piece_id, p["l2"].piece_id], true)
	PowerControl.set_targets(fs.sim, m.call("ti"), [p["l3"].piece_id], true)
	PowerControl.set_targets(fs.sim, m.call("ga"), [p["dr"].piece_id], true)
	PowerControl.set_rank(fs.sim, m.call("sp"), [p["tu"].piece_id], 1)
	PowerControl.set_rank(fs.sim, m.call("sp"), [p["dr"].piece_id], 3)
	if only != "ui":
		await _settle(30)
		await _count("장치 4개")
		await _shot("ct_01_devices")
		_place(base + Vector3(-1.05, 0, 1.7), base + Vector3(-1.05, 0, 0), -0.32)
		await _frames(12)
		await _shot("ct_02_near_left")
		_place(base + Vector3(0.9, 0, 1.8), base + Vector3(0.9, 0, 0), -0.32)
		await _frames(12)
		await _shot("ct_03_near_right")
		_place(base + Vector3(-1.5, 0, 1.3), base + Vector3(-1.5, 0, 0), -0.45)
		await _frames(20)
		print("[control] 문구: ", hud.get_prompt_text() if hud.has_method("get_prompt_text") else hud._prompt.text)
		await _shot("ct_04_prompt")
		WorldTime.set_hour(21.0)
		world.get_node("EnvironmentController").apply_now()
		_place(base + Vector3(-0.4, 0, 3.6), base, -0.1)
		await _frames(20)
		await _shot("ct_07_night_on")
		GameCommands.machines.request_machine_toggle(player, p["sw"])
		_place(base + Vector3(-1.5, 0, 1.5), base + Vector3(-1.5, 0, 0), -0.1)
		GameCommands.machines.request_machine_toggle(player, p["sw"]) if m.call("sw").enabled else null
		_place(base + Vector3(-0.4, 0, 3.6), base, -0.1)
		await _frames(20)
		await _shot("ct_08_night_switch_off")
		print("[control] 등: ", [m.call("l1").status, m.call("l2").status, m.call("l3").status])
	if only != "look":
		for e: Array in [["ga", "", "gauge"], ["sp", "", "splitter"], ["sp", "ranks", "ranks"], ["sw", "targets/each", "targets"]]:
			_place(base + (Vector3(0.3, 0, 1.6) if e[0] != "sw" else Vector3(-1.5, 0, 1.6)), base + Vector3(0.3, 0, 0), -0.2)
			hud.desk.open_machine(p[e[0]])
			hud.desk._show_sub(e[1])
			hud.desk.refresh_machine()
			await _frames(4)
			await _shot("ct_05_" + str(e[2]))
		var lid := fs.create_link(sorter, box)
		for item: String in ["wood", "stone", "scrap_metal"]:
			fs.sim.insert(fs.sim.get_machine(sorter.piece_id), item, 4)
		fs.sim.set_pick(fs.sim.links[lid], "wood")
		fs.sim.set_pick(fs.sim.links[lid], "stone")
		fs.sim.set_limit(fs.sim.links[lid], "wood", 10, 20)
		_place(base + Vector3(-1.6, 0, 9.0), base + Vector3(-2.0, 0, 7.0), -0.2)
		hud.desk.open_machine(sorter)
		hud.desk._show_sub("link:%d" % lid)
		hud.desk.refresh_machine()
		await _frames(4)
		await _shot("ct_06_sorter")
		hud.desk.close_machine()
	print("CAPTURE_DONE")
	Sfx.quit_game(0)


func _count(title: String) -> void:
	get_viewport().disable_3d = false
	await _frames(3)
	var vp := get_viewport().get_viewport_rid()
	var out: Array = []
	for pass_ in [RenderingServer.VIEWPORT_RENDER_INFO_TYPE_VISIBLE, RenderingServer.VIEWPORT_RENDER_INFO_TYPE_SHADOW]:
		for what in [RenderingServer.VIEWPORT_RENDER_INFO_DRAW_CALLS_IN_FRAME, RenderingServer.VIEWPORT_RENDER_INFO_PRIMITIVES_IN_FRAME]:
			out.append(RenderingServer.viewport_get_render_info(vp, pass_, what))
	print("[control] %s: 화면 호출 %d 삼각형 %d · 그림자 호출 %d 삼각형 %d" % ([title] + out))
	get_viewport().disable_3d = true


func _shot(name: String) -> void:
	get_viewport().disable_3d = false
	await _frames(2)
	await super(name)
	print("[shot] ", name)
	get_viewport().disable_3d = true
