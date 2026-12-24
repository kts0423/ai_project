## 재배 상자·식물 전등·물뿌리개·거름통·부엌 확인용 캡처와 그리기 비용(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_crops.tscn -- --out=/경로 [--only=farm|room|ui] [--lang=en]
extends "res://tools/capture_control.gd"

const BASE := Vector3(-8.0, 0.0, 8.0)


func _begin() -> void:
	get_viewport().disable_3d = true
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
	cm.load_around_now(BASE, 1)
	await _frames(10)


func _ready() -> void:
	await _begin()
	match only:
		"room":
			await _room()
		"ui":
			await _windows()
		_:
			await _farm()
	print("CAPTURE_DONE")
	Sfx.quit_game(0)


func _m(p: StructurePiece) -> FactorySim.Machine:
	return fs.sim.get_machine(p.piece_id)


func _planted(at: Vector3, crop: String, frac: float, type := "planter_long") -> FactorySim.Machine:
	var m := _m(_put(type, at, 0.0))
	m.crop = crop
	m.sown = Garden.beds(m)
	m.job = true
	m.fuel_left = 600.0
	m.progress = float(CropDB.get_crop(crop)["grow_sec"]) * frac
	return m


func _farm() -> void:
	_place(BASE + Vector3(0.4, 0.6, 5.4), BASE + Vector3(0, 0, -1.0), -0.22)
	await _settle(20)
	await _count("빈 땅")
	var i := 0
	for e: Array in [["corn", 0.9], ["tomato", 0.95], ["carrot", 0.85], ["cabbage", 0.9]]:
		var m := _planted(BASE + Vector3(-2.0 + (i % 2) * 4.0, 0, 0.6 - (i / 2) * 2.2), e[0], e[1])
		if i == 1:
			m.outputs = {"tomato": 6}
		i += 1
	_planted(BASE + Vector3(4.9, 0, 0.6), "potato", 0.9, "garden").outputs = {"potato": 4}
	_planted(BASE + Vector3(4.9, 0, -1.7), "potato", 0.5, "garden").fuel_left = 0.0
	await _settle(40)
	await _count("상자 4개·텃밭 2개(52포기)")
	var spray := _m(_put("sprinkler", BASE + Vector3(0, 0, -0.5), 0.0))
	_put("grow_lamp", BASE + Vector3(-2.0, 0, 0.6), 0.0)
	_put("compost_bin", BASE + Vector3(-4.7, 0, 0.6), 0.0)
	var pot := _m(_put("pot_tripod", BASE + Vector3(-4.6, 0, 2.6), 0.0))
	var gen := _m(_put("generator", BASE + Vector3(-4.8, 0, -2.2), 0.0))
	fs.sim.insert(gen, "wood", 40)
	fs.sim.insert(spray, "river_water", 10)
	fs.sim.set_recipe(pot, "kimchi")
	fs.sim.insert(pot, "cabbage", 8)
	fs.sim.insert(pot, "carrot", 4)
	fs.sim.insert(pot, "wood", 10)
	for g in spray.serves:
		g.fuel_left = 5.0
	await _settle(40)
	await _count("시설까지")
	await _shot("cr_01_farm")
	_place(BASE + Vector3(2.1, 0.3, 2.4), BASE + Vector3(1.9, 0, 0.4), -0.45)
	await _frames(15)
	await _shot("cr_02_tomato")
	_place(BASE + Vector3(4.9, 0.3, 2.9), BASE + Vector3(4.9, 0, 0.4), -0.5)
	await _frames(15)
	await _shot("cr_03_potato")
	_place(BASE + Vector3(-3.0, 0.2, 4.9), BASE + Vector3(-4.6, 0, 2.6), -0.35)
	await _frames(15)
	await _shot("cr_04_pot")
	print("[crops] ", spray.status, " ", pot.status, " ", fs.crops.find_children("*", "MultiMeshInstance3D", true, false).size(), "묶음")


## 지붕 있는 방에서 식물 전등으로 키우는 모습(밤)과 조절 장치의 등.
func _room() -> void:
	for x in 2:
		for z in 2:
			var at := BASE + Vector3(x * 3.0, 0.3, z * 3.0)
			bs.place("foundation", Transform3D(Basis(), at), 1.0, "wood", 0, true)
			bs.place("floor", Transform3D(Basis(), at + Vector3.UP * 3.0), 1.0, "wood", 0, false)
			if z == 0:
				bs.place("wall", Transform3D(Basis(), at + Vector3(0, 0, -1.5)), 1.0, "wood", 0, false)
			bs.place("wall", Transform3D(Basis(Vector3.UP, PI * 0.5), at + Vector3(-1.5 if x == 0 else 1.5, 0, 0)), 1.0, "wood", 0, false)
	await _frames(5)
	var up := Vector3(0, bs.pieces.values()[0].global_position.y, 0)
	var put := func(type: String, at: Vector3, yaw := 0.0) -> FactorySim.Machine:
		return _m(bs.place(type, Transform3D(Basis(Vector3.UP, yaw), BASE + at + up), 1.0, "", 0, false))
	var box: FactorySim.Machine = put.call("planter_long", Vector3(0.05, 0, -0.7))
	box.crop = "tomato"
	box.sown = 2
	box.job = true
	box.progress = 800.0
	box.fuel_left = 500.0
	put.call("grow_lamp", Vector3(0.05, 0, -0.7))
	var top: FactorySim.Machine = put.call("kitchen_counter", Vector3(3.2, 0, -1.0), PI)
	fs.sim.set_recipe(top, "meat_stew")
	for item: String in ["raw_meat", "potato", "carrot"]:
		fs.sim.insert(top, item, 5)
	var gen := _m(_put("generator", BASE + Vector3(-2.7, 0, -0.7), PI * 0.5))
	fs.sim.insert(gen, "wood", 40)
	var i := 0
	for type: String in ["power_switch", "power_timer", "battery_gauge", "power_splitter"]:
		var d: FactorySim.Machine = put.call(type, Vector3(0.4 + i * 0.75, 0, 1.0), PI)
		if type in ["power_switch", "power_timer"]:
			PowerControl.set_targets(fs.sim, d, [top.id], true)
		i += 1
	put.call("light", Vector3(4.0, 0, 3.4))
	for hour: Array in [[13.0, "day"], [23.0, "night"]]:
		WorldTime.set_hour(hour[0])
		world.get_node("EnvironmentController").apply_now()
		fs.ground.update_cover()
		_place(BASE + Vector3(1.6, 0.4, 4.1), BASE + Vector3(1.5, 0, -0.7), -0.1)
		await _settle(30)
		print("[crops] %s: 상자 %s ×%.2f, 덮임 %s" % [hour[1], box.status, Garden.rate(box), box.covered])
		await _shot("cr_10_room_" + str(hour[1]))
	_place(BASE + Vector3(1.5, 0.4, 2.5), BASE + Vector3(1.5, 0, 1.0), -0.3)
	await _frames(15)
	await _shot("cr_11_devices_night")
	WorldTime.set_hour(13.0)
	world.get_node("EnvironmentController").apply_now()
	await _frames(15)
	await _shot("cr_12_devices_day")
	_place(BASE + Vector3(3.2, 0.4, 0.6), BASE + Vector3(3.2, 0, -1.0), -0.35)
	await _frames(15)
	await _shot("cr_13_counter")


func _windows() -> void:
	player.inventory.add_item("carrot_seeds", 4)
	player.inventory.add_item("fertilizer", 3)
	player.inventory.add_item("meat_stew", 1)
	var box := _planted(BASE, "corn", 0.4)
	fs.sim.insert(box, "corn_seeds", 2)
	fs.sim.insert(box, "tomato_seeds", 2)
	var pot := _put("pot_tripod", BASE + Vector3(3.4, 0, 0), 0.0)
	fs.sim.insert(_m(pot), "wood", 5)
	player.stats.hunger = 20.0
	player.stats.apply_effects(ItemDB.get_use_effects("meat_stew"))
	player.stats.apply_effects(ItemDB.get_use_effects("salad"))
	_place(BASE + Vector3(1.0, 0.2, 3.0), BASE, -0.3)
	await _settle(20)
	await _shot("cr_20_hud")
	hud.desk.open_machine(fs.machine_piece(box.id))
	await _frames(4)
	await _shot("cr_21_planter")
	hud.desk.close_machine()
	_place(BASE + Vector3(2.8, 0.2, 2.4), BASE + Vector3(3.4, 0, 0), -0.3)
	hud.desk.open_machine(pot)
	hud.desk.refresh_machine()
	await _frames(4)
	await _shot("cr_22_pot")
