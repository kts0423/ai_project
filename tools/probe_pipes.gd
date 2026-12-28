## 처음 보는 모양 때문에 셰이더를 그 자리에서 준비하는 순간(멈칫)을 찾는다(개발용, 게임에 포함 안 됨).
## 새 게임처럼 시작해 자리마다 한 바퀴 돌며, 파이프라인이 새로 생긴 프레임과 그때 처음 화면에 들어온 노드를 적는다.
## 실행: godot --path . --resolution 320x180 res://tools/probe_pipes.tscn -- --spots=field,town --q=medium,high --hour=10
extends Node

const KINDS := {"canvas": RenderingServer.RENDERING_INFO_PIPELINE_COMPILATIONS_CANVAS, "mesh": RenderingServer.RENDERING_INFO_PIPELINE_COMPILATIONS_MESH,
	"surface": RenderingServer.RENDERING_INFO_PIPELINE_COMPILATIONS_SURFACE, "draw": RenderingServer.RENDERING_INFO_PIPELINE_COMPILATIONS_DRAW,
	"special": RenderingServer.RENDERING_INFO_PIPELINE_COMPILATIONS_SPECIALIZATION}
var args := {"spots": "field,town", "q": "medium,high", "hour": "10", "steps": "36", "wait": "150"}
var _was := {}
var _seen := {}
var _found := {}
var world: Node3D


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=")
		if kv.size() == 2:
			args[kv[0]] = kv[1]
	Settings.reset_to_defaults()
	Settings.set_value("quality", str(args["q"]).get_slice(",", 0))
	WorldTime.set_hour(float(args["hour"]))
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.set("autosave_sec", 0.0)
	add_child(world)
	var player: Player = world.get_node("Player")
	player.use_device_input = false
	var cm: ChunkManager = world.get_node("ChunkManager")
	await _frame("시작")
	for spot: String in str(args["spots"]).split(","):
		if has_method("_do_" + spot):
			for title: String in await call("_do_" + spot):
				await _frame(title)
			for i in 6:
				player.rotation.y += TAU / 6.0
				await _frame("%s %d" % [spot, i])
			continue
		var at := DrawCuts.stand(cm.gen, Vector3.ZERO, spot)
		player.global_position = at[0]
		cm.load_around_now(at[0], 1)
		for q: String in str(args["q"]).split(","):
			Settings.set_value("quality", q)
			for i in int(args["wait"]):
				await get_tree().physics_frame
			var n := int(args["steps"])
			for i in n:
				player.rotation.y += TAU / n
				await _frame("%s %s %d" % [spot, q, i])
	if args.has("save"):
		_save(str(args["save"]))
	print("PROBE_DONE")
	get_tree().quit()


## 찾은 모양을 이미 있는 목록에 더해 적는다.
func _save(path: String) -> void:
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(path)) if FileAccess.file_exists(path) else null
	for look: Dictionary in (data["looks"] if data is Dictionary else []):
		look["form"] = int(look["form"])
		for k: String in look.get("set", {}):
			look["set"][k] = int(look["set"][k])
		_found[JSON.stringify(look)] = look
	var keys := _found.keys()
	keys.sort()
	FileAccess.open(path, FileAccess.WRITE).store_string("{\n\t\"version\": 1,\n\t\"looks\": [\n\t\t%s\n\t]\n}\n" % ",\n\t\t".join(keys))


## 아래 _do_* 는 --spots 에 이름을 적으면 그 자리에서 해 보는 일이다. 프레임 제목들을 돌려준다.
func _front(i: int) -> Vector3:
	var player: Player = world.get_node("Player")
	var p := player.global_position + Basis(Vector3.UP, player.rotation.y + (i - 4) * 0.12) * Vector3(0, 0, -7.0)
	p.y = world.get_node("ChunkManager").gen.height(p.x, p.z) + 0.1
	return p


func _do_base() -> PackedStringArray:
	SaveSystem.apply_save_data(JSON.parse_string(FileAccess.get_file_as_string("res://data/perf_base.json")))
	for i in int(args["wait"]):
		await get_tree().physics_frame
	return ["base"]


## 눈보라와 모래바람(내리는 입자).
func _do_storms() -> PackedStringArray:
	var ctl := world.get_node("EnvironmentController")
	WorldTime.force_weather("storm")
	for falls: String in ["rain", "snow", "dry"]:
		WorldTime.ground = falls
		ctl.apply_now()
		for i in 3:
			await _frame("storm " + falls)
	WorldTime.force_weather("clear")
	return []


## 돌고 있는 거대 굴착기(벨트, 먼지, 배기, 장치).
func _do_mine() -> PackedStringArray:
	var cm: ChunkManager = world.get_node("ChunkManager")
	var player: Player = world.get_node("Player")
	var sys := FacilitySystem.find(get_tree())
	for f: Dictionary in cm.gen.atlas.facilities():
		if DigWork.is_dig(f):
			DigWork.add_fuel(sys, f, 30)
			for p: Vector3 in [Vector3(-36.0, -5.2, 0.0), Vector3(-15.0, 0.5, -16.0), Vector3(-30.0, 5.2, -19.6), Vector3(-24.0, 0.3, 34.0)]:
				player.global_position = (f["xform"] as Transform3D) * p
				cm.load_around_now(player.global_position, 1)
				if not DigWork.running(sys, f):
					DigWork.toggle(sys, f)
				for i in int(args["wait"]):
					await get_tree().physics_frame
				for i in 8:
					player.rotation.y += TAU / 8.0
					await _frame("mine %s %d" % [p, i])
	return []


func _do_chem() -> PackedStringArray:
	var cm: ChunkManager = world.get_node("ChunkManager")
	var player: Player = world.get_node("Player")
	player.inventory.add_item("gas_mask", 1)
	GameCommands.items.request_wear(player, player.inventory.first_slot_of("gas_mask"))
	for f: Dictionary in cm.gen.atlas.facilities():
		if f["kind"] == "chem_plant":
			for p: Vector3 in [Vector3(-9.2, 0.3, 50.0), Vector3(-2.0, 0.3, 26.0), Vector3(-28.0, 0.3, -2.0), Vector3(-16.0, 0.3, -2.5), Vector3(20.0, 0.3, 6.0), Vector3(36.0, 0.3, -28.0), Vector3(50.0, 0.3, -4.0)]:
				player.global_position = (f["xform"] as Transform3D) * p
				cm.load_around_now(player.global_position, 1)
				GasCloud.release(world, player.global_position + Vector3(4, 0, 0), {"radius": 3.6, "seconds": 9.0, "strength": 0.1})
				for i in int(args["wait"]):
					await get_tree().physics_frame
				for i in 8:
					player.rotation.y += TAU / 8.0
					await _frame("chem %s %d" % [p, i])
	return []


func _do_zombies() -> PackedStringArray:
	for type_id: String in ZombieDB.types():
		world.get_node("ZombieSpawner").spawn(type_id, _front(randi() % 9), 1)
		await _frame("zombie " + type_id)
	return []


func _do_animals() -> PackedStringArray:
	var sys: Node = world.find_children("*", "Node", true, false).filter(func(n: Node) -> bool: return n is AnimalSystem)[0]
	for type_id: String in AnimalDB.types():
		sys.spawn(type_id, _front(randi() % 9))
		await _frame("animal " + type_id)
	return []


func _do_cave() -> PackedStringArray:
	var gen: TerrainGen = world.get_node("ChunkManager").gen
	for p: Dictionary in gen.atlas.caves():
		if str(p["kind"]).begins_with("cave"):
			var at := FacilityGen.to_world(p, Vector2.ZERO)
			var pos := Vector3(at.x, gen.height(at.x, at.y) + 0.3, at.y)
			world.get_node("Player").global_position = pos
			world.get_node("ChunkManager").load_around_now(pos, 1)
			for i in int(args["wait"]):
				await get_tree().physics_frame
			await _frame(str(p["kind"]))
	return []


func _do_outer() -> PackedStringArray:
	var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem
	for type_id: String in StructureDB.outer_menu:
		for tier: String in (["wood", "stone"] if StructureDB.piece_class(type_id) == "outer" else [""]):
			var piece := bs.place(type_id, Transform3D(Basis(), _front(4)), 1.0, tier, 0, true)
			await _frame("%s %s" % [type_id, tier])
			piece.apply_damage(piece.hp * 0.6)
			await _frame("%s %s 부서짐" % [type_id, tier])
			if is_instance_valid(piece):
				bs.destroy(piece)
	return []


func _do_control() -> PackedStringArray:
	var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var ids: Array[int] = []
	for type_id: String in ControlLook.BODY:
		ids.append(bs.place(type_id, Transform3D(Basis(Vector3.UP, PI), _front(2 + ids.size())), 1.0, "", 0, true).piece_id)
		await _frame(type_id)
	var light := bs.place("light", Transform3D(Basis(), _front(6)), 1.0, "", 0, true)
	for id in ids:  # 등이 켜진 모습
		PowerControl.set_targets(fs.sim, fs.sim.get_machine(id), [light.piece_id], true)
	for i in 40:
		await get_tree().physics_frame
	for id in ids:  # 재질이 바뀐 등을 처음 보는 것으로 다시 적는다
		for g in bs.get_piece(id).power_look.find_children("*", "GeometryInstance3D", true, false):
			_seen.erase(g.get_instance_id())
	return ["control"]


func _do_farm() -> PackedStringArray:
	var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var put := func(type_id: String, i: int) -> FactorySim.Machine:
		return fs.sim.get_machine(bs.place(type_id, Transform3D(Basis(), _front(i)), 1.0, "", 0, true).piece_id)
	var beds: Array[FactorySim.Machine] = []
	for crop: String in CropDB.ids():
		var m: FactorySim.Machine = put.call("planter_long", beds.size() * 2)
		m.crop = crop
		m.sown = Garden.beds(m)
		m.job = true
		m.fuel_left = 300.0
		beds.append(m)
	for frac: float in [0.0, 0.5, 0.9]:
		for m in beds:
			m.progress = float(CropDB.get_crop(m.crop)["grow_sec"]) * frac
			m.outputs = {CropDB.get_crop(m.crop)["item"]: 3}
		for i in 40:
			await get_tree().physics_frame
		await _frame("작물 %.1f" % frac)
	var gen: FactorySim.Machine = put.call("generator", 8)
	fs.sim.insert(gen, "wood", 40)
	WorldTime.set_hour(23.0)  # 식물 전등은 어두울 때 켜진다
	for type_id: String in FarmLook.TYPES.slice(1):
		var m: FactorySim.Machine = put.call(type_id, 3)
		await _frame(type_id)
		if type_id == "sprinkler":
			beds[1].fuel_left = 0.0
			fs.sim.insert(m, "river_water", 10)
		elif m.recipe != "":
			fs.sim.set_recipe(m, "salad")
			for item: String in ["tomato", "carrot", "cabbage", "wood"]:
				fs.sim.insert(m, item, 4)
		for i in 40:
			await get_tree().physics_frame
		for g in bs.get_piece(m.id).find_children("*", "GeometryInstance3D", true, false):
			_seen.erase(g.get_instance_id())
		await _frame("%s %s" % [type_id, m.status])
	return ["farm"]


## 두 헬기: 바깥 모습, 도는 날개(원판), 조종석, 날개 바람.
func _do_heli() -> PackedStringArray:
	var player: Player = world.get_node("Player")
	for kind: String in VehicleDB.heli_kinds():
		var p := _front(4)
		var h := VehicleSystem.find(get_tree()).add_vehicle(kind, Transform3D(Basis.IDENTITY, p)) as Heli
		h.parts = (h.def["parts"] as Dictionary).duplicate()
		h.fuel = float(h.def["tank"])
		h.hp = h.max_hp()
		await _frame(kind + " 바깥")
		for fx: String in ["rotor_dust", "rotor_snow", "rotor_spray"]:
			Fx.burst(fx, p + Vector3.UP * 0.5)
			await _frame(fx)
		h.board(player)
		for i in 12:
			await get_tree().physics_frame
		h.air().rotor = 1.0
		for i in 8:
			await _frame(kind + " 조종석")
		player.seat.get_off()
		h.queue_free()
	return []


func _do_flash() -> PackedStringArray:
	world.get_node("Player").flashlight.switch(true)
	return ["flashlight"]


func _do_night() -> PackedStringArray:
	WorldTime.set_hour(23.0)
	for i in 30:
		await get_tree().physics_frame
	return ["night"]


func _do_fx() -> PackedStringArray:
	for kind: String in Fx.KINDS:
		Fx.burst(kind, _front(4) + Vector3.UP)
		await _frame("fx " + kind)
	var streak := BulletFlight.make_streak()
	add_child(streak)
	BulletFlight.place_streak(streak, _front(3) + Vector3.UP, _front(5) + Vector3.UP)
	return ["tracer"]


## 손에 드는 물건 전부와 맨손, 장갑과 긴 소매.
func _do_held() -> PackedStringArray:
	var view := (world.get_node("Player") as Player).view_model
	for look: Dictionary in [{}, {"glove": Color.GRAY, "sleeve": Color.GRAY}]:
		view.set_look(look)
		for id: String in [""] + (ModelLibrary.cfg["held"] as Dictionary).keys():
			if id.is_empty() or not ItemDB.get_item(id).is_empty():
				view.show_item(id, false)
				await _frame("held " + id)
	return []


func _frame(title: String) -> void:
	await RenderingServer.frame_post_draw
	var grew: PackedStringArray = []
	for k: String in KINDS:
		var n := int(RenderingServer.get_rendering_info(KINDS[k]))
		if n > int(_was.get(k, 0)):
			grew.append("%s +%d" % [k, n - int(_was.get(k, 0))])
		_was[k] = n
	var fresh: PackedStringArray = []
	for node: Node in get_tree().root.find_children("*", "GeometryInstance3D", true, false):
		var g := node as GeometryInstance3D
		if _seen.has(g.get_instance_id()) or not g.is_visible_in_tree():
			continue
		_seen[g.get_instance_id()] = true
		for look in ShaderWarmup.looks_of(g):
			var key := JSON.stringify(look)
			if not _seen.has(key):
				_seen[key] = true
				_found[key] = look
				fresh.append("%s <- %s" % [key, str(g.get_path()).right(70)])
	if not grew.is_empty() and not title.begins_with("시작"):
		print("[준비] %s: %s\n    %s" % [title, ", ".join(grew), "\n    ".join(fresh)])
