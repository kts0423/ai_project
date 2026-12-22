## 함께 사는 생존자를 진짜 섬에서 돌려 보는 도구(개발용, 게임에 포함 안 됨).
## 문 달린 돌집에 침대·보관함을 놓고 셋에게 일을 맡겨, 걷기·문·잠자리와 건너뛴 횟수를 적는다.
## 실행: godot --headless --fixed-fps 60 --path . res://tools/capture_settlers.tscn -- [--sec=900] [--hour=15] [--at=x,z]
## 그림: godot --path . res://tools/capture_settlers.tscn -- --out=/경로 --shots
extends "res://tools/capture_home.gd"

const JOBS := [["farm", "medic", "lis"], ["cook", "trader", "matt"], ["gather", "mechanic", "lis"]]

var sys: SettlerSystem
var store: FactorySim.Machine
var door: StructurePiece


func _ready() -> void:
	var sec := 900.0
	var hour := 15.0
	var at := Vector2(-8, 8)
	var shots := false
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg.begins_with("--sec="):
			sec = float(arg.substr(6))
		elif arg.begins_with("--hour="):
			hour = float(arg.substr(7))
		elif arg.begins_with("--at="):
			at = Vector2(float(arg.substr(5).get_slice(",", 0)), float(arg.substr(5).get_slice(",", 1)))
		elif arg == "--shots":
			shots = true
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.set_hour(hour)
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
	sys = world.get_node("Settlers")
	world.get_node("EnvironmentController").apply_now()
	await _frames(20)
	var o := await _base(at)
	if shots:
		await _pictures(o)
	else:
		await _live(sec)
	print("CAPTURE_DONE")
	Sfx.quit_game(0)


func _base(at: Vector2) -> Vector3:
	var o := Vector3(at.x, 0.0, at.y)
	cm.load_around_now(o, 1)
	o.y = cm.gen.height(o.x, o.z) + 0.6
	var g := PieceShapes.G
	for x in 2:
		for z in 2:
			bs.place("foundation", Transform3D(Basis(), o + Vector3(x * g, 0, z * g)), 1.0, "stone", 0, true)
	for i in 2:
		_wall("wall", o + Vector3(i * g, 0, -0.5 * g), 180)
		_wall("window" if i == 0 else "wall", o + Vector3(-0.5 * g, 0, i * g), -90)
		_wall("wall", o + Vector3(1.5 * g, 0, i * g), 90)
		_wall("wall" if i == 0 else "doorway", o + Vector3(i * g, 0, 1.5 * g), 0)
	_wall("foundation_steps", o + Vector3(g, 0, 1.5 * g), 0)
	for x in 2:
		for z in 2:
			_wall("floor", o + Vector3(x * g, PieceShapes.H, z * g), 0)
	door = bs.place("door", Transform3D(Basis(), o + Vector3(g - PieceShapes.DOOR_W * 0.5, 0, 1.5 * g)), 1.0, "")
	player.global_position = o + Vector3(12, 1, 12)
	await _frames(4)
	for it: Array in [["bed", -0.7, -0.2, 0], ["bed", 1.3, -0.2, 0], ["bed", 3.6, -0.2, 0], ["storage", -0.6, 3.0, 0], ["lantern", 1.4, 4.0, 0], ["chair", 3.8, 2.4, -90]]:
		var p := _put_in(str(it[0]), o + Vector3(it[1], 0, it[2]), deg_to_rad(float(it[3])))
		if p != null and it[0] == "storage":
			store = fs.sim.get_machine(p.piece_id)
	player.home_bed = _put("bed", o + Vector3(-7, 0, 3), 0.0).piece_id  # 셋이 집 안 침대를 쓰게 내 것은 밖에
	var garden := _put("garden", o + Vector3(9, 0, 3), PI)
	var fire := _put("campfire", o + Vector3(7, 0, 8), PI)
	print("[살기] 텃밭 %s 모닥불 %s 보관함 %s" % [garden, fire, store])
	for item: Array in [["potato", 16], ["wood", 80], ["raw_meat", 10], ["canned_food", 8], ["rain_water", 14]]:
		fs.sim.insert(store, item[0], item[1])
	player.global_position = o + Vector3(12, 1, 12)
	await _settle(60)
	var t0 := Time.get_ticks_msec()
	while cm.nav_rebuild_pending() and Time.get_ticks_msec() - t0 < 60000:
		await get_tree().process_frame
	for k in JOBS.size():
		var s := Settler.new()
		s.key = "cap_%d" % k
		s.job = JOBS[k][0]
		s.role = JOBS[k][1]
		s.character = JOBS[k][2]
		s.health = SettlerDB.num("health", "max")
		s.fed = 60.0 + k * 40.0
		sys._give_bed(s, sys.free_beds()[0])
		s.pos = sys.bed_step(s)["at"]
		sys.people.append(s)
	return o


func _live(sec: float) -> void:
	var t := 0.0
	var next := 0.0
	var opened := 0
	var was_open := false
	var warps := {}
	while t < sec:
		await get_tree().physics_frame
		t += get_physics_process_delta_time()
		if door.is_open != was_open:
			was_open = door.is_open
			opened += int(was_open)
		for s in sys.people:
			if s.body != null and s.body.warps > int(warps.get(s.key, 0)):
				warps[s.key] = s.body.warps
				print("[건너뜀] %.0f초 %s %s → %s" % [t, s.job, sys.status_text(s), (s.pos - sys.people[0].home).snapped(Vector3.ONE * 0.1)])
		if t >= next:
			next += 30.0
			print("[살기] %.0f초 %.1f시 문%d %s" % [t, WorldTime.hour, opened, " | ".join(sys.people.map(func(s: Settler) -> String: return "%s %s %s" % [s.job, sys.status_text(s), (s.pos - s.home).snapped(Vector3.ONE * 0.1)]))])
	print("[살기] 끝: 문 연 횟수 %d, 건너뜀 %s, 보관함 %s, 한 일 %s" % [opened, warps, store.inputs, sys.people.map(func(s: Settler) -> Dictionary: return s.tally)])


## 일하는 모습, 자는 모습, 창 두 개를 찍는다.
func _pictures(o: Vector3) -> void:
	var cook := sys.people[1]
	var gather := sys.people[2]
	var seen := {"cook": true, "chop": true, "carry": true} if OS.get_cmdline_user_args().has("--night") else {}
	get_viewport().disable_3d = true  # 찍을 때만 그린다(소프트웨어 렌더링이 느림)
	var t := 0.0
	while t < 150.0 and seen.size() < 3:
		await get_tree().physics_frame
		t += get_physics_process_delta_time()
		if not seen.has("cook") and cook.working and str(cook.step().get("do", "")) == "put":
			seen["cook"] = true
			await _look(cook, Vector3(2.2, 0, 2.2))
			await _shot("st_01_cook")
		if not seen.has("chop") and gather.working and str(gather.step().get("act", "")) == "chop":
			seen["chop"] = true
			await _look(gather, Vector3(2.0, 0, 1.6))
			await _shot("st_02_gather")
		if not seen.has("carry") and gather.body != null and gather.body.current_action() == "work_carry":
			seen["carry"] = true
			await _look(gather, Vector3(2.0, 0, 1.6))
			await _shot("st_03_carry")
	print("[그림] ", seen.keys())
	if seen.size() == 3 and t == 0.0:
		await _sleep_shot(o)
		return
	hud.open_settler(gather.body)
	await _frames(6)
	await _shot("st_04_panel")
	hud._close_settler()
	var who := Survivor.new()
	who.setup("cap_town", 77, Vector2(0, 1))
	world.add_child(who)
	who.global_position = player.global_position - player.global_transform.basis.z * 2.0
	who.state["trades"] = 3
	await _frames(5)
	hud.open_shop(who)
	await _frames(6)
	await _shot("st_06_invite")
	hud.close_machine()
	who.queue_free()
	await _sleep_shot(o)


func _sleep_shot(o: Vector3) -> void:
	WorldTime.set_hour(23.0)
	world.get_node("EnvironmentController").apply_now()
	player.global_position = o + Vector3(1.4, 0.05, 2.6)
	player.rotation.y = 0.0
	player.head.rotation.x = -0.45
	for i in 1800:
		await get_tree().physics_frame
		if sys.people.all(func(s: Settler) -> bool: return s.asleep):
			break
	await _frames(20)
	await _shot("st_05_sleep")
	for q in sys.people:
		print("[그림] 잠 ", q.job, " ", q.asleep, " ", q.body.current_action() if q.body != null else "몸 없음", " ", (q.body.visual.global_position - o).snapped(Vector3.ONE * 0.01) if q.body != null else "", " 침대 ", (q.home - o).snapped(Vector3.ONE * 0.01))


func _shot(shot_name: String) -> void:
	get_viewport().disable_3d = false
	for i in 4:
		await get_tree().process_frame
	await super(shot_name)
	get_viewport().disable_3d = true


func _look(s: Settler, off: Vector3) -> void:
	var at := s.body.global_position
	var from := at + s.body.global_transform.basis * off
	from.y = cm.gen.height(from.x, from.z) + 0.05
	player.global_position = from
	player.velocity = Vector3.ZERO
	player.rotation.y = atan2(-(at - from).x, -(at - from).z)
	player.head.rotation.x = -0.12
	await _frames(12)
