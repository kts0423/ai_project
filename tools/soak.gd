## 오래 돌려 보는 도구(개발용, 게임에 포함 안 됨): 큰 기지와 함께 사는 생존자 넷을 두고 머물기·먼 길·저장/불러오기·
## 메뉴로 나갔다 오기·습격·잠·창 열기·죽고 살아나기·열차를 되풀이하며, 한 바퀴마다 객체 수·메모리·프레임 시간을 적는다.
## 실행: godot --headless --fixed-fps 60 --path . res://tools/soak.tscn -- [--plan=stay,trip,load,menu,raid,sleep,ui,die,metro] [--rounds=10] [--stay=60] [--seed=수] [--at=x,z] [--reach=1100]
## --draw3d=0: 화면은 있되 3D를 그리지 않음(메모리만 볼 때 빠름). 저장 폴더를 쓰므로 XDG_DATA_HOME을 따로 줄 것. 메모리·객체는 "[오래]" 줄을 첫 바퀴와 견준다(첫 바퀴는 한 번만 만드는 것들이 섞임).
extends "res://tools/capture_settlers.gd"

const FrameCost := preload("res://tools/frame_cost.gd")

const FORT := 5  # 요새 한 변 칸 수(2층)
const SPEED := 15.0
const JOBS4 := ["farm", "guard", "cook", "gather"]

var plan: PackedStringArray = ["stay", "trip", "load", "ui", "sleep", "menu", "raid", "die"]
var rounds := 10
var stay := 60.0
var rng := RandomNumberGenerator.new()
var base := Vector3.ZERO
var t_game := 0.0
var _times: PackedInt64Array = []
var _last := 0
var cost := FrameCost.new()
var _first: Dictionary = {}
var _feed_left := 0.0
var reach := 1100.0  # 먼 길의 한도(m)
var _pieces := 0
var _now := ""


func _ready() -> void:
	var sd := 7
	var at := Vector2(300, -200)
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--plan="):
			plan = arg.substr(7).split(",")
		elif arg.begins_with("--rounds="):
			rounds = int(arg.substr(9))
		elif arg.begins_with("--stay="):
			stay = float(arg.substr(7))
		elif arg.begins_with("--seed="):
			sd = int(arg.substr(7))
		elif arg.begins_with("--at="):
			at = Vector2(float(arg.substr(5).get_slice(",", 0)), float(arg.substr(5).get_slice(",", 1)))
		elif arg.begins_with("--reach="):
			reach = float(arg.substr(8))
		elif arg == "--draw3d=0":
			get_viewport().disable_3d = true
	rng.seed = sd
	seed(sd)
	process_mode = Node.PROCESS_MODE_ALWAYS
	await get_tree().process_frame
	get_tree().current_scene = null  # 장면을 바꿔도 이 도구는 남는다
	SaveSystem.pending_new_game = true
	get_tree().change_scene_to_file("res://game/world/open_world.tscn")
	await _hook()
	(world.get_node("RaidDirector") as RaidDirector).enabled = false
	WorldTime.set_hour(9.0)
	await _big_base(at)
	get_tree().physics_frame.connect(_each_frame)
	EventBus.structure_nav_changed.connect(func(_a: Rect2) -> void:
		if is_instance_valid(bs) and bs.pieces.size() < _pieces:
			print("[오래] 부품 %d → %d (%.0f초, 단계 %s)" % [_pieces, bs.pieces.size(), t_game, _now])
		_pieces = bs.pieces.size() if is_instance_valid(bs) else 0)
	print("[오래] 기지: 부품 %d, 기계 %d, 컨베이어 %d, 생존자 %d" % [bs.pieces.size(), fs.sim.machines.size(), fs.sim.links.size(), sys.people.size()])
	SaveSystem.save_game()
	for r in rounds:
		for what in plan:
			var t0 := Time.get_ticks_msec()
			_now = what
			_times.clear()
			cost.start()
			_last = 0
			await call("_do_" + what)
			_line("%d %s" % [r, what], Time.get_ticks_msec() - t0)
			cost.report(what)
		await _go_home()
		await _wait(5.0)
		_sum_up(r)
	var had := Performance.get_monitor(Performance.MEMORY_STATIC)
	var kept := FacilityShapes._shared.size()
	FacilityShapes._shared.clear()
	print("[오래] 건물 보관함 %d개(한도 %d) = %.1fMB" % [kept, FacilityShapes.SHARED_MAX, (had - Performance.get_monitor(Performance.MEMORY_STATIC)) / 1048576.0])
	print("SOAK_DONE")
	Sfx.quit_game(0)


## 새로 열린 월드의 노드를 다시 잡는다.
func _hook() -> void:
	world = null
	while get_tree().current_scene == null or get_tree().current_scene.get_node_or_null("ChunkManager") == null:
		await get_tree().process_frame
	world = get_tree().current_scene
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	bs = world.get_node("BuildingSystem")
	fs = world.get_node("FactorySystem")
	hud = world.get_node("HUD")
	sys = world.get_node("Settlers")
	await _frames(20)


func _each_frame() -> void:
	var now := Time.get_ticks_usec()
	if _last > 0:
		_times.append(now - _last)
		cost.add(now - _last)
	_last = now
	t_game += 1.0 / 60.0
	if not is_instance_valid(world) or not world.is_inside_tree() or player.stats.dead:
		return
	player.stats.health = 100.0
	player.stats.hunger = 80.0
	player.stats.thirst = 80.0
	_feed_left -= 1.0 / 60.0
	if _feed_left > 0.0:
		return
	_feed_left = 3.0
	for p: StructurePiece in bs.pieces.values():  # 기지 크기를 그대로 둔다(재는 조건이 바뀌지 않게)
		p.hp = p.max_hp()
	for m: FactorySim.Machine in fs.sim.machines.values():
		if m.type == "storage":
			for e: Array in [["wood", 40], ["raw_meat", 6], ["canned_food", 8], ["rain_water", 10], ["pistol_ammo", 40], ["potato", 8], ["scrap_metal", 40]]:
				if int(m.inputs.get(e[0], 0)) < int(e[1]):
					fs.sim.insert(m, e[0], int(e[1]))
		elif m.type in ["generator", "campfire"]:
			fs.sim.insert(m, "wood", 10)
		elif m.type == "turret":
			fs.sim.insert(m, "ammo", 20)


# ---------------------------------------------------------------- 기지

func _flat_spot(near: Vector2) -> Vector2:
	var best := near
	var least := INF
	for dx in range(-160, 161, 16):
		for dz in range(-160, 161, 16):
			var c := near + Vector2(dx, dz)
			if not cm.gen.atlas.facility_at(c.x + 10, c.y + 15, 45.0).is_empty() or not cm.gen.atlas.place_at(c.x + 10, c.y + 15, 40.0).is_empty() or not cm.gen.atlas.station_at(c.x + 10, c.y + 15, 40.0).is_empty() or cm.gen.atlas.in_town(c.x + 10, c.y + 15):
				continue
			var lo := INF
			var hi := -INF
			for i in 5:
				for k in 5:
					var h := cm.gen.height(c.x - 8 + i * 13.0, c.y - 8 + k * 13.0)
					if bs.placer.too_deep(Vector3(c.x - 8 + i * 13.0, h, c.y - 8 + k * 13.0)):
						hi = INF
					lo = minf(lo, h)
					hi = maxf(hi, h)
			if lo > 1.5 and hi - lo < least:
				least = hi - lo
				best = c
	print("[오래] 자리 %s 높낮이 %.1fm" % [best, least])
	return best


func _big_base(near: Vector2) -> void:
	var c := _flat_spot(near)
	if Vector2(c - near).length() < 0.1 and bs.placer.too_deep(Vector3(c.x, cm.gen.height(c.x, c.y), c.y)):
		print("[문제] 집 지을 땅이 없음: --at을 바꿀 것")
		get_tree().quit(1)
		return
	var stores: Array = []
	for k in 2:
		var o := Vector3(c.x + k * 14.0, 0, c.y)
		cm.load_around_now(o, 1)
		o.y = _top(o, 9.0) + 0.3
		if k == 0:
			base = o
		await _one_floor(o)
		stores.append(store)
	_put("garden", base + Vector3(9, 0, 9), PI)
	_put("garden", base + Vector3(6, 0, 9), PI)
	_put("campfire", base + Vector3(9, 0, 6), PI)
	_put("rain_collector", base + Vector3(3, 0, 9), PI)
	await _fort(base + Vector3(0, 0, 16))
	_feed_left = 0.0
	player.global_position = base + Vector3(9.5, 0.5, 11)
	await _settle(60)
	for k in 4:
		var s := Settler.new()
		s.key = "soak_%d" % k
		s.job = JOBS4[k]
		s.role = PEOPLE[k % 3][0]
		s.character = PEOPLE[k % 3][1]
		s.health = SettlerDB.num("health", "max")
		s.fed = 60.0 + k * 40.0
		sys._give_bed(s, sys.free_beds()[0 if k < 3 else -1])
		s.pos = sys.bed_step(s)["at"]
		sys.people.append(s)


func _top(o: Vector3, side: float) -> float:
	var h := -INF
	for i in 4:
		for k in 4:
			h = maxf(h, cm.gen.height(o.x - 2.0 + side * i / 3.0, o.z - 2.0 + side * k / 3.0))
	return h


## 2층 돌 요새. 1층에 기계와 컨베이어를 늘어놓고 지붕에 포탑을 둔다.
func _fort(o: Vector3) -> void:
	var g := PieceShapes.G
	o.y = _top(o, FORT * g) + 0.3
	for x in FORT:
		for z in FORT:
			bs.place("foundation", Transform3D(Basis(), o + Vector3(x * g, 0, z * g)), 1.0, "stone", 0, true)
	for up in 2:
		var y := Vector3.UP * PieceShapes.H * up
		for i in FORT:
			_wall("wall", o + y + Vector3(i * g, 0, -0.5 * g), 180)
			_wall("doorway" if i == 2 and up == 0 else "wall", o + y + Vector3(i * g, 0, (FORT - 0.5) * g), 0)
			_wall("wall", o + y + Vector3(-0.5 * g, 0, i * g), -90)
			_wall("window", o + y + Vector3((FORT - 0.5) * g, 0, i * g), 90)
		for x in FORT:
			for z in FORT:
				_wall("floor", o + y + Vector3(x * g, PieceShapes.H, z * g), 0)
	player.global_position = o + Vector3(-4, 1, -4)
	await _frames(4)
	for x in FORT:
		var line: Array = []
		for t: String in ["generator", "storage", "smelter", "storage", "light" if x % 2 == 0 else "battery"]:
			line.append(_put_in(t, o + Vector3(x * g, 0, line.size() * g), 0.0))
		for k in [1, 2]:
			if line[k] != null and line[k + 1] != null:
				fs.create_link(line[k], line[k + 1])
		if x % 2 == 0:
			_put_in("turret", o + Vector3(x * g, PieceShapes.H * 2, g), 0.0)
			_put_in("power_pole", o + Vector3(x * g, PieceShapes.H * 2, 2.5 * g), 0.0)
	await _frames(4)


# ---------------------------------------------------------------- 하는 일

func _wait(sec: float) -> void:
	for i in int(sec * 60.0):
		await get_tree().physics_frame


func _spawner() -> ZombieSpawner:
	return world.get_node("ZombieSpawner")


func _home_spot() -> Vector3:
	return base + Vector3(2.0, 0.05, 2.0)


func _go_home() -> void:
	if player.global_position.distance_to(base) < 40.0:
		player.global_position = _home_spot()
		player.velocity = Vector3.ZERO
		return
	await _move(Vector2(base.x + 9.5, base.z + 11.0))
	player.global_position = _home_spot()


func _move(to: Vector2) -> void:
	player.set_physics_process(false)
	var at := Vector2(player.global_position.x, player.global_position.z)
	while at.distance_to(to) > 0.3:
		at = at.move_toward(to, SPEED / 60.0)
		player.global_position = Vector3(at.x, maxf(cm.gen.height(at.x, at.y), 0.0) + 1.0, at.y)
		await get_tree().physics_frame
	player.velocity = Vector3.ZERO
	player.set_physics_process(true)


func _do_stay() -> void:
	await _go_home()
	await _wait(stay)


## 시설이나 볼거리 하나로 가서 잠시 서 있다가 돌아온다.
func _do_trip() -> void:
	var goals: Array = (cm.gen.atlas.facilities() + cm.gen.atlas.places()).map(func(f: Dictionary) -> Vector2: return f["center"])
	goals = goals.filter(func(p: Vector2) -> bool: return p.distance_to(Vector2(base.x, base.z)) < reach)
	var g: Vector2 = goals[rng.randi() % goals.size()]
	await _move(g)
	for i in 5:
		_spawner().try_spawn_near(player.global_position)
		await _wait(2.0)
	await _go_home()


func _do_load() -> void:
	for i in 3:
		await _go_home()
		var before: Variant = _saved()
		SaveSystem.save_game()
		SaveSystem.load_game()
		_same("", before, _saved())
		await _wait(6.0)


func _saved() -> Variant:
	return JSON.parse_string(JSON.stringify(SaveSystem.build_save_data()["nodes"]))


## 저장한 것과 불러온 뒤 다시 적은 것이 다르면 알린다.
func _same(at: String, a: Variant, b: Variant) -> void:
	if a is Dictionary and b is Dictionary:
		for k: Variant in a:
			_same("%s/%s" % [at, k], a[k], b.get(k))
		for k: Variant in b:
			if not a.has(k):
				print("[문제] 불러온 뒤 생김 %s/%s = %s" % [at, k, str(b[k]).left(80)])
	elif a is Array and b is Array:
		if a.size() != b.size():
			print("[문제] 불러온 뒤 개수 %s: %d → %d" % [at, a.size(), b.size()])
		for i in mini(a.size(), b.size()):
			_same("%s/%d" % [at, i], a[i], b[i])
	elif typeof(a) != typeof(b) or (a is float and absf(a - b) > 0.01) or (not a is float and a != b):
		print("[문제] 불러온 뒤 달라짐 %s: %s → %s" % [at, str(a).left(60), str(b).left(60)])


## 메뉴로 나갔다가 이어하기.
func _do_menu() -> void:
	SaveSystem.save_game()
	var was: WeakRef = weakref(world)
	(world.get_node("PauseMenu") as Node).call("to_main_menu")
	while get_tree().current_scene == null or get_tree().current_scene.get("_menu") == null:
		await get_tree().process_frame
	await _frames(20)
	if was.get_ref() != null:
		print("[문제] 나간 월드가 남아 있음")
	SaveSystem.pending_load_slot = SaveSystem.latest_slot()
	get_tree().change_scene_to_file("res://game/world/open_world.tscn")
	await _hook()
	await _wait(3.0)


func _do_raid() -> void:
	await _go_home()
	var rd := world.get_node("RaidDirector") as RaidDirector
	rd.enabled = true
	rd.start_raid()
	var left := 150.0
	while rd.active and left > 0.0:
		await _wait(1.0)
		left -= 1.0
	if rd.active:
		_spawner().despawn_all()
		rd.end_raid("survived")
	rd.enabled = false


func _do_sleep() -> void:
	await _go_home()
	WorldTime.set_hour(22.0)
	await _wait(20.0)  # 생존자들이 먼저 눕는다
	var bed := player.waking.home_bed_piece()
	player.global_position = bed.global_position + Vector3(1.3, 0.3, 0)
	await _wait(1.0)
	player.stats.fatigue = 90.0
	_spawner().despawn_all()
	print("[오래] 잠 ", GameCommands.rest.request_sleep(player, bed))
	await _wait(10.0)


func _do_ui() -> void:
	for i in 6:
		hud.set_inventory_open(true)
		await _wait(0.5)
		hud.set_inventory_open(false)
		hud.set_crafting_open(true)
		await _wait(0.5)
		hud.set_crafting_open(false)
		hud.set_map_open(true)
		await _wait(1.0)
		hud.set_map_open(false)
		for m: FactorySim.Machine in fs.sim.machines.values():
			hud.desk.open_machine(bs.get_piece(m.id))
			await _wait(0.05)
			hud.desk.close_machine()
		for s in sys.people:
			if s.body != null:
				hud.desk.open_settler(s.body)
				await _wait(0.1)
				hud.desk._close_settler()
	await _wait(1.0)


func _do_die() -> void:
	for i in 3:
		player.stats.health = 0.5
		player.apply_damage(50.0)
		await _wait(2.0)
		player.waking.respawn_after_death()
		await _wait(2.0)


func _do_metro() -> void:
	var ride := world.get_node("Metro") as MetroSystem
	ride.ensure_ready()
	cm.load_around_now(ride.train.global_position, 1)
	player.global_position = ride.train.global_position
	await _wait(2.0)
	ride.fuel = 30.0
	ride.board(player, 1.0)
	player.move_input = Vector2(0, 1)
	await _wait(60.0)
	player.move_input = Vector2.ZERO
	ride.leave()
	player.global_position = _home_spot()
	cm.load_around_now(base, 1)


# ---------------------------------------------------------------- 재기

func _state() -> Dictionary:
	var rss := 0.0
	for l in FileAccess.open("/proc/self/status", FileAccess.READ).get_buffer(4096).get_string_from_ascii().split("\n"):
		if l.begins_with("VmRSS"):
			rss = float(l.get_slice(":", 1).strip_edges().get_slice(" ", 0)) / 1024.0
	return {
		"객체": Performance.get_monitor(Performance.OBJECT_COUNT), "자원": Performance.get_monitor(Performance.OBJECT_RESOURCE_COUNT),
		"노드": Performance.get_monitor(Performance.OBJECT_NODE_COUNT), "떠돎": Performance.get_monitor(Performance.OBJECT_ORPHAN_NODE_COUNT),
		"MB": Performance.get_monitor(Performance.MEMORY_STATIC) / 1048576.0, "RSS": rss,
		"그래픽MB": Performance.get_monitor(Performance.RENDER_VIDEO_MEM_USED) / 1048576.0,
		"길찾기지역": Performance.get_monitor(Performance.NAVIGATION_REGION_COUNT), "물리쌍": Performance.get_monitor(Performance.PHYSICS_3D_COLLISION_PAIRS),
	}


func _line(name_: String, ms: int) -> void:
	var a := _times.duplicate()
	a.sort()
	var n := a.size()
	var sum := 0
	for v in a:
		sum += v
	var st := _state()
	print("[오래] %-9s %5.0f초 실제 %3.0f초 | 프레임 평균 %.1f p95 %.1f 최대 %.0fms | %s | 좀비 %d 동물 %d 물건 %d 잔해 %d 청크상태 %d 부품 %d 생존자 %s" % [
		name_, t_game, ms / 1000.0, sum / 1000.0 / maxi(1, n), a[int(n * 0.95)] / 1000.0 if n > 0 else 0.0, a[-1] / 1000.0 if n > 0 else 0.0,
		" ".join(st.keys().map(func(k: String) -> String: return "%s %d" % [k, roundi(st[k])])),
		_spawner().active_count(), Animal.everyone.size(), world.get_node("DynamicPickups").get_child_count(), Ragdoll.active.size(), cm.states.size(), bs.pieces.size(),
		sys.people.map(func(s: Settler) -> String: return "%s%d" % ["아픔" if s.is_down() else "", s.body.warps if s.body != null else -1])])


## 노드를 종류별로 세어 첫 바퀴와 견준다.
func _sum_up(r: int) -> void:
	var count := {}
	var todo: Array[Node] = [get_tree().root]
	while not todo.is_empty():
		var n: Node = todo.pop_back()
		var s: Script = n.get_script()
		var k := s.resource_path.get_file() if s != null and s.resource_path != "" else n.get_class()
		count[k] = int(count.get(k, 0)) + 1
		todo.append_array(n.get_children(true))
	for auto: String in ["EventBus", "WorldTime", "Settings"]:
		var node := get_tree().root.get_node(auto)
		var conns := 0
		for sig in node.get_signal_list():
			conns += node.get_signal_connection_list(sig["name"]).size()
		count["신호 " + auto] = conns
	for f: Array in [["ModelLibrary._dark_mats", ModelLibrary._dark_mats], ["SurfaceMaterials._painted", SurfaceMaterials._painted], ["FacilityShapes._shared", FacilityShapes._shared],
			["TerrainChunk._mat_cache", TerrainChunk._mat_cache], ["ResourceNode._cut_cache", ResourceNode._cut_cache], ["ResourceNode._parts_cache", ResourceNode._parts_cache],
			["Breakup._cache", Breakup._cache], ["ModelLibrary._view_mats", ModelLibrary._view_mats], ["IslandMap._shared", IslandMap._shared]]:
		count["보관 " + f[0]] = f[1].size()
	if _first.is_empty():
		if r >= 1 or rounds == 1:
			_first = count
		return
	var grew: PackedStringArray = []
	for k: String in count:
		var d := int(count[k]) - int(_first.get(k, 0))
		if absi(d) >= 5:
			grew.append("%s %+d(%d)" % [k, d, count[k]])
	print("[늘어남] %d바퀴: %s" % [r, ", ".join(grew)])
