## 함께 사는 생존자를 진짜 섬에서 돌려 보는 도구(개발용, 게임에 포함 안 됨).
## 문 달린 돌집에 침대·보관함을 놓고 셋에게 일을 맡겨, 걷기·문·잠자리와 건너뛴 횟수를 적는다.
## 실행: godot --headless --fixed-fps 60 --path . res://tools/capture_settlers.tscn -- [--sec=900] [--hour=15] [--at=x,z] [--jobs=guard,farm,cook]
## --stairs=stairs|stairs_l|stairs_u|stairs_spiral|ladder_hatch: 침대를 위층에 둔 2층 집. --foes: 떠도는 좀비를 켜고 플레이어는 집 안에 선다. --day=8 --raid=초: 그때 습격을 부름
## 일이 escort면 소총과 탄약을 주고 데려다닌다(플레이어는 집 둘레를 --walk=반지름으로 걷고 뛰며 돈다). chores면 흐트러진 물건·부서진 벽·둘째 보관함을 둔다.
## --door-open: 문을 열어 둔 채로 시작. --trace: 걷는 자취를 0.5초마다 적음
## 그림: godot --path . res://tools/capture_settlers.tscn -- --out=/경로 --shots
extends "res://tools/capture_home.gd"

const PEOPLE := [["medic", "lis"], ["trader", "matt"], ["mechanic", "lis"]]

var sys: SettlerSystem
var store: FactorySim.Machine
var door: StructurePiece
var jobs: PackedStringArray = ["farm", "cook", "gather"]
var stairs := ""  # 비어 있으면 단층집
var foes := false
var raid_at := -1.0
var walk := 0.0
var center := Vector3.ZERO
var inside := Vector3.ZERO  # 플레이어가 집 안에서 설 자리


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
		elif arg.begins_with("--jobs="):
			jobs = arg.substr(7).split(",")
		elif arg.begins_with("--stairs="):
			stairs = arg.substr(9)
		elif arg == "--foes":
			foes = true
		elif arg.begins_with("--raid="):
			raid_at = float(arg.substr(7))
		elif arg.begins_with("--walk="):
			walk = float(arg.substr(7))
		elif arg.begins_with("--day="):
			WorldTime.day = int(arg.substr(6))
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
	if shots and jobs.has("escort"):
		await _crew_pictures(o)
	elif shots:
		await _pictures(o)
	else:
		await _live(sec)
	print("CAPTURE_DONE")
	Sfx.quit_game(0)


func _base(at: Vector2) -> Vector3:
	var o := Vector3(at.x, 0.0, at.y)
	cm.load_around_now(o, 1)
	o.y = cm.gen.height(o.x, o.z) + 0.6
	if stairs != "":
		await _two_floors(o)
	else:
		await _one_floor(o)
	var garden := _put("garden", o + Vector3(9, 0, 3), PI)
	var fire := _put("campfire", o + Vector3(7, 0, 8), PI)
	print("[살기] 텃밭 %s 모닥불 %s 보관함 %s" % [garden, fire, store])
	for item: Array in [["potato", 16], ["wood", 80], ["raw_meat", 10], ["canned_food", 8], ["rain_water", 14], ["pistol_ammo", 60]]:
		fs.sim.insert(store, item[0], item[1])
	player.global_position = o + Vector3(12, 1, 12)
	await _settle(60)
	var t0 := Time.get_ticks_msec()
	while cm.nav_rebuild_pending() and Time.get_ticks_msec() - t0 < 60000:
		await get_tree().process_frame
	for k in jobs.size():
		var s := Settler.new()
		s.key = "cap_%d" % k
		s.job = jobs[k]
		s.role = PEOPLE[k][0]
		s.character = PEOPLE[k][1]
		s.health = SettlerDB.num("health", "max")
		s.fed = 60.0 + k * 40.0
		sys._give_bed(s, sys.free_beds()[0])
		s.pos = sys.bed_step(s)["at"]
		sys.people.append(s)
		if s.job == "escort":
			for it: Array in [["rifle", 1], ["rifle_ammo", 90], ["spear", 1], ["bandage", 6], ["canned_food", 4]]:
				fs.sim.insert(s.pack(), it[0], it[1])
	center = o
	if jobs.has("chores"):
		_mess(o)
	return o


## 집안일거리: 바닥에 떨어진 물건, 부서진 벽, 갈래가 다른 것이 섞인 둘째 보관함.
func _mess(o: Vector3) -> void:
	var things := world.find_children("*", "", true, false).filter(func(n: Node) -> bool: return n.has_method("spawn") and n.get_script().resource_path.ends_with("dynamic_pickups.gd"))
	for it: Array in [["scrap_metal", 12, 6, -4], ["cloth", 5, -5, 7], ["pipe", 1, 8, 10]]:
		var at := o + Vector3(it[2], 0, it[3])
		at.y = cm.gen.height(at.x, at.z) + 0.3
		things[0].spawn(it[0], it[1], at)
	var second := fs.sim.get_machine(_put("storage", o + Vector3(9, 0, -2), 0.0).piece_id)
	for it: Array in [["wood", 30], ["canned_food", 4], ["metal_plate", 20]]:
		fs.sim.insert(second, it[0], it[1])
	for q in bs.pieces.values().filter(func(q: StructurePiece) -> bool: return q.type == "wall").slice(0, 2):
		q.hp *= 0.4


func _one_floor(o: Vector3) -> void:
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
	player.waking.home_bed = _put("bed", o + Vector3(-7, 0, 3), 0.0).piece_id  # 셋이 집 안 침대를 쓰게 내 것은 밖에
	inside = o + Vector3(2.0, 0.05, 2.0)


## 2×3칸 2층 집: 가운데 왼쪽 칸에 계단, 침대는 위층, 보관함은 아래층.
func _two_floors(o: Vector3) -> void:
	var g := PieceShapes.G
	for x in 2:
		for z in 3:
			bs.place("foundation", Transform3D(Basis(), o + Vector3(x * g, 0, z * g)), 1.0, "stone", 0, true)
	for up in 2:
		var y := Vector3.UP * PieceShapes.H * up
		for x in 2:
			_wall("wall", o + y + Vector3(x * g, 0, -0.5 * g), 180)
			_wall("doorway" if x == 1 and up == 0 else "wall", o + y + Vector3(x * g, 0, 2.5 * g), 0)
		for z in 3:
			_wall("window" if z == 1 else "wall", o + y + Vector3(-0.5 * g, 0, z * g), -90)
			_wall("window" if z == 1 and up == 1 else "wall", o + y + Vector3(1.5 * g, 0, z * g), 90)
		for x in 2:
			for z in 3:
				if up == 1 or x == 1 or z != 1:
					_wall("floor", o + y + Vector3(x * g, PieceShapes.H, z * g), 0)
	if stairs == "ladder_hatch":
		_wall("floor_frame", o + Vector3(0, PieceShapes.H, g), 0)
		_wall(stairs, o + Vector3(0, PieceShapes.H, g), 0)
	else:
		_wall(stairs, o + Vector3(0, 0, g), 0)
	_wall("foundation_steps", o + Vector3(g, 0, 2.5 * g), 0)
	door = bs.place("door", Transform3D(Basis(), o + Vector3(g - PieceShapes.DOOR_W * 0.5, 0, 2.5 * g)), 1.0, "")
	player.global_position = o + Vector3(12, 1, 12)
	await _frames(4)
	var top := o + Vector3.UP * PieceShapes.H
	for it: Array in [["bed", 3.7, 0.0, 0], ["bed", 3.7, 3.4, 0], ["bed", 3.7, 6.3, 0], ["lantern", 1.4, 7.0, 0]]:
		_put_in(str(it[0]), top + Vector3(it[1], 0, it[2]), deg_to_rad(float(it[3])))
	store = fs.sim.get_machine(_put_in("storage", o + Vector3(3.6, 0, -0.9), 0.0).piece_id)
	player.waking.home_bed = _put("bed", o + Vector3(-7, 0, 3), 0.0).piece_id
	inside = o + Vector3(3.0, 0.05, 2.5)


func _live(sec: float) -> void:
	var t := 0.0
	var next := 0.0
	var opened := 0
	var was_open := false
	var warps := {}
	var alarms := {}
	var was := {}
	var hurt := {}
	var still := {}  # 걷는 중인데 제자리인 시간
	var kills := [0]
	EventBus.zombie_killed.connect(func(_z: Variant = null, _b: Variant = null) -> void: kills[0] += 1)
	var spawner := world.get_node("ZombieSpawner") as ZombieSpawner
	if foes:
		spawner.enabled = true
		player.global_position = inside
	if walk > 0.0:
		player.global_position = center + Vector3(walk, 0, 0)
		player.global_position.y = cm.gen.height(player.global_position.x, player.global_position.z) + 0.3
	if OS.get_cmdline_user_args().has("--door-open"):  # 플레이어가 문을 열어 둔 집
		door.set_open(true)
	for s in sys.people:
		if s.job == "escort":
			s.pos = player.global_position + Vector3(1.5, 0, 0) if walk > 0.0 else inside
			print("[명령] ", SettlerCrew.give_order(sys, s, player, "follow"), " ", SettlerCrew.order_block(sys, s, player, "follow"))
	var gaps: Array[float] = []
	while t < sec:
		await get_tree().physics_frame
		t += get_physics_process_delta_time()
		if walk > 0.0:
			_stroll(t)
			for s in sys.people:
				if s.is_escorting() and Engine.get_physics_frames() % 30 == 0:
					gaps.append(s.pos.distance_to(player.global_position))
					if gaps[-1] > 15.0:
						print("[멀어짐] %.0f초 %.0fm %s %s 플레이어 %s" % [t, gaps[-1], sys.status_text(s), s.body.route.trace() if s.body != null else "몸 없음", player.global_position.snapped(Vector3.ONE * 0.1)])
		if foes:
			player.stats.health = 100.0
			player.stats.hunger = 80.0
			player.stats.thirst = 80.0
		if raid_at >= 0.0 and t >= raid_at:
			raid_at = -1.0
			var rd := world.get_node("RaidDirector") as RaidDirector
			rd.enabled = true
			rd.start_raid()
		if is_instance_valid(door) and door.is_open != was_open:
			was_open = door.is_open
			opened += int(was_open)
		for s in sys.people:
			var b := s.body
			if b == null:
				continue
			var k := s.key
			if b.warps > int(warps.get(k, 0)):
				warps[k] = b.warps
				print("[건너뜀] %.0f초 %s %s %s" % [t, s.job, sys.status_text(s), b.last_warp])
			if b.foe != null and s.is_escorting() and OS.get_cmdline_user_args().has("--trace") and Engine.get_physics_frames() % 20 == 0:
				var e := b.escort
				var from := b.global_position + Vector3.UP * SettlerBody.EYE
				print("[싸움] %.1f초 %s @%s %.1fm 본지 %.1f %s 탄창 %d 식힘 %.1f 장전 %.1f 각 %.2f 보임 %s 안전 %s 쏨 %d 빠르기 %.1f" % [t, b.foe.get("type_id"), s.pos.snapped(Vector3.ONE * 0.1), b.foe.global_position.distance_to(s.pos), e._seen_for, e.arms.held, e.arms.mag(e.arms.held), e.arms.cool, e.arms.reload_left, b._facing(b.foe.global_position), b._clear_shot(b.foe), e.arms.is_safe(from, b.foe.global_position + Vector3.UP * b.foe.aim_height()), b.shots, b._speed])
			if s.health < float(hurt.get(k, s.health)) - 0.5:
				print("[다침] %.0f초 %s %.0f %s @%s" % [t, s.job, s.health, sys.status_text(s), (s.pos - s.home).snapped(Vector3.ONE * 0.1)])
			hurt[k] = s.health
			var now := sys.status_text(s)
			if now != str(was.get(k, "")):
				if s.hiding:
					alarms[k] = int(alarms.get(k, 0)) + 1
				if foes and (s.hiding or s.is_down() or b.foe != null):
					print("[위험] %.0f초 %s %s @%s 좀비 %s" % [t, s.job, now, (s.pos - s.home).snapped(Vector3.ONE * 0.1), _nearest(s.pos)])
				was[k] = now
			if OS.get_cmdline_user_args().has("--trace") and b._speed > 0.0 and Engine.get_physics_frames() % 30 == 0:
				print("[자취] %.1f초 %s 늦음 %.0f 문 %s %s" % [t, s.job, b.route.late, door.is_open if is_instance_valid(door) else "부서짐", b.route.trace()])
			var c: Dictionary = still.get_or_add(k, {"at": s.pos, "for": 0.0})
			if b._speed == 0.0 or s.pos.distance_to(c["at"]) > 0.4:
				c["at"] = s.pos
				c["for"] = 0.0
			else:
				c["for"] += get_physics_process_delta_time()
				if c["for"] > 4.0:
					c["for"] = -20.0
					print("[제자리] %.0f초 %s %s 문 %s %s" % [t, s.job, now, door.is_open if is_instance_valid(door) else "부서짐", b.route.trace()])
		if t >= next:
			next += 30.0
			print("[살기] %.0f초 %.1f시 문%d %s%s" % [t, WorldTime.hour, opened, " | ".join(sys.people.map(func(s: Settler) -> String: return "%s %s %s" % [s.job, sys.status_text(s), (s.pos - s.home).snapped(Vector3.ONE * 0.1)])), " 좀비 %d %s" % [spawner.active_count(), _nearest(player.global_position)] if foes else ""])
	print("[살기] 끝: 문 연 횟수 %d, 건너뜀 %s, 보관함 %s, 한 일 %s" % [opened, warps, store.inputs, sys.people.map(func(s: Settler) -> Dictionary: return s.tally)])
	if not gaps.is_empty():
		gaps.sort()
		print("[따라감] 거리 가운데 %.1f, 95%% %.1f, 가장 멈 %.1f, 지금 짐 %s" % [gaps[gaps.size() / 2], gaps[int(gaps.size() * 0.95)], gaps[-1], sys.people.filter(func(s: Settler) -> bool: return s.job == "escort").map(func(s: Settler) -> Dictionary: return s.bag.inputs)])
	if foes:
		print("[살기] 처치 %d, 숨은 횟수 %s, 쏜 수 %s, 부품 %d개" % [kills[0], alarms, sys.people.map(func(s: Settler) -> int: return s.body.shots if s.body != null else -1), bs.pieces.size()])


## 집 둘레를 돈다: 20초 걷고 10초 뛰고 10초 선다. 막히면 옆으로 비키며 뛴다.
func _stroll(t: float) -> void:
	var out := player.global_position - center
	var a := atan2(out.z, out.x) + 0.35
	var to := center + Vector3(cos(a), 0, sin(a)) * walk - player.global_position
	player.rotation.y = atan2(-to.x, -to.z)
	var beat := fmod(t, 40.0)
	player.sprint_input = beat > 20.0 and beat < 30.0
	player.move_input = Vector2(0, 1) if beat < 30.0 else Vector2.ZERO
	if beat < 30.0 and Vector2(player.velocity.x, player.velocity.z).length() < 0.8:
		player.jump_requested = true
		player.move_input = Vector2(1.0 if fmod(t, 6.0) < 3.0 else -1.0, 0.4)


## 가장 가까운 좀비: 거리와 상태.
func _nearest(at: Vector3) -> String:
	var best := "없음"
	var d := 40.0
	for z in (world.get_node("ZombieSpawner") as ZombieSpawner).get_active():
		if z.global_position.distance_to(at) < d:
			d = z.global_position.distance_to(at)
			best = "%s %.0fm %s" % [z.type_id, d, Zombie.State.keys()[z.state]]
	return best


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
	hud.desk.open_settler(gather.body)
	await _frames(6)
	await _shot("st_04_panel")
	hud.desk._close_settler()
	var who := Survivor.new()
	who.setup("cap_town", 77, Vector2(0, 1))
	world.add_child(who)
	who.global_position = player.global_position - player.global_transform.basis.z * 2.0
	who.state["trades"] = 3
	await _frames(5)
	hud.desk.open_shop(who)
	await _frames(6)
	await _shot("st_06_invite")
	hud.desk.close_machine()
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


## 전투 동료: 함께 선 모습, 명령 메뉴, 말 거는 창, 짐, 부르는 창.
func _crew_pictures(o: Vector3) -> void:
	get_viewport().disable_3d = true
	var mate := sys.people[jobs.find("escort")]
	player.global_position = o + Vector3(9, 0, 14)
	player.global_position.y = cm.gen.height(player.global_position.x, player.global_position.z) + 0.2
	player.rotation.y = 0.0
	mate.pos = player.global_position + Vector3(1.0, 0, -3.2)
	SettlerCrew.give_order(sys, mate, player, "follow")
	SettlerCrew.give_order(sys, mate, player, "stay")
	await _wait(120)
	mate.body.rotation.y = PI * 0.8
	await _shot("cr_01_mate")
	hud.crew.open_menu()
	await _frames(20)
	await _shot("cr_02_menu")
	hud.crew.menu.close()
	hud.desk.open_settler(mate.body)
	await _frames(6)
	await _shot("cr_03_panel")
	hud.desk._close_settler()
	EventBus.pack_opened.emit(mate.body)
	await _frames(6)
	await _shot("cr_04_pack")
	hud.desk.close_machine()
	var who := Survivor.new()
	who.setup("cap_town", 77, Vector2(0, 1))
	world.add_child(who)
	who.global_position = player.global_position + Vector3(-1.0, 0, -2.0)
	who.state["trades"] = 3
	await _frames(5)
	hud.desk.open_shop(who)
	await _frames(6)
	await _shot("cr_05_invite")


func _wait(n: int) -> void:
	for i in n:
		await get_tree().physics_frame
