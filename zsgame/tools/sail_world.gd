## 실제 섬에서 배를 몰아 보는 점검(개발용, 게임에 포함 안 됨).
## godot --headless --fixed-fps 60 --path . res://tools/sail_world.tscn -- [--seed=N] [--kind=boat_motor|raft] [--mode=coast|bridge|islet|rig|bigrig|ship|save|edge|shot] [--sec=45] [--fast]
## coast = 해안을 따라 돌기, bridge = 강을 따라 다리 밑 지나기, islet = 포구에서 작은 섬까지 가서 내려 걸어 들어가기(--mate면 전투 동료와 함께), rig = 시추대에 대고 갑판까지 걸어 오르기,
## bigrig = 대형 시추대에 대고 헬기장까지 걸어 오른 뒤 상자를 열고 버티기(--guards),
## ship = 달리는 화물선을 뒤쫓아 대고 화물창·조타실까지 걸어 오르기, 물에서 옆 사다리로 오르기(--guards면 경비와 40초),
## shot = --out=폴더에 배와 낚시의 1인칭 모습을 찍음(그래픽 필요)
## save = 달리다 저장·불러오기와 세워 두고 멀리 갔다 오기, edge = 지도 끝까지 곧장
extends Node

const FrameCost := preload("res://tools/frame_cost.gd")

var world: Node
var player: Player
var cm: ChunkManager
var boat: Boat
var opt := {"kind": "boat_motor", "sec": "45", "mode": "coast"}
var seen := {"slow": 0, "worst": 0.0, "wait": 0, "went": 0.0, "top": 0.0, "tilt": 1.0, "dry": 0, "crash": 0, "low": 0}
var _last := Vector3.ZERO
var _tick := 0
var cost := FrameCost.new()


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=")
		opt[kv[0]] = kv[1] if kv.size() > 1 else "1"
	if opt.has("seed"):
		SaveSystem.pending_new_game = true
		SaveSystem.pending_seed = int(opt["seed"])
	DevMode.forced = false
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(11.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	(world.get_node("Animals") as AnimalSystem).enabled = false
	get_viewport().disable_3d = true
	match opt["mode"]:
		"coast":
			await _coast(float(opt["sec"]))
		"bridge":
			await _bridges()
		"islet":
			await _islet()
		"rig":
			await _rig()
		"bigrig":
			await _big_rig()
		"ship":
			await _cargo_ship()
		"save":
			await _save()
		"edge":
			await _edge()
		"shot":
			await _shots()
	Sfx.quit_game(0)


func _settle_chunks(at: Vector3) -> void:
	cm.load_around_now(at, 1)
	for i in 900:
		player.global_position = at
		player.velocity = Vector3.ZERO
		await get_tree().physics_frame
		if i > 20 and cm._pending.is_empty() and cm._collision_queue.is_empty():
			break


## 이 물 위에 배를 띄우고 탄다. dir = 뱃머리 방향(XZ).
func _start(at: Vector2, dir: Vector2) -> void:
	player.seat.get_off()
	var level := cm.gen.water_level(at.x, at.y)
	await _settle_chunks(Vector3(at.x, level + 0.5, at.y))
	if boat != null:
		boat.free()
	boat = VehicleSystem.find(get_tree()).add_vehicle(opt["kind"], Transform3D(Basis(Vector3.UP, atan2(dir.x, dir.y)), Vector3(at.x, level - 0.1, at.y))) as Boat
	boat.parts = (boat.def["parts"] as Dictionary).duplicate()
	boat.fuel = float(boat.def["tank"])
	if not boat.board(player):
		print("  못 탐")
	_last = boat.global_position
	_tick = 0
	cost.start()


func _frame() -> void:
	var now := Time.get_ticks_usec()
	var used := now - _tick
	if not opt.has("fast") and used < 16667:
		OS.delay_usec(16667 - used)
	if _tick > 0:
		cost.add(used)
		seen["slow"] += int(used > 16667)
		seen["worst"] = maxf(seen["worst"], used / 1000.0)
	_tick = Time.get_ticks_usec()
	await get_tree().physics_frame
	player.stats.health = 100.0
	if boat == null:
		return
	var p := boat.global_position
	seen["went"] += Vector2(p.x - _last.x, p.z - _last.z).length()
	_last = p
	seen["top"] = maxf(seen["top"], boat.drive.v)
	seen["tilt"] = minf(seen["tilt"], boat.global_transform.basis.y.y)
	seen["dry"] += int(boat.drive.grounded == 0)
	seen["low"] += int(p.y < cm.gen.height(p.x, p.z) - 0.5)
	seen["wait"] = boat.waiting_for_land
	seen["crash"] = boat.crashes


func _report(title: String) -> void:
	cost.report(title)
	print("sail %s %s seed=%d %.0fm 최고 %.1fm/s 땅 기다림 %d 느린 프레임 %d(최대 %.0fms) 부딪힘 %d 물 밖 %d 땅밑 %d 가장 기움 %.2f 선체 %d%% 연료 %.1f" % [title, boat.kind, cm.gen.seed_value, seen["went"], seen["top"], seen["wait"], seen["slow"], seen["worst"], seen["crash"], seen["dry"], seen["low"], seen["tilt"], boat.hp_percent(), boat.fuel])


## 목표로 뱃머리를 돌리며 간다. 앞이 얕으면 깊은 쪽으로 비킨다.
func _toward(goal: Vector2, avoid := true, top := 99.0) -> void:
	var p := Vector2(boat.global_position.x, boat.global_position.z)
	var f := boat.global_transform.basis.z
	var want := goal - p
	if avoid:
		for a: float in [0.0, 0.35, -0.35, 0.7, -0.7, 1.1, -1.1, 1.6, -1.6, 2.2, -2.2]:
			var d := want.normalized().rotated(a)
			var ok := true
			for r: float in [8.0, 16.0, 26.0, 38.0]:
				if r > want.length() + 4.0:
					break
				var q := p + d * r
				if cm.gen.water_depth(q.x, q.y) < 0.9:
					ok = false
					break
			if ok:
				want = d
				break
	var err := wrapf(atan2(want.x, want.y) - atan2(f.x, f.z), -PI, PI)
	player.move_input = Vector2(clampf(-err * 2.2, -1.0, 1.0), 1.0 if boat.drive.v < top and absf(err) < 1.4 else 0.0)


func _sail_to(goal: Vector2, near: float, sec: float, avoid := true, top := 99.0) -> bool:
	for i in int(sec * 60.0):
		var p := Vector2(boat.global_position.x, boat.global_position.z)
		if p.distance_to(goal) < near:
			return true
		if boat.driver == null:
			print("  내려짐 ", p.round())
			return false
		_toward(goal, avoid, top)
		await _frame()
	print("  다 못 감: 남은 거리 %.0fm %s" % [Vector2(boat.global_position.x, boat.global_position.z).distance_to(goal), boat.global_position.round()])
	return false


func _place(kind: String, n := 0) -> Dictionary:
	return cm.gen.atlas.places().filter(func(f: Dictionary) -> bool: return f["kind"] == kind)[n]


## 포구의 선착장 끝에서 출발한다.
func _from_harbor(n := 0) -> void:
	var f := _place("harbor", n)
	await _start(FacilityGen.to_world(f, Vector2(6.4, 19.0)), (FacilityGen.to_world(f, Vector2(0, 30)) - FacilityGen.to_world(f, Vector2.ZERO)).normalized())


## 해안에서 60m쯤 떨어져 시계 방향으로 돈다.
func _coast(sec: float) -> void:
	await _from_harbor(int(opt.get("n", "0")))
	var g := cm.gen
	for i in int(sec * 60.0):
		var p := Vector2(boat.global_position.x, boat.global_position.z)
		var e := 24.0
		var grad := Vector2(g.island.inland(p.x + e, p.y) - g.island.inland(p.x - e, p.y), g.island.inland(p.x, p.y + e) - g.island.inland(p.x, p.y - e)).normalized()
		var off := -g.island.inland(p.x, p.y)
		_toward(p + (grad.orthogonal() + grad * clampf((off - 60.0) / 60.0, -1.0, 1.0)) * 60.0)
		await _frame()
	_report("coast " + ("OK" if seen["low"] == 0 and seen["went"] > sec * float(boat.def["speed"]) * 0.6 else "FAIL"))


func _bridges() -> void:
	var g := cm.gen
	var n := 0
	var good := 0
	for i in g.island.roads.lines.size():
		var l: PathLine = g.island.roads.lines[i]
		var a := -1.0
		for k in l.ground.size():
			var over: bool = l.ground[k] < 0.05
			if over and a < 0.0:
				a = k * PathLine.STEP
			elif a >= 0.0 and not over:
				var b := k * PathLine.STEP
				if b - a >= 8.0 and n < int(opt.get("max", "9")):
					n += 1
					var ok := await _under(l, (a + b) * 0.5)
					good += int(ok)
				a = -1.0
	print("bridges 밑으로 %d/%d" % [good, n])
	_report("bridge")


## 다리 가운데에서 가장 가까운 강줄기를 따라 30m 앞에서 30m 뒤까지.
func _under(road: PathLine, t: float) -> bool:
	var g := cm.gen
	var mid := road.point(t)
	var best: PathLine = null
	var at := 0.0
	var best_d := 60.0
	for r: PathLine in g.island.rivers.lines:
		var s := 0.0
		while s < r.length():
			var d := r.point(s).distance_to(mid)
			if d < best_d:
				best_d = d
				best = r
				at = s
			s += 2.0
	var clear := road.height_at(t) - g.water_level(mid.x, mid.y)
	if best == null:
		print("  길 %s: 강이 아님(바다 위), 상판 %.1fm" % [mid.round(), clear])
		return false
	var from := best.point(at - 30.0)
	var deep := INF
	for s in range(-30, 31, 3):
		var q := best.point(at + s)
		deep = minf(deep, g.water_depth(q.x, q.y))
	await _start(from, best.tangent(at - 30.0))
	var ok := false
	for i in 60 * (22 if opt["kind"] == "boat_motor" else 45):
		var p := Vector2(boat.global_position.x, boat.global_position.z)
		var s := at - 34.0
		var near := INF
		var now := s
		while s < at + 40.0:
			if best.point(s).distance_to(p) < near:
				near = best.point(s).distance_to(p)
				now = s
			s += 1.0
		if now > at + 25.0:
			ok = true
			break
		_toward(best.point(now + 9.0), false, 5.0)
		await _frame()
	print("  다리 %s 상판에서 수면 %.1fm, 가장 얕은 물 %.1fm: %s (탄 채=%s)" % [mid.round(), clear, deep, "지남" if ok else "못 지남 %s v=%.1f 물에 닿은 점 %d" % [boat.global_position, boat.drive.v, boat.drive.grounded], boat.driver != null])
	return ok


func _nearest(kind: String) -> Dictionary:
	var h := _place("harbor", int(opt.get("n", "0")))["center"] as Vector2
	var best := {}
	for f: Dictionary in cm.gen.atlas.places():
		if f["kind"] == kind and (best.is_empty() or h.distance_to(f["center"]) < h.distance_to(best["center"])):
			best = f
	return best


## 걸어서 간다(계단·비탈 포함). 닿았으면 true.
func _walk(goal: Vector3, sec: float) -> bool:
	for i in int(sec * 60.0):
		var to := goal - player.global_position
		if Vector2(to.x, to.z).length() < 0.6:
			player.move_input = Vector2.ZERO
			return absf(to.y) < 1.2
		player.rotation.y = atan2(-to.x, -to.z)
		player.move_input = Vector2(0, 1)
		await _frame()
	player.move_input = Vector2.ZERO
	print("  걷다 막힘 %s → %s" % [player.global_position, goal])
	return false


func _islet() -> void:
	var f := _nearest(opt.get("to", "castaway"))
	await _from_harbor(int(opt.get("n", "0")))
	if opt.has("mate"):
		await _bring_mate()
	var c: Vector2 = f["center"]
	print("  %s까지 %.0fm" % [f["name"], Vector2(boat.global_position.x, boat.global_position.z).distance_to(c)])
	# 섬이 가까워지면 그대로 물가로 올라탄다
	var ok := await _sail_to(c, 95.0, 180.0)
	for i in 60 * 15:
		if boat.drive.v < 0.4 and i > 200:
			break
		_toward(c, false, 4.0)
		await _frame()
	player.seat.get_off()
	var land := player.global_position
	print("  내린 곳 %s 물 깊이 %.2f 배 %s 물에 닿은 점 %d" % [land.round(), cm.gen.water_depth(land.x, land.z), boat.global_position.round(), boat.drive.grounded])
	ok = await _walk(Vector3(c.x, cm.gen.height(c.x, c.y), c.y) + (f["xform"] as Transform3D).basis * Vector3(0, 0, f["lhalf"].y), 60.0) and ok
	var known: bool = PlaceSystem.find(get_tree()).known.get(f["id"], 0) == PlaceSystem.FOUND
	await _tell_mate("섬 안")
	# 돌아와 다시 띄우고 떠난다
	player.global_position = boat.global_transform * Vector3(1.7, 0.6, 0)
	for i in 30 if not opt.has("mate") else 600:  # 섬 안에서 따라 나올 시간
		await _frame()
	if boat.is_stranded():
		print("  물에 띄우기 ", GameCommands.rides.request_recover_vehicle(player, boat))
		for i in 90:
			await _frame()
		player.global_position = boat.global_transform * Vector3(1.7, 0.6, 0)
	var again := boat.board(player)
	await _tell_mate("다시 탐", 12.0)
	var here := Vector2(boat.global_position.x, boat.global_position.z)
	ok = await _sail_to(here + (here - c).normalized() * 120.0, 30.0, 50.0) and again and ok
	_report("islet %s 발견=%s" % ["OK" if ok and known else "FAIL", known])


## 선착장에 선 전투 동료가 함께 타고 가는지 본다(--mate).
func _bring_mate() -> void:
	var people := SettlerSystem.find(get_tree())
	var m := Settler.new()
	m.key = "mate"
	m.character = "lis"
	m.role = "mechanic"
	m.job = "escort"
	m.health = SettlerDB.num("health", "max")
	m.fed = 400.0
	var shore := boat._landing(player) + Vector3.UP * 0.1
	people._give_bed(m, people.buildings().place("bed", Transform3D(Basis(), shore), 1.0, "", 0, true))
	m.pos = shore
	people.people.append(m)
	print("  동료가 따라나섬 %s 배에서 %.1fm" % [SettlerCrew.give_order(people, m, player, "follow"), shore.distance_to(boat.global_position)])
	await _tell_mate("떠나기 전", 15.0)


## 동료가 배에 탈 때까지(길어도 sec초) 기다리고 어디 있는지 적는다.
func _tell_mate(when: String, sec := 3.0) -> void:
	if not opt.has("mate"):
		return
	var m := SettlerSystem.find(get_tree()).people[0]
	var t := 0
	while t < sec * 60.0 and (m.body == null or m.body.escort.riding == null):
		player.move_input = Vector2.ZERO
		await _frame()
		t += 1
	print("  동료(%s, %.1f초): 배에 탐 %s, 나와 %.1fm, 물 깊이 %.1f, %s" % [when, t / 60.0, m.body != null and m.body.escort.riding == boat, m.pos.distance_to(player.global_position), cm.gen.water_depth(m.pos.x, m.pos.z), SettlerSystem.find(get_tree()).status_text(m)])


func _rig() -> void:
	var f := _nearest("sea_rig")
	var from := FacilityGen.to_world(f, Vector2(-90.0, 90.0))
	await _start(from, ((f["center"] as Vector2) - from).normalized())
	var xf: Transform3D = f["xform"]
	print("  시추대까지 %.0fm" % Vector2(boat.global_position.x, boat.global_position.z).distance_to(f["center"]))
	var ok := await _sail_to(FacilityGen.to_world(f, Vector2(-32.0, 14.2)), 6.0, 240.0)
	ok = await _sail_to(FacilityGen.to_world(f, Vector2(-8.0, 13.6)), 2.6, 40.0, false, 2.0) and ok
	player.move_input = Vector2.ZERO
	for i in 80:
		player.jump_requested = true
		await _frame()
	player.seat.get_off()
	var local := xf.affine_inverse() * player.global_position
	print("  내린 곳(시추대 기준) %s" % local)
	for sc in get_tree().get_nodes_in_group(Creature.GROUP):
		(sc as Creature).set_physics_process(opt.has("guards"))
	for q: Vector3 in [Vector3(-4.6, 13.9, 9.3), Vector3(5.0, 18.2, 9.25), Vector3(7.6, 19.0, 9.0), Vector3(7.6, 19.0, 6.6), Vector3(5.8, 19, -0.4), Vector3(-7.9, 19, -0.4), Vector3(-7.9, 19, -4.0)]:
		ok = await _walk(xf * q, 14.0) and ok
	print("  관제실 안(시추대 기준) %s" % (xf.affine_inverse() * player.global_position))
	if opt.has("guards"):
		await _watch_guards(xf)
		return
	# 바다에 빠졌다가 사다리로 다시 오르기
	player.global_position = xf * Vector3(-8.4, 11.9, 12.6)
	player.rotation.y = xf.basis.get_euler().y
	for i in 60 * 12:
		player.move_input = Vector2(0, 1)
		await _frame()
		if player.global_position.y > (xf * Vector3(0, 13.7, 0)).y and (xf.affine_inverse() * player.global_position).z < 11.4:
			break
	player.move_input = Vector2.ZERO
	var up := (xf.affine_inverse() * player.global_position)
	print("  물에서 사다리로 %s" % up)
	_report("rig " + ("OK" if ok and up.y > 13.6 else "FAIL"))


## 갑판 위 경비가 돌아다니고 쏘는지 25초 본다.
func _watch_guards(xf: Transform3D) -> void:
	player.global_position = xf * Vector3(-4.0, 19.1, 1.4)
	var hits := [0]
	EventBus.player_damaged.connect(func(_a: Variant = null, _b: Variant = null, _c: Variant = null) -> void: hits[0] += 1)
	var from := {}
	var far := {}
	for i in 60 * 25:
		await _frame()
		for n in get_tree().get_nodes_in_group(Creature.GROUP):
			var c := n as Creature
			if not c.is_active() or c.is_dead():
				continue
			if not from.has(c):
				from[c] = c.global_position
				far[c] = 0.0
			far[c] = maxf(far[c], c.global_position.distance_to(from[c]))
	for c: Creature in from:
		if is_instance_valid(c):
			print("  경비 %s 움직인 거리 %.1fm 높이 %.1f" % [(xf.affine_inverse() * c.global_position).round(), far[c], (xf.affine_inverse() * c.global_position).y])
	print("  맞은 횟수 ", hits[0])


func _big_rig() -> void:
	ScientistSystem.find(get_tree()).enabled = false
	var f := _nearest(SeaSystem.RIG)
	var from := FacilityGen.to_world(f, Vector2(-60.0, 90.0))
	await _start(from, ((f["center"] as Vector2) - from).normalized())
	var xf: Transform3D = f["xform"]
	var ok := await _sail_to(FacilityGen.to_world(f, Vector2(-34.0, 23.0)), 6.0, 60.0)
	ok = await _sail_to(FacilityGen.to_world(f, Vector2(-9.0, 21.4)), 2.6, 40.0, false, 2.0) and ok
	player.move_input = Vector2.ZERO
	for i in 60:
		player.jump_requested = true
		await _frame()
	player.seat.get_off()
	print("  내린 곳(시추대 기준) %s" % (xf.affine_inverse() * player.global_position))
	for q: Vector3 in [Vector3(-8.0, 13.9, 16.2), Vector3(-5.6, 13.9, 14.2), Vector3(1.6, 18.4, 14.1), Vector3(4.2, 18.4, 10.0), Vector3(4.2, 18.4, -10.0), Vector3(5.3, 18.4, -11.0), Vector3(5.3, 18.4, -14.2), Vector3(-3.2, 23.2, -14.1), Vector3(-3.2, 23.2, -11.0), Vector3(1.4, 23.2, -9.0), Vector3(5.6, 23.2, -0.4), Vector3(13.6, 27.2, -0.2), Vector3(13.6, 27.2, -3.6), Vector3(13.6, 27.2, -5.6)]:
		if not await _walk(xf * q, 14.0):
			ok = false
			print("  못 감 ", q)
			break
	if opt.has("guards"):
		await _rig_fight(f, xf)
	_report("bigrig " + ("OK" if ok else "FAIL"))


## 상자를 열기 시작하고 50초: 경비와 지원 병력이 헬기장으로 올라오는지.
func _rig_fight(f: Dictionary, xf: Transform3D) -> void:
	var sc := ScientistSystem.find(get_tree())
	sc.enabled = true
	var hits := [0]
	EventBus.player_damaged.connect(func(_a: Variant = null) -> void: hits[0] += 1)
	var h: CrateHold = SeaSystem.find(get_tree()).rigs[f["id"]]
	print("  상자 풀기 ", GameCommands.sites.request_unlock_crate(player, h.crate))
	var last := {}
	var top := {}
	for i in 60 * 70:
		await _frame()
		for s in sc.active():
			var q := xf.affine_inverse() * s.global_position
			last[s.post["key"]] = q.round()
			top[s.post["key"]] = maxf(top.get(s.post["key"], 0.0), q.y)
	for k: String in last:
		print("  %s %s 가장 높이 %.1f" % [k, last[k], top[k]])
	print("  맞은 횟수 %d" % hits[0])


## 배 기준 자리로 걷는다(배가 달리는 동안에도).
func _walk_deck(ship: CargoShip, goal: Vector3, sec: float) -> bool:
	for i in int(sec * 60.0):
		var to := ship.to_global(goal) - player.global_position
		if Vector2(to.x, to.z).length() < 0.5:
			player.move_input = Vector2.ZERO
			return absf(to.y) < 1.2
		player.rotation.y = atan2(-to.x, -to.z)
		player.move_input = Vector2(0, 1)
		await _frame()
	player.move_input = Vector2.ZERO
	print("  걷다 막힘 %s → %s" % [ship.to_local(player.global_position), goal])
	return false


func _cargo_ship() -> void:
	var sea := SeaSystem.find(get_tree())
	ScientistSystem.find(get_tree()).enabled = opt.has("guards")
	sea._seek(cm.gen, player.global_position)
	sea._wait_route()
	sea.launch(sea._found[0])
	sea.voyage["t"] = sea.route.leg_sec(sea.route.stops[0]) + (sea.route.stop_sec + 30.0 if opt.has("moving") else -20.0)
	var xf := sea.ship_pose(cm.gen)
	var from := xf * Vector3(-14.0, 0, -110.0)
	await _start(Vector2(from.x, from.z), Vector2(xf.basis.z.x, xf.basis.z.z))
	var ship := sea.ship
	var ok := false
	for i in 60 * 70:
		var q := ship.to_local(boat.global_position)
		if q.z > -44.6 and absf(q.x) < 5.0:
			ok = true
			break
		# 먼저 배 뒤로 줄을 맞추고, 그대로 따라붙는다
		var goal := ship.to_global(Vector3(0.0, 0, -40.0 if absf(q.x) < 4.0 else minf(-72.0, q.z + 14.0)))
		_toward(Vector2(goal.x, goal.z), false, ship.speed.length() + (2.2 if q.z > -58.0 else (6.0 if q.z < -76.0 else 3.0)))
		if opt.has("log") and i % 60 == 0:
			print("  %d초 %s 빠르기 %.1f/%.1f" % [i / 60, q.round(), boat.drive.v, boat.linear_velocity.length()])
		await _frame()
	player.move_input = Vector2.ZERO
	print("  배 뒤에 댐=%s 배 빠르기 %.1f 자리 %s" % [ok, ship.speed.length(), ship.to_local(boat.global_position)])
	player.seat.get_off()
	print("  내린 곳(배 기준) %s 탔음=%s" % [ship.to_local(player.global_position), ship.has_aboard(player)])
	if not ship.has_aboard(player):  # 사다리로
		player.rotation.y = ship.rotation.y + PI
		player.global_position = ship.to_global(Vector3(3.2, -1.2, -41.15))
		for i in 60 * 8:
			player.move_input = Vector2(0, 1)
			await _frame()
			if ship.to_local(player.global_position).z > -39.6:
				break
		player.move_input = Vector2.ZERO
		print("  뒤 사다리로 %s" % ship.to_local(player.global_position))
	var legs := {"발판": Vector3(-3.6, 0.45, -37.05), "갑판": Vector3(3.6, 4.4, -37.05), "뒤 갑판": Vector3(3.8, 4.4, -34.6), "옆 통로": Vector3(6.0, 4.4, -33.0), "앞": Vector3(6.0, 4.4, -21.0), "선실 앞": Vector3(1.0, 4.4, -18.4), "컨테이너 뒤": Vector3(1.6, 4.4, -17.0), "컨테이너 사이": Vector3(1.4, 4.4, -10.0), "우현 틈": Vector3(4.6, 4.4, -9.4), "화물창 계단 위": Vector3(4.0, 4.4, -5.3)}
	if not opt.has("guards"):
		for n: String in legs:
			if not await _walk_deck(ship, legs[n], 16.0):
				ok = false
				print("  못 감: ", n)
				break
	print("  %s 배 빠르기 %.1f" % [ship.to_local(player.global_position), ship.speed.length()])
	for e: float in [1.0, -1.0]:  # 물에 빠졌다가 옆 사다리로
		player.global_position = ship.to_global(Vector3(e * 7.65, -1.3, ShipShapes.LADDER_Z))
		player.velocity = Vector3.ZERO
		for i in 60 * 12:
			player.rotation.y = ship.rotation.y + e * PI * 0.5
			player.move_input = Vector2(0, 1)
			await _frame()
			if absf(ship.to_local(player.global_position).x) < 6.3:
				break
		player.move_input = Vector2.ZERO
		var up := ship.to_local(player.global_position)
		ok = ok and up.y > 4.2 and absf(up.x) < 6.4
		print("  옆 사다리로 %s 배 빠르기 %.1f" % [up, ship.speed.length()])
	if opt.has("guards"):
		await _ship_fight(ship)
	_report("ship " + ("OK" if ok else "FAIL"))


## 갑판에 서서 40초: 경비가 배 위에서 돌아다니고 쏘고 숨는지.
func _ship_fight(ship: CargoShip) -> void:
	player.global_position = ship.to_global(Vector3(0.0, ShipShapes.DECK + 0.05, 27.0))
	var hits := [0]
	EventBus.player_damaged.connect(func(_a: Variant = null) -> void: hits[0] += 1)
	var from := {}
	var far := {}
	var spots := 0
	var off := 0
	for i in 60 * 40:
		await _frame()
		if i == 60 * 8:
			SeaSystem.find(get_tree()).hold.start_unlock()
		for s in ScientistSystem.find(get_tree()).active():
			var q := ship.to_local(s.global_position)
			from.get_or_add(s, q)
			far[s] = maxf(far.get(s, 0.0), q.distance_to(from[s]))
			spots += int(not s.spot.is_empty())
			off += int(not ship.holds(s.global_position))
	for s: Scientist in from:
		print("  %s %s → %s 움직임 %.1fm" % [s.post["key"], (from[s] as Vector3).round(), ship.to_local(s.global_position).round(), far[s]])
	print("  맞은 횟수 %d, 엄폐 자리를 잡은 프레임 %d, 배 밖 %d, 배 빠르기 %.1f" % [hits[0], spots, off, ship.speed.length()])


func _save() -> void:
	await _from_harbor()
	var out := Vector2(boat.global_position.x, boat.global_position.z)
	var goal := out + (out - cm.gen.island.center).normalized() * 260.0
	await _sail_to(goal, 10.0, 12.0)
	boat.trunk().inputs = {"wood": 77}
	var at := boat.global_position
	var fuel := boat.fuel
	print("save ", SaveSystem.save_game("sail_check"))
	await _sail_to(goal, 10.0, 10.0)
	print("  저장 뒤 더 감 %.0fm" % boat.global_position.distance_to(at))
	print("load ", SaveSystem.load_game("sail_check"))
	for i in 30:
		await get_tree().physics_frame
	boat = player.seat.driving as Boat
	if boat == null:
		print("sail save FAIL: 다시 타지 못함")
		return
	print("  불러온 자리 차이 %.2fm, 연료 차이 %.3f, 짐 %d" % [boat.global_position.distance_to(at), boat.fuel - fuel, boat.cargo_count()])
	await _sail_to(goal, 10.0, 6.0)
	player.move_input = Vector2.ZERO
	player.seat.get_off()
	for i in 240:
		await _frame()
	var parked := boat.global_transform
	print("  세움: 굳음=%s" % boat.freeze)
	await _settle_chunks(Vector3(0, cm.gen.height(0, 0) + 0.3, 0))
	SaveSystem.save_game("sail_check")
	SaveSystem.load_game("sail_check")
	await _settle_chunks(parked.origin + Vector3(3, 1, 0))
	boat = VehicleSystem.find(get_tree()).all()[0]
	var moved := boat.global_position.distance_to(parked.origin)
	player.global_position = boat.global_transform * Vector3(1.7, 0.3, 0)
	var again := boat.board(player)
	for i in 120:
		await _frame()
	print("sail save %s: 세워 둔 배 움직임 %.3fm, 다시 탐=%s 잠긴 깊이 %.2f" % ["OK" if moved < 0.05 and again and boat.drive.grounded == 4 else "FAIL", moved, again, boat.wet_depth()])
	SaveSystem.delete_save("sail_check")


func _edge() -> void:
	await _from_harbor()
	var p := Vector2(boat.global_position.x, boat.global_position.z)
	var dir := (p - cm.gen.island.center).normalized()
	await _sail_to(p + dir * 9000.0, 10.0, float(opt["sec"]))
	var m := cm.gen.island
	var inside := Rect2(m.origin, Vector2.ONE * m.n * m.cell).has_point(Vector2(boat.global_position.x, boat.global_position.z))
	_report("edge %s 자리 %s" % ["OK" if inside else "FAIL", boat.global_position.round()])


func _shoot(title: String) -> void:
	get_viewport().disable_3d = false
	for i in 4:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_jpg("%s/sail_%s.jpg" % [opt.get("out", "/tmp/cap"), title], 0.9)
	get_viewport().disable_3d = true


## 모터보트를 몰 때, 뗏목에서 노 저을 때, 선착장에서 낚을 때.
func _shots() -> void:
	opt["fast"] = "1"
	for kind: String in ["boat_motor", "raft"]:
		opt["kind"] = kind
		await _from_harbor()
		player.head.rotation.x = -0.22
		for i in 200:
			player.move_input = Vector2(0.15, 1)
			await _frame()
		await _shoot(kind)
	var f := _place("harbor")
	player.seat.get_off()
	var at := FacilityGen.to_world(f, Vector2(3.2, 13.6))
	boat.global_position += (f["xform"] as Transform3D).basis * Vector3(-3.0, 0, 0)
	await _settle_chunks(Vector3(at.x, cm.gen.island.sea + 1.6, at.y))
	print("  처음 %s 끝 %s" % [player.global_position, (f["xform"] as Transform3D).affine_inverse() * player.global_position])
	player.rotation.y = (f["xform"] as Transform3D).basis.get_euler().y + PI - 0.2
	player.move_input = Vector2.ZERO
	player.head.rotation.x = -0.12
	player.inventory.add_item("fishing_rod", 1)
	player.inventory.add_item("raw_meat", 3)
	player.set_equipped("fishing_rod")
	player.fishing.next_bait(player.inventory)
	for i in 60:
		await _frame()
	print("  선착장 위 %.2f" % (player.global_position.y - cm.gen.island.sea))
	player.try_attack()
	for i in 90:
		await _frame()
	await _shoot("wait")
	player.fishing.hooked = {"item": "mackerel", "n": 1, "power": 0.5}
	player.fishing.state = Fishing.BITE
	player.fishing.click(player)
	player.attack_held = true
	for i in 70:
		await _frame()
	await _shoot("reel")
