## 실제 섬에서 헬기를 몰아 보는 점검(개발용, 게임에 포함 안 됨).
## godot --headless --fixed-fps 60 --path . res://tools/fly_world.tscn -- [--seed=N] [--kind=heli_light|heli_cargo] [--mode=tour|low|port|rig|ship|save|edge|shot] [--sec=45] [--fast] [--log]
## tour = 높이(--alt=60) 날아 섬을 가로지르기, low = 나무 위로 낮게, port = 헬기장의 버려진 헬기를 고쳐 떠서 돌아와 앉기, rig = 대형 시추대 헬기장에 앉기,
## ship = 달리는 화물선 위에 앉아 함께 가다 다시 뜨기, save = 나는 중에 저장·불러오기, edge = 지도 끝으로 곧장, shot = --out=폴더에 1인칭과 바깥 모습을 찍음(그래픽 필요)
extends Node

const FrameCost := preload("res://tools/frame_cost.gd")

var world: Node
var player: Player
var cm: ChunkManager
var heli: Heli
var opt := {"kind": "heli_light", "sec": "45", "mode": "tour", "alt": "60"}
var seen := {"slow": 0, "worst": 0.0, "went": 0.0, "top": 0.0, "bare": 0, "low": 0, "high": 0.0, "wait": 0}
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
	if not opt.has("foes"):
		world.get_node("ZombieSpawner").enabled = false
		(world.get_node("Animals") as AnimalSystem).enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	get_viewport().disable_3d = true
	match opt["mode"]:
		"tour", "low":
			await _tour(float(opt["sec"]), 14.0 if opt["mode"] == "low" else float(opt["alt"]))
		"port":
			await _port()
		"rig":
			await _rig()
		"ship":
			await _ship()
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


## at에 다 고친 헬기를 두고 탄 채 날개가 다 돌게 한다. up = 땅에서의 높이(0이면 땅에).
func _start(at: Vector2, up := 0.0, dir := Vector2(0, 1)) -> void:
	player.seat.get_off()
	var y := maxf(cm.gen.height(at.x, at.y), cm.gen.water_level(at.x, at.y))
	await _settle_chunks(Vector3(at.x, y + 0.3, at.y))
	heli = VehicleSystem.find(get_tree()).add_vehicle(opt["kind"], Transform3D(Basis(Vector3.UP, atan2(dir.x, dir.y)), Vector3(at.x, y + 0.1 + up, at.y))) as Heli
	heli.parts = (heli.def["parts"] as Dictionary).duplicate()
	heli.fuel = float(heli.def["tank"])
	heli.hp = heli.max_hp()
	player.global_position = heli.global_transform * Vector3(1.8, 0.1, 0.6)
	if not heli.board(player):
		print("  못 탐")
	if up > 0.0:
		heli.air().rotor = 1.0
	_last = heli.global_position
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
	if not is_instance_valid(heli):
		return
	var p := heli.global_position
	seen["went"] += Vector2(p.x - _last.x, p.z - _last.z).length()
	_last = p
	seen["top"] = maxf(seen["top"], heli.air().v)
	seen["high"] = maxf(seen["high"], heli.air().height)
	seen["bare"] += int(not cm.is_ready_around(p))
	seen["low"] += int(p.y < cm.gen.height(p.x, p.z) - 0.5)
	seen["wait"] = heli.waiting_for_land


func _report(title: String) -> void:
	cost.report(title)
	print("fly %s %s seed=%d %.0fm 최고 %.1fm/s 가장 높이 %.0fm 발밑 땅 없음 %d 땅 기다림 %d 느린 프레임 %d(최대 %.0fms) 날개 닿음 %d 부딪힘 %d 땅밑 %d 차체 %d%% 연료 %.1f" % [title, heli.kind, cm.gen.seed_value, seen["went"], seen["top"], seen["high"],
		seen["bare"], seen["wait"], seen["slow"], seen["worst"], heli.struck, heli.crashes, seen["low"], heli.hp_percent(), heli.fuel])


## 이 앞의 가장 높은 땅.
func _peak(p: Vector2, dir: Vector2) -> float:
	var top := -INF
	for r: float in [0.0, 20.0, 45.0, 75.0]:
		var q := p + dir * r
		top = maxf(top, maxf(cm.gen.height(q.x, q.y), cm.gen.water_level(q.x, q.y)))
	return top


## goal 쪽으로 가는 빠르기 want(m/s, 월드)와 높이 y를 맞춘다. 사람이 쓰는 입력(기울기·상승 키)만 쓴다.
func _steer(want: Vector2, y: float) -> void:
	var v := heli.linear_velocity
	var f := heli.global_transform.basis.z
	var ahead := Vector2(f.x, f.z).normalized()
	var right := Vector2(-ahead.y, ahead.x)
	var off := (want - Vector2(v.x, v.z)) * 0.055
	heli.air().lean = Vector2.ZERO
	heli.air().tip(Vector2(off.dot(right), off.dot(ahead)))
	var turn := ahead.angle_to(want) if want.length() > 5.0 else 0.0
	player.move_input = Vector2(clampf(turn * 1.6, -1.0, 1.0), clampf((y - heli.global_position.y) * 0.35 - v.y * 0.05, -1.0, 1.0))


## goal까지 날아간다. 닿으면 true.
func _go(goal: Vector2, over: float, sec: float, near := 12.0) -> bool:
	for i in int(sec * 60.0):
		var p := Vector2(heli.global_position.x, heli.global_position.z)
		var to := goal - p
		if to.length() < near:
			return true
		var fast := minf(float(heli.def["speed"]) * (1.6 if to.length() > 160.0 else 1.0), maxf(to.length() * 0.28, 2.0))
		_steer(to.normalized() * fast, _peak(p, to.normalized()) + over)
		if opt.has("log") and i % 120 == 0:
			print("  %d초 %s 남은 %.0fm 빠르기 %.1f 높이 %.0f 회전 %.2f" % [i / 60, p.round(), to.length(), heli.air().v, heli.air().height, heli.air().rotor])
		await _frame()
	return false


## at(월드, 닿을 면) 위로 와서 내려앉는다. moving = 그 자리를 돌려주는 함수(움직이는 배).
func _land(spot: Callable, speed: Callable, sec := 40.0) -> bool:
	for i in int(sec * 60.0):
		var at: Vector3 = spot.call()
		var base: Vector3 = speed.call()
		var to := Vector2(at.x - heli.global_position.x, at.z - heli.global_position.z)
		var over := to.length()
		var y := at.y + (4.0 if over > 0.9 else -1.0)
		_steer((to * 1.1).limit_length(4.0) + Vector2(base.x, base.z) * 1.35, y)
		if over < 0.9:
			player.move_input.y = -1.0 if heli.air().height > 2.5 else -0.6
		if base.length() < 1.0:
			player.move_input.x = 0.0
		await _frame()
		if opt.has("log") and i % 60 == 0:
			print("  내려앉기 %d초 떨어짐 %.1f %s 높이 %.1f 발 %d 빠르기 %s 바닥 %s 기움 %s 회전 %.2f 위 %s" % [i / 60, over, to, heli.global_position.y - at.y, heli.air().grounded, heli.linear_velocity, base, heli.air().lean, heli.air().rotor, heli.global_basis.y])
		if heli.air().grounded >= 3 and absf(heli.linear_velocity.y - base.y) < 0.5:
			for k in 45:
				player.move_input = Vector2(0, -1)
				heli.air().lean = Vector2.ZERO
				await _frame()
			player.move_input = Vector2.ZERO
			return true
	return false


func _tour(sec: float, over: float) -> void:
	var half := cm.gen.island.n * cm.gen.island.cell * 0.32
	var from := Vector2(player.global_position.x, player.global_position.z)
	await _start(from, over)
	var goals: Array[Vector2] = [Vector2(half, half * 0.4), Vector2(-half * 0.7, half * 0.6), Vector2(-half * 0.5, -half * 0.8), Vector2(half * 0.6, -half * 0.5)]
	var left := sec
	var k := 0
	while left > 0.0:
		var before := cost.used.size()
		await _go(goals[k % 4], over, minf(left, 60.0), 40.0)
		left -= maxf((cost.used.size() - before) / 60.0, 0.1)
		k += 1
	_report("%s 높이 %d" % [opt["mode"], int(over)])


## 헬기장: 버려진 헬기를 비우고 고쳐 떠서 한 바퀴 돌고 돌아와 앉는다.
func _port() -> void:
	for f: Dictionary in cm.gen.atlas.places():
		if f["kind"] != ("heliport" if opt["kind"] == "heli_light" else "army_heliport"):
			continue
		var xf: Transform3D = f["xform"]
		var v: Array = f["def"]["vehicles"][0]
		var pad := xf * Vector3(v[1], 0.0, v[2])
		await _settle_chunks(xf * Vector3(float(v[1]) + 4.0, 0.4, float(v[2]) + 4.0))
		var wreck: LootContainer = null
		for n in get_tree().get_nodes_in_group("vehicles"):
			if n is LootContainer and (n as LootContainer).kind == opt["kind"] and (n as LootContainer).global_position.distance_to(pad) < 5.0:
				wreck = n
		if wreck == null:
			print("  %s: 헬기가 없음" % f["name"])
			continue
		wreck.searched = true
		wreck.items = []
		var d := VehicleDB.get_def(opt["kind"])
		for item: String in d["parts"]:
			player.inventory.add_item(item, int(d["parts"][item]))
		player.inventory.add_item("fuel", 20)
		player.global_position = wreck.global_transform * Vector3(1.7, 0.1, 0.4)
		await get_tree().physics_frame
		await get_tree().physics_frame
		heli = GameCommands.rides.request_fix_wreck(player, wreck) as Heli
		if heli == null:
			print("  못 고침")
			continue
		if heli.fuel < 5.0:
			GameCommands.rides.request_service_vehicle(player, heli)
		player.global_position = heli.global_transform * Vector3(1.7, 0.1, 0.4)
		await get_tree().physics_frame
		await get_tree().physics_frame
		var on := GameCommands.rides.request_drive(player, heli)
		_last = heli.global_position
		_tick = 0
		cost.start()
		for i in 60 * 12:
			player.move_input = Vector2(0, 1)
			await _frame()
			if heli.air().height > 18.0:
				break
		var up := heli.air().height
		var away := await _go(Vector2(pad.x, pad.z) + Vector2(150, 60), 30.0, 25.0)
		var back := await _go(Vector2(pad.x, pad.z), 22.0, 30.0, 6.0)
		var down := await _land(func() -> Vector3: return pad, func() -> Vector3: return Vector3.ZERO)
		player.seat.step_out()
		var out := player.seat.driving == null
		for i in 120:
			await _frame()
		print("  %s: 탐 %s, 뜸 %.0fm, 갔다 옴 %s %s, 앉음 %s(자리에서 %.1fm), 내림 %s, 세워짐 %s, 사람 높이 %.2f" % [f["name"], on, up, away, back, down, heli.global_position.distance_to(pad), out, heli.freeze, player.global_position.y - pad.y])
		_report("port")


func _rig() -> void:
	for f: Dictionary in cm.gen.atlas.places():
		if f["kind"] != "sea_platform":
			continue
		var xf: Transform3D = f["xform"]
		ScientistSystem.find(get_tree()).enabled = false
		var pad := xf * Vector3(13.4, 27.2, -10.2)
		await _start(Vector2(pad.x, pad.z) + Vector2(140, 90), 45.0)
		var there := await _go(Vector2(pad.x, pad.z), 45.0, 40.0, 6.0)
		var down := await _land(func() -> Vector3: return pad, func() -> Vector3: return Vector3.ZERO)
		player.seat.step_out()
		for i in 120:
			await _frame()
		print("  시추대: 감 %s, 앉음 %s, 헬기 높이 %.2f(헬기장 27.2), 사람 %.2f, 세워짐 %s" % [there, down, (xf.affine_inverse() * heli.global_position).y, (xf.affine_inverse() * player.global_position).y, heli.freeze])
		_report("rig")


## 배 위에서 헬기 한 대가 앉을 만큼 고르고 트인 자리(배 기준).
func _deck_spot(ship: CargoShip) -> Vector3:
	var space := ship.get_world_3d().direct_space_state
	var best := Vector3.INF
	var best_step := INF
	for zi in range(int(ShipShapes.STERN) + 4, int(ShipShapes.BOW) - 6):
		for x: float in [-2.0, -1.0, 0.0, 1.0, 2.0]:
			var lo := INF
			var hi := -INF
			for dx: float in [-1.1, 0.0, 1.1]:
				for dz: float in [-1.4, 0.0, 1.4]:
					var a := ship.to_global(Vector3(x + dx, 40.0, zi + dz))
					var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(a, a + Vector3.DOWN * 42.0, 1))
					var y := ship.to_local(hit["position"]).y if not hit.is_empty() else -9.0
					lo = minf(lo, y)
					hi = maxf(hi, y)
			var clear := true
			for k in 12:
				var a := ship.to_global(Vector3(x + cos(k * TAU / 12.0) * 4.3, 40.0, zi + sin(k * TAU / 12.0) * 4.3))
				var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(a, a + Vector3.DOWN * 42.0, 1))
				if not hit.is_empty() and ship.to_local(hit["position"]).y > lo + 1.9:
					clear = false
			if clear and lo > 1.0 and hi - lo < best_step:
				best_step = hi - lo
				best = Vector3(x, hi, zi)
	print("  배 위 자리 %s 턱 %.2f" % [best, best_step])
	return best


func _ship() -> void:
	var sea := SeaSystem.find(get_tree())
	ScientistSystem.find(get_tree()).enabled = false
	sea._seek(cm.gen, player.global_position)
	sea._wait_route()
	sea.launch(sea._found[0])
	sea.voyage["t"] = sea.route.leg_sec(sea.route.stops[0]) + sea.route.stop_sec + 30.0
	var xf := sea.ship_pose(cm.gen)
	var from := xf * Vector3(-14.0, 0, -80.0)
	await _start(Vector2(from.x, from.z), 40.0, Vector2(xf.basis.z.x, xf.basis.z.z))
	for i in 30:
		await _frame()
	var ship := sea.ship
	var at := _deck_spot(ship)
	if at == Vector3.INF:
		print("  앉을 자리가 없음")
		return
	for i in 60 * 30:
		var g := ship.to_global(at)
		var to := Vector2(g.x - heli.global_position.x, g.z - heli.global_position.z)
		if to.length() < 5.0:
			break
		_steer(to * 0.4 + Vector2(ship.speed.x, ship.speed.z), g.y + 14.0)
		await _frame()
	var down := await _land(func() -> Vector3: return ship.to_global(at), func() -> Vector3: return ship.speed)
	var on := ship.to_local(heli.global_position)
	player.seat.step_out()
	print("  앉음 %s 배 빠르기 %.1f, 배 기준 %s, 사람 %s 탔음 %s" % [down, ship.speed.length(), on, ship.to_local(player.global_position), ship.has_aboard(player)])
	for i in 60 * 15:
		await _frame()
	print("  15초 뒤 배 기준 %s 세워짐 %s, 사람 %s" % [ship.to_local(heli.global_position), heli.freeze, ship.to_local(player.global_position)])
	player.global_position = heli.global_transform * Vector3(1.6, 0.1, 0.5)
	print("  다시 탐 %s" % heli.board(player))
	for i in 60 * 14:
		player.move_input = Vector2(0, 1)
		await _frame()
		if i == 200:
			print("  시동 중 배 기준 %s" % ship.to_local(heli.global_position))
	print("  다시 뜸: 배에서 %.0fm 위" % (ship.to_local(heli.global_position).y - at.y))
	_report("ship")
	if opt.has("leave"):
		return


func _save() -> void:
	await _start(Vector2(player.global_position.x, player.global_position.z), 50.0)
	await _go(Vector2(player.global_position.x, player.global_position.z) + Vector2(400, 0), 50.0, 12.0)
	var at := heli.global_position
	var v := heli.linear_velocity.length()
	print("  저장 ", SaveSystem.save_game("fly_world") == OK)
	player.seat.get_off()
	for i in 60:
		await _frame()
	print("  불러오기 ", SaveSystem.load_game("fly_world") == OK)
	heli = VehicleSystem.find(get_tree()).all()[0] as Heli
	for i in 60 * 8:
		await _frame()
		if i in [2, 60, 300, 470]:
			heli = VehicleSystem.find(get_tree()).all()[0] as Heli
			print("  %d: 탄 채 %s, 자리 차이 %.1fm, 높이 %.1f, 회전 %.2f, 체력 %.0f (저장 때 %.1fm/s)" % [i, player.seat.driving == heli, heli.global_position.distance_to(at), heli.air().height, heli.air().rotor, player.stats.health, v])
	SaveSystem.delete_save("fly_world")
	_report("save")


func _edge() -> void:
	var g := cm.gen
	var side := g.island.origin.x + g.island.n * g.island.cell
	await _start(Vector2(side - 420.0, 0.0), 40.0, Vector2(1, 0))
	var far := 0.0
	for i in 60 * 40:
		_steer(Vector2(float(heli.def["speed"]), 0.0), g.island.sea + 40.0)
		await _frame()
		far = maxf(far, heli.global_position.x)
	print("  끝까지 %.0fm 남기고 멈춤, 지금 %.0f" % [side - far, side - heli.global_position.x])
	for i in 60 * 45:
		player.move_input = Vector2(0, 1)
		heli.air().lean = Vector2.ZERO
		await _frame()
	print("  가장 높이: 해수면에서 %.0fm (한계 %.0f)" % [heli.global_position.y - g.island.sea, float(VehicleDB.heli_cfg()["ceiling"]["above_sea"])])
	_report("edge")


func _shoot(title: String) -> void:
	get_viewport().disable_3d = false
	for i in 4:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_jpg("%s/fly_%s_%s.jpg" % [opt.get("out", "/tmp/cap"), opt["kind"], title], 0.9)
	get_viewport().disable_3d = true


## 헬기장에서 떠서: 지상 시동, 낮게 날 때, 높이 날 때의 1인칭과 바깥에서 본 모습.
func _shots() -> void:
	opt["fast"] = "1"
	for f: Dictionary in cm.gen.atlas.places():
		if f["kind"] != ("heliport" if opt["kind"] == "heli_light" else "army_heliport"):
			continue
		var v: Array = f["def"]["vehicles"][0]
		var pad := (f["xform"] as Transform3D) * Vector3(v[1], 0.0, v[2])
		await _start(Vector2(pad.x, pad.z), 5.0, Vector2(cos(0.4), sin(0.4)))
		for n in get_tree().get_nodes_in_group("vehicles"):
			if n is LootContainer and (n as LootContainer).kind == opt["kind"]:
				(n as LootContainer).set_gone(true)
		for i in 90:
			_steer(Vector2.ZERO, pad.y + 3.0)
			await _frame()
		await _shoot("1hover")
		var cam := Camera3D.new()
		cam.fov = 60.0
		add_child(cam)
		cam.global_position = heli.global_position + Vector3(8.0, 1.2, 9.5)
		cam.look_at(heli.global_position + Vector3.UP * 1.0)
		cam.current = true
		await _shoot("2outside")
		player.camera.current = true
		await _go(Vector2(pad.x, pad.z) + Vector2(400, 200), 28.0, 11.0)
		await _shoot("3low")
		await _go(Vector2(pad.x, pad.z) + Vector2(900, 200), 90.0, 9.0)
		await _shoot("4high")
		return
