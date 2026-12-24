## 실제 섬에서 차를 몰아 보는 점검(개발용, 게임에 포함 안 됨).
## godot --headless --fixed-fps 60 --path . res://tools/drive_world.tscn -- [--seed=N] [--kind=car_pickup] [--sec=60] [--mode=road|bridge|wild|horse|save|water] [--road=N --t=M] [--back] [--fast(실제 시간에 맞추지 않음)]
## road = 일주 도로를 따라, bridge = 다리들을 차례로 건넘, wild = 들판을 곧장, horse = 말로 다리 건너기, save = 달리다 저장·불러오기, water = 물에 들어갔다 끌어내기
## 화면: --shot=/경로 를 주면 1초마다가 아니라 끝에서 운전석 모습을 찍는다.
extends Node

const FrameCost := preload("res://tools/frame_cost.gd")

var world: Node
var player: Player
var cm: ChunkManager
var car: Vehicle
var opt := {"kind": "car_pickup", "sec": "60", "mode": "road", "road": "0", "t": "0", "shot": "", "hour": "11"}
var seen := {"slow": 0, "worst": 0.0, "wait": 0, "low": 0, "tilt": 1.0, "top": 0.0, "went": 0.0, "air": 0, "off": 0.0, "crash": 0}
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
	WorldTime.set_hour(float(opt["hour"]))
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = opt.has("zombies")
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	(world.get_node("Animals") as AnimalSystem).enabled = false
	if opt["shot"] == "":
		get_viewport().disable_3d = true
	match opt["mode"]:
		"road":
			await _road(int(opt["road"]), float(opt["t"]), float(opt["sec"]))
		"bridge":
			await _bridges(false)
		"horse":
			await _bridges(true)
		"wild":
			await _wild(float(opt["sec"]))
		"save":
			await _save()
		"water":
			await _water()
	if opt["shot"] != "":
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_jpg(opt["shot"], 0.9)
	Sfx.quit_game(0)


func _line(i: int) -> PathLine:
	return cm.gen.island.roads.lines[i]


func _go(at: Vector3) -> void:
	player.global_position = at + Vector3.UP * 0.3
	player.velocity = Vector3.ZERO
	cm.load_around_now(at, 1)
	for i in 900:
		await get_tree().physics_frame
		if i > 20 and cm._pending.is_empty() and cm._collision_queue.is_empty():
			break


## 길 i의 t 자리에 차를 세우고 탄다. dir = 1 앞으로, -1 거꾸로.
func _start(i: int, t: float, dir := 1.0) -> void:
	var l := _line(i)
	var p := l.point(t)
	var at := Vector3(p.x, l.height_at(t) + 0.25, p.y)
	player.seat.get_off()
	await _go(at)
	if car != null:
		car.free()
	var f := l.tangent(t) * dir
	car = VehicleSystem.find(get_tree()).add_vehicle(opt["kind"], Transform3D(Basis(Vector3.UP, atan2(f.x, f.y)), at))
	car.parts = (car.def["parts"] as Dictionary).duplicate()
	car.fuel = float(car.def["tank"])
	car.refresh_look()
	car.board(player)
	_last = at
	if opt.has("lights"):
		car.toggle_lights()


## 한 물리 프레임을 실제 시간(1/60초)에 맞춰 보낸다: 땅 만드는 작업 스레드가 게임에서와 같은 시간을 쓰게.
func _frame() -> void:
	var now := Time.get_ticks_usec()
	var used := now - _tick
	if not opt.has("fast") and used < 16667:
		OS.delay_usec(16667 - used)
	if _tick > 0 and used > 16667:
		seen["slow"] += 1
	if _tick > 0:
		cost.add(used)
		seen["worst"] = maxf(seen["worst"], used / 1000.0)
	_tick = Time.get_ticks_usec()
	await get_tree().physics_frame
	player.stats.health = 100.0
	if car == null:
		return
	var p := car.global_position
	seen["went"] += Vector2(p.x - _last.x, p.z - _last.z).length()
	_last = p
	seen["top"] = maxf(seen["top"], car.drive.v)
	seen["tilt"] = minf(seen["tilt"], car.global_transform.basis.y.y)
	seen["air"] += int(car.drive.grounded == 0)
	seen["low"] += int(p.y < cm.gen.height(p.x, p.z) - 0.6)
	seen["wait"] = car.waiting_for_land
	seen["crash"] = car.crashes


## 길을 따라가는 운전: 앞의 점을 보고 꺾고, 굽은 곳에서는 줄인다.
func _steer(l: PathLine, t: float, dir: float) -> void:
	var v := maxf(car.drive.v, 0.0)
	var ahead := l.point(t + dir * (6.0 + v * 0.75)) + l.tangent(t + dir * (6.0 + v * 0.75)).orthogonal() * _dodge(l, t, dir, v)
	var f := car.global_transform.basis.z
	var to := Vector2(ahead.x - car.global_position.x, ahead.y - car.global_position.z)
	var err := wrapf(atan2(to.x, to.y) - atan2(f.x, f.z), -PI, PI)
	var bend := 0.0
	for k in 5:
		bend = maxf(bend, absf(l.tangent(t).angle_to(l.tangent(t + dir * v * 0.45 * (k + 1)))))
	var want := lerpf(30.0, 7.0, clampf(bend / 1.1, 0.0, 1.0))
	player.move_input = Vector2(clampf(-err * 2.6, -1.0, 1.0), 1.0 if v < want else (-0.6 if v > want + 3.0 else 0.0))


## 길 위의 버려진 차 따위를 비켜 갈 옆 거리: 가운데가 막혔으면 빈 쪽으로.
func _dodge(l: PathLine, t: float, dir: float, v: float) -> float:
	var box := BoxShape3D.new()
	box.size = Vector3(2.3, 0.7, 2.3)
	var q := PhysicsShapeQueryParameters3D.new()
	q.shape = box
	q.collision_mask = VehicleDrive.MASK
	q.exclude = [car.get_rid()]
	var space := car.get_world_3d().direct_space_state
	for off: float in [0.0, 1.8, -1.8, 3.2, -3.2, 5.0, -5.0]:
		var clear := true
		for d: float in [5.0, 8.0, 11.0, 14.0, 18.0, 22.0]:
			var at := t + dir * d
			var p := l.point(at) + l.tangent(at).orthogonal() * off
			q.transform = Transform3D(Basis(Vector3.UP, atan2(l.tangent(at).x, l.tangent(at).y)), Vector3(p.x, l.height_at(at) + 1.1, p.y))
			var hits := space.intersect_shape(q, 1)
			if not hits.is_empty():
				clear = false
				break
		if clear:
			return off
	return 0.0


func _follow(i: int, t: float, dir: float, sec: float, goal := INF) -> bool:
	var l := _line(i)
	var stuck := 0
	for n in int(sec * 60.0):
		var p := car.global_position
		t = cm.gen.roads.t_at(Vector2i(2, i), p.x, p.z)
		if t == INF or car.driver == null:
			print("  길을 벗어남 ", p.round())
			return false
		if not l.closed and (t > l.length() - 12.0 or t < 12.0) and n > 300:
			break
		if goal != INF and (t - goal) * dir > 0.0 and absf(t - goal) < 200.0:
			return true
		seen["off"] = maxf(seen["off"], cm.gen.roads.distance(Vector2i(2, i), p.x, p.z))
		stuck = stuck + 1 if car.drive.v < 1.0 else 0
		if stuck > 240:
			var q := PhysicsRayQueryParameters3D.create(p + Vector3.UP, p + Vector3.UP + car.global_transform.basis.z * 6.0, VehicleDrive.MASK, [car.get_rid()])
			var h := car.get_world_3d().direct_space_state.intersect_ray(q)
			print("  막힘 ", (h["collider"] as Node).name if not h.is_empty() else "없음", " ", p.round(), " t=", roundi(t), " 물 ", car.water_depth())
			return false
		_steer(l, t, dir)
		await _frame()
	return goal == INF


func _report(name: String) -> void:
	cost.report(name)
	print("drive %s %s seed=%d %.0fm 최고 %.1fm/s 땅 기다림 %d프레임 느린 프레임 %d(최대 %.0fms) 부딪힘 %d 뜸 %d 땅밑 %d 가장 기움 %.2f 길에서 %.1fm 차체 %d%% 연료 %.1f" % [name, car.kind, cm.gen.seed_value, seen["went"], seen["top"], seen["wait"], seen["slow"], seen["worst"], seen["crash"], seen["air"], seen["low"], seen["tilt"], seen["off"], car.hp_percent(), car.fuel])


func _road(i: int, t: float, sec: float) -> void:
	await _start(i, t, -1.0 if opt.has("back") else 1.0)
	_tick = 0
	cost.start()
	var ok := await _follow(i, t, -1.0 if opt.has("back") else 1.0, sec)
	_report("road%d %s" % [i, "OK" if ok else "FAIL"])


## 섬의 다리마다 60m 앞에서 출발해 건넌다. 말이면 같은 자리를 말로.
func _bridges(horse: bool) -> void:
	var n := 0
	var good := 0
	for i in cm.gen.island.roads.lines.size():
		var l := _line(i)
		var a := -1.0
		for k in l.ground.size():
			var over: bool = l.ground[k] < 0.05
			if over and a < 0.0:
				a = k * PathLine.STEP
			elif a >= 0.0 and not over:
				var b := k * PathLine.STEP
				if b - a >= 8.0 and n < int(opt.get("max", "8")) and a >= float(opt["t"]):
					n += 1
					var ok := false
					if horse:
						ok = await _horse_over(i, a, b)
					else:
						ok = await _car_over(i, a, b)
					good += int(ok)
					print("bridge 길%d t=%d~%d %s" % [i, a, b, "건넘" if ok else "못 건넘"])
				a = -1.0
	print("bridges %d/%d" % [good, n])
	if car != null:
		_report("bridge")


func _car_over(i: int, a: float, b: float) -> bool:
	await _start(i, a - 60.0)
	_tick = 0
	return await _follow(i, a - 60.0, 1.0, 40.0, b + 25.0)


func _horse_over(i: int, a: float, b: float) -> bool:
	var l := _line(i)
	var p := l.point(a - 20.0)
	await _go(Vector3(p.x, l.height_at(a - 20.0) + 0.1, p.y))
	var sys: AnimalSystem = world.get_node("Animals")
	AnimalSystem.allowed = true
	var h := sys.spawn("horse", player.global_position, 0, 7)
	h.ride.saddled = true
	h.figure.refresh_model()
	await _frame()
	h.ride.mount(player)
	var done := false
	for k in 60 * 30:
		var at := h.global_position
		var t: float = cm.gen.roads.t_at(Vector2i(2, i), at.x, at.z)
		if t == INF:
			break
		if t > b + 10.0:
			done = true
			break
		if opt.has("trace") and k % 20 == 0:
			print("    t=%.1f y=%.2f 길 %.2f 땅 %.2f 옆 %.2f" % [t, at.y, l.height_at(t), cm.gen.height(at.x, at.z), cm.gen.roads.distance(Vector2i(2, i), at.x, at.z)])
		var to := l.point(t + 8.0) - Vector2(at.x, at.z)
		var err := wrapf(atan2(-to.x, -to.y) - h.rotation.y, -PI, PI)
		player.move_input = Vector2(clampf(-err * 3.0, -1.0, 1.0), 1.0)
		await _frame()
	if not done:
		var q := h.global_position
		print("  말 자리 %s 길 t=%.0f v=%.1f 물 %.2f 다리위=%s 벽=%s 탐=%s %s" % [q, cm.gen.roads.t_at(Vector2i(2, i), q.x, q.z), h.ride.v, HorseRide.depth_at(cm.gen, q), cm.gen.atlas.on_bridge(q), h.get_last_slide_collision().get_collider() if h.get_last_slide_collision() != null else null, player.seat.mount != null, h.ride.stamina])
	player.seat.get_off()
	h.deactivate()
	return done


## 앞이 막혔으면 트인 쪽으로 꺾는다(나무·바위를 보고 피하는 사람처럼).
func _open_side() -> float:
	var space := car.get_world_3d().direct_space_state
	var box := BoxShape3D.new()
	box.size = Vector3(2.2, 0.6, 1.6)
	var q := PhysicsShapeQueryParameters3D.new()
	q.shape = box
	q.collision_mask = VehicleDrive.MASK
	q.exclude = [car.get_rid()]
	for a: float in [0.0, 0.25, -0.25, 0.5, -0.5, 0.8, -0.8]:
		var f := car.global_transform.basis.z.rotated(Vector3.UP, -a)
		var clear := true
		for d: float in [4.5, 6.5, 8.5, 10.5, 13.0]:
			var at := car.global_position + f * d
			at.y = cm.gen.height(at.x, at.z) + 1.0
			q.transform = Transform3D(Basis(Vector3.UP, atan2(f.x, f.z)), at)
			if not space.intersect_shape(q, 1).is_empty():
				clear = false
				break
		if clear:
			return clampf(a * 2.5, -1.0, 1.0)
	return 1.0


## 길이 없는 땅을 곧장 달린다. 막히면 뒤로 뺐다가 돌린다(사람처럼).
func _wild(sec: float) -> void:
	var g := cm.gen
	var rng := RandomNumberGenerator.new()
	rng.seed = int(opt.get("try", "3"))
	var at := Vector3.ZERO
	for k in 5000:
		at = Vector3(rng.randf_range(-1500, 1500), 0, rng.randf_range(-1500, 1500))
		at.y = g.height(at.x, at.z)
		if g.biome(at.x, at.z) == opt.get("biome", "plains") and g.water_depth(at.x, at.z) <= 0.0 and absf(g.height(at.x + 4, at.z) - at.y) < 0.5 and absf(g.height(at.x, at.z + 4) - at.y) < 0.5:
			break
	await _start(0, 0.0)
	player.seat.get_off()
	await _go(at)
	car.place_at(at + Vector3.UP * 0.4, 0.0)
	await get_tree().physics_frame
	car.board(player)
	_last = car.global_position
	_tick = 0
	var back := 0
	var stuck := 0
	var jams := 0
	var recovered := 0
	var side := 1.0
	for i in int(sec * 60.0):
		if car.driver == null:
			print("  내려짐 ", car.global_position.round(), " 물 ", car.water_depth())
			break
		var f := car.global_transform.basis.z
		var wet := false
		for d: float in [8.0, 16.0, 24.0]:
			wet = wet or g.water_depth(car.global_position.x + f.x * d, car.global_position.z + f.z * d) > 0.3
		if back > 0:
			back -= 1
			player.move_input = Vector2(side, -1)
		else:
			player.move_input = Vector2(1.0 if wet else _open_side(), 1.0 if not wet or car.drive.v < 6.0 else -0.5)
			stuck = stuck + 1 if car.drive.v < 0.7 else 0
			if stuck > 50:
				stuck = 0
				jams += 1
				side = -side
				back = 80
		if car.wedged and GameCommands.rides.request_recover_vehicle(player, car):
			recovered += 1
		await _frame()
	print("  막혔다 빠짐 %d, 끌어내기 %d" % [jams, recovered])
	_report("wild " + str(opt.get("biome", "plains")))


## 달리는 중에 저장하고, 멀리 간 뒤 불러와 이어 달린다. 세워 두고 멀리 갔다 와도 그대로인지.
func _save() -> void:
	await _start(0, 0.0)
	_tick = 0
	await _follow(0, 0.0, 1.0, 10.0)
	car.trunk().inputs = {"wood": 123}
	var at := car.global_position
	var fuel := car.fuel
	print("save ", SaveSystem.save_game("drive_check"))
	await _follow(0, 0.0, 1.0, 25.0)
	print("  저장 뒤 더 감 %.0fm" % car.global_position.distance_to(at))
	print("load ", SaveSystem.load_game("drive_check"))
	for i in 30:
		await get_tree().physics_frame
	car = player.seat.driving
	if car == null:
		print("save FAIL: 다시 타지 못함")
		return
	print("  불러온 자리 차이 %.2fm, 연료 차이 %.3f, 짐 %d" % [car.global_position.distance_to(at), car.fuel - fuel, car.cargo_count()])
	var ok := await _follow(0, 0.0, 1.0, 8.0)
	player.move_input = Vector2.ZERO
	player.jump_requested = true
	for i in 200:
		player.jump_requested = true
		await _frame()
	player.seat.get_off()
	for i in 120:
		await _frame()
	var parked := car.global_transform
	await _go(_far(900.0))
	print("  멀리 감: 차 자리의 땅 있음=%s 굳음=%s" % [cm.is_ready_around(parked.origin), car.freeze])
	SaveSystem.save_game("drive_check")
	SaveSystem.load_game("drive_check")
	await _go(parked.origin + Vector3(3, 1, 0))
	car = VehicleSystem.find(get_tree()).all()[0]
	print("save %s: 세워 둔 차 움직임 %.3fm, 땅에서 %.2fm" % ["OK" if ok and car.global_position.distance_to(parked.origin) < 0.05 else "FAIL", car.global_position.distance_to(parked.origin), car.global_position.y - cm.gen.height(car.global_position.x, car.global_position.z)])
	SaveSystem.delete_save("drive_check")


func _far(t: float) -> Vector3:
	var p := _line(0).point(t + 900.0)
	return Vector3(p.x, _line(0).height_at(t + 900.0), p.y)


## 강물로 몰고 들어가 멈춘 뒤, 내려서 끌어내기.
func _water() -> void:
	var l := _line(0)
	var a := 0.0
	for i in cm.gen.island.roads.lines.size():
		l = _line(i)
		for k in l.ground.size():
			if l.ground[k] < 0.02:
				a = k * PathLine.STEP
				break
		if a > 0.0:
			await _start(i, a - 30.0)
			break
	var p := l.point(a + 8.0)
	car.place_at(Vector3(p.x, cm.gen.height(p.x, p.y) + 0.4, p.y) + Vector3(l.tangent(a).y, 0, -l.tangent(a).x) * 14.0, car.yaw())
	for i in 180:
		await _frame()
	print("water 깊이 %.2f 잠김=%s 탄 채=%s 플레이어 %s" % [car.water_depth(), car.stalled, car.driver != null, player.global_position.round()])
	player.seat.get_off()
	for i in 240:
		await _frame()
	print("  갇힘=%s 굳음=%s" % [car.is_stranded(), car.freeze])
	player.global_position = car.global_position + Vector3(2.0, 1.0, 0)
	print("  끌어내기 ", GameCommands.rides.request_recover_vehicle(player, car))
	for i in 200:
		await _frame()
	print("water %s 깊이 %.2f 기움 %.2f 자리 %s" % ["OK" if car.water_depth() <= 0.05 else "FAIL", car.water_depth(), car.global_transform.basis.y.y, car.global_position.round()])
