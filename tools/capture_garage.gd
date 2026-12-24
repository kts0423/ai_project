## 진짜 섬에 차고·선착장·전진 기지를 놓아 보고 차와 배로 드나드는 확인용 캡처(개발용, 게임에 포함 안 됨).
## 모든 부품을 게임과 같은 배치 판정(BuildingSystem.evaluate)으로 놓는다.
## 실행: godot --path . res://tools/capture_garage.tscn -- --out=/경로 [--only=garage,dock,outpost] [--seed=N] [--lang=en]
extends Node

var out_dir := "user://captures"
var only: PackedStringArray = ["garage", "dock", "outpost"]
var world: Node3D
var player: Player
var cm: ChunkManager
var bs: BuildingSystem
var fs: FactorySystem
var hud: Node
var sys: VehicleSystem
var fails := 0


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg.begins_with("--only="):
			only = arg.substr(7).split(",")
		elif arg.begins_with("--seed="):
			SaveSystem.pending_new_game = true
			SaveSystem.pending_seed = int(arg.substr(7))
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(10.5)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	(world.get_node("RaidDirector") as RaidDirector).enabled = false
	(world.get_node("Animals") as AnimalSystem).enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	bs = world.get_node("BuildingSystem")
	fs = world.get_node("FactorySystem")
	hud = world.get_node("HUD")
	sys = VehicleSystem.find(get_tree())
	world.get_node("EnvironmentController").apply_now()
	get_tree().physics_frame.connect(func() -> void:
		if not player.stats.dead:
			player.stats.health = 100.0)
	get_viewport().disable_3d = true  # 찍을 때만 그린다(소프트웨어 렌더러에서 오래 걸림)
	await _frames(10)
	if only.has("garage"):
		await _garage()
	if only.has("dock"):
		await _dock()
	if only.has("outpost"):
		await _outpost()
	print("CAPTURE_DONE 실패 ", fails)
	Sfx.quit_game(0)


func _frames(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


func _go(at: Vector3) -> void:
	cm.load_around_now(at, 1)
	for i in 900:
		player.global_position = at
		player.velocity = Vector3.ZERO
		await get_tree().physics_frame
		if i > 20 and cm._pending.is_empty() and cm._collision_queue.is_empty():
			break


func _look(from: Vector3, to: Vector3) -> void:
	player.global_position = from - Vector3.UP * 1.6
	player.velocity = Vector3.ZERO
	var d := to - from
	player.rotation.y = atan2(-d.x, -d.z)
	player.head.rotation.x = atan2(d.y, Vector2(d.x, d.z).length())


func _shot(file: String, from := Vector3.INF, to := Vector3.ZERO) -> void:
	if DisplayServer.get_name() == "headless":
		return
	var cam: Camera3D = null
	if from != Vector3.INF:
		cam = Camera3D.new()
		cam.fov = 70.0
		add_child(cam)
		cam.look_at_from_position(from, to)
		cam.current = true
		player.visible = false
	get_viewport().disable_3d = false
	for i in 4:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_jpg(out_dir.path_join(file + ".jpg"), 0.9)
	print("shot ", file)
	get_viewport().disable_3d = true
	if cam != null:
		cam.free()
		player.camera.current = true
		player.visible = true


func _put(type: String, aim: Dictionary, viewer: Vector3, yaw: float, tier := "") -> StructurePiece:
	await _frames(2)
	var ev := bs.placer.evaluate(type, aim, viewer, yaw)
	if not ev["ok"]:
		fails += 1
		print("[못 놓음] %s@%s: %s %s" % [type, ev["xform"], ev["reason"], _blockers(type, ev["xform"])])
		return null
	return bs.place(type, ev["xform"], ev["depth"], tier, 0, bool(ev.get("grounded", false)))


## 배치를 막은 물체들(점검용).
func _blockers(type: String, xf: Transform3D) -> PackedStringArray:
	var out: PackedStringArray = []
	for s: Dictionary in StructureDB.query_solids(type):
		var cs := PieceShapes.collision_shape(s)
		var q := PhysicsShapeQueryParameters3D.new()
		q.shape = cs.shape
		q.transform = xf * cs.transform
		q.collision_mask = 1 | 4 | 8 | 16
		cs.free()
		for r: Dictionary in get_viewport().world_3d.direct_space_state.intersect_shape(q, 4):
			out.append("%s@%s" % [(r["collider"] as Node).name, (r["collider"] as Node3D).global_position.snapped(Vector3.ONE * 0.1)])
	return out


func _on(p: StructurePiece, local: Vector3) -> Dictionary:
	return {"collider": p, "position": p.global_position + local, "normal": Vector3.UP}


func _hit(at: Vector3) -> Dictionary:
	return get_viewport().world_3d.direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(at + Vector3.UP * 5.0, at + Vector3.DOWN * 12.0, 1 | 16))


## 시작점 둘레에서 가장 평평하고 빈 자리.
func _flat(size: float) -> Vector3:
	var g := cm.gen
	var best := Vector3.ZERO
	var best_s := INF
	var here := Vector2(player.global_position.x, player.global_position.z)
	for ring in range(4, 26):
		for k in 24:
			var p := here + Vector2.from_angle(k * TAU / 24.0) * ring * 12.0
			var lo := INF
			var hi := -INF
			for i in 25:
				var h := g.height(p.x + (i % 5 - 2) * size * 0.5, p.y + (i / 5 - 2) * size * 0.5)
				lo = minf(lo, h)
				hi = maxf(hi, h)
			if hi - lo < best_s and not g.water_depth(p.x, p.y) > 0.0 and g.atlas.facility_at(p.x, p.y, 30.0).is_empty() and not g.atlas.in_town(p.x, p.y):
				best_s = hi - lo
				best = Vector3(p.x, g.height(p.x, p.y), p.y)
	print("[자리] %s 높이차 %.2fm" % [best.round(), best_s])
	return best


## 자리를 막는 나무·바위를 치운다(플레이어가 베고 캔 셈).
func _clear(at: Vector3, r: float) -> void:
	for n: ResourceNode in get_tree().get_nodes_in_group("resource_nodes"):
		if n.global_position.distance_to(at) < r:
			n.respawn_seconds = 1e9
			n.set_remaining(0)


func _garage() -> void:
	var at := _flat(16.0)
	await _go(at + Vector3(0, 0.5, 14))
	_clear(at, 22.0)
	await _frames(4)
	var eye := at + Vector3(0, 2.4, 8)
	var first := await _put("foundation", {"from": at + Vector3(-1.5, 3.0, 3.0), "dir": Vector3(0, -0.55, -0.84).normalized()}, eye, 0.0)
	if first == null:
		return
	var o := first.global_position + Vector3(1.5, 0, 0)  # 두 칸의 가운데(앞줄)
	var deck := {Vector2i(0, 0): first}
	for z in 3:
		for x in 2:
			if deck.has(Vector2i(x, z)):
				continue
			var from: StructurePiece = deck[Vector2i(0, z)] if x == 1 else deck[Vector2i(0, z - 1)]
			deck[Vector2i(x, z)] = await _put("foundation", _on(from, Vector3(1.45, 0, 0) if x == 1 else Vector3(0, 0, -1.45)), eye, 0.0)
	var front := o + Vector3(0, 0, 1.5)
	for x in 2:
		await _frames(1)
		var ev := bs.placer.evaluate("ramp", _on(deck[Vector2i(x, 0)], Vector3(0, 0, 1.45)), eye, 0.0)
		print("[경사로] ", ev["xform"], ev["ok"], " ", ev["reason"], _blockers("ramp", ev["xform"]))
		if ev["ok"]:
			bs.place("ramp", ev["xform"], ev["depth"])
	var frame := await _put("garage_frame", _on(deck[Vector2i(0, 0)], Vector3(1.4, 0, 1.45)), eye, 0.0)
	var door := await _put("garage_door", {"collider": frame, "position": front + Vector3.UP, "normal": Vector3.BACK}, eye, 0.0)
	for z in 3:
		for x in 2:
			var s := 1.0 if x == 1 else -1.0
			var w := await _put("wall", _on(deck[Vector2i(x, z)], Vector3(s * 1.45, 0, 0)), o + Vector3(s * 8.0, 1, -z * 3.0), 0.0)
			if w != null:
				await _put("wall_half", {"collider": w, "position": w.global_position + Vector3.UP * 3.0, "normal": Vector3.UP}, o + Vector3(s * 8.0, 1, 0), 0.0)
	for x in 2:
		var w := await _put("wall", _on(deck[Vector2i(x, 2)], Vector3(0, 0, -1.45)), o + Vector3(0, 1, -14), PI)
		if w != null:
			await _put("wall_half", {"collider": w, "position": w.global_position + Vector3.UP * 3.0, "normal": Vector3.UP}, o + Vector3(0, 1, -14), PI)
	for z in 3:
		for x in 2:
			await _put("floor", {"collider": deck[Vector2i(x, z)], "position": o + Vector3(x * 3.0 - 1.5, 4.5, -z * 3.0), "normal": Vector3.UP}, eye, 0.0)
	var bay := await _put("service_bay", _on(deck[Vector2i(0, 2)], Vector3(-0.3, 0, -0.9)), o, 0.0)
	var box := await _put("storage_big", _on(deck[Vector2i(1, 2)], Vector3(0.1, 0, -0.85)), o, 0.0)
	if box == null or bay == null or door == null:
		return
	for e: Array in [["metal_plate", 20], ["fuel", 40]]:
		fs.sim.insert(fs.sim.get_machine(box.piece_id), e[0], e[1])
	for kind: String in ["car_truck", "car_pickup"]:
		var from := front + Vector3(0, 0, 13)
		from.y = cm.gen.height(from.x, from.z) + 0.3
		var v := sys.add_vehicle(kind, Transform3D(Basis(Vector3.UP, PI), from))
		v.parts = (v.def["parts"] as Dictionary).duplicate()
		v.fuel = 8.0
		v.hp = v.max_hp() * 0.7
		Vehicle.sim().insert(v.hold, "stone", 60)
		await _frames(20)
		v.board(player)
		for i in 420:
			if not door.is_open and GameCommands.build.garage_ahead(player) == door:
				player.try_attack()
			var there := v.global_position.z < o.z - 1.4
			player.move_input = Vector2(0, 0.0 if there else 0.45)
			if there:
				player.jump_requested = true
				if v.linear_velocity.length() < 0.2:
					break
			await get_tree().physics_frame
		if kind == "car_truck":
			await _shot("garage_seat")
		player.seat.get_off()
		await _frames(120)
		print("[차고] %s 안으로 %.1fm 부딪힘 %d 내린 곳 %s · 차체 %d%% 연료 %.0f 남은 짐 %d · 보관함 돌 %d" % [kind, front.z - v.global_position.z, v.crashes, (player.global_position - o).snapped(Vector3.ONE * 0.1), v.hp_percent(), v.fuel, v.cargo_count(), int(fs.sim.get_machine(box.piece_id).inputs.get("stone", 0))])
		if kind == "car_truck":
			await _shot("garage_front", front + Vector3(4.6, 2.4, 9.0), front + Vector3(0, 1.7, -2))
			v.free()
	_look(bay.global_position + Vector3(0.6, 1.6, 2.1), bay.global_position + Vector3.UP)
	await _shot("garage_bay", front + Vector3(2.3, 2.3, -0.4), bay.global_position + Vector3(0.9, 0.8, 0))
	GameCommands.machines.request_open_machine(player, bay)
	await _shot("garage_panel")
	hud.desk.close_machine()


func _shore() -> Array:
	var g := cm.gen
	var isl := g.island
	var c: Vector2 = isl.origin + Vector2.ONE * isl.n * isl.cell * 0.5
	for k in 72:
		var dir := Vector2.from_angle(k * TAU / 72.0)
		var r := isl.n * isl.cell * 0.5
		while r > 200.0 and g.water_depth(c.x + dir.x * r, c.y + dir.y * r) > 0.0:
			r -= 1.0
		var p := c + dir * r
		var d := g.water_depth(p.x + dir.x * 14.0, p.y + dir.y * 14.0)
		if d > 1.6 and d < 6.0 and g.atlas.places().all(func(f: Dictionary) -> bool: return p.distance_to(f["center"]) > 80.0):
			return [Vector3(p.x, g.height(p.x, p.y), p.y), Vector3(dir.x, 0, dir.y)]
	return []


func _dock() -> void:
	var s := _shore()
	if s.is_empty():
		return
	var at: Vector3 = s[0]
	var dir: Vector3 = s[1]
	var side := Vector3(dir.z, 0, -dir.x)
	await _go(at + Vector3.UP * 0.6)
	_clear(at, 14.0)
	var yaw := atan2(-dir.x, -dir.z)
	var lv := cm.gen.water_level(at.x, at.z)
	var last := await _put("pier", {"from": Vector3(at.x, lv + 1.8, at.z), "dir": (dir - Vector3.UP * 0.5).normalized()}, at, yaw)
	for i in 5:
		if last == null:
			return
		last = await _put("pier", {"collider": last, "position": last.global_position + dir * 1.45, "normal": Vector3.UP}, at, yaw)
	var end := last.global_position
	await _put("pier", {"collider": last, "position": end - side * 1.45, "normal": Vector3.UP}, at, yaw)
	var tee := bs.pieces.values().back() as StructurePiece
	await _put("service_bay", {"collider": tee, "position": tee.global_position - side * 0.6, "normal": Vector3.UP}, at, atan2(side.x, side.z))
	await _put("storage", {"collider": last, "position": last.global_position - dir * 3.0 - side * 0.8, "normal": Vector3.UP}, at, atan2(side.x, side.z))
	var boat := sys.add_vehicle("boat_motor", Transform3D(Basis(Vector3.UP, atan2(dir.x, dir.z)), end + side * 9.0 - dir * 18.0 + dir * 30.0)) as Boat
	boat.parts = (boat.def["parts"] as Dictionary).duplicate()
	boat.fuel = 10.0
	boat.global_position.y = lv - float(boat.def["draft"])
	boat.global_rotation.y += PI
	await _frames(5)
	boat.board(player)
	for i in 900:  # 바다에서 들어와 옆에 댄다
		var q := boat.global_transform.affine_inverse() * (end + side * 2.9 - dir * 0.5)
		var far := Vector2(q.x, q.z).length()
		player.move_input = Vector2(clampf(-q.x * 0.5, -1, 1), 0.35 if far > 6.0 else (0.12 if far > 2.0 else 0.0))
		if far <= 2.0:
			player.jump_requested = true
			if boat.linear_velocity.length() < 0.4:
				break
		await get_tree().physics_frame
	player.seat.get_off()
	await _frames(60)
	await _frames(30)
	print("[선착장] 물 깊이 %.1fm 높이 %.2fm · 배까지 %.1fm 부딪힘 %d · 내린 높이 차 %.2f 바닥 %s" % [cm.gen.water_depth(end.x, end.z), end.y - lv, boat.global_position.distance_to(end), boat.crashes, player.global_position.y - end.y, player.is_on_floor()])
	await _shot("dock", at + side * 9.0 + dir * 3.0 + Vector3.UP * 4.6, end - dir * 3.0)


func _outpost() -> void:
	var at := _flat(9.0)
	await _go(at + Vector3(0, 0.5, 6))
	_clear(at, 12.0)
	await _frames(4)
	var list := {}
	for e: Array in [["tent", Vector3(-1.6, 0, 0), 0.0], ["outpost_flag", Vector3(1.9, 0, -1.2), 0.0], ["campfire", Vector3(0.6, 0, 2.6), 0.0], ["storage", Vector3(3.4, 0, 1.0), -0.8]]:
		var h := _hit(at + e[1])
		list[e[0]] = await _put(e[0], {"collider": h.get("collider"), "position": h.get("position", at), "normal": h.get("normal", Vector3.UP)}, at, e[2]) if not h.is_empty() else null
	if list.values().has(null):
		return
	fs.sim.insert(fs.sim.get_machine(list["campfire"].piece_id), "wood", 10)
	fs.sim.insert(fs.sim.get_machine(list["storage"].piece_id), "iron_ore", 120)
	await _frames(130)
	await _shot("outpost", at + Vector3(2.4, 1.9, 7.4), at + Vector3(0.6, 1.3, 0))
	bs.place("bed", Transform3D(Basis(), at + Vector3(140, 1, 0)), 1.0, "", 0, true)
	hud.set_map_open(true) if hud.has_method("set_map_open") else null
	if hud.map_open:
		(hud.map_screen.view as MapView).finish_now()
		await _shot("outpost_map")
		hud.set_map_open(false)
	player.waking.home_bed = (bs.pieces.values().back() as StructurePiece).piece_id
	player.apply_damage(10000.0)
	await _shot("outpost_wake")
	for b in hud.death._wake_box.get_children():
		if b is Button:
			print("[일어날 곳] ", b.text)
	player.waking.respawn_after_death(list["tent"].piece_id)
	await _frames(40)
	print("[천막] 일어난 곳 %.1fm 땅 위 %s" % [player.global_position.distance_to(list["tent"].global_position), player.is_on_floor()])
