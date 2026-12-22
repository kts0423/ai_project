## README용 화면·움직이는 그림 캡처(개발용, 게임에 포함 안 됨). F3 정보는 끄고 찍는다.
## 실행: godot --path . --resolution 1600x900 res://tools/capture_portfolio.tscn -- --out=/경로 [--lang=en]
##   습격 장면을 프레임별로(ffmpeg으로 묶음): --fixed-fps 12 --resolution 1280x720 ... -- --out=/경로 --clip=raid
extends Node

const CLIP_SEC := 6.0
const CLIP_FPS := 12
const EYE := 1.6

var out_dir := "user://captures"
var clip := ""
var lang := ""
var world: Node3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var sp: ZombieSpawner


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg.begins_with("--clip="):
			clip = arg.substr(7)
		elif arg.begins_with("--lang="):
			lang = arg.substr(7)
	DirAccess.make_dir_recursive_absolute(out_dir)
	DevMode.forced = false
	if not lang.is_empty():
		Settings.set_value("language", lang)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(10.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	world.get_node("RaidDirector").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	bs = world.get_node("BuildingSystem")
	fs = world.get_node("FactorySystem")
	sp = world.get_node("ZombieSpawner")
	get_tree().physics_frame.connect(func() -> void: player.stats.health = maxf(player.stats.health, 72.0))
	await _hour(10.0)
	await _settle(4)
	_build_base()
	await _frames(4)
	_build_factory()
	if clip == "raid":
		await _clip_raid()
	else:
		await _stills()
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	Sfx.quit_game(0)


func _stills() -> void:
	# 1) 기지와 공장
	_stand(Vector3(-0.5, 0, 3.6), Vector3(-4.4, 1.3, -6.0))
	player.inventory.add_item("fire_axe", 1)
	GameCommands.request_equip(player, "fire_axe")
	await _settle(12)
	await _shot("base")
	_stand(Vector3(0.4, 0, 1.6), Vector3(2.6, 0.7, -3.5))
	await _settle(12)
	await _shot("factory")
	# 2) 마을 전투(산탄총)
	var cm: ChunkManager = world.get_node("ChunkManager")
	var g := cm.gen
	var town := g.first_town()
	var road: Vector2i = town["road"]
	var t: float = float(town["t0"]) + 24.0
	var a := g.roads.point(road, t)
	var b := g.roads.point(road, t + 30.0)
	var fwd := (b - a).normalized()
	_stand(Vector3(a.x, 0, a.y), Vector3(b.x, g.height(b.x, b.y) + 1.2, b.y))
	await _settle(12)
	player.inventory.add_item("shotgun", 1)
	player.inventory.add_item("shotgun_shell", 24)
	GameCommands.request_equip(player, "shotgun")
	player.set_mag("shotgun", 6)
	var kinds: Array[String] = ["walker", "runner", "brute", "walker", "bloater", "walker"]
	var side := Vector2(-fwd.y, fwd.x)
	for i in kinds.size():
		var q: Vector2 = a + fwd * (7.0 + i * 1.7) + side * (float(i % 3) - 1.0) * 2.4
		var z := sp.spawn(kinds[i], Vector3(q.x, g.height(q.x, q.y) + 0.1, q.y), 40 + i)
		z.hunting = true
		z.go_investigate(player.global_position)
	await _physics(45)
	player.try_attack()
	await _frames(1)
	await _shot("combat")
	sp.despawn_all()
	# 3) 생존자 교환 창
	var sv := get_tree().get_first_node_in_group(Survivor.GROUP) as Survivor
	if sv != null:
		for e: Array in [["scrap_metal", 14], ["cloth", 8], ["canned_food", 3], ["berries", 12]]:
			player.inventory.add_item(e[0], e[1])
		var f3 := -sv.global_transform.basis.z
		player.global_position = sv.global_position + f3 * 2.6 + Vector3.UP * 0.05
		_look_at(sv.global_position + Vector3.UP * 1.4)
		await _settle(12)
		GameCommands.request_talk(player, sv)
		await _frames(6)
		await _shot("trade")
		(world.get_node("HUD")).close_machine()


func _clip_raid() -> void:
	await _hour(16.0)
	player.inventory.add_item("smg", 1)
	player.inventory.add_item("pistol_ammo", 180)
	GameCommands.request_equip(player, "smg")
	player.set_mag("smg", 30)
	_stand(Vector3(1.4, 0, 9.4), Vector3(1.4, 1.2, 24.0))
	await _settle(12)
	var mix: Array[String] = ["walker", "runner", "walker", "brute", "walker", "runner", "bloater", "walker", "walker", "runner"]
	for i in 26:
		var x := -9.0 + float((i * 7) % 21)
		var zz := 19.0 + float(i % 9) * 1.9
		var z := sp.spawn(mix[i % mix.size()], _ground(Vector3(x, 0, zz)) + Vector3.UP * 0.1, 60 + i)
		z.hunting = true
		z.go_investigate(player.global_position)
	await _physics(50)
	get_viewport().disable_3d = false
	for n in roundi(CLIP_SEC * CLIP_FPS):
		_track_nearest(0.3)
		await get_tree().process_frame
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_jpg("%s/raid_%03d.jpg" % [out_dir, n], 0.92)
	print("CLIP kills=%d turret_shots=%d" % [26 - sp.active_count(), fs.shots_fired])


## 가장 가까운 좀비 쪽으로 부드럽게 조준하고, 조준이 맞으면 쏜다.
func _track_nearest(rate: float) -> void:
	var best: Zombie = null
	for z in sp.get_active():
		if best == null or z.global_position.distance_to(player.global_position) < best.global_position.distance_to(player.global_position):
			best = z
	player.attack_held = false
	if best == null:
		return
	var to := best.global_position + Vector3.UP * 1.2 - player.get_eye_position()
	var yaw := atan2(-to.x, -to.z)
	player.rotation.y = lerp_angle(player.rotation.y, yaw, rate)
	player.head.rotation.x = lerpf(player.head.rotation.x, atan2(to.y, Vector2(to.x, to.z).length()), rate)
	player.attack_held = absf(angle_difference(player.rotation.y, yaw)) < 0.06


# --- 기지 ---

func _build_base() -> void:
	var f00 := _found(Vector3(-9.0, 0, -9.0))
	var f10 := _snap("foundation", f00, Vector3(1.4, 0, 0))
	var f01 := _snap("foundation", f00, Vector3(0, 0, 1.4))
	var f11 := _snap("foundation", f10, Vector3(0, 0, 1.4))
	var mid := (f00.global_position + f11.global_position) * 0.5
	var walls: Array[StructurePiece] = []
	for s: Array in [[f01, Vector3(0, 0, 1.4), "window"], [f11, Vector3(0, 0, 1.4), "doorway"], [f00, Vector3(0, 0, -1.4), "wall"],
			[f10, Vector3(0, 0, -1.4), "wall"], [f00, Vector3(-1.4, 0, 0), "wall"], [f01, Vector3(-1.4, 0, 0), "wall"],
			[f10, Vector3(1.4, 0, 0), "wall"], [f11, Vector3(1.4, 0, 0), "window"]]:
		var f: StructurePiece = s[0]
		var at: Vector3 = f.global_position + s[1]
		walls.append(_eval_place(s[2], {"collider": f, "position": at + Vector3(0, 0.1, 0), "normal": Vector3.UP}, mid + (at - mid).normalized() * 20.0))
	_eval_place("door", {"collider": walls[1], "position": walls[1].global_position + Vector3(0.1, 1.0, 0), "normal": Vector3.UP}, walls[1].global_position + Vector3(0, 0, 6))
	for w: StructurePiece in walls:
		w.set_tier("stone")
	for i: int in [0, 1, 2, 3]:
		var w := walls[i]
		_eval_place("floor", {"collider": w, "position": w.global_position + Vector3(0, 3.0, 0) + (mid - w.global_position).normalized() * 0.8, "normal": Vector3.UP}, w.global_position + Vector3(0, 0, 8))


func _build_factory() -> void:
	var drill := _put("drill", Vector3(6.5, 0, -3.0))
	var store := _put("storage", Vector3(3.5, 0, -3.0))
	var smelter := _put("smelter", Vector3(0.6, 0, -3.0))
	var asm := _put("assembler", Vector3(-2.5, 0, -3.0))
	var t1 := _put("turret", Vector3(-2.4, 0, 8.6))
	var t2 := _put("turret", Vector3(5.6, 0, 8.6))
	var gen := _put("generator", Vector3(5.2, 0, -6.4))
	_put("power_pole", Vector3(1.8, 0, -6.0))
	_put("power_pole", Vector3(6.5, 0, 4.2))
	_put("solar_panel", Vector3(8.6, 0, 0.2))
	for i in 4:
		_put("spikes", Vector3(-4.5 + i * 3.6, 0, 13.5))
	for pair: Array in [[drill, store], [store, smelter], [smelter, asm]]:
		if pair[0] == null or pair[1] == null or not fs.evaluate_link(pair[0], pair[1])["ok"]:
			push_warning("컨베이어 실패")
			continue
		fs.create_link(pair[0], pair[1])
	for e: Array in [[gen, "wood", 40], [store, "scrap_metal", 24], [asm, "stone", 20], [t1, "ammo", 100], [t2, "ammo", 100]]:
		if e[0] != null:
			fs.sim.insert(fs.sim.get_machine(e[0].piece_id), e[1], e[2])
	if asm != null:
		fs.sim.set_recipe(fs.sim.get_machine(asm.piece_id), "ammo")
	for i in 900:
		fs.sim.tick(0.1, 1.0)
	for id: int in fs.sim.machines:
		var m: FactorySim.Machine = fs.sim.machines[id]
		print("MACHINE %s %s" % [m.type, m.status])


func _ground(p: Vector3) -> Vector3:
	var hit := _ray_down(p.x, p.z)
	return hit["position"] if not hit.is_empty() else p


func _ray_down(x: float, z: float) -> Dictionary:
	return world.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(Vector3(x, 60, z), Vector3(x, -60, z), 1))


func _found(pos: Vector3) -> StructurePiece:
	return _eval_place("foundation", _ray_down(pos.x, pos.z), pos + Vector3(0, 0, 8))


func _snap(type: String, parent: StructurePiece, off: Vector3) -> StructurePiece:
	var p := parent.global_position
	return _eval_place(type, {"collider": parent, "position": p + off, "normal": Vector3.UP}, p + Vector3(0, 0, 8))


func _put(type: String, pos: Vector3) -> StructurePiece:
	return _eval_place(type, _ray_down(pos.x, pos.z), pos + Vector3(0, 0, 6))


func _eval_place(type: String, aim: Dictionary, viewer: Vector3) -> StructurePiece:
	var ev := bs.evaluate(type, aim, viewer, 0.0)
	if not ev["ok"]:
		push_warning("%s 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, bool(ev.get("grounded", false)))


# --- 시점·대기 ---

func _hour(h: float) -> void:
	WorldTime.set_hour(h)
	world.get_node("EnvironmentController").apply_now()
	await _frames(2)


func _stand(pos: Vector3, target: Vector3) -> void:
	var cm: ChunkManager = world.get_node("ChunkManager")
	player.global_position = Vector3(pos.x, cm.gen.height(pos.x, pos.z) + 0.05, pos.z)
	player.velocity = Vector3.ZERO
	_look_at(target)


func _look_at(target: Vector3) -> void:
	var to := target - (player.global_position + Vector3.UP * EYE)
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length())


## 청크·길찾기가 다 올라올 때까지(최대 40초) 기다린 뒤 n프레임 더. 기다리는 동안은 3D를 그리지 않는다(소프트웨어 렌더러에서 느림).
func _settle(n: int) -> void:
	get_viewport().disable_3d = true
	var cm: ChunkManager = world.get_node("ChunkManager")
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 40000:
		await get_tree().process_frame
		if cm.wanted_chunks(player.global_position).all(func(c: Vector2i) -> bool: return cm.chunks.has(c) and cm.chunks[c].is_nav_on_map()):
			break
	await _frames(n)


func _physics(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _shot(shot_name: String) -> void:
	get_viewport().disable_3d = false
	await _frames(3)
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out_dir, shot_name])
	print("shot ", shot_name)
