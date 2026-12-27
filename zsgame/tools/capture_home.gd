## 광맥 채굴기·가구를 놓은 집 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_home.tscn -- --out=/경로 [--lang=en]
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var cm: ChunkManager
var bs: BuildingSystem
var fs: FactorySystem
var hud: Node


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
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
	await _vein_drill()
	await _home()
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	Sfx.quit_game(0)


## 섬에서 가장 가까운 진짜 철·유황 광맥을 찾아 채굴기를 놓고 30초를 돌린다.
func _vein_drill() -> void:
	var vein: ResourceNode = null
	for ring in range(0, 9):
		cm.load_around_now(Vector3(ring * 90.0, 0, 0), 1)
		await _frames(4)
		for n in world.find_children("*", "ResourceNode", true, false):
			var node := n as ResourceNode
			if MachineDB.get_def("ore_drill")["vein"]["kinds"].has(node.kind) and (vein == null or node.global_position.length() < vein.global_position.length()):
				vein = node
		if vein != null:
			break
	if vein == null:
		print("[home] 광맥을 못 찾음")
		return
	var at := vein.global_position
	_place(at + Vector3(0, 0, 11), at, -0.1)
	await _settle(20)
	var drill: StructurePiece = null
	var gen: StructurePiece = null
	for i in 12:
		var dir := Vector3.FORWARD.rotated(Vector3.UP, i * TAU / 12.0)
		if drill == null:
			drill = _put("ore_drill", at + dir * 3.5, 0.0)
		elif gen == null:
			gen = _put("generator", at + dir * 6.0, 0.0)
	if drill == null or gen == null:
		print("[home] 놓을 자리가 없음 ", drill, gen)
		return
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 40)
	await _frames(60)
	for i in 30:
		fs.advance(1.0)
	var m := fs.sim.get_machine(drill.piece_id)
	print("[home] 광맥 %s %s 채굴기 상태=%s 캔 것=%s" % [vein.kind, at.round(), m.status, m.outputs])
	_place(at + Vector3(3, 0, 8), at + Vector3.UP, -0.02)
	await _frames(20)
	await _shot("hm_01_drill")


## 진짜 땅 위에 돌집을 짓고 가구를 놓은 뒤 안에 선다.
func _home() -> void:
	var o := Vector3(-8.0, 0.0, 8.0)
	cm.load_around_now(o, 1)
	o.y = cm.gen.height(o.x, o.z) + 0.6
	var g := PieceShapes.G
	for x in 2:
		for z in 2:
			var p := o + Vector3(x * g, 0, z * g)
			bs.place("foundation", Transform3D(Basis(), p), 1.0, "stone", 0, true)
	for i in 2:
		_wall("wall", o + Vector3(i * g, 0, -0.5 * g), 180)
		_wall("window" if i == 0 else "wall", o + Vector3(-0.5 * g, 0, i * g), -90)
		_wall("wall", o + Vector3(1.5 * g, 0, i * g), 90)
		_wall("wall" if i == 0 else "doorway", o + Vector3(i * g, 0, 1.5 * g), 0)
	for x in 2:
		for z in 2:
			_wall("floor", o + Vector3(x * g, PieceShapes.H, z * g), 0)
	await get_tree().physics_frame
	await get_tree().physics_frame
	var bed: StructurePiece = null
	var hearth: StructurePiece = null
	for it: Array in [["rug", 1.53, 1.75, 0], ["fireplace", 1.53, -0.95, 0], ["bed", -0.7, 0.2, 0], ["sofa", 3.9, 1.4, -90], ["table", 1.53, 1.75, 0], ["chair", 0.25, 1.75, -90], ["shelf", 3.6, -1.0, 0], ["planter", 0.1, -1.0, 0], ["lantern", 4.0, 3.2, 0]]:
		var at := o + Vector3(it[1], 0, it[2])
		var piece := _put_in(str(it[0]), at, deg_to_rad(float(it[3])))
		if it[0] == "bed":
			bed = piece
		elif it[0] == "fireplace":
			hearth = piece
	if hearth != null:
		fs.sim.insert(fs.sim.get_machine(hearth.piece_id), "wood", 20)
	WorldTime.set_hour(18.5)
	world.get_node("EnvironmentController").apply_now()
	player.global_position = o + Vector3(2.6, 0.05, 3.7)
	player.velocity = Vector3.ZERO
	player.rotation.y = 0.3
	player.head.rotation.x = -0.22
	await _frames(90)
	print("[home] 아늑함=%.0f 푹쉼=%.0f 온기=%.0f 지붕=%s" % [player.stats.comfort, player.stats.rested, fs.warmth_at(player.global_position), player.stats.is_home()])
	await _shot("hm_02_home")
	if bed != null:
		GameCommands.rest.set_home_bed(player, bed)
		player.waking.respawn_after_death()
		await _frames(60)
		print("[home] 침대에서 일어난 자리 차이=%s 바닥에 섬=%s" % [player.global_position - bed.global_position, player.is_on_floor()])


func _wall(type: String, at: Vector3, yaw_deg: float) -> void:
	bs.place(type, Transform3D(Basis(Vector3.UP, deg_to_rad(yaw_deg)), at), 1.0, "stone" if StructureDB.tiers_for(type).has("stone") else "")


## 집 안에 가구를 놓는다(천장 아래에서 내려 쏨). 게임과 같은 배치 검사를 거친다.
func _put_in(type: String, at: Vector3, yaw: float) -> StructurePiece:
	var q := PhysicsRayQueryParameters3D.create(at + Vector3.UP * 2.2, at + Vector3.DOWN * 2.0, 1 | 16)
	var hit := player.get_world_3d().direct_space_state.intersect_ray(q)
	if hit.is_empty():
		print("[home] %s: 바닥 없음" % type)
		return null
	var ev := bs.placer.evaluate(type, {"collider": hit["collider"], "position": hit["position"], "normal": hit["normal"]}, at + Vector3(0, 1.6, 2.0), yaw)
	if not ev["ok"]:
		print("[home] %s: %s" % [type, ev["reason"]])
		return null
	var piece := bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])
	return piece


## 땅 위에 기계를 놓는다(바로 위에서 내려 쏜 광선으로 땅을 찾음).
func _put(type: String, at: Vector3, yaw: float) -> StructurePiece:
	var space := player.get_world_3d().direct_space_state
	var q := PhysicsRayQueryParameters3D.create(at + Vector3.UP * 60.0, at + Vector3.DOWN * 60.0, 1)
	var hit := space.intersect_ray(q)
	if hit.is_empty():
		return null
	var aim := {"collider": hit["collider"], "position": hit["position"], "normal": hit["normal"]}
	var ev := bs.placer.evaluate(type, aim, hit["position"] + Vector3(0, 1.6, 5.0), yaw)
	if not ev["ok"]:
		print("[home] %s: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])


func _place(pos: Vector3, look_at_pos: Vector3, pitch: float) -> void:
	cm.load_around_now(pos, 1)
	pos.y = cm.gen.height(pos.x, pos.z)
	player.global_position = pos + Vector3.UP * 0.05
	player.velocity = Vector3.ZERO
	var to := look_at_pos - pos
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = pitch


func _settle(min_frames := 90) -> void:
	await _frames(min_frames)
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 30000:
		var all := true
		for w in cm.wanted_chunks(player.global_position):
			all = all and cm.chunks.has(w)
		if all:
			break
		await get_tree().process_frame
	await _frames(10)


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _shot(name: String) -> void:
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png("%s/%s.png" % [out_dir, name])
