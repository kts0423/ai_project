## 물리 확인용 화면 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . --fixed-fps 60 --resolution 1280x720 res://tools/capture_physics.tscn -- --out=/경로 [--only=collapse,ragdoll,bomb,items,view] [--lang=en]
extends Node3D

var out_dir := "user://captures"
var only: PackedStringArray = []
var player: Player
var bs: BuildingSystem
var cam: Camera3D


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out_dir = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7).split(",")
		elif a.begins_with("--lang="):
			Settings.set_value("language", a.substr(7))
	DirAccess.make_dir_recursive_absolute(out_dir)
	seed(5)
	_stage()
	await _wait(5)
	for shot: String in ["collapse", "ragdoll", "bomb", "items", "view"]:
		if only.is_empty() or only.has(shot):
			await call("_shot_" + shot)
	Sfx.quit_game(0)


func _stage() -> void:
	var env := WorldEnvironment.new()
	env.environment = Environment.new()
	env.environment.background_mode = Environment.BG_COLOR
	env.environment.background_color = Color(0.55, 0.66, 0.76)
	env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.environment.ambient_light_color = Color(0.75, 0.8, 0.9)
	env.environment.ambient_light_energy = 0.7
	add_child(env)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-48, 35, 0)
	sun.shadow_enabled = true
	add_child(sun)
	var ground := StaticBody3D.new()
	ground.collision_layer = 1
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(120, 1, 120)
	cs.shape = box
	cs.position.y = -0.5
	ground.add_child(cs)
	var mi := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(120, 120)
	mi.mesh = plane
	var m := StandardMaterial3D.new()
	m.albedo_color = Color(0.36, 0.44, 0.27)
	mi.material_override = m
	ground.add_child(mi)
	add_child(ground)
	bs = BuildingSystem.new()
	add_child(bs)
	player = load("res://game/player/player.tscn").instantiate()
	player.use_device_input = false
	add_child(player)
	player.global_position = Vector3(0, 0.1, 9)
	cam = Camera3D.new()
	add_child(cam)
	cam.current = true
	var root: Node3D = load("res://game/world/dynamic_pickups.gd").new()
	root.name = "Pickups"
	add_child(root)


func _look(from: Vector3, at: Vector3) -> void:
	cam.global_position = from
	cam.look_at(at)


func _wait(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


func _snap(shot: String) -> void:
	get_viewport().disable_3d = false
	await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out_dir, shot])
	print("shot ", shot)
	get_viewport().disable_3d = true


func _house(at: Vector3, tier: String) -> Array[StructurePiece]:
	var out: Array[StructurePiece] = []
	for x in 2:
		out.append(bs.place("foundation", Transform3D(Basis(), at + Vector3(x * 3.0, 0.3, 0)), 0.5, tier))
	for x in 2:
		out.append(bs.place("wall" if x == 0 else "window", Transform3D(Basis(), at + Vector3(x * 3.0, 0.3, 1.5)), 1.0, tier))
		out.append(bs.place("wall", Transform3D(Basis(), at + Vector3(x * 3.0, 0.3, -1.5)), 1.0, tier))
		out.append(bs.place("floor", Transform3D(Basis(), at + Vector3(x * 3.0, 3.3, 0)), 1.0, tier))
		out.append(bs.place("wall", Transform3D(Basis(), at + Vector3(x * 3.0, 3.3, 1.5)), 1.0, tier))
	return out


func _shot_collapse() -> void:
	player.global_position = Vector3(0, 0.1, 12)
	var a := _house(Vector3(-6.5, 0, 0), "wood")
	var b := _house(Vector3(2.0, 0, 0), "stone")
	_look(Vector3(0.5, 3.4, 11), Vector3(0, 1.8, 0))
	await _wait(3)
	await _snap("collapse_0")
	for h: Array in [a, b]:
		for p: StructurePiece in h:
			if is_instance_valid(p) and p.is_inside_tree() and p.global_position.y < 1.0 and p.type != "foundation":
				p.apply_damage(99999.0, p.global_position + Vector3(0, 1, 3))
	for i in 5:
		await _wait([8, 16, 14, 25, 70][i])
		await _snap("collapse_%d" % (i + 1))
	print("bodies ", bs.debris.bodies.size())
	bs.clear_all()


func _shot_ragdoll() -> void:
	player.global_position = Vector3(0, 0.1, 5)
	_look(Vector3(0, 2.0, 5.2), Vector3(0, 0.7, 0))
	var list: Array[Zombie] = []
	var types := ["walker", "runner", "brute", "bloater", "screamer", "spitter"]
	for i in types.size():
		var z: Zombie = load("res://game/zombies/zombie.tscn").instantiate()
		add_child(z)
		z.activate(types[i] if not ZombieDB.get_type(types[i]).is_empty() else "walker", Vector3(-3.6 + i * 1.45, 0.02, -0.5), 11 + i)
		z.figure.set_shadow(true)
		list.append(z)
	await _wait(20)
	await _snap("ragdoll_0")
	for i in list.size():
		var z := list[i]
		z.set_meta("x", 1)
		z.exploded = true
		z.note_hit(z.global_position + Vector3(0.1, 1.3, 0.2), Vector3([0, 60, -90, 0, 120, 0][i], 40, [-260, -160, -520, 300, -300, -420][i]))
		z.take_damage(99999.0)
	for i in 4:
		await _wait([8, 14, 26, 120][i])
		await _snap("ragdoll_%d" % (i + 1))
	for z in list:
		z.queue_free()


func _shot_bomb() -> void:
	player.global_position = Vector3(0, 0.1, 8)
	var a := _house(Vector3(-1.5, 0, -5), "wood")
	a.clear()
	var list: Array[Zombie] = []
	for i in 6:
		var z: Zombie = load("res://game/zombies/zombie.tscn").instantiate()
		add_child(z)
		z.activate("walker", Vector3(-2.5 + i * 1.0, 0.02, -1.6 + (i % 2) * 1.0), 20 + i)
		z.set_physics_process(false)
		list.append(z)
	_look(Vector3(2.5, 2.4, 8.5), Vector3(0, 1.2, -2))
	await _wait(5)
	player.inventory.add_item("pipe_bomb", 1)
	GameCommands.items.request_equip(player, "pipe_bomb")
	var b := player.arms.try_throw()
	for z in list:
		z.set_physics_process(true)
		z.think_left = 99.0
	await _wait(12)
	await _snap("bomb_0")
	await get_tree().physics_frame
	b.freeze = true
	b.global_position = Vector3(0.2, 0.1, -2.2)
	b.fuse_left = 0.02
	for i in 5:
		await _wait([3, 4, 9, 20, 90][i])
		await _snap("bomb_%d" % (i + 1))
	for z in list:
		z.queue_free()
	bs.clear_all()


func _shot_items() -> void:
	var root := get_node("Pickups")
	var ids := ["wood", "stone", "canned_food", "pistol", "fire_axe", "water_bottle", "iron_ore", "shotgun", "bandage", "pipe_bomb", "gunpowder", "building_plan"]
	for i in ids.size():
		root.toss(ids[i], 3 if ItemDB.get_max_stack(ids[i]) > 1 else 1, Vector3(-1.5 + (i % 6) * 0.6, 1.2, -0.6 + (i / 6) * 0.9), Vector3(randf_range(-0.6, 0.6), 1.0, randf_range(-0.6, 0.6)))
	_look(Vector3(0, 1.7, 2.3), Vector3(0, 0.1, 0))
	await _wait(150)
	await _snap("items")


func _shot_view() -> void:
	cam.current = false
	player.camera.current = true
	player.global_position = Vector3(0, 0.05, 6)
	player.rotation.y = 0.0
	player.inventory.add_item("pipe_bomb", 3)
	if player.equipped_id != "pipe_bomb":
		GameCommands.items.request_equip(player, "pipe_bomb")
	await _wait(40)
	await _snap("view_bomb")
	player.arms.try_throw()
	await _wait(10)
	await _snap("view_throw")
