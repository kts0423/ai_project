## 채광·벌목 화면 확인용 캡처(개발용, 게임에 포함 안 됨): 광맥 모양·단계, 약점 표시, 쓰러지는 나무, 화로, 빠른 칸·획득 표시.
## 실행: godot --path . --resolution 1280x720 res://tools/capture_harvest.tscn -- --out=/경로 [--only=ore,mark,fall,furnace,prompt] [--lang=en]
extends Node3D

var out := "user://"
var only: PackedStringArray = []
var player: Player
var cam: Camera3D


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7).split(",")
		elif a.begins_with("--lang="):
			Settings.set_value("language", a.substr(7))
	_scene()
	await get_tree().physics_frame
	if _want("ore"):
		await _ores()
	if _want("mark"):
		await _marks()
	if _want("prompt"):
		await _prompts()
	if _want("fall"):
		await _fall()
	if _want("furnace"):
		await _furnace()
	get_tree().quit()


func _want(n: String) -> bool:
	return only.is_empty() or only.has(n)


func _scene() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.56, 0.66, 0.76)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.7, 0.76, 0.85)
	env.ambient_light_energy = 0.55
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-42, 32, 0)
	sun.light_energy = 1.2
	sun.shadow_enabled = true
	add_child(sun)
	var ground := StaticBody3D.new()
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(160, 1, 160)
	cs.shape = box
	cs.position.y = -0.5
	ground.add_child(cs)
	var mi := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(160, 160)
	mi.mesh = pm
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.36, 0.42, 0.27)
	mi.material_override = mat
	ground.add_child(mi)
	add_child(ground)
	add_child(BuildingSystem.new())
	add_child(FactorySystem.new())
	player = load("res://game/player/player.tscn").instantiate()
	player.use_device_input = false
	add_child(player)
	player.global_position = Vector3(0, 0.1, 40)
	var hud := CanvasLayer.new()
	hud.set_script(load("res://game/ui/hud.gd"))
	add_child(hud)
	cam = Camera3D.new()
	add_child(cam)


func _node(kind: String, id: String, pos: Vector3) -> ResourceNode:
	var n := ResourceNode.new()
	n.kind = kind
	n.node_id = id
	n.position = pos
	add_child(n)
	return n


func _ores() -> void:
	var made: Array[Node] = []
	var x := -7.5
	for kind: String in ["rock", "iron", "sulfur"]:
		var got := {}
		var i := 0
		while got.size() < 3 and i < 60:
			var id := "o%d" % i
			var v := ModelLibrary.variant_index(id, ResourceNode.visual_variants(kind).size())
			if not got.has(v):
				got[v] = true
				made.append(_node(kind, id, Vector3(x + got.size() * 2.4 - 2.4, 0, -got.size() * 1.6)))
			i += 1
		x += 6.6
	await _shot_from(Vector3(0, 3.0, 5.5), Vector3(0, 0.3, -3.0), "harvest_ores", 62.0)
	for n in made:
		n.free()


func _look_at(p: Vector3) -> void:
	var d := p - player.get_eye_position()
	player.rotation.y = atan2(-d.x, -d.z)
	player.head.rotation.x = atan2(d.y, Vector2(d.x, d.z).length())


func _marks() -> void:
	player.camera.current = true
	player.inventory.add_item("iron_axe", 1)
	player.inventory.add_item("iron_pickaxe", 1)
	player.inventory.add_item("building_plan", 1)
	player.inventory.add_item("bandage", 4)
	for e: Array in [["tree", "iron_axe", "t1"], ["iron", "iron_pickaxe", "o1"], ["sulfur", "stone_pickaxe", "o2"]]:
		player.inventory.add_item(e[1], 0 if player.inventory.count_item(e[1]) > 0 else 1)
		player.set_equipped(e[1])
		player.global_position = Vector3(0, 0.1, 1.9)
		player.velocity = Vector3.ZERO
		var n := _node(e[0], e[2], Vector3.ZERO)
		_look_at(Vector3(0, 1.35 if e[0] == "tree" else 0.6, 0))
		for i in 30:
			await get_tree().physics_frame
		player.stats.stamina = 100.0
		player.attack_cooldown_left = 0.0
		player.try_attack()
		for i in 60:
			await get_tree().physics_frame
		await _save("harvest_mark_%s" % e[0])
		n.free()


## 조준점의 상호작용 표시: 맨손·도구·먼 나무·못 캐는 광맥·총을 든 채·E로 모으는 덤불·바닥의 물건·작업대.
func _prompts() -> void:
	player.camera.current = true
	for e: Array in [["tree", "", 1.9, 1.35], ["rock", "stone_pickaxe", 1.9, 0.5], ["tree", "", 2.6, 1.35], ["iron", "", 1.9, 0.5], ["tree", "pistol", 1.9, 1.35], ["bush", "", 1.9, 0.5]]:
		if e[1] != "" and player.inventory.count_item(e[1]) == 0:
			player.inventory.add_item(e[1], 1)
		player.set_equipped(e[1])
		player.global_position = Vector3(0, 0.1, e[2])
		player.velocity = Vector3.ZERO
		var n := _node(e[0], "t1", Vector3.ZERO)
		_look_at(Vector3(0, e[3], 0))
		for i in 60:
			await get_tree().physics_frame
		await _save("prompt_%s_%s_%d" % [e[0], e[1], roundi(e[2] * 10)])
		n.free()
	player.set_equipped("")
	var bench: StructurePiece = (get_tree().get_first_node_in_group("building_system") as BuildingSystem).place("workbench", Transform3D(Basis(), Vector3.ZERO), 0.0)
	_look_at(Vector3(0, 0.7, 0))
	for i in 60:
		await get_tree().physics_frame
	await _save("prompt_workbench")
	bench.free()


func _fall() -> void:
	cam.current = true
	player.global_position = Vector3(0, 0.1, 3.2)
	var i := 0
	for x: float in [-9.0, 0.0, 9.0]:
		var n := _node("tree", "t%d" % i, Vector3(x, 0, 0))
		i += 1
		var vi := ModelLibrary.variant_index(n.node_id, ResourceNode.visual_variants("tree").size())
		n.felled.connect(func(r: ResourceNode, dir: Vector3) -> void:
			var cut := ResourceNode.cut_meshes("tree", vi)
			var stump := MeshInstance3D.new()
			stump.mesh = cut["bottom"]
			stump.position = r.position
			add_child(stump)
			FallingTree.spawn(self, cut["top"], r.position + Vector3(0, ResourceNode.STUMP_HEIGHT, 0), Basis(), dir))
		n.take_yield(n.capacity, Vector3(0.4, 0, -1).normalized())
	cam.global_position = Vector3(-3, 3.2, 12)
	cam.look_at(Vector3(0, 2.2, -1))
	cam.fov = 66.0
	for f: int in [40, 60, 40, 90]:
		for k in f:
			await get_tree().physics_frame
		await _save("harvest_fall_%d" % f if f != 40 else "harvest_fall_%d_%d" % [f, Engine.get_physics_frames() % 1000])
	cam.global_position = Vector3(2.0, 1.7, 2.2)
	cam.look_at(Vector3(0, 0.3, 0))
	await _save("harvest_stump")


func _furnace() -> void:
	var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem
	if bs == null:
		for c in get_children():
			if c is BuildingSystem:
				bs = c
	var p := bs.place("furnace", Transform3D(Basis(Vector3.UP, PI), Vector3(20, 0, 0)), 0.0)
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	fs.sim.insert(fs.sim.machines[p.piece_id], "wood", 5)
	for k in 60:
		await get_tree().physics_frame
	await _shot_from(Vector3(21.5, 1.8, 3.6), Vector3(20, 0.8, 0), "harvest_furnace", 55.0)


func _shot_from(from: Vector3, to: Vector3, name_: String, fov: float) -> void:
	cam.current = true
	cam.fov = fov
	cam.global_position = from
	cam.look_at(to)
	await _save(name_)


func _save(name_: String) -> void:
	for i in 3:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png(out.path_join(name_ + ".png"))
	print("shot ", name_)
