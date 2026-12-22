## 건축 부품·도구 화면 확인용 캡처(개발용, 게임에 포함 안 됨): 평평한 땅에 등급별로 같은 집을 짓고, 설계도·망치 화면과 원형 메뉴를 찍는다.
## 실행: godot --path . --resolution 1280x720 res://tools/capture_pieces.tscn -- --out=/경로 [--only=house,menu] [--lang=en]
extends Node3D

const TIERS := ["twig", "wood", "stone", "metal", "steel"]

var out := "user://"
var only: PackedStringArray = []
var lang := "ko"
var bs: BuildingSystem
var player: Player
var ground: StaticBody3D
var cam: Camera3D


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7).split(",")
		elif a.begins_with("--lang="):
			lang = a.substr(7)
	Settings.set_value("language", lang)
	_scene()
	await get_tree().physics_frame
	if only.is_empty() or only.has("house"):
		for i in TIERS.size():
			_house(Vector3((i - 2) * 14.0, 0, 0), TIERS[i])
		await _shot_from(Vector3(-3, 7.5, 27), Vector3(0, 1.0, 0), "pieces_tiers", 68.0)
		await _shot_from(Vector3(-20, 5.5, 13), Vector3(-14, 2.0, 0), "pieces_wood", 60.0)
		await _shot_from(Vector3(8.5, 4.5, 12), Vector3(0, 2.0, -1), "pieces_stone", 62.0)
		await _shot_from(Vector3(20.5, 5.0, 12), Vector3(28, 2.0, -1), "pieces_steel", 62.0)
		await _shot_from(Vector3(-14, 9.5, -12), Vector3(-14, 1.0, 0), "pieces_back", 62.0)
	if only.is_empty() or only.has("menu"):
		await _menus()
	get_tree().quit()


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
	ground = StaticBody3D.new()
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(120, 1, 80)
	cs.shape = box
	cs.position.y = -0.5
	ground.add_child(cs)
	var mi := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(120, 80)
	mi.mesh = pm
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.36, 0.42, 0.27)
	mi.material_override = mat
	ground.add_child(mi)
	add_child(ground)
	bs = BuildingSystem.new()
	add_child(bs)
	add_child(FactorySystem.new())
	player = load("res://game/player/player.tscn").instantiate()
	player.use_device_input = false
	add_child(player)
	player.global_position = Vector3(0, 0.1, 30)
	cam = Camera3D.new()
	add_child(cam)


func _at(type: String, at: Vector3, yaw_deg: float, tier: String) -> StructurePiece:
	var t := tier if StructureDB.tiers_for(type).has(tier) else StructureDB.default_tier(type)
	return bs.place(type, Transform3D(Basis(Vector3.UP, deg_to_rad(yaw_deg)), at), 0.7, t)


## 부품을 골고루 쓴 집 한 채(앞이 +Z). 소켓 변환을 그대로 써서 놓는다.
func _house(o: Vector3, tier: String) -> void:
	o.y = 0.5
	var g := PieceShapes.G
	for x in 2:
		for z in 2:
			_at("foundation", o + Vector3(x * g, 0, z * g), 0, tier)
	# 왼쪽에 세모 토대와 세모 바닥·지붕
	var f := bs.pieces[bs.next_id - 4] as StructurePiece
	var tri := _socket("foundation_tri", f, Vector3(-1.5, 0, 0), tier)
	for e in PieceShapes.deck_edges(true):
		var at := tri.global_transform * e
		if at.origin.distance_to(f.global_position + Vector3(-1.5, 0, 0)) > 0.1:
			bs.place("window" if at.origin.z > f.global_position.z else "wall", at, 1.0, tier)
	_at("ramp", o + Vector3(0, 0, 1.5 * g), 0, tier)
	_at("foundation_steps", o + Vector3(g, 0, 1.5 * g), 0, tier)
	var h := PieceShapes.H
	_at("wall_frame", o + Vector3(0, 0, 1.5 * g), 0, tier)
	_at("double_door", o + Vector3(0, 0, 1.5 * g), 0, tier).set_open(true)
	_at("doorway", o + Vector3(g, 0, 1.5 * g), 0, tier)
	_at("door", o + Vector3(g - PieceShapes.DOOR_W * 0.5, 0, 1.5 * g), 0, tier)
	_at("window", o + Vector3(1.5 * g, 0, g), 90, tier)
	_at("wall", o + Vector3(1.5 * g, 0, 0), 90, tier)
	_at("wall", o + Vector3(0, 0, -0.5 * g), 180, tier)
	_at("window", o + Vector3(g, 0, -0.5 * g), 180, tier)
	_at("wall", o + Vector3(-0.5 * g, 0, g), -90, tier)
	_at("wall", o + Vector3(-0.5 * g, 0, 0), -90, tier)
	_at("stairs_u", o + Vector3(g, 0, 0), 180, tier)
	_at("floor", o + Vector3(0, h, 0), 0, tier)
	_at("floor", o + Vector3(0, h, g), 0, tier)
	_at("floor", o + Vector3(g, h, g), 0, tier)
	_at("floor_frame", o + Vector3(g, h, 0), 0, tier)
	bs.place("roof_tri", Transform3D(tri.global_basis, tri.global_position + Vector3(0, h, 0)) * Transform3D(Basis(Vector3.UP, TAU / 3.0), Vector3.ZERO), 1.0, tier)
	# 2층: 난간·반벽, 뒤쪽 지붕
	for x in 2:
		_at("wall_low", o + Vector3(x * g, h, 1.5 * g), 0, tier)
	_at("wall_half", o + Vector3(-0.5 * g, h, 0), -90, tier)
	_at("wall_half", o + Vector3(1.5 * g, h, 0), 90, tier)
	_at("wall_half", o + Vector3(0, h, -0.5 * g), 180, tier)
	_at("wall_half", o + Vector3(g, h, -0.5 * g), 180, tier)
	for x in 2:
		_at("roof", o + Vector3(x * g, h + PieceShapes.HALF_H, 0), 0, tier)
	_at("stairs_spiral", o + Vector3(2.4 * g, -0.45, 1.2 * g), 0, tier)
	_at("spikes", o + Vector3(2.4 * g, -0.5, -0.2 * g), 30, tier)


func _socket(child: String, parent: StructurePiece, near: Vector3, tier: String) -> StructurePiece:
	var best := Transform3D()
	var d := INF
	for s: Dictionary in StructureDB.sockets(parent.type, child):
		var xf: Transform3D = parent.global_transform * (s["xform"] as Transform3D)
		if xf.origin.distance_to(parent.global_position + near) < d:
			d = xf.origin.distance_to(parent.global_position + near)
			best = xf
	return bs.place(child, best, 0.7, tier)


func _menus() -> void:
	player.camera.make_current()
	var hud: Node = load("res://game/ui/hud.gd").new()
	add_child(hud)
	player.inventory.add_item("building_plan", 1)
	player.inventory.add_item("hammer", 1)
	player.inventory.add_item("wood", 120)
	player.inventory.add_item("stone", 20)
	GameCommands.request_equip(player, "building_plan")
	player.head.rotation.x = -0.22
	player.global_position = Vector3(-14, 0.1, 15)
	player.rotation.y = 0.0
	player.build.select_type("foundation_tri")
	await _wait(40)
	await _save("menu_ghost")
	player.build.open_menu()
	player.build.menu.point_at(StructureDB.menu.find("stairs_u"))
	await _save("menu_plan")
	player.build.set_category(1)
	player.build.open_menu()
	player.build.menu.point_at(StructureDB.machine_menu.find("workbench"))
	await _save("menu_machines")
	player.build.menu.close()
	GameCommands.request_equip(player, "hammer")
	if bs.pieces.is_empty():
		_house(Vector3(-14, 0, 0), "wood")
	player.global_position = Vector3(-18.5, 0.1, 6.5)
	player.head.rotation.x = 0.05
	player.rotation.y = -0.62
	await _wait(40)
	await _save("menu_hammer_target")
	player.build.open_menu()
	player.build.menu.point_at(1)
	await _save("menu_hammer")


func _wait(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


func _shot_from(at: Vector3, look: Vector3, name: String, fov: float) -> void:
	cam.make_current()
	cam.fov = fov
	cam.look_at_from_position(at, look)
	await _save(name)


func _save(name: String) -> void:
	for i in 3:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png(out.path_join(name + ".png"))
	print("저장: ", name)
