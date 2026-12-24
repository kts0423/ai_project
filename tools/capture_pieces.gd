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
	if only.has("decor"):
		await _decor()
	if only.has("storage"):
		await _storage()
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
	GameCommands.items.request_equip(player, "building_plan")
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
	player.build.menu.point_at(StructureDB.home_menu.find("workbench"))
	await _save("menu_machines")
	player.build.menu.close()
	GameCommands.items.request_equip(player, "hammer")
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


## 등급·겉면·색을 늘어놓은 벽과, 칠한 가구, 색을 고르는 메뉴.
func _decor() -> void:
	var y := 0
	var colors := DecorDB.color_ids()
	for tier: String in ["wood", "stone", "metal", "steel"]:
		var x := 0
		for f: String in [""] + DecorDB.finishes_for(tier):
			for c: String in ["", "white", colors[(x * 3 + y * 5) % colors.size()]]:
				_at("wall", Vector3(-24.0 + x * 3.05, y * 3.05, -6), 0, tier).set_decor(f, c)
				x += 1
		y += 1
	await _shot_from(Vector3(-3, 6, 9), Vector3(-3, 6, -6), "decor_walls", 72.0)
	var i := 0
	for type: String in ["storage", "storage_big", "shelf", "stove", "chair", "table", "rug", "sofa", "planter", "bed"]:
		for k in 3:
			var p := bs.place(type, Transform3D(Basis(Vector3.UP, PI), Vector3(-11 + i * 2.4, 0, 14 - k * 2.4)), 1.0, "", 0, true)
			p.set_decor("", ["", "white", colors[(i + 5) % colors.size()]][k])
		i += 1
	await _shot_from(Vector3(0, 5.5, 23), Vector3(0, 0.2, 11), "decor_furniture", 62.0)
	bs.clear_all()
	for tier: String in ["wood", "stone"]:
		var o := Vector3(-8 if tier == "wood" else 6, 0, 0)
		_house(o, tier)
	for p: StructurePiece in bs.pieces.values():
		if DecorDB.can_paint(p):
			var cls := StructureDB.piece_class(p.type)
			p.set_decor("plaster" if cls == "wall" and p.tier == "stone" else "", {"wall": "white" if p.tier == "stone" else "green", "roof": "red" if p.tier == "stone" else "black", "door": "teal"}.get(cls, ""))
	await _shot_from(Vector3(1, 5.5, 18), Vector3(0, 2.0, 0), "decor_houses", 62.0)
	bs.clear_all()
	_at("wall", Vector3(0, 0, 26.5), 0, "stone").set_decor("plaster", "teal")
	player.global_position = Vector3(0, 0.1, 30)
	player.camera.make_current()
	var hud: Node = load("res://game/ui/hud.gd").new()
	add_child(hud)
	player.inventory.add_item("paint_brush", 1)
	player.tech.start_new()
	GameCommands.items.request_equip(player, "paint_brush")
	await _wait(30)
	await _save("decor_brush")
	player.build.open_menu()
	player.build.menu.point_at(7)
	await _wait(3)
	await _save("decor_menu_color")
	player.build.menu.close()
	player.build.brush_finishes = true
	player.build.open_menu()
	player.build.menu.point_at(3)
	await _wait(3)
	await _save("decor_menu_finish")
	hud.queue_free()
	bs.clear_all()


## 갈래를 적은 보관함들과 보관함 창.
func _storage() -> void:
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var first: StructurePiece = null
	var boxes := [["storage", "food", "red", {"canned_food": 23, "water_bottle": 12, "potato": 40, "cooked_meat": 9}], ["storage", "ammo", "olive", {"pistol_ammo": 88}],
		["storage_big", "material", "", {"wood": 340, "stone": 210, "metal_plate": 45, "cloth": 31, "gear": 6, "wood_club": 1}], ["shelf", "medical", "white", {"bandage": 12, "antibiotics": 2}]]
	for i in boxes.size():
		var p := bs.place(boxes[i][0], Transform3D(Basis(Vector3.UP, PI), Vector3(-3 + i * 2.1, 0, 27)), 1.0, "", 0, true)
		p.set_decor("", boxes[i][2])
		var m := fs.sim.get_machine(p.piece_id)
		for item: String in boxes[i][3]:
			fs.sim.insert(m, item, boxes[i][3][item])
		m.keeps[boxes[i][1]] = true
		fs.refresh_sign(p.piece_id)
		if i == 2:
			first = p
	player.global_position = Vector3(1.0, 0.1, 29.6)
	player.camera.make_current()
	for e: Array in [["knife", 1], ["hammer", 1], ["bandage", 6], ["canned_food", 7], ["wood", 160], ["rifle_ammo", 30], ["work_boots", 1], ["paint_can", 2], ["scrap_metal", 90]]:
		player.inventory.add_item(e[0], e[1])
	var hud: Node = load("res://game/ui/hud.gd").new()
	add_child(hud)
	await _wait(30)
	await _save("storage_boxes")
	hud.desk.open_machine(first)
	hud.desk.storage_panel.store_list.select(0)
	hud.desk.storage_panel._show_detail()
	await _wait(5)
	await _save("storage_window")
	hud.desk.storage_panel._edit.button_pressed = true
	await _wait(5)
	await _save("storage_groups")
	hud.desk.storage_panel._edit.button_pressed = false
	hud.desk.storage_panel.buttons["around"].button_pressed = true
	await _wait(5)
	await _save("storage_around")
	hud.desk.close_machine()
	hud.queue_free()
	bs.clear_all()
