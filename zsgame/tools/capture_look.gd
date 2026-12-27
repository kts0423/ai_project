## 화면 배치 확인용 캡처(개발용, 게임에 포함 안 됨): 나침반·생존 수치·상태 줄·창·웅크리기·설정.
## 실행: godot --path . res://tools/capture_look.tscn -- --only=field,status --out=/경로
extends Node

var out_dir := "user://captures"
var only: PackedStringArray = []


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg.begins_with("--only="):
			only = arg.substr(7).split(",")
	DirAccess.make_dir_recursive_absolute(out_dir)
	Settings.reset_to_defaults()
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(10.0)
	WorldTime.force_weather("clear")
	if only.has("settings"):
		var menu: Control = load("res://game/ui/main_menu.tscn").instantiate()
		add_child(menu)
		menu._on_settings()
		await _shot("settings", 6)
		menu.queue_free()
		if only.size() == 1:
			get_tree().quit()
			return
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	var player: Player = world.get_node("Player")
	player.use_device_input = false
	var hud := world.get_node("HUD")
	hud.debug_visible = false
	hud._debug.visible = false
	for e: Array in [["rifle", 1], ["stone_pickaxe", 1], ["building_plan", 1], ["bandage", 3], ["rifle_ammo", 40], ["wood", 230], ["stone", 90]]:
		player.inventory.add_item(e[0], e[1])
	GameCommands.items.request_equip(player, "rifle")
	player.rotation.y = deg_to_rad(-32)
	player.head.rotation.x = -0.04
	world.get_node("EnvironmentController").apply_now()
	for i in 60 if only.size() == 1 else 240:
		await get_tree().physics_frame
	if only.has("field"):
		await _shot("field")
	for place: String in ["sun", "forest", "hills", "beach", "dusk", "low"]:
		if only.has(place):
			await _view(world, player, hud, place)
	for id: String in ["rifle", "shotgun", "smg", "pistol", "iron_axe", "iron_pickaxe", "stone_axe", "sniper_rifle", "knife", "barbed_bat", "spear"]:
		if only.has("hold_" + id):
			hud._help_left = 0.0
			if player.equipped_id != id:  # 이미 들고 있으면 다시 누르지 않는다(내려놓게 됨)
				player.inventory.add_item(id, 1)
				GameCommands.items.request_equip(player, id)
			player.rotation.y = deg_to_rad(150)
			for i in 40:
				await get_tree().physics_frame
			await _shot("hold_" + id)
	if only.has("rocks"):
		await _rocks(world, player, hud)
	if only.has("fov90"):
		Settings.set_value("fov", 90.0)
		await _shot("fov90")
		Settings.set_value("fov", 75.0)
	if only.has("status"):
		hud._help_left = 0.0
		player.stats.health = 62.0
		player.stats.thirst = 38.0
		player.stats.hunger = 14.0
		player.stats.stamina = 45.0
		player.stats.bleeding = true
		player.stats.fractures["leg"] = {"left": 1.0, "splint": false}
		EventBus.harvested.emit("wood", 40, false)
		EventBus.harvested.emit("stone", 12, true)
		await _shot("status")
	if only.has("crouch"):
		player.crouch_input = true
		for i in 60:
			await get_tree().physics_frame
		await _shot("crouch")
		player.crouch_input = false
	if only.has("inventory"):
		hud.set_inventory_open(true)
		await _shot("inventory")
		hud.set_crafting_open(true)
		await _shot("crafting")
	get_tree().quit()


## 풍경 보기: 자리를 찾아 옮기고 둘레 청크와 풀이 다 올라올 때까지 기다린 뒤 찍는다.
func _view(world: Node3D, player: Player, hud: Node, place: String) -> void:
	hud._help_left = 0.0
	var cm: ChunkManager = world.get_node("ChunkManager")
	var at := player.global_position
	if place == "dusk":
		WorldTime.set_hour(17.4)
	if place == "low":
		Settings.set_value("quality", "low")
	if place in ["forest", "hills", "beach"]:
		var best := INF
		for i in 90:
			for j in 90:
				var x := at.x + (i - 45) * 16.0
				var z := at.z + (j - 45) * 16.0
				var d := Vector2(x - at.x, z - at.z).length()
				if d < best and cm.gen.biome(x, z) == place and cm.gen.biome(x + 14, z) == place and cm.gen.biome(x - 14, z + 9) == place and cm.gen.slope(x, z) < 0.3:
					best = d
					player.global_position = Vector3(x, cm.gen.height(x, z) + 0.1, z)
	cm.load_around_now(player.global_position, 2)
	player.rotation.y = deg_to_rad({"sun": 150.0, "hills": 60.0, "beach": 200.0}.get(place, -32.0))
	player.velocity = Vector3.ZERO
	world.get_node("EnvironmentController").apply_now()
	for i in 90:
		await get_tree().physics_frame
	while world._grass_near_built() == 0:
		await get_tree().process_frame
	await _shot(place, 3)
	Settings.reset_to_defaults()
	WorldTime.set_hour(10.0)


## 바위·광맥·덤불을 앞에 늘어놓고 찍는다.
func _rocks(world: Node3D, player: Player, hud: Node) -> void:
	hud._help_left = 0.0
	player.set_equipped("")
	player.rotation.y = 0.0
	player.head.rotation.x = -0.12
	var cm: ChunkManager = world.get_node("ChunkManager")
	var seen := {}
	for i in 200:  # 종류마다 모양 세 가지가 모두 나올 때까지 id를 바꿔 본다
		var kind: String = ["rock", "iron", "sulfur"][i % 3]
		var vi := ModelLibrary.variant_index("cap_%d" % i, 3)
		if seen.has([kind, vi]):
			continue
		seen[[kind, vi]] = true
		var n := ResourceNode.new()
		n.node_id = "cap_%d" % i
		n.kind = kind
		var x := player.global_position.x + (vi - 1) * 2.7
		var z := player.global_position.z - 3.6 - (i % 3) * 2.4
		world.add_child(n)
		n.global_position = Vector3(x, cm.gen.height(x, z), z)
	for i in 20:
		await get_tree().physics_frame
	await _shot("rocks")


func _shot(name_: String, frames := 4) -> void:
	for i in frames:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/look_%s.png" % [out_dir, name_])
	print("shot ", name_)
