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
	GameCommands.request_equip(player, "rifle")
	player.rotation.y = deg_to_rad(-32)
	player.head.rotation.x = -0.04
	world.get_node("EnvironmentController").apply_now()
	for i in 240:
		await get_tree().physics_frame
	if only.has("field"):
		await _shot("field")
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


func _shot(name_: String, frames := 4) -> void:
	for i in frames:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/look_%s.png" % [out_dir, name_])
	print("shot ", name_)
