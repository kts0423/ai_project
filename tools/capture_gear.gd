## 옷·방어구 확인용 캡처(개발용, 게임에 포함 안 됨): 인벤토리 옆 "입은 것" 창과, 입은 것에 따라 바뀌는 1인칭 손.
## 실행: godot --path . res://tools/capture_gear.tscn -- --out=/경로 [--lang=en]
extends Node3D

const SETS := {
	"bare": [],
	"warm": ["beanie", "padded_jacket", "padded_pants", "work_gloves", "work_boots"],
	"rain": ["hard_hat", "raincoat", "padded_pants", "work_gloves", "work_boots"],
	"plate": ["metal_helmet", "metal_vest", "metal_bracers", "metal_leg_guards", "work_boots"],
}

var out := "user://captures"


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out = arg.substr(6)
		elif arg.begins_with("--lang="):
			Settings.set_value("language", arg.substr(7))
	DirAccess.make_dir_recursive_absolute(out)
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.5, 0.57, 0.62)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.7, 0.75, 0.8)
	env.ambient_light_energy = 0.6
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-50, 40, 0)
	add_child(sun)
	var floor_body := StaticBody3D.new()
	var shape := CollisionShape3D.new()
	shape.shape = WorldBoundaryShape3D.new()
	floor_body.add_child(shape)
	add_child(floor_body)
	var player: Player = load("res://game/player/player.tscn").instantiate()
	player.use_device_input = false
	add_child(player)
	var hud: CanvasLayer = load("res://game/ui/hud.gd").new()
	add_child(hud)
	hud.debug_visible = false
	hud.get_node("Root/Debug").visible = false
	for item: Array in [["pistol", 1], ["wood_club", 1], ["bandage", 4], ["canned_food", 3], ["water_bottle", 2], ["repair_kit", 2], ["wood", 80], ["cloth", 24], ["metal_plate", 9], ["wood_vest", 1], ["raincoat", 1]]:
		player.inventory.add_item(item[0], item[1])
	await get_tree().physics_frame
	for look: String in SETS:
		for slot in WornGear.SLOTS:
			player.gear.take_off(slot)
		for i in SETS[look].size():
			var id: String = SETS[look][i]
			player.gear.put_on({"id": id, "dur": int(ItemDB.get_max_durability(id) * [0.92, 0.61, 0.17, 0.78, 1.0][i])})
		for held: String in ["", "wood_club", "pistol"]:
			player.set_equipped(held)
			await _shot("hand_%s_%s" % [look, held if not held.is_empty() else "fists"], 30)
		hud.set_inventory_open(true)
		if look == "bare":
			hud.bag.inv_list.select(player.inventory.first_slot_of("wood_vest"))
			hud.bag._refresh_inv_detail()
		else:
			hud.bag.gear_panel.list.select(1)
			hud.bag._refresh_inv_detail()
		await _shot("inv_" + look, 4)
		hud.set_inventory_open(false)
	get_tree().quit()


func _shot(shot_name: String, wait: int) -> void:
	for i in wait:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png(out.path_join(shot_name + ".png"))
