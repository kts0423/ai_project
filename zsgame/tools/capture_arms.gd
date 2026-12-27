## 총 부착물·석궁·던진 창을 실제 섬에서 확인하는 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . --resolution 1280x720 res://tools/capture_arms.tscn -- --out=/폴더 [--only=aim|guns|throw|bag|spear|tech]
extends Node

var out := "/tmp/cap"
var only := ""
var player: Player
var world: Node3D


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7)
	Settings.reset_to_defaults()
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(11.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.set("autosave_sec", 0.0)
	world.get_node("ZombieSpawner").enabled = false
	(world.get_node("RaidDirector") as RaidDirector).enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0)
	for id: String in ["rifle", "smg", "pistol", "shotgun", "crossbow", "spear", "suppressor", "sight_reddot", "sight_scope", "mag_extended"]:
		player.inventory.add_item(id, 1 if ItemDB.get_part(id).is_empty() else 4)
	for id: String in ["rifle_ammo", "pistol_ammo", "bolt_iron", "bolt_wood"]:
		player.inventory.add_item(id, 20)
	await _wait(60)
	for part: String in ["aim", "guns", "throw", "bag", "spear", "tech"]:
		if only.is_empty() or only == part:
			await call("_do_" + part)
	print("DONE")
	get_tree().quit()


func _hold(id: String, parts: Array) -> void:
	player.set_equipped("")
	for p: String in parts:
		GameCommands.combat.request_fit(player, id, p)
	player.set_equipped(id)
	player.arms.set_mag(id, int(player.arms.held_gun()["magazine"]))


func _do_guns() -> void:
	player.inventory.add_item("sniper_rifle", 1)
	for id: String in ["pistol", "smg", "shotgun", "sniper_rifle"]:
		_hold(id, ["suppressor", "sight_reddot", "mag_extended"])
		player.aiming.held = false
		await _wait(50)
		await _shot("arm_%s_hip" % id)
		player.aiming.held = true
		await _wait(50)
		await _shot("arm_%s_dot" % id)


func _do_throw() -> void:
	player.aiming.held = true
	player.set_equipped("spear")
	await _wait(50)
	await _shot("arm_spear_up")


func _do_aim() -> void:
	player.head.rotation.x = -0.05
	_hold("rifle", ["suppressor", "sight_reddot", "mag_extended"])
	await _wait(40)
	await _shot("arm_rifle_hip")
	player.aiming.held = true
	await _wait(50)
	await _shot("arm_rifle_dot")
	GameCommands.combat.request_fit(player, "rifle", "sight_scope")
	await _wait(50)
	await _shot("arm_rifle_scope")
	player.arms.loaded_bolt = "bolt_iron"
	_hold("crossbow", ["sight_reddot"])
	player.aiming.held = false
	await _wait(50)
	await _shot("arm_crossbow_hip")
	player.aiming.held = true
	await _wait(50)
	await _shot("arm_crossbow_dot")
	player.aiming.held = false


func _do_bag() -> void:
	_hold("rifle", ["suppressor", "sight_reddot"])
	var hud: Node = get_tree().get_first_node_in_group("hud")
	hud.set_inventory_open(true)
	await _wait(5)
	hud.bag.inv_list.select(player.inventory.first_slot_of("rifle"))
	hud.bag._refresh_inv_detail()
	await _wait(5)
	await _shot("arm_bag_gun")
	hud.bag.inv_list.select(player.inventory.first_slot_of("suppressor"))
	hud.bag._refresh_inv_detail()
	await _wait(5)
	await _shot("arm_bag_part")
	hud.set_inventory_open(false)


func _do_spear() -> void:
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	var ahead := player.global_position + player.global_basis * Vector3(0, 0, -4.0)
	var cm: ChunkManager = world.get_node("ChunkManager")
	ahead.y = cm.gen.height(ahead.x, ahead.z) + 0.05
	var z := sp.spawn("brute", ahead, 12)
	z.set_physics_process(false)
	z.face(player.global_position)
	await _wait(20)
	_look(z.global_position + Vector3.UP * 1.2)
	player.set_equipped("spear")
	player.aiming.amount = 1.0
	print("HURL ", GameCommands.combat.request_hurl(player))
	await _wait(30)
	player.arms.loaded_bolt = "bolt_iron"
	_hold("crossbow", [])
	player.head.rotation.x += 0.05
	player.attack_cooldown_left = 0.0
	print("BOLT ", player.arms.try_shoot(), " ", z.lodged)
	await _wait(30)
	player.set_equipped("")
	print("LODGED ", z.lodged, " hp ", z.health)
	var from := player.global_position  # 옆에서 봐야 꽂힌 모습이 보인다
	player.global_position = z.global_position + Vector3(-1.9, 0.1, 1.3)
	_look(z.global_position + Vector3.UP * 1.1)
	await _wait(15)
	await _shot("arm_spear_zombie")
	player.global_position = from
	player.rotation.y = 0.0
	await _wait(5)
	z.deactivate()
	player.head.rotation.x = -0.45
	var drops := get_tree().get_first_node_in_group("dynamic_pickups_root")
	player.inventory.add_item("spear", 1)
	player.set_equipped("spear")
	player.attack_cooldown_left = 0.0
	player.stats.stamina = 100.0
	GameCommands.combat.request_hurl(player)
	await _wait(40)
	print("GROUND ", drops.get_children().filter(func(p: Pickup) -> bool: return p.stuck).size())
	var at: Vector3 = drops.get_children().filter(func(p: Pickup) -> bool: return p.stuck)[0].global_position
	player.global_position = at + Vector3(-1.8, 0.1, 0.2)
	_look(at + Vector3.UP * 0.4)
	await _wait(15)
	await _shot("arm_spear_ground")


func _look(at: Vector3) -> void:
	var to := at - player.get_eye_position()
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length())


func _do_tech() -> void:
	player.tech.start_new()  # 새 게임처럼 연구가 켜진 상태
	var hud: Node = get_tree().get_first_node_in_group("hud")
	hud.set_crafting_open(true)
	hud._craft_panel.open(player, null, true)
	await get_tree().create_timer(3.0).timeout
	hud._research_list.select("gun_parts")
	await get_tree().create_timer(3.0).timeout
	await _shot("arm_tech")


func _wait(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


func _shot(title: String) -> void:
	await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out, title])
	print("shot ", title)
