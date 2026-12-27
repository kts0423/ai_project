## 손에 든 무기 화면 확인용 캡처(개발용, 게임에 포함 안 됨): 무기마다 1인칭 화면, 사격 순간(총구 불꽃), 좀비 맞히기.
## 실행: godot --path . res://tools/capture_weapons.tscn -- --out=/경로 [--only=id,…]
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var sp: ZombieSpawner
var cm: ChunkManager
var weapons := ["pipe", "wood_club", "stone_axe", "knife", "fire_axe", "barbed_bat", "spear", "saw_bat", "pistol", "shotgun", "rifle", "smg"]


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg.begins_with("--only="):
			weapons = Array(arg.substr(7).split(","))
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(15.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	sp = world.get_node("ZombieSpawner")
	cm = world.get_node("ChunkManager")
	world.get_node("EnvironmentController").apply_now()
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0; player.stats.stamina = 100.0)
	await _frames(120)
	var base := Vector3(0, cm.gen.height(0, 0) + 0.05, 0)
	player.global_position = base
	player.rotation.y = 0.0
	player.head.rotation.x = 0.0
	player.sight.view_bob = false
	for id: String in weapons:
		player.inventory.add_item(id, 1)
	player.inventory.add_item("pistol_ammo", 24)
	player.inventory.add_item("shotgun_shell", 12)
	player.inventory.add_item("rifle_ammo", 10)
	player.inventory.add_item("pistol_ammo", 40)
	await _physics(5)
	for id: String in weapons:
		player.set_equipped(id)
		await _physics(25)
		await _shot("wq_%s" % id)
	# 사격 순간: 총구 불꽃(소프트웨어 렌더러는 프레임이 길어 시간을 느리게)
	var z := sp.spawn("walker", Vector3(0, cm.gen.height(0, -6) + 0.1, -6), 7)
	z._set_state(Zombie.State.IDLE)
	z.idle_left = 1e9
	z.think_left = 1e9
	z.face(base)
	for id: String in weapons.filter(func(w: String) -> bool: return ItemDB.is_gun(w)):
		player.set_equipped(id)
		player.arms.set_mag(id, int(ItemDB.get_gun(id)["magazine"]))
		player.attack_cooldown_left = 0.0
		await _physics(25)
		Engine.time_scale = 0.05
		var r := player.arms.try_shoot()
		player.arms._muzzle_light_left = 1e9  # 캡처: 불꽃을 찍을 때까지 켜 둔다(소프트웨어 렌더러는 프레임이 길어 0.06초가 금방 지남)
		print("SHOT ", id, " ", r)
		await _frames(2)
		var mp := player.arms.get_muzzle_position()
		print("FLASH ", player.arms.is_muzzle_flash_visible(), " muzzle=", mp, " screen=", player.camera.unproject_position(mp), " behind=", player.camera.is_position_behind(mp), " fx=", Fx.burst_count.get("muzzle", 0))
		await _shot("wq_fire_%s" % id)
		player.arms._muzzle_light_left = 0.01
		Engine.time_scale = 1.0
		await _physics(30)
	await _shot("wq_hud")
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	Sfx.quit_game(0)


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _physics(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


func _shot(name: String) -> void:
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png("%s/%s.png" % [out_dir, name])
	print("shot ", name)
