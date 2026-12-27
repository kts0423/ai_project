## 볼거리 기록 화면 확인용(개발용, 게임에 포함 안 됨): 진짜 섬에서 감시탑을 걸어 올라 둘러보고, 쪽지를 읽어 지도를 열고, 숨긴 상자를 찾아간다.
## 실행: godot --path . res://tools/capture_places.tscn -- --out=/경로 [--lang=en]
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var cm: ChunkManager
var hud: Node


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg.begins_with("--lang="):
			Settings.set_value("language", arg.substr(7))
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
	hud = world.get_node("HUD")
	EventBus.notification.connect(func(t: String) -> void: print("알림: ", t))
	get_viewport().disable_3d = true
	await _run()
	Sfx.quit_game(0)


func _run() -> void:
	var places := PlaceSystem.find(get_tree())
	var f: Dictionary = cm.gen.atlas.places().filter(func(e: Dictionary) -> bool: return e["kind"] == "fire_tower")[2]
	await _go(f["xform"] * Vector3(0, 0.2, 5.0))
	await _wait(60)
	var scope: Lookout = null
	for n: Node in world.find_children("*", "StaticBody3D", true, false):
		if n is Lookout and n.place == f["id"]:
			scope = n
	player.global_position = scope.global_position + (f["xform"] as Transform3D).basis * Vector3(0, 0.05, 1.0)
	player.rotation.y = f["yaw"]
	await _wait(20)
	print("둘러봄: ", GameCommands.sites.request_lookout(player, scope))
	player.inventory.add_item("stash_note", 1)
	for i in player.inventory.slots.size():
		if player.inventory.slots[i] != null and player.inventory.slots[i]["id"] == "stash_note":
			print("쪽지: ", GameCommands.items.request_use_slot(player, i))
			break
	await _wait(40)
	await _shot("places_top")
	hud.set_map_open(true)
	hud.map_screen.view.finish_now()
	await _wait(20)
	await _shot("places_map")
	hud.map_screen.view.zoom_at(hud.map_screen.view.size * 0.5, 2.6)
	hud.map_screen.refresh()
	await _wait(4)
	await _shot("places_map_near")
	hud.set_map_open(false)
	var at: Vector2 = places.stashes.values()[0]["at"]
	await _go(Vector3(at.x, cm.gen.height(at.x, at.y) + 0.2, at.y + 3.2))
	player.rotation.y = 0.0
	player.head.rotation.x = -0.35
	await _wait(60)
	await _shot("places_stash")
	var box: LootContainer = places._nodes.values()[0]
	print("숨긴 물건: ", GameCommands.gather.request_loot(player, box), " 남은 표시 ", places.stashes.size(), " 상자 안 ", box.items)


func _go(p: Vector3) -> void:
	cm.load_around_now(p, 1)
	player.global_position = p
	player.velocity = Vector3.ZERO
	await _wait(3)


func _wait(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


func _shot(n: String) -> void:
	get_viewport().disable_3d = false
	for i in 5:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out_dir, n])
	get_viewport().disable_3d = true
	print("shot ", n)
