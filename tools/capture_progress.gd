## 진행 요소 화면 확인용 캡처(개발용, 게임에 포함 안 됨): 작업대·모닥불, 밤의 모닥불, 연구 창, 첫 목표, 잠긴 건축 메뉴.
## 실행: godot --path . res://tools/capture_progress.tscn -- --out=/경로
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var hud: Node


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(16.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	player.sight.view_bob = false
	bs = world.get_node("BuildingSystem")
	fs = world.get_node("FactorySystem")
	hud = world.get_node("HUD")
	world.get_node("EnvironmentController").apply_now()
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0)
	await _frames(120)
	world.start_new_game()
	player.global_position = Vector3(0, 0.1, 0)
	await _frames(5)
	var bench := _put("workbench", Vector3(1.5, 0, 9))
	var fire := _put("campfire", Vector3(-1.5, 0, 9.5))
	await _frames(3)
	player.inventory.add_item("wood", 12)
	player.inventory.add_item("stone", 12)
	player.inventory.add_item("berries", 5)
	var fm := fs.sim.get_machine(fire.piece_id)
	fs.sim.insert(fm, "wood", 4)
	fs.sim.insert(fm, "berries", 5)
	await _frames(10)
	print("FIRE burning=", fs.sim.is_burning(fm), " visual=", fire.fittings.is_fire_on(), " status=", fm.status)
	# 1) 낮: 작업대·모닥불
	player.global_position = Vector3(0, 0.1, 13.5)
	_look_at(Vector3(0, 0.4, 9.2), 0.0)
	Engine.time_scale = 0.05
	await _frames(8)
	await _shot("pr_01_bench_campfire_day")
	# 2) 밤: 모닥불 불빛
	WorldTime.set_hour(22.5)
	world.get_node("EnvironmentController").apply_now()
	await _frames(8)
	await _shot("pr_02_campfire_night")
	Engine.time_scale = 1.0
	WorldTime.set_hour(16.0)
	world.get_node("EnvironmentController").apply_now()
	# 3) 연구 창(작업대 옆, 첫 목표 문구 함께)
	player.global_position = Vector3(1.5, 0.1, 11.5)
	await _frames(5)
	print("NEAR bench=", fs.has_machine_near("workbench", player.global_position, TechDB.workbench_range), " warmth=", player.senses.warmth())
	# 2b) 인벤토리 칸(아이콘)
	for it: Array in [["knife", 1], ["pistol", 1], ["pistol_ammo", 18], ["canned_food", 2], ["water_bottle", 3], ["bandage", 4], ["first_aid_kit", 1], ["scrap_metal", 7], ["cloth", 5], ["energy_bar", 2]]:
		player.inventory.add_item(it[0], it[1])
	hud.set_inventory_open(true)
	hud.bag.inv_list.select(1)
	hud.bag.inv_list.item_selected.emit(1)
	await _frames(5)
	await _shot("pr_02b_inventory")
	hud.set_inventory_open(false)
	hud.set_crafting_open(true)
	await _frames(5)
	await _shot("pr_03_research_panel")
	for l in hud.get_research_lines():
		print("RESEARCH ", l)
	hud._on_research_activated(0)  # 불 피우기 연구
	await _frames(5)
	await _shot("pr_04_research_done")
	hud.set_crafting_open(false)
	print("OBJECTIVE ", hud.get_objective_text().replace("\n", " | "))
	# 4) 잠긴 건축 메뉴
	player.build.set_active(true)
	player.build.select_type("turret")
	player.head.rotation.x = -0.4
	await _frames(10)
	await _shot("pr_05_build_menu_locked")
	print("BUILD ", " / ".join(player.build.status_lines()))
	player.build.set_active(false)
	# 5) 모닥불 창
	player.global_position = Vector3(-1.5, 0.1, 12.0)
	_look_at(fire.global_position, 0.0)
	await _frames(5)
	GameCommands.machines.request_open_machine(player, fire)
	await _frames(10)
	await _shot("pr_06_campfire_panel")
	for l in hud.desk.get_machine_lines():
		print("MACHINE ", l)
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	Sfx.quit_game(0)


func _put(type: String, pos: Vector3) -> StructurePiece:
	var q := PhysicsRayQueryParameters3D.create(Vector3(pos.x, 60, pos.z), Vector3(pos.x, -60, pos.z), 1)
	var hit := world.get_world_3d().direct_space_state.intersect_ray(q)
	var ev := bs.placer.evaluate(type, hit, pos + Vector3(0, 0, 6), 0.0)
	if not ev["ok"]:
		push_warning("%s 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])


func _look_at(target: Vector3, pitch_extra: float) -> void:
	var to := target - player.get_eye_position()
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length()) + pitch_extra


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _shot(name: String) -> void:
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png("%s/%s.png" % [out_dir, name])
	print("shot ", name)
