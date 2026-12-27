## 처음 켜는 순서대로 모든 화면을 찍는다(개발용, 게임에 포함 안 됨). 저장(user://saves)이 있으면 그 월드에서 찍는다.
## 실행: godot --path . --resolution 1280x720 res://tools/capture_screens.tscn -- --out=/경로 [--lang=en] [--only=menu,hud,…] [--scale=1.3]
extends Node

var out_dir := "user://captures"
var only: PackedStringArray = []


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg.begins_with("--scale="):
			Settings.values["ui_scale"] = float(arg.substr(8))
			Settings.apply()
		elif arg.begins_with("--only="):
			only = arg.substr(7).split(",")
	DirAccess.make_dir_recursive_absolute(out_dir)
	await _menus()
	if only.is_empty() or only[0] != "menus":
		await _game()
	print("CAPTURE_DONE")
	Sfx.quit_game(0)


func _menus() -> void:
	var menu: Control = load("res://game/ui/main_menu.tscn").instantiate()
	add_child(menu)
	await _wait(3.0)
	await _shot("01_menu")
	menu._on_new_game()
	await _wait(4.0)
	await _shot("02_new_game")
	menu.new_game.closed.emit()
	if menu.has_method("open_saves"):
		menu.call("open_saves")
		await _wait(0.5)
		await _shot("03_saves")
		menu.call("show_menu")
	menu._on_settings()
	var sp: SettingsPanel = menu.settings
	if sp.has_method("show_tab"):
		for i in 5:
			sp.call("show_tab", i)
			await _wait(0.3)
			await _shot("04_settings_%d" % i)
	else:
		await _wait(0.3)
		await _shot("04_settings")
		sp.show_keys()
		await _wait(0.3)
		await _shot("04_settings_keys")
	menu.show_menu()
	menu._on_credits()
	await _wait(0.3)
	await _shot("05_credits")
	menu.queue_free()
	await get_tree().process_frame


func _game() -> void:
	SaveSystem.pending_load_slot = SaveSystem.latest_slot()
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	world.autosave_sec = 0.0
	world.get_node("ZombieSpawner").enabled = false
	(world.get_node("RaidDirector") as RaidDirector).enabled = false
	add_child(world)
	var p: Player = world.get_node("Player")
	p.use_device_input = false
	var hud := world.get_node("HUD")
	hud.debug_visible = false
	hud._debug.visible = false
	await _wait(6.0)
	WorldTime.set_hour(10.0)
	WorldTime.force_weather("clear")
	WorldTime.time_scale = 0.0
	world.get_node("EnvironmentController").apply_now()
	if p.stats.dead:
		p.waking.respawn_after_death()
	await _wait(2.0)
	await _shot("10_hud")
	p.stats.health = 34.0
	p.stats.hunger = 18.0
	p.stats.thirst = 9.0
	p.stats.stamina = 40.0
	p.stats.infection = 42.0
	p.stats.bleeding = true
	p.stats.fatigue = 90.0
	EventBus.notification.emit(L.t("저장했습니다"))
	EventBus.interaction_focus_changed.emit(L.t("[E] 줍기"))
	await _wait(0.6)
	await _shot("11_hud_hurt")
	p.stats.health = 100.0
	p.stats.hunger = 80.0
	p.stats.thirst = 80.0
	p.stats.infection = 0.0
	p.stats.bleeding = false
	p.stats.fatigue = 0.0
	for it: Array in [["wood", 60], ["stone", 40], ["pistol", 1], ["pistol_ammo", 30], ["bandage", 3], ["canned_food", 2], ["cloth", 12]]:
		p.inventory.add_item(it[0], it[1])
	hud.set_inventory_open(true)
	hud.bag.inv_list.select(1)
	hud.bag._refresh_inv_detail()
	await _wait(0.4)
	await _shot("12_inventory")
	hud.bag.inv_list.select(p.inventory.first_slot_of("wood"))
	hud.bag.ask_split()
	await _wait(0.4)
	await _shot("12_split")
	hud.set_crafting_open(true)
	hud._craft_panel.set_times(3)
	await _wait(0.4)
	await _shot("13_crafting")
	hud._craft_panel.search.text = "ㅊ"
	hud._craft_panel._refilter()
	await _wait(0.4)
	await _shot("13_search")
	hud.set_crafting_open(false)
	Settings.values["captions"] = true
	for c: Array in [["groan", Vector3(9, 0, 0)], ["wolf_howl", Vector3(-40, 0, -30)], ["rifle_shot", Vector3(0, 0, 60)], ["raid_horn", null]]:
		Sfx.say(c[0], p.global_position + p.global_basis * (c[1] as Vector3) if c[1] != null else null)
	hud.show_notification(L.t("저장했습니다"))
	await _wait(0.4)
	await _shot("19_captions")
	Settings.values["captions"] = false
	hud.set_map_open(true)
	for i in 40:
		if hud.map_screen.view.is_drawn():
			break
		await _wait(0.5)
	p.map_pin = Vector2(p.global_position.x + 700.0, p.global_position.z - 900.0)
	await _wait(0.5)
	await _shot("14_map")
	hud.set_map_open(false)
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var seen := {}
	for n in get_tree().get_nodes_in_group("structures"):
		var piece := n as StructurePiece
		if piece == null or fs.machine_piece(piece.piece_id) != piece:
			continue
		if bool(MachineDB.get_def(piece.type).get("workbench", false)) and not seen.has("17_research"):
			seen["17_research"] = true
			p.global_position = piece.global_position + Vector3(0, 0.5, 1.6)
			await _wait(0.2)
			hud.desk.open_machine(piece)
			await _wait(0.4)
			await _shot("17_research")
			var known: Dictionary = p.tech.unlocked.duplicate()
			p.tech.start_new()
			for t: String in ["fire", "weapon_craft", "mining", "metalwork"]:
				p.tech.unlock(t)
			hud._refresh_crafting()
			hud._research_list.select("deep_mining")
			await _wait(0.4)
			await _shot("17_tree")
			p.tech.unlocked = known
			hud.set_crafting_open(false)
			continue
		var kind := "15_storage" if StorageNet.is_store(fs.sim.get_machine(piece.piece_id)) else "16_machine"
		if seen.has(kind):
			continue
		seen[kind] = true
		p.global_position = piece.global_position + Vector3(0, 0.5, 1.6)
		hud.desk.open_machine(piece)
		await _wait(0.4)
		await _shot(kind)
		hud.desk.close_machine()
	var pm: PauseMenu = world.get_node("PauseMenu")
	pm.open()
	await _wait(0.3)
	await _shot("20_pause")
	pm._ask_leave("시작 메뉴로 나갈까요?", func() -> void: pass)
	await _wait(0.3)
	await _shot("20_pause_ask")
	(pm._root.get_node("ConfirmBox") as ConfirmBox)._close()
	pm._open_saves()
	await _wait(0.3)
	await _shot("20_pause_saves")
	pm.saves.close()
	pm.close()
	p.apply_damage(9999.0, false, false, "bite")
	await _wait(2.0)
	await _shot("21_death")
	p.waking.respawn_after_death()
	await _wait(1.0)
	EventBus.rescue_arrived.emit({"day": 21, "kills": 143, "raids": 5, "built": 212})
	await _wait(1.5)
	await _shot("22_ending")
	get_tree().paused = false


func _wait(sec: float) -> void:
	await get_tree().create_timer(sec, true, false, true).timeout


func _shot(shot_name: String) -> void:
	if not only.is_empty() and only[0] != "menus" and not only.has(shot_name.get_slice("_", 0)):
		return
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out_dir, shot_name])
	print("shot ", shot_name)
