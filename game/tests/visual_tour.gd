extends Node
## 새 화면 확인용 스크린샷: 메뉴(풀밭/별빛숲), 출석, 미션, 바이옴 4종 전투, 레벨업 카드, 결과(별 3개)
## 실행: godot --path . --rendering-driver opengl3 res://tests/visual_tour.tscn -- <출력폴더>

const U := preload("res://scripts/run/upgrades.gd")

var main
var t := 0.0
var step := 0
var out_dir := "user://"
var biome_i := 0


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	var args := OS.get_cmdline_user_args()
	if args.size() > 0:
		out_dir = args[0]
	GameData.reset_save()
	GameData.coins = 1234
	GameData.total_runs = 5
	GameData.owned_chars["berry"] = true
	GameData.selected_char = "berry"
	GameData.tutorial_done = true
	GameData.max_stage = 12
	GameData.selected_stage = 1
	GameData.stage_stars = {"1": 3, "2": 2, "3": 1}
	GameData.idle_last = GameData.now() - 3600.0
	GameData.ensure_daily()
	GameData.daily_missions[0]["progress"] = GameData.daily_missions[0]["goal"]
	GameData.record_collection({"jelly": 600, "bat": 40, "mush": 12, "bee": 30, "boss": 1, "elite": 2, "thief": 1}, {"star": true, "orbit": true}, 1)
	main = load("res://scripts/main.gd").new()
	add_child(main)


func _shot(file: String) -> void:
	var img := get_viewport().get_texture().get_image()
	img.save_png(out_dir.path_join(file))
	print("saved ", file)


func _menu():
	return main.current.get_child(0)


func _setup_run(stage: int) -> void:
	GameData.selected_stage = stage
	main.start_run("normal")
	var run = main.current
	run.time = 70.0
	for id in ["star", "orbit", "pulse", "bolt", "petal", "spirit"]:
		run.player.weapons[id] = 5
		run.player.passives[U.WEAPONS[id]["partner"]] = 1
	run.player.max_hp = 99999.0
	run.player.hp = 99999.0
	for i in 45:
		run._spawn_enemy(["jelly", "bat", "mush", "bee", "frog"][i % 5], run.player.position + Vector2.from_angle(randf() * TAU) * randf_range(150, 430))


func _process(delta: float) -> void:
	t += delta
	var run = main.current
	if run != null and "bot_move" in run:
		run.bot_move = Vector2.from_angle(t * 0.8) * 0.6
		if run.levelup.visible and step != 21:
			run.levelup.lock_t = 0.0
			run.levelup._pick(0)
	match step:
		0:
			if t > 1.2:
				_shot("menu.png")
				_menu()._open_attend()
				step = 1
				t = 0.0
		1:
			if t > 0.6:
				_shot("attend.png")
				_menu()._open_missions()
				step = 2
				t = 0.0
		2:
			if t > 0.6:
				_shot("missions.png")
				_menu()._open_settings()
				step = 4
				t = 0.0
		4:
			if t > 0.6:
				_shot("settings.png")
				_menu()._open_achievements()
				step = 5
				t = 0.0
		5:
			if t > 0.6:
				_shot("achievements.png")
				_menu()._open_collection()
				step = 6
				t = 0.0
		6:
			if t > 0.6:
				_shot("collection.png")
				GameData.owned_pets = {"starling": true}
				GameData.selected_pet = "starling"
				_menu()._open_pets()
				step = 61
				t = 0.0
		61:
			if t > 0.6:
				_shot("pets.png")
				_menu()._open_daily()
				step = 62
				t = 0.0
		62:
			if t > 0.6:
				_shot("daily.png")
				_menu()._open_history()
				step = 63
				t = 0.0
		63:
			if t > 0.6:
				_shot("history.png")
				_menu()._close_popup()
				GameData.selected_stage = 11
				_menu()._apply_stage(false)
				step = 3
				t = 0.0
		3:
			if t > 0.6:
				_shot("menu_night.png")
				_setup_run(1)
				step = 10
				t = 0.0
		10, 11, 12, 13:
			if t > 2.2:
				_shot("biome_%d.png" % (step - 10))
				if step < 13:
					_setup_run([1, 4, 7, 10][step - 9])
					step += 1
					t = 0.0
				else:
					run.player.evolved.clear()
					run.levelup_queue.append("보물상자!")
					run._try_open_levelup()
					step = 21
					t = 0.0
		21:
			if t > 0.9:
				_shot("levelup.png")
				run.levelup.lock_t = 0.0
				run.levelup._pick(0)
				# 체력 회복 후 보스 처치 → 결과 화면 (별 3개)
				run.player.max_hp = 100.0
				run.player.hp = 100.0
				run.evolutions = 1
				run.time = run.BOSS_TIME - 0.1
				step = 22
				t = 0.0
		22:
			if run.boss != null and t > 1.5:
				run.player.hp = run.player.max_hp
				run.boss.hp = 1.0
				run.deal_damage(run.boss, 100.0, Vector2.ZERO, 0.0)
				step = 23
				t = 0.0
		23:
			if t > 0.4 and step == 23:
				_shot("boss_kill.png")
				step = 24
				t = 0.0
		24:
			if main.current != null and not ("bot_move" in main.current) and t > 5.0:
				_shot("result.png")
				print("RESULT OK")
				get_tree().quit()
		_:
			pass
	if t > 30.0:
		print("RESULT FAIL timeout at step ", step)
		get_tree().quit()
