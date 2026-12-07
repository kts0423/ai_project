extends Node
## 렌더링 확인용 스크린샷: 메뉴, 기본 스킬 전투, 진화 카드, 진화 스킬 전투, 결과 화면.
## 실행: godot --path . --rendering-driver opengl3 res://tests/screenshot.tscn -- <출력폴더>

const U := preload("res://scripts/run/upgrades.gd")

var main
var t := 0.0
var step := 0
var out_dir := "user://"


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	var args := OS.get_cmdline_user_args()
	if args.size() > 0:
		out_dir = args[0]
	main = load("res://scripts/main.gd").new()
	add_child(main)


func _shot(file: String) -> void:
	var img := get_viewport().get_texture().get_image()
	img.save_png(out_dir.path_join(file))
	print("saved ", file)


func _setup_run(evolve: bool) -> void:
	main.start_run()
	var run = main.current
	run.time = 70.0
	for id in U.WEAPON_ORDER:
		run.player.weapons[id] = 5
		run.player.passives[U.WEAPONS[id]["partner"]] = 1
		if evolve:
			run.player.evolved[id] = true
	run.player.max_hp = 99999.0
	run.player.hp = 99999.0
	for i in 40:
		run._spawn_enemy(["jelly", "bat", "mush"][i % 3], run.player.position + Vector2.from_angle(randf() * TAU) * randf_range(150, 420))


func _process(delta: float) -> void:
	t += delta
	var run = main.current
	if run != null and "bot_move" in run:
		run.bot_move = Vector2.from_angle(t * 0.8) * 0.6
		if run.levelup.visible and step != 3:
			run.levelup.lock_t = 0.0
			run.levelup._pick(0)
	match step:
		0:
			if t > 1.0:
				_shot("menu.png")
				_setup_run(false)
				step = 1
				t = 0.0
		1:
			if t > 2.5:
				_shot("skills_base.png")
				# 진화 카드 화면
				run.player.evolved.clear()
				run.levelup_queue.append("보물상자!")
				run._try_open_levelup()
				step = 3
				t = 0.0
		3:
			if t > 0.8:
				_shot("evolve_card.png")
				run.levelup.lock_t = 0.0
				run.levelup._pick(0)
				step = 4
				t = 0.0
		4:
			if t > 0.15:
				_shot("evolve_moment.png")
				for id in U.WEAPON_ORDER:
					run.player.evolved[id] = true
				for i in 40:
					run._spawn_enemy("jelly", run.player.position + Vector2.from_angle(randf() * TAU) * randf_range(150, 420))
				step = 5
				t = 0.0
		5:
			if t > 2.5:
				_shot("skills_evolved.png")
				run.hud.toggle_pause()
				step = 6
				t = 0.0
		6:
			if t > 0.5:
				_shot("pause_combos.png")
				get_tree().quit()
