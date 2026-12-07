extends Node
## 성능/안정성 점검: 4배속으로 2분 30초(게임 시간) 동안 원을 그리며 이동, 레벨업은 자동 선택.
## 실행: godot --headless --path . res://tests/stress_test.tscn

var main
var run
var t := 0.0
var max_enemies := 0
var frames := 0


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	GameData.reset_save()
	main = load("res://scripts/main.gd").new()
	add_child(main)
	main.start_run()
	run = main.current
	Engine.time_scale = 4.0


func _process(delta: float) -> void:
	t += delta
	frames += 1
	if run == null or not is_instance_valid(run):
		return
	if run.levelup.visible:
		run.levelup.lock_t = 0.0
		run.levelup._pick(randi() % run.levelup.choices.size())
	run.player.invuln = 1.0  # 오래 버티며 부하를 보기 위해 무적
	max_enemies = max(max_enemies, run.enemies.size())
	if frames % 120 == 0:
		print("게임시간 %s  Lv.%d  적 %d  처치 %d  코인 %d  아이템 %d  무기 %s" % [GameData.format_time(run.time), run.level,
			run.enemies.size(), run.kills, run.coins, run.pickups.size(), run.player.weapons])
	if run.time > 150.0:
		print("RESULT OK  최대 적 수 %d, 처치 %d, Lv.%d" % [max_enemies, run.kills, run.level])
		Engine.time_scale = 1.0
		GameData.reset_save()
		get_tree().quit(0)
