extends Node
## 헤드리스 점검: 첫 판 튜토리얼 진행(이동 → 레벨업 → 카드 고르기 → 보스 안내 → 끝)과 처음 메뉴 잠금
## 실행: godot --headless --path . res://tests/tutorial_test.tscn

var main
var step := 0
var t := 0.0
var errors: Array[String] = []
var tut


func _check(cond: bool, msg: String) -> void:
	print(("PASS " if cond else "FAIL ") + msg)
	if not cond:
		errors.append(msg)


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	GameData.reset_save()
	main = load("res://scripts/main.gd").new()
	add_child(main)


func _process(delta: float) -> void:
	t += delta
	var run = main.current
	match step:
		0:
			if t > 0.3:
				var menu = run.get_child(0)
				_check(not GameData.meta_unlocked() and not menu.shop_box.visible, "첫 실행: 강화·출석 등 잠김")
				_check(not GameData.endless_unlocked(), "첫 실행: 무한 모드 잠김")
				main.start_run("normal")
				step = 1
				t = 0.0
		1:
			for c in run.get_children():
				if c is CanvasLayer and c.get_script() == load("res://scripts/ui/tutorial.gd"):
					tut = c
			_check(tut != null and tut.step == 0, "튜토리얼 시작")
			run.bot_move = Vector2(1, 0)
			step = 2
			t = 0.0
		2:
			if tut.step == 1:
				_check(true, "이동하면 2단계")
				run.bot_move = Vector2.ZERO
				run._gain_xp(50)
				step = 3
				t = 0.0
			elif t > 6.0:
				_check(false, "이동 단계 넘어가지 않음")
				step = 9
		3:
			if tut.step == 2:
				_check(run.levelup.visible, "레벨업 화면에서 3단계")
				run.levelup_queue.clear()
				run.levelup.lock_t = 0.0
				run.levelup._pick(0)
				step = 4
				t = 0.0
			elif t > 3.0:
				_check(false, "레벨업 단계 넘어가지 않음 (step %d)" % tut.step)
				step = 9
		4:
			if run.levelup.visible:
				run.levelup.lock_t = 0.0
				run.levelup._pick(0)
			if tut.done or not is_instance_valid(tut):
				_check(GameData.tutorial_done, "튜토리얼 완료 저장")
				step = 9
			elif t > 10.0:
				_check(false, "튜토리얼이 끝나지 않음 (step %d)" % tut.step)
				step = 9
		9:
			print("RESULT OK" if errors.is_empty() else "RESULT FAIL %s" % str(errors))
			get_tree().quit()
