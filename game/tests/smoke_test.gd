extends Node
## 헤드리스 자동 점검: 메뉴 → 전투(이동·레벨업·보물상자·보스) → 결과 → 메뉴 흐름을 빠르게 돌려봅니다.
## 실행: godot --headless --path . res://tests/smoke_test.tscn

var main
var step := 0
var t := 0.0
var errors: Array[String] = []


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	GameData.reset_save()
	GameData.coins = 5000
	main = load("res://scripts/main.gd").new()
	add_child(main)


func _check(cond: bool, msg: String) -> void:
	if cond:
		print("PASS ", msg)
	else:
		print("FAIL ", msg)
		errors.append(msg)


func _process(delta: float) -> void:
	t += delta
	match step:
		0:
			if t > 0.3:
				for id in GameData.META_ORDER:
					GameData.buy(id)
				_check(GameData.get_level("hp") == 1, "영구 강화 구매")
				main.start_run()
				step = 1
				t = 0.0
		1:
			var run = main.current
			if t > 8.0:
				_check(run.enemies.size() > 0, "적 생성됨 (%d)" % run.enemies.size())
				_check(run.kills > 0, "자동 공격으로 처치 (%d)" % run.kills)
				var has_xp := false
				for k in run.pickups:
					if k.kind == "xp":
						has_xp = true
				_check(has_xp or run.xp > 0, "경험치 사탕 드롭")
				# 무기 전부 장착해서 모든 무기 코드 경로 실행
				for w in ["orbit", "pulse", "bolt"]:
					run.player.weapons[w] = 3
				run._gain_xp(200)
				step = 2
				t = 0.0
		2:
			var run = main.current
			if run.levelup.visible:
				_check(run.levelup.choices.size() > 0, "레벨업 선택지 %d개" % run.levelup.choices.size())
				run._on_reroll()
				run.levelup.lock_t = 0.0
				run.levelup._pick(0)
			elif t > 0.5:
				_check(run.level > 1, "레벨업 진행 (Lv.%d)" % run.level)
				run._spawn_enemy("elite", run.player.position + Vector2(60, 0))
				run.time = run.BOSS_TIME - 0.1
				step = 3
				t = 0.0
		3:
			var run = main.current
			if run.levelup.visible:
				run.levelup.lock_t = 0.0
				run.levelup._pick(0)
			if t > 3.0:
				_check(run.boss != null, "보스 등장")
				var pick_kinds := {}
				for k in run.pickups:
					pick_kinds[k.kind] = true
				print("  아이템 종류: ", pick_kinds.keys())
				run.boss.hp = 1.0
				run.deal_damage(run.boss, 100.0, Vector2.ZERO, 0.0)
				step = 4
				t = 0.0
		4:
			if main.current.get_script() != load("res://scripts/run/run.gd"):
				_check(GameData.clears == 1, "보스 처치 → 클리어 기록")
				_check(GameData.total_runs == 1, "판 수 기록")
				step = 5
				t = 0.0
			elif t > 6.0:
				_check(false, "결과 화면 전환")
				step = 9
		5:
			if t > 1.5:
				main.start_run()
				step = 6
				t = 0.0
		6:
			var run = main.current
			if t > 0.5:
				_check(run.revives == GameData.get_level("revive"), "부활 깃털 강화가 판에 적용")
				run.revives = 0
				run.player.hp = 1.0
				run.player.invuln = 0.0
				run._hurt_player(999.0)
				step = 7
				t = 0.0
		7:
			if t > 3.0:
				_check(GameData.total_runs == 2, "사망 → 결과 기록")
				main.show_menu()
				step = 9
				t = 0.0
		9:
			if t > 0.5:
				GameData.reset_save()
				print("RESULT ", "OK" if errors.is_empty() else "FAILED: %s" % [errors])
				get_tree().quit(0 if errors.is_empty() else 1)
