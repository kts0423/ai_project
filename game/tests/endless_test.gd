extends Node
## 무한 모드 점검: 6배속으로 11분(게임 시간) 진행. 보스 4종 순환, 신규 잡몹 등장, 적 탄환/장판 동작을 확인합니다.
## 실행: godot --headless --path . res://tests/endless_test.tscn

const U := preload("res://scripts/run/upgrades.gd")

var main
var run
var t := 0.0
var frames := 0
var kinds_seen := {}
var bosses_seen := {}
var boss_alive_t := 0.0
var saw_bullets := false
var saw_zones := false
var min_hp_ratio := 1.0


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	GameData.reset_save()
	main = load("res://scripts/main.gd").new()
	add_child(main)
	main.start_run("endless")
	run = main.current
	run.player.max_hp = 1000000.0
	run.player.hp = 1000000.0
	Engine.time_scale = 6.0


func _process(delta: float) -> void:
	t += delta
	frames += 1
	if run == null or not is_instance_valid(run) or run.finished:
		return
	run.bot_move = Vector2.from_angle(t * 1.6) * 0.8
	if run.levelup.visible:
		run.levelup.lock_t = 0.0
		var idx := 0
		for i in run.levelup.choices.size():
			var ch: Dictionary = run.levelup.choices[i]
			if ch["type"] == "evolve" or (ch["type"] == "weapon" and run.player.weapons.has(ch["id"])):
				idx = i
		run.levelup._pick(idx)
	for e in run.enemies:
		kinds_seen[e.kind] = true
	if run.boss != null and not run.boss.dead:
		bosses_seen[run.boss.kind] = true
		boss_alive_t += delta
		if boss_alive_t > 12.0:
			# 봇 화력으로는 오래 걸리므로 12초 후 강제로 처치해 다음 보스로 넘어갑니다.
			run.boss.hp = 1.0
			run.deal_damage(run.boss, 999.0, Vector2.ZERO, 0.0)
	else:
		boss_alive_t = 0.0
	saw_bullets = saw_bullets or not run.hazards.bullets.is_empty()
	saw_zones = saw_zones or not run.hazards.zones.is_empty()
	if frames % 240 == 0:
		print("게임시간 %s  Lv.%d  적 %d  처치 %d  보스처치 %d  탄환 %d  hp배율 %.1f" % [GameData.format_time(run.time), run.level,
			run.enemies.size(), run.kills, run.bosses_killed, run.hazards.bullets.size(), run._hp_scale()])
	if run.time > 660.0:
		Engine.time_scale = 1.0
		var errors: Array[String] = []
		for k in run.Enemy.TYPES:
			if k != "elite" and not kinds_seen.has(k) and not run.Enemy.BOSSES.has(k):
				errors.append("미등장 잡몹: " + k)
		# 보스는 섞은 순서로 겹치지 않게 나옴 (11분에 4마리 → 서로 다른 4종). 새 보스 패턴은 content_test 에서 확인.
		if bosses_seen.size() < mini(run.bosses_killed, run.Enemy.BOSSES.size()):
			errors.append("보스 중복 등장: %s" % [bosses_seen.keys()])
		if run.next_milestone < 900.0:
			errors.append("5분·10분 보상 미지급 (next=%.0f)" % run.next_milestone)
		if run.bosses_killed < 4:
			errors.append("보스 처치 수 %d" % run.bosses_killed)
		if not saw_bullets:
			errors.append("적 탄환 없음")
		if not saw_zones:
			errors.append("장판 없음")
		print("잡몹 종류: ", kinds_seen.keys())
		print("보스 종류: ", bosses_seen.keys())
		print("RESULT ", "OK" if errors.is_empty() else "FAILED: %s" % [errors])
		GameData.reset_save()
		get_tree().quit(0 if errors.is_empty() else 1)
