extends Node
## 고정 장면 성능 측정: 적 150, 경험치 120, 코인 40, 스킬 6개를 세워 두고
## 레이어별로 숨겨 가며 드로우콜/도형 수/프레임 시간을 비교합니다.
## 실행: godot --path . --rendering-driver opengl3 res://tests/bench.tscn

var main
var run
var frames := 0
var step := 0
var acc := {"ms": 0.0, "calls": 0.0, "prims": 0.0}
var last_us := 0
var names := ["준비(굽는 중)", "전체", "적 숨김", "아이템 숨김", "이펙트 숨김", "스킬 그림 숨김", "바닥 숨김", "HUD 숨김", "탄환 숨김"]


func _layers() -> Array:
	return [null, null, run.enemy_layer, run.pickup_layer, run.fx, run.weapons, run.ground, run.hud, run.proj_layer]


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	seed(7)
	Engine.max_fps = 0
	main = load("res://scripts/main.gd").new()
	add_child(main)
	main.start_run("endless")
	run = main.current
	run.player.max_hp = 1e9
	run.player.hp = 1e9
	run.next_swarm = 1e9
	run.next_elite = 1e9
	run.next_boss_time = 1e9
	for w in ["star", "orbit", "pulse", "bolt", "balloon", "frost"]:
		run.player.weapons[w] = 3
	var kinds := ["jelly", "bat", "mush", "dasher", "spitter", "splitter", "ghost", "tank"]
	for i in 150:
		var e = run._spawn_enemy(kinds[i % kinds.size()], Vector2.from_angle(randf() * TAU) * randf_range(200, 600))
		e.speed = 0.0
		e.max_hp = 1e9
		e.hp = 1e9
		e.ai_t = 1e9
	for i in 120:
		run._drop("xp", Vector2.from_angle(randf() * TAU) * randf_range(150, 650), 1 + (i % 3) * 2)
	for i in 40:
		run._drop("coin", Vector2.from_angle(randf() * TAU) * randf_range(150, 650), 1)
	last_us = Time.get_ticks_usec()


func _process(_delta: float) -> void:
	run.spawn_acc = 0.0
	run.time = 100.0
	var now := Time.get_ticks_usec()
	var ms := (now - last_us) / 1000.0
	last_us = now
	frames += 1
	if frames > 30:
		acc["ms"] += ms
		acc["calls"] += Performance.get_monitor(Performance.RENDER_TOTAL_DRAW_CALLS_IN_FRAME)
		acc["prims"] += Performance.get_monitor(Performance.RENDER_TOTAL_PRIMITIVES_IN_FRAME)
	if frames == 150:
		var n := 120.0
		print("%-10s  %.1f ms  드로우콜 %d  도형 %d" % [names[step], acc["ms"] / n, acc["calls"] / n, acc["prims"] / n])
		var l = _layers()[step]
		if l != null:
			l.visible = true
		step += 1
		for e in run.enemies:
			e.queue_redraw()
		frames = 0
		acc = {"ms": 0.0, "calls": 0.0, "prims": 0.0}
		if step >= names.size():
			get_tree().quit()
			return
		var l2 = _layers()[step]
		if l2 != null:
			l2.visible = false
