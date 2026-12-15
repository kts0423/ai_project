extends Node
## 성능 측정: 실제 렌더링 환경에서 실시간(1배속)으로 진행하며 10초마다 프레임 시간과 개수를 기록합니다.
## 실행: godot --path . --rendering-driver opengl3 res://tests/profile_test.tscn -- <모드> <초> <배속>

var main
var run
var t := 0.0
var window_t := 0.0
var frames := 0
var worst := 0.0
var sum_ms := 0.0
var sum_proc := 0.0
var sum_prims := 0.0
var sum_calls := 0.0
var last_us := 0
var mode := "endless"
var duration := 300.0
var ab_on := false
var ab_step := -1
var ab_t := 0.0
var ab_ms := 0.0
var ab_n := 0
var ab_names := ["기준", "아이템 숨김", "적 숨김", "이펙트 숨김", "무기 그림 숨김", "바닥 숨김", "HUD 숨김", "기준(다시)"]


func _layers() -> Array:
	return [null, run.pickup_layer, run.enemy_layer, run.fx, run.weapons, run.ground, run.hud, null]


func _ab() -> void:
	var now_ms := (Time.get_ticks_usec() - last_us) / 1000.0
	ab_t += get_process_delta_time()
	if ab_step >= 0:
		ab_ms += get_process_delta_time()
		ab_n += 1
	if ab_step == -1 or ab_t > 4.0 * Engine.time_scale:
		if ab_step >= 0:
			print("A/B %s: %.1f ms/프레임 (적 %d, 아이템 %d)" % [ab_names[ab_step], ab_ms / Engine.time_scale * 1000.0 / maxf(ab_n, 1), run.enemies.size(), run.pickups.size()])
			var l = _layers()[ab_step]
			if l != null:
				l.visible = true
		ab_step += 1
		ab_t = 0.0
		ab_ms = 0.0
		ab_n = 0
		if ab_step >= ab_names.size():
			ab_on = false
			return
		var l2 = _layers()[ab_step]
		if l2 != null:
			l2.visible = false


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	var args := OS.get_cmdline_user_args()
	if args.size() > 0:
		mode = args[0]
	if args.size() > 1:
		duration = float(args[1])
	if args.size() > 2:
		Engine.time_scale = float(args[2])
	Engine.max_fps = 0
	GameData.reset_save()
	main = load("res://scripts/main.gd").new()
	add_child(main)
	main.start_run(mode)
	run = main.current
	run.profile = true
	run.player.max_hp = 1000000.0
	run.player.hp = 1000000.0
	last_us = Time.get_ticks_usec()
	print("게임시간 | 평균ms 최악ms | 노드 | 적 아이템 탄환 적탄 | 파티클 글자 빛 | 적갱신 탄환 아이템 무기(ms/프레임)")


func _process(delta: float) -> void:
	var now := Time.get_ticks_usec()
	var ms := (now - last_us) / 1000.0
	last_us = now
	t += delta
	window_t += delta
	frames += 1
	sum_ms += ms
	worst = maxf(worst, ms)
	sum_proc += Performance.get_monitor(Performance.TIME_PROCESS) * 1000.0
	sum_prims += Performance.get_monitor(Performance.RENDER_TOTAL_PRIMITIVES_IN_FRAME)
	sum_calls += Performance.get_monitor(Performance.RENDER_TOTAL_DRAW_CALLS_IN_FRAME)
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
	if run.boss != null and run.time - run.next_boss_time > 15.0:
		run.boss.hp = 1.0
		run.deal_damage(run.boss, 999.0, Vector2.ZERO, 0.0)
	if window_t >= 10.0 * Engine.time_scale:
		var fxn = run.fx
		var p: Dictionary = run.prof
		var f := float(frames)
		print("%s | %.1f %.1f | %d | %d %d %d %d | %d %d %d | %.2f %.2f %.2f %.2f" % [GameData.format_time(run.time), sum_ms / f, worst,
			Performance.get_monitor(Performance.OBJECT_NODE_COUNT), run.enemies.size(), run.pickups.size(), run.projectiles.size(),
			run.hazards.bullets.size(), fxn.parts.size() + fxn.confetti.size(), fxn.texts.size(),
			fxn.glow.sparks.size() + fxn.glow.rings.size() + fxn.glow.orbs.size(),
			p.get("enemies", 0) / f / 1000.0, p.get("projectiles", 0) / f / 1000.0, p.get("pickups", 0) / f / 1000.0, p.get("weapons", 0) / f / 1000.0])
		var kinds := {}
		for k in run.pickups:
			kinds[k.kind] = kinds.get(k.kind, 0) + 1
		print("    스크립트(_process+_draw) %.1fms  드로우콜 %d  도형수 %d  아이템구성 %s" % [sum_proc / f, sum_calls / f, sum_prims / f, kinds])
		sum_proc = 0.0
		sum_prims = 0.0
		sum_calls = 0.0
		run.prof = {}
		window_t = 0.0
		frames = 0
		sum_ms = 0.0
		worst = 0.0
	if ab_on and run.time > duration - 60.0:
		_ab()
	if run.time > duration:
		print("RESULT DONE")
		get_tree().quit()
