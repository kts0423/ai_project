extends Node
## 대량 부하 측정: 적 N마리를 항상 유지(죽으면 바로 보충), 스킬 8종 진화 상태로 계속 전투합니다.
## 실행: godot [--headless] --path . res://tests/bench2.tscn -- <적 수> <측정 프레임>

const U := preload("res://scripts/run/upgrades.gd")

var main
var run
var n_enemies := 300
var measure := 300
var frames := 0
var last_us := 0
var ms_list: Array[float] = []
var logic_us := 0
var calls := 0.0
var prims := 0.0


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	var args := OS.get_cmdline_user_args()
	if args.size() > 0:
		n_enemies = int(args[0])
	if args.size() > 1:
		measure = int(args[1])
	seed(11)
	Engine.max_fps = 0
	GameData.reset_save()
	main = load("res://scripts/main.gd").new()
	add_child(main)
	main.start_run("endless")
	run = main.current
	run.profile = true
	run.player.max_hp = 1e9
	run.player.hp = 1e9
	run.next_swarm = 1e9
	run.next_elite = 1e9
	run.next_boss_time = 1e9
	var evolve := not (args.size() > 3 and args[3] == "base")
	for id in U.WEAPON_ORDER:
		run.player.weapons[id] = 5
		if evolve:
			run.player.evolved[id] = true
	if args.size() > 2:
		var m := {"ground": run.ground, "pickup": run.pickup_layer, "enemy": run.enemy_layer, "player": run.player,
			"weapons": run.weapons, "proj": run.proj_layer, "hazards": run.hazards, "fx": run.fx, "hud": run.hud, "atmo": run.atmosphere,
			"dash": run.hud.dash_btn, "edge": run.hud.edge_marks}
		for nm in args[2].split(","):
			if m.has(nm):
				m[nm].visible = false
		print("hidden: ", args[2])
	last_us = Time.get_ticks_usec()


func _process(_delta: float) -> void:
	var now := Time.get_ticks_usec()
	var ms := (now - last_us) / 1000.0
	last_us = now
	run.time = 120.0
	run.spawn_acc = 0.0
	run.levelup_queue.clear()
	if run.levelup.visible:
		run.levelup.lock_t = 0.0
		run.levelup._pick(0)
	var alive: int = run.enemy_count()
	var kinds := ["jelly", "bat", "mush", "dasher", "spitter", "splitter", "ghost", "tank", "rock", "bomber",
		"bee", "frog", "snail", "cloudlet", "healer", "knight"]
	while alive < n_enemies:
		run._spawn_enemy(kinds[randi() % kinds.size()], run.player.position + Vector2.from_angle(randf() * TAU) * randf_range(250, 900))
		alive += 1
	frames += 1
	if frames == 60:
		run.prof = {}
		Engine.set_meta("prof", {})
	if frames > 60:
		ms_list.append(ms)
		calls += Performance.get_monitor(Performance.RENDER_TOTAL_DRAW_CALLS_IN_FRAME)
		prims += Performance.get_monitor(Performance.RENDER_TOTAL_PRIMITIVES_IN_FRAME)
	if frames == 60 + measure:
		ms_list.sort()
		var sum := 0.0
		for m in ms_list:
			sum += m
		var n := float(ms_list.size())
		var p: Dictionary = run.prof
		var p2: Dictionary = Engine.get_meta("prof", {})
		for k in p2:
			p[k] = p2[k]
		var logic := 0.0
		for k in p:
			logic += p[k]
		print("RESULT 적 %d | 평균 %.1fms  95%% %.1fms | 로직 %.2fms (%s) | 드로우콜 %d 도형 %d | 노드 %d" % [
			n_enemies, sum / n, ms_list[int(n * 0.95)], logic / n / 1000.0,
			", ".join(p.keys().map(func(k): return "%s %.2f" % [k, p[k] / n / 1000.0])),
			calls / n, prims / n, Performance.get_monitor(Performance.OBJECT_NODE_COUNT)])
		GameData.reset_save()
		get_tree().quit()
