extends Node
## 밸런스 자동 플레이: 적·탄·예고 원을 피해 다니는 봇이 한 판을 끝까지 플레이합니다(무적 아님).
## 실행: godot --headless --path . res://tests/balance_sim.tscn -- <스테이지> <시드> <영구강화레벨>
## 출력: SIM stage=.. win=.. time=.. hp=.. lv=.. evo=.. stars=..

const U := preload("res://scripts/run/upgrades.gd")

var main
var run
var t := 0.0
var stage := 1
var meta := 0
var done := false
var use_dash := true
var dashes := 0


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	var a := OS.get_cmdline_user_args()
	stage = int(a[0]) if a.size() > 0 else 1
	seed(int(a[1]) if a.size() > 1 else 1)
	meta = int(a[2]) if a.size() > 2 else 0
	use_dash = not (a.size() > 3 and a[3] == "nodash")
	GameData.reset_save()
	GameData.tutorial_done = true
	for id in GameData.META_ORDER:
		GameData.meta_levels[id] = mini(meta, int(GameData.META_UPGRADES[id]["max"]))
	GameData.max_stage = stage
	GameData.selected_stage = stage
	main = load("res://scripts/main.gd").new()
	add_child(main)
	main.start_run("normal")
	run = main.current
	run.run_finished.connect(_on_finished)
	Engine.time_scale = 4.0


func _steer() -> Vector2:
	if run.cells.is_empty():
		return Vector2.ZERO
	var p: Vector2 = run.player.position
	var f := Vector2.ZERO
	for e in run.enemies_in_radius(p, 260.0):
		var d: Vector2 = p - e.position
		var l := maxf(10.0, d.length() - e.radius)
		f += d.normalized() * (1.0 if not e.is_boss else 3.0) * 6000.0 / (l * l)
	if run.boss != null and not run.boss.dead:
		var d2: Vector2 = p - run.boss.position
		if d2.length() < 200.0:
			f += d2.normalized() * 1.5
		elif d2.length() > 320.0:
			return (-d2.normalized() + f.limit_length(0.8)).limit_length(1.0)  # 보스 쪽으로 다가가 공격
	for b in run.hazards.bullets:
		var d3: Vector2 = p - b["pos"]
		if d3.length() < 140.0:
			f += d3.normalized() * 4000.0 / maxf(100.0, d3.length_squared())
	for z in run.hazards.zones:
		var d4: Vector2 = p - z["pos"]
		if d4.length() < z["r"] + 40.0:
			f += d4.normalized() * 3.0
	# 경험치 사탕 쪽으로 약하게
	var best = null
	var bd := 1e9
	for k in run.pickups:
		if k.dead:
			continue
		var dd: float = p.distance_squared_to(k.position)
		if dd < bd:
			bd = dd
			best = k
	if best != null:
		f += (best.position - p).normalized() * (0.9 if f.length() < 1.2 else 0.3)
	if f.length() < 0.05:
		f = Vector2.from_angle(t * 0.7) * 0.5
	return f.limit_length(1.0)


func _process(delta: float) -> void:
	t += delta
	if done or run == null or not is_instance_valid(run):
		return
	run.bot_move = _steer()
	# 대시: 탄이나 적이 바로 옆까지 오면 피함 (4번째 인자 nodash 면 안 씀)
	if use_dash and run.player.dash_cd <= 0.0 and not run.cells.is_empty():
		var p: Vector2 = run.player.position
		var danger := false
		for b in run.hazards.bullets:
			if p.distance_to(b["pos"]) < 60.0:
				danger = true
				break
		if not danger:
			for e in run.enemies_in_radius(p, 70.0):
				if e.dmg > 0.0:
					danger = true
					break
		if danger:
			run.try_dash()
			dashes += 1
	if run.levelup.visible:
		run.levelup.lock_t = 0.0
		var idx := 0
		var best := -1
		for i in run.levelup.choices.size():
			var ch: Dictionary = run.levelup.choices[i]
			var score := randi() % 3
			if ch["type"] == "evolve":
				score += 100
			elif ch["type"] == "weapon" and run.player.weapons.has(ch["id"]):
				score += 20
			elif ch["type"] == "passive":
				for wid in run.player.weapons:
					if U.WEAPONS[wid]["partner"] == ch["id"]:
						score += 15
			elif ch["type"] == "weapon" and run.player.weapons.size() < 4:
				score += 18
			if score > best:
				best = score
				idx = i
		run.levelup._pick(idx)
	if t > 400.0:
		print("SIM stage=%d meta=%d win=0 time=%.0f hp=%.0f lv=%d evo=%d stars=0 TIMEOUT boss=%s" % [stage, meta, run.time, run.player.hp, run.level, run.evolutions,
			"none" if run.boss == null else "%s %.0f/%.0f dist %.0f" % [run.boss.kind, run.boss.hp, run.boss.max_hp, run.boss.position.distance_to(run.player.position)]])
		get_tree().quit()


func _on_finished(st: Dictionary) -> void:
	done = true
	var stars := 0
	for s in st["stars"]:
		if s:
			stars += 1
	print("SIM stage=%d meta=%d win=%d time=%.0f hp=%.0f/%.0f lv=%d evo=%d stars=%d kills=%d dashes=%d" % [stage, meta, 1 if st["victory"] else 0,
		st["time"], run.player.hp, run.player.max_hp, st["level"], st["evolutions"], stars, st["kills"], dashes])
	Engine.time_scale = 1.0
	get_tree().quit()
