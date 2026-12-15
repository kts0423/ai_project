extends Node
## 새 스킬 4종(기본/진화)과 새 잡몹 6종이 실제로 동작하는지 확인합니다.
## 실행: godot --headless --path . res://tests/content_test.tscn  → "RESULT OK"

const U := preload("res://scripts/run/upgrades.gd")

var main
var run
var frames := 0
var seen := {}
var phase := 0


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	seed(5)
	GameData.reset_save()
	main = load("res://scripts/main.gd").new()
	add_child(main)
	main.start_run("normal")
	run = main.current
	run.player.max_hp = 1e9
	run.player.hp = 1e9
	run.next_boss_time = 1e9
	run.next_elite = 1e9
	run.next_swarm = 1e9
	for id in ["petal", "meteor", "bubble", "spirit"]:
		run.player.weapons[id] = 5
	for k in ["bee", "frog", "snail", "cloudlet", "healer", "knight"]:
		for i in 3:
			run._spawn_enemy(k, run.player.position + Vector2.from_angle(randf() * TAU) * randf_range(150, 400))


func _process(_delta: float) -> void:
	frames += 1
	run.spawn_acc = 0.0
	run.levelup_queue.clear()
	if run.levelup.visible:
		run.levelup._pick(0)
	var w = run.weapons
	if not w.winds.is_empty():
		seen["petal"] = true
	if not w.meteors.is_empty():
		seen["meteor"] = true
	if not w.bubbles.is_empty():
		seen["bubble"] = true
	for b in w.bubbles:
		if b["held"] != null:
			seen["bubble_trap"] = true
	if not w.burns.is_empty():
		seen["meteor_burn"] = true
	for p in run.projectiles:
		if p.kind == "homing":
			seen["spirit"] = true
	for z in run.hazards.zones:
		seen["zone_" + z["kind"]] = true
	for e in run.enemies:
		if e.kind == "frog" and e.dash_t > 0.0:
			seen["frog_jump"] = true
		if e.kind == "healer" and e.ai_t > 3.9:
			seen["healer_heal"] = true
	# 적이 줄면 계속 보충
	if run.enemy_count() < 30:
		var kinds := ["bee", "frog", "snail", "cloudlet", "healer", "knight", "jelly"]
		run._spawn_enemy(kinds[randi() % kinds.size()], run.player.position + Vector2.from_angle(randf() * TAU) * randf_range(200, 420))
	var out := OS.get_cmdline_user_args()
	if not out.is_empty() and (frames == 400 or frames == 1500 or frames == 1560):
		get_viewport().get_texture().get_image().save_png(out[0] + "/content_%d.png" % frames)
	if frames == 900 and phase == 0:
		phase = 1
		for id in ["petal", "meteor", "bubble", "spirit"]:
			run.player.evolved[id] = true
	if frames == 1800:
		var need := ["petal", "meteor", "bubble", "bubble_trap", "meteor_burn", "spirit", "zone_slime", "zone_zap",
			"frog_jump", "healer_heal"]
		var missing: Array = []
		for k in need:
			if not seen.has(k):
				missing.append(k)
		print("seen: ", seen.keys(), " kills ", run.kills)
		GameData.reset_save()
		if missing.is_empty() and run.kills > 0:
			print("RESULT OK")
		else:
			print("RESULT FAIL missing ", missing)
		get_tree().quit()
