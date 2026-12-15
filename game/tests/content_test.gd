extends Node
## 새 스킬 4종(기본/진화)과 새 잡몹 6종이 실제로 동작하는지 확인합니다.
## 실행: godot --headless --path . res://tests/content_test.tscn  → "RESULT OK"

const U := preload("res://scripts/run/upgrades.gd")

var main
var run
var frames := 0
var seen := {}
var phase := 0
var thief


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	seed(5)
	GameData.reset_save()
	GameData.owned_pets = {"starling": true}
	GameData.selected_pet = "starling"
	main = load("res://scripts/main.gd").new()
	add_child(main)
	main.start_run("normal")
	run = main.current
	run.player.max_hp = 1e9
	run.player.hp = 1e9
	run.next_boss_time = 1e9
	run.next_elite = 1e9
	run.next_swarm = 1e9
	for id in ["petal", "meteor", "bubble", "spirit", "honey"]:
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
	if not w.honeys.is_empty():
		seen["honey"] = true
	if run.dmg_by_src.get("honey", 0.0) > 0.0:
		seen["honey_dmg"] = true
	if not w.burns.is_empty():
		seen["meteor_burn"] = true
	if run.dmg_by_src.get("pet", 0.0) > 0.0:
		seen["pet_shot"] = true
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
	# 보물 다람쥐: 멀어지는지, 잡으면 코인 10개, 오래 두면 도망
	if frames == 10:
		thief = run._spawn_enemy("thief", run.player.position + Vector2(120, 0))
		thief.max_hp = 1e9
		thief.hp = 1e9
	if frames == 60 and thief.position.distance_to(run.player.position) > 135.0:
		seen["thief_flee"] = true
	if frames == 61:
		var coins0 := 0
		for k in run.pickups:
			if k.kind == "coin" and not k.dead:
				coins0 += 1
		var t2 = run._spawn_enemy("thief", run.player.position + Vector2(0, 2000))
		run._kill(t2)
		var coins1 := 0
		for k in run.pickups:
			if k.kind == "coin" and not k.dead:
				coins1 += 1
		if coins1 - coins0 >= 10 and run.special_enemies().has(thief) and not run.special_enemies().has(t2):
			seen["thief_coins"] = true
		thief.ai_t2 = run.THIEF_LIFE + 1.0
	if frames == 64 and thief.dead and not run.special_enemies().has(thief):
		seen["thief_escape"] = true
	# 카드 제외: 뺀 카드는 다시 안 나오고, 횟수가 줄고, 남은 카드는 유지
	if frames == 5:
		var chs: Array = [U._make_choice(run.player, {"type": "passive", "id": "greed"}),
			U._make_choice(run.player, {"type": "passive", "id": "lucky"})]
		run.levelup.open("레벨 업!", chs, 0, run.banishes)
		run.levelup.lock_t = 0.0
		run.levelup.banish_btn.button_pressed = true
		run.levelup._pick(0)
		var again := false
		for n in 300:
			for c in U.roll_choices(run.player, 3):
				if c["id"] == "greed":
					again = true
		var ids: Array = []
		for c in run.levelup.choices:
			ids.append(c["id"])
		if run.banishes == 1 and run.player.banned.has("greed") and not again and not ids.has("greed") \
				and ids.has("lucky") and ids.size() == 2 and not run.levelup.banish_mode:
			seen["banish"] = true
		run.levelup.close()
	# 새 보스 2종: 패턴을 한 번씩 강제로 돌려 탄·소환·장판이 생기는지
	if frames == 6:
		var b0: int = run.hazards.bullets.size()
		var z0: int = run.hazards.zones.size()
		var n0: int = run.enemy_count()
		var hive = run._spawn_enemy("hive", run.player.position + Vector2(0, 2400))
		var dir: Vector2 = (run.player.position - hive.position).normalized()
		hive._hive(7.5, dir, Vector2.ZERO)
		if run.hazards.bullets.size() >= b0 + 5 and run.enemy_count() >= n0 + 6 and run.hazards.zones.size() >= z0 + 3:
			seen["boss_hive"] = true
		var b1: int = run.hazards.bullets.size()
		var z1: int = run.hazards.zones.size()
		var fr = run._spawn_enemy("frost", run.player.position + Vector2(0, -2400))
		fr._frost(6.5, dir, Vector2.ZERO)
		if run.hazards.bullets.size() >= b1 + 3 and run.hazards.zones.size() >= z1 + 6:
			seen["boss_frost"] = true
		run.kill_silent(hive)
		run.kill_silent(fr)
	# 대시 회피: 탄이 통과하고, 대시 1번에 1회만 쿨타임 환급
	if frames == 70:
		var pl = run.player
		pl.dash_cd = 0.0
		pl.try_dash()
		var cd0: float = pl.dash_cd
		var hp0: float = pl.hp
		var nb: int = run.hazards.bullets.size()
		run.enemy_shoot(pl.position, Vector2.ZERO, 10.0, 50.0, Color.WHITE)
		run.enemy_shoot(pl.position, Vector2.ZERO, 10.0, 50.0, Color.WHITE)
		run._update_hazards(0.001)
		if run.dodges == 1 and is_equal_approx(pl.dash_cd, cd0 - run.DODGE_REFUND) and pl.hp == hp0 \
				and run.hazards.bullets.size() == nb + 2:
			seen["dodge"] = true
		run.hazards.bullets.clear()
	if frames == 900 and phase == 0:
		phase = 1
		for id in ["petal", "meteor", "bubble", "spirit", "honey"]:
			run.player.evolved[id] = true
	if frames == 1800:
		var need := ["petal", "meteor", "bubble", "bubble_trap", "meteor_burn", "spirit", "zone_slime", "zone_zap",
			"frog_jump", "healer_heal", "thief_flee", "thief_coins", "thief_escape", "pet_shot", "honey", "honey_dmg", "banish", "boss_hive", "boss_frost", "dodge"]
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
