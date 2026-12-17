extends "res://tests/run_tests.gd"
## 시드를 바꿔 3시간 시뮬레이션만 돌린다 (밸런스 확인용): -- --seed=N
func _init() -> void:
	var seed := 42
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--seed="):
			seed = int(a.substr(7))
	var sim := GameSession.new(null, seed)
	sim.on_resume(0, "2026-12-16")
	var t := 0.0
	var last_auto := -1
	var marks := {}
	var max_t := -1
	while t < 3 * 3600:
		sim.tick(0.1)
		t += 0.1
		for e in sim.battle.events:
			if e.t == BattleSystem.Ev.HERO_DOWN and sim.battle.mode == BattleSystem.Mode.FIELD:
				_sim_downs += 1
		sim.battle.events.clear()
		if int(t) % 5 == 0 and int(t) != last_auto:
			last_auto = int(t)
			auto_play(sim, t)
		if max_t < 0 and sim.s.mob_up >= GC.MOB_UP_MAX:
			max_t = int(t / 60)
		for m in [30, 60, 120, 180]:
			if not marks.has(m) and t >= m * 60 - 0.05:
				marks[m] = "%s/%s/%d" % [Fmt.num(sim.s.rate_gpm), Fmt.num(HeroSystem.power_score(sim.s)), GC.field_mobs(sim.s.mob_up)]
	print("SEED %d bosses %s downs %d kills %d | 30m %s 60m %s 120m %s 180m %s (gpm/party power/mobs) mobs %d, max at %s" % [seed, str(_boss_times), _sim_downs, sim.s.stat(0), marks.get(30, "-"), marks.get(60, "-"), marks.get(120, "-"), marks.get(180, "-"), GC.field_mobs(sim.s.mob_up), ("%d분" % max_t) if max_t >= 0 else "-"])
	quit(0)
