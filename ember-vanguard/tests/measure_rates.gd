extends SceneTree
## 밸런스 측정: 일반맵에서 자동 사냥 N분 동안 분당 처치·골드·사망. 실행: godot --headless --path . -s res://tests/measure_rates.gd -- --preset=rich --map=6 --min=3 [--acc=원정대레벨]
func _init():
	var args := {}
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--") and a.contains("="):
			var kv := a.substr(2).split("=", true, 1)
			args[kv[0]] = kv[1]
	var st: GameState = GameSession.new_state()
	if args.has("preset"):
		st = Presets.make(args.preset)
	if args.has("acc"):   # 원정대 레벨 지정 (예: --acc=1 → 레벨 보너스 없이 비교)
		st.acc_level = int(args.acc)
	if args.has("mobs"):  # 일반맵 몹 수 지정 (기본 GC.FIELD_MOBS_BASE ~ 최대)
		st.mob_up = clampi(int(args.mobs) - GC.FIELD_MOBS_BASE, 0, GC.MOB_UP_MAX)
	if args.has("leader"):
		for h in st.heroes:
			if GC.cls(h.cls).key == args.leader:
				HeroSystem.set_leader(st, h.uid)
				break
	var g := GameSession.new(st, 7)
	var mp := int(args.get("map", str(st.map)))
	st.bosses_cleared = maxi(st.bosses_cleared, GC.map_def(mp).region)
	g.battle.enter_map(mp)
	var mins := float(args.get("min", "3"))
	var gold0 := st.gold
	var k0 := st.stat(GameState.Stat.KILLS)
	var deaths := 0
	var t := 0.0
	var multi := {}
	var splash_n := 0
	var splash_hits := 0
	var skills := 0
	var blinks := 0
	var retreats := 0
	var lv0 := st.acc_level
	var min_hp := 1.0
	var exp0 := st.exp_total
	while t < mins * 60.0:
		g.tick(0.1)
		t += 0.1
		var kills_this := 0
		for e in g.battle.events:
			if e.t == BattleSystem.Ev.HERO_DOWN:
				deaths += 1
			if e.t == BattleSystem.Ev.KILL:
				kills_this += 1
			if e.t == BattleSystem.Ev.SPLASH:
				splash_n += 1
				splash_hits += int(e.n)
			if e.t == BattleSystem.Ev.SKILL:
				skills += 1
			if e.t == BattleSystem.Ev.BLINK:
				blinks += 1
			if e.t == BattleSystem.Ev.RETREAT:
				retreats += 1
		if kills_this > 0:
			var b := mini(kills_this, 10)
			multi[b] = multi.get(b, 0) + 1
		g.battle.events.clear()
		var lu = g.battle.leader_unit()
		if lu != null and lu.alive:
			min_hp = minf(min_hp, lu.hp / lu.max_hp)
	var kills := st.stat(GameState.Stat.KILLS) - k0
	var lead = HeroSystem.leader(st)
	print("map=%d %s lv%d mobs=%d leader=%s lv%d rar%d power=%s rec=%s | %.1f분: 처치 %d (분당 %.1f), 골드/분 %s, 경험치/분 %s, 원정대 Lv %d→%d, 사망 %d, 최저HP %d%%, 기본공격 평균 %.2f마리, 스킬 %d회, 블링크 %d회, 후퇴 %d회(끝 맵 %d) | 0.1초당 처치수 %s" % [mp, GC.map_def(mp).name, GC.map_def(mp).lv, GC.field_mobs(st.mob_up),
		GC.cls(lead.cls).name, lead.lv, lead.rar, Fmt.num(HeroSystem.solo_power(st, lead)), Fmt.num(HeroSystem.rec_power(mp)), mins, kills, kills / mins, Fmt.num((st.gold - gold0) / mins),
		Fmt.num((st.exp_total - exp0) / mins), lv0, st.acc_level, deaths, roundi(min_hp * 100), float(splash_hits) / maxf(1, splash_n), skills, blinks, retreats, st.map, str(multi)])
	quit()
