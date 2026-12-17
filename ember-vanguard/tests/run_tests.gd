extends SceneTree
## 헤드리스 테스트: godot --headless --path . -s res://tests/run_tests.gd

var fails := 0
var _hour_marks := []        # 시간별 [처치한 지역 보스 수, 전투력]


func check(cond: bool, name: String) -> void:
	print(("PASS " if cond else "FAIL ") + name)
	if not cond:
		fails += 1


func _init() -> void:
	run_core()
	for t in extra_tests():
		t.call()
	run_simulation()
	print("ALL PASSED" if fails == 0 else "%d FAILED" % fails)
	quit(0 if fails == 0 else 1)


func extra_tests() -> Array:
	return [t_daily, t_attend, t_pass_ach, t_summon, t_codex_bulk, t_event, t_guide, t_no_ads,
		t_maps, t_move, t_field_drops, t_boss_stone, t_engrave, t_tele, t_raid, t_migrate,
		t_aoe, t_horde, t_retreat, t_heal_kill, t_field_skill, t_exp_level, t_rates, t_offline_rate, t_mass_hunt,
		t_mob_up, t_blink, t_blink_auto, t_mob_rate]


func _fresh(date := "2026-12-16") -> GameSession:
	var g := GameSession.new(null, 77)
	g.on_resume(1_800_000_000, date)
	return g


func _run(g: GameSession, secs: float, dt := 0.05) -> void:
	var t := 0.0
	while t < secs:
		g.tick(dt)
		t += dt


func _count(g: GameSession, ev: int, cond := Callable()) -> int:
	var n := 0
	for e in g.battle.events:
		if e.t == ev and (not cond.is_valid() or cond.call(e)):
			n += 1
	return n


# ═════════ 라이브 운영 (기존 회차) ═════════
func t_daily() -> void:
	var g := _fresh()
	var s := g.s
	check(LiveOps.mission_progress(s, 2) == 0 and LiveOps.claim_mission(s, 2) != "" and s.gems == 30, "4회 미션: 미완료 시 수령 불가")
	s.gold = 1e9
	for i in 10:
		HeroSystem.summon_gold(s, g.rng)
	var gems := s.gems
	var msg := LiveOps.claim_mission(s, 2)
	check(LiveOps.mission_done(s, 2) and s.gems == gems + 10 and s.pass_xp == 30 and LiveOps.claim_mission(s, 2) == "이미 받았습니다.", "4회 미션: 소환 10회 완료 → 보석·패스XP 1회 지급 (%s)" % msg)
	g.set_clock(1_800_086_400, "2026-12-17")
	check(LiveOps.mission_progress(s, 2) == 0 and not s.daily_claimed[2], "4회 미션: 날짜 변경 시 초기화")


func t_attend() -> void:
	var g := _fresh()
	var s := g.s
	var r1 := LiveOps.attend(s, "2026-12-16")
	var r2 := LiveOps.attend(s, "2026-12-16")
	check(s.gems == 60 and r2 == "오늘은 이미 출석했습니다.", "4회 출석: 하루 1회, 1일차 보석 30 (%s)" % r1)
	for d in range(17, 23):
		LiveOps.attend(s, "2026-12-%d" % d)
	check(s.attend_count == 7 and s.legend_tickets == 1 and s.summon_tickets == 1, "4회 출석: 7일차 전설 소환권, 4일차 영웅 소환권")


func t_pass_ach() -> void:
	var g := _fresh()
	var s := g.s
	s.pass_xp = 1000
	check(LiveOps.pass_tier(s) == 10 and LiveOps.claimable_pass(s) == 10, "5회 패스: XP 1000 → 10단계, 무료 10개 수령 가능")
	var g0 := s.gems
	var n := LiveOps.claim_pass_all(s)
	check(n == 10 and s.gems == g0 + 4 * 30 and s.stones >= 4 * 20 and s.summon_tickets == 2 and LiveOps.claimable_pass(s) == 0,
		"5회 패스(무료만): 10단계 일괄 수령 — 보석 120, 강화석 80, 영웅 소환권 2")
	s.bosses_cleared = 2
	var c := LiveOps.claimable_ach(s)
	LiveOps.claim_ach(s, 7)
	LiveOps.claim_ach(s, 7)
	check(c == 1 and LiveOps.ach_level(s, 7) == 2 and not LiveOps.ach_ready(s, 7), "업적 개척자: 지역 보스 2마리 첫 처치 → 2단계까지")


func t_summon() -> void:
	var s := GameSession.new_state()
	var rng := RandomNumberGenerator.new()
	rng.seed = 11
	s.gems = 100000
	var max_gap := 0
	var gap := 0
	var legends := 0
	for k in 300:
		s.heroes.clear()
		s.party.clear()
		var r := HeroSystem.summon_gems_10(s, rng)
		for h in r:
			gap += 1
			if h.rar >= GC.Rar.LEGEND:
				legends += 1
				max_gap = maxi(max_gap, gap)
				gap = 0
	check(max_gap <= LiveOps.PREMIUM_PITY and s.gems == 100000 - 300 * LiveOps.PREMIUM_10_GEMS, "7회 소환: 10연 가격, 천장 %d회 이내 전설 보장 (최대 간격 %d, 전설 %d/3000)" % [LiveOps.PREMIUM_PITY, max_gap, legends])
	s.heroes.clear()
	s.legend_tickets = 1
	var t := HeroSystem.summon_ticket(s, rng, true)
	check(t.rar == GC.Rar.LEGEND and s.legend_tickets == 0, "7회 소환: 전설 확정 소환권")
	s.heroes.clear()
	for i in GC.MAX_HEROES - 5:
		s.heroes.append({"uid": 1000 + i, "cls": 0, "rar": 0, "lv": 1})
	check(HeroSystem.summon_gems_10(s, rng)[0].has("error"), "7회 소환: 보관함 10칸 부족 시 10연 차단")


func t_codex_bulk() -> void:
	var s := GameState.new()
	for i in 9:
		s.heroes.append({"uid": s.next_uid, "cls": 2, "rar": 0, "lv": 1 + i})
		s.next_uid += 1
	s.normalize()
	var n := HeroSystem.merge_all(s)
	check(n == 4 and s.heroes.size() == 1 and s.heroes[0].rar == 2 and s.heroes[0].lv == 9, "8회 일괄 조합: 일반 9 → 희귀 3 → 영웅 1 (조합 %d회)" % n)
	check(LiveOps.codex_count(s) == 3 and absf(LiveOps.codex_bonus(s) - 0.03) < 1e-9, "8회 도감: 일반·희귀·영웅 3칸 기록, 보너스 +3%")
	var ps := HeroSystem.party_stats(s)
	check(absf(ps.atk_mult - 1.03) < 1e-9, "8회 도감: 파티 공격력 배수에 반영")
	s.gold = 1e6
	s.party = [s.heroes[0].uid]
	var lv: int = s.heroes[0].lv
	check(HeroSystem.level_party_auto(s, 5) == 5 and s.heroes[0].lv == lv + 5, "8회 일괄 레벨업: 5회")
	for c in [1, 3, 0, 5, 7, 6]:
		s.heroes.append({"uid": s.next_uid, "cls": c, "rar": 1, "lv": 5})
		s.next_uid += 1
	HeroSystem.auto_party(s)
	var has_tank := false
	for uid in s.party:
		if GC.cls(HeroSystem.find(s, uid).cls).role == GC.Role.TANK:
			has_tank = true
	var lead = HeroSystem.leader(s)
	var best_solo := 0.0
	for h in s.heroes:
		best_solo = maxf(best_solo, HeroSystem.solo_power(s, h))
	check(s.party.size() == GC.MAX_PARTY and has_tank and absf(HeroSystem.solo_power(s, lead) - best_solo) < 1e-6,
		"자동 편성: 보스 파티 3명(탱커 포함), 대표 = 혼자 싸울 때 가장 강한 영웅")


func t_event() -> void:
	check(LiveOps.event_season("2026-12-16") == "2026-12-14" and LiveOps.event_season("2026-12-20") == "2026-12-14"
		and LiveOps.event_season("2026-12-21") == "2026-12-21", "9회 이벤트: 월요일 시작 주간 시즌 (12-16 수요일 → 12-14)")
	check(LiveOps.event_days_left("2026-12-16") == 5 and LiveOps.event_days_left("2026-12-20") == 1, "9회 이벤트: 남은 일수")
	var g := _fresh()
	var s := g.s
	var t0 := s.event_tokens
	for i in 200:
		LiveOps.on_kill(s, g.rng, false)
	check(s.event_tokens == t0, "이벤트: 몬스터 %d마리 처치 전에는 미해금" % LiveOps.UNLOCK.event_kills)
	s.add_stat(GameState.Stat.KILLS, LiveOps.UNLOCK.event_kills)
	for i in 10000:
		LiveOps.on_kill(s, g.rng, false)
	var expect_tok := 10000 * LiveOps.EVENT_TOKEN_CHANCE
	check(s.event_tokens > expect_tok * 0.65 and s.event_tokens < expect_tok * 1.35, "9회 이벤트: 처치당 약 %.1f%% 확률로 불씨 (%d/10000)" % [LiveOps.EVENT_TOKEN_CHANCE * 100, s.event_tokens])
	s.event_tokens = 10000
	LiveOps.buy_event(s, 3)
	check(s.legend_tickets == 1 and LiveOps.buy_event(s, 3).begins_with("이번 시즌"), "9회 이벤트: 상점 구매 한도")
	g.set_clock(g.now_unix + 6 * 86400, "2026-12-22")
	check(s.event_tokens == 0 and s.event_bought[3] == 0, "9회 이벤트: 새 시즌에 불씨·구매 기록 초기화")


func t_guide() -> void:
	var g := _fresh()
	var s := g.s
	check(not LiveOps.guide_ready(s), "10회 가이드: 시작 시 미완료")
	s.gold = 1000
	HeroSystem.summon_gold(s, g.rng)
	var gems := s.gems
	LiveOps.claim_guide(s)
	check(s.guide_step == 1 and s.gems == gems + LiveOps.GUIDE[0].gems, "10회 가이드: 소환 1회 → 다음 단계, 보석 지급")
	check(not LiveOps.raid_unlocked(s) and not LiveOps.event_unlocked(s), "해금: 초반에는 레이드·이벤트 잠김")
	s.bosses_cleared = 1
	check(LiveOps.raid_unlocked(s), "해금: 첫 지역 보스 처치 후 레이드 열림")


func t_no_ads() -> void:
	var names := ""
	for m in LiveOps.MISSIONS:
		names += m.name
	check(not ("광고" in names) and not ("pass_premium" in GameState.new().to_dict()) and not ("ad_counts" in GameState.new().to_dict()),
		"광고·결제 제외: 광고 미션·프리미엄 패스·광고 기록 없음")


# ═════════ 맵 사냥 ═════════
func t_maps() -> void:
	var g := _fresh()
	var b := g.battle
	check(b.mode == BattleSystem.Mode.FIELD and b.heroes.size() == 1 and b.heroes[0].uid == g.s.party[0] and b.mobs.size() == GC.field_mobs(g.s.mob_up),
		"일반맵: 대표 1명만 출전, 몹 %d마리" % b.mobs.size())
	var err := b.enter_map(3)
	check(err != "" and g.s.map == 0, "잠긴 지역 입장 불가 (%s)" % err)
	check(b.enter_map(2) == "" and b.mode == BattleSystem.Mode.BOSS and b.heroes.size() == 3, "보스맵: 보스 파티 3명 출전")
	_run(g, 2.0)
	check(b.boss_unit() != null and b.boss_unit().alive and b.mobs.size() == 1, "보스맵: 보스 1마리 등장")
	check(b.enter_map(1) == "" and b.mode == BattleSystem.Mode.FIELD and b.heroes.size() == 1 and g.s.last_field == 1, "일반맵 복귀: 다시 1명, 마지막 일반맵 기록")
	# 맵별 장비 등급: 뒤 맵일수록 기대 등급이 높고, 최고 등급이 낮아지지 않는다
	var prev_avg := -1.0
	var prev_top := -1
	var ok := true
	var fields := 0
	for md in GC.MAPS:
		if md.kind != "field":
			continue
		fields += 1
		var avg := 0.0
		var top := 0
		var tot := 0.0
		for i in md.drop.size():
			avg += i * md.drop[i]
			tot += md.drop[i]
			if md.drop[i] > 0:
				top = i
		avg /= tot
		ok = ok and absf(tot - 100.0) < 1e-6 and avg > prev_avg and top >= prev_top
		prev_avg = avg
		prev_top = top
	check(ok and fields == 10, "맵별 장비: 일반맵 10곳, 뒤 맵일수록 기대 등급 상승·최고 등급 유지 (마지막 맵 기대 등급 %.2f)" % prev_avg)
	var bosses := 0
	var stone_ok := true
	for md in GC.MAPS:
		if md.kind == "boss":
			bosses += 1
			stone_ok = stone_ok and md.stone > 0.0 and md.stone <= 5.0
	check(bosses == 5 and stone_ok, "보스맵 5곳, 스킬 각인석 확률 모두 5% 이하")


func t_move() -> void:
	var g := _fresh()
	var b := g.battle
	var s := g.s
	s.auto_hunt = false
	# 좁은 사냥터는 시작 자리 가까이에도 무리가 있으므로, 이동만 재는 동안은 몹을 비운다
	for mm in b.mobs:
		mm.alive = false
		mm.dead_t = 1e9
	_run(g, 0.5)
	var u = b.leader_unit()
	var x0: float = u.pos.x
	b.set_input(Vector2(1, 0))
	b.events.clear()
	_run(g, 1.0)
	var moved: float = u.pos.x - x0
	var atk_while_moving := _count(g, BattleSystem.Ev.ATK, func(e): return e.h == 0)
	check(absf(moved - GC.HERO_SPEED) < 0.35 and atk_while_moving == 0, "직접 이동: 1초에 %.2f 이동 (속도 %.1f), 이동 중 공격 없음" % [moved, GC.HERO_SPEED])
	b.set_input(Vector2.ZERO)
	var x1: float = u.pos.x
	_run(g, 2.0)
	check(absf(u.pos.x - x1) < 0.01, "자동 사냥 끔: 입력이 없으면 제자리")
	b.set_input(Vector2(1, 0))
	_run(g, 6.0)
	check(u.pos.x <= b.half.x - 0.5 + 1e-4 and u.pos.x > b.half.x - 1.0, "맵 경계: 오른쪽 끝에서 멈춤 (x=%.2f)" % u.pos.x)
	b.set_input(Vector2.ZERO)
	# 몹 옆에 세우면 멈춘 상태에서 자동 공격
	b.enter_map(0)
	u = b.leader_unit()
	var m = b.mobs[0]
	u.pos = m.pos + Vector2(-0.95, 0)
	b.events.clear()
	_run(g, 1.5)
	check(_count(g, BattleSystem.Ev.ATK, func(e): return e.h == 0) > 0 and _count(g, BattleSystem.Ev.HIT) > 0, "멈추면 사거리 안의 적을 자동 공격")
	# 자동 사냥 켜면 입력을 놓은 뒤 스스로 몹을 찾아 이동 (몹 한 마리만 4.5 거리에 남김, 블링크는 대기 중)
	s.auto_hunt = true
	b.enter_map(0)
	u = b.leader_unit()
	u.pos = Vector2(-b.half.x + 1.0, 0.0)
	u.blink_t = 999.0
	for mm in b.mobs:
		mm.alive = false
		mm.dead_t = 1e9
	var t1 = b.mobs[0]
	t1.alive = true
	t1.pos = u.pos + Vector2(8.0, 0.0)   # 몹이 먼저 알아채는 거리(6)보다 멀리
	t1.home = t1.pos
	var near0: float = u.pos.distance_to(t1.pos)
	b.events.clear()
	_run(g, near0 / GC.HERO_SPEED + 1.0)
	var hits := _count(g, BattleSystem.Ev.ATK, func(e): return e.h == 0)
	var walked: float = u.pos.distance_to(Vector2(-b.half.x + 1.0, 0.0))
	check(hits > 0 and walked > 1.5, "자동 사냥: 입력이 없으면 %.1f 떨어진 몹에게 가서 공격 (%.1f 이동, 공격 %d회)" % [near0, walked, hits])


func t_field_drops() -> void:
	for mid in [0, 12]:
		var g := GameSession.new(null, 31 + mid)
		g.on_resume(1_800_000_000, "2026-12-16")
		var s := g.s
		s.bosses_cleared = 5
		g.battle.enter_map(mid)
		var md := GC.map_def(mid)
		var counts := [0, 0, 0, 0, 0]
		var drops := 0
		var n := 6000
		var mob: Dictionary = g.battle.mobs[0]
		for i in n:
			mob.alive = true
			g.battle.events.clear()
			g.battle._kill(mob)
			for e in g.battle.events:
				if e.t == BattleSystem.Ev.DROP:
					drops += 1
					counts[e.v] += 1
			if s.equips.size() > 50:
				s.equips.clear()
				s.equipped = [0, 0, 0]
		var bad := false
		for r in 5:
			if md.drop[r] <= 0.0 and counts[r] > 0:
				bad = true
		var rate := float(drops) / n
		check(not bad and absf(rate - GC.EQUIP_DROP_CHANCE) < 0.0045, "맵 %s: 장비 %.2f%% 획득 (설정 %.1f%%), 표에 없는 등급 없음 %s" % [md.name, rate * 100, GC.EQUIP_DROP_CHANCE * 100, str(counts)])


func t_boss_stone() -> void:
	var g := _fresh()
	var s := g.s
	var b := g.battle
	b.enter_map(2)
	_run(g, 2.0)
	var boss: Dictionary = b.boss_unit()
	var equips := s.equips.size()
	var n := 4000
	b._kill(boss)
	check(s.bosses_cleared == 1 and b.can_enter(3) == "", "보스 첫 처치 → 다음 지역 해금")
	for i in n - 1:
		boss.alive = true
		b._kill(boss)
	var rate := float(s.skill_stones) / n * 100.0
	check(rate > 0.8 and rate < 2.3 and s.equips.size() == equips, "보스 드랍: 스킬 각인석 %.2f%% (설정 %.1f%%, 낮은 확률), 장비는 나오지 않음" % [rate, GC.map_def(2).stone])
	check(s.stat(GameState.Stat.BOSS_KILLS) == n and s.bosses_cleared == 1, "보스 반복 처치: 처치 수 누적, 해금은 한 번만")


func t_engrave() -> void:
	var g := _fresh()
	var s := g.s
	var lead = HeroSystem.leader(s)
	var c: int = lead.cls
	check(HeroSystem.engrave(s, c).begins_with("스킬 각인석이 없습니다"), "각인: 각인석이 없으면 불가")
	var dps0 := HeroSystem.estimated_dps(HeroSystem.leader_stats(s))
	s.skill_stones = 6
	var ok := true
	for i in GC.ENGRAVE_MAX:
		ok = ok and not HeroSystem.engrave(s, c).begins_with("이미")
	var dps1 := HeroSystem.estimated_dps(HeroSystem.leader_stats(s))
	check(ok and HeroSystem.engrave_level(s, c) == GC.ENGRAVE_MAX and HeroSystem.engrave(s, c).begins_with("이미") and s.skill_stones == 1,
		"각인: 5단계까지 각인석 1개씩, 최대 단계에서 정지")
	check(absf(HeroSystem.engrave_mult(5) - 4.0) < 1e-9 and absf(HeroSystem.engrave_cd(5) - 0.7) < 1e-9 and dps1 > dps0 * 1.5,
		"각인 5단계: 스킬 위력 ×4, 재사용 대기 ×0.7 (예상 DPS %.1f → %.1f)" % [dps0, dps1])
	g.battle.mark_dirty()
	_run(g, 0.1)
	var u = g.battle.leader_unit()
	check(u.elv == 5 and absf(u.emult - 4.0) < 1e-9, "각인이 출전 중인 영웅에 바로 반영")


func t_tele() -> void:
	var g := _fresh()
	var s := g.s
	var b := g.battle
	s.auto_hunt = false
	b.enter_map(2)
	_run(g, 2.0)
	var u = b.leader_unit()
	var boss = b.boss_unit()
	boss.pattern_t = 999.0
	boss.atk_t = 999.0
	boss.pos = Vector2(b.half.x - 1.0, b.half.y - 1.0)
	u.pos = Vector2(-3, 0)
	var hp0: float = u.hp
	b.teles.append({"id": 9001, "pos": u.pos, "r": GC.TELE_RADIUS, "t": 0.3, "dur": 0.3, "dmg": 10.0})
	b.teles.append({"id": 9002, "pos": u.pos + Vector2(8, 0), "r": GC.TELE_RADIUS, "t": 0.3, "dur": 0.3, "dmg": 999999.0})
	_run(g, 0.5)
	var lost: float = hp0 - u.hp
	check(u.alive and lost > 0.0 and lost <= 10.0, "장판: 범위 안의 영웅만 피해 (%.1f), 먼 장판은 무해" % lost)
	# 직접 조작으로 피하면 피해 없음
	hp0 = u.hp
	b.teles.append({"id": 9003, "pos": u.pos, "r": GC.TELE_RADIUS, "t": GC.TELE_WINDUP, "dur": GC.TELE_WINDUP, "dmg": 50.0})
	b.set_input(Vector2(0, -1))
	_run(g, GC.TELE_WINDUP + 0.1)
	b.set_input(Vector2.ZERO)
	check(u.hp >= hp0 - 1e-6, "장판: 예고 시간 안에 범위 밖으로 이동하면 피해 없음")
	# 자동 조작 영웅의 회피: 반응 시간이 랜덤이라 대부분 피하지만 가끔 맞는다
	var dodged := 0
	var trials := 60
	for k in trials:
		var a = b.heroes[1]
		a.alive = true
		a.hp = a.max_hp
		a.shield = 0.0
		a.dodging = false
		a.pos = Vector2(-2, 2)
		var before: float = a.hp
		b.teles.append({"id": 9100 + k, "pos": a.pos, "r": GC.TELE_RADIUS, "t": GC.TELE_WINDUP, "dur": GC.TELE_WINDUP, "dmg": 1.0})
		_run(g, GC.TELE_WINDUP + 0.1)
		if a.hp >= before - 1e-6:
			dodged += 1
	check(dodged > trials * 0.4 and dodged < trials, "자동 회피: %d/%d 성공 (직접 조작이 더 확실)" % [dodged, trials])


func t_raid() -> void:
	var g := _fresh()
	var s := g.s
	RaidSystem.refresh_tickets(s, "2026-12-16")
	s.raid_tickets = 0
	RaidSystem.refresh_tickets(s, "2026-12-16")
	var same := s.raid_tickets == 0
	RaidSystem.refresh_tickets(s, "2026-12-17")
	check(same and s.raid_tickets == GC.RAID_TICKETS, "레이드 입장권: 날짜 바뀔 때만 충전")
	g.battle.enter_map(1)
	check(g.raid.start() == "" and s.raid_tickets == GC.RAID_TICKETS - 1 and g.raid.running and g.battle.heroes.size() == 3, "레이드 시작: 입장권 1장, 보스 파티 3명")
	check(g.battle.enter_map(0) != "", "레이드 중 맵 이동 불가")
	var gems := s.gems
	var ends := 0
	var t := 0.0
	while t < GC.RAID_DURATION + 5.0:
		g.tick(0.05)
		t += 0.05
		for e in g.battle.events:
			if e.t == BattleSystem.Ev.RAID_END:
				ends += 1
		g.battle.events.clear()
	var tier := g.raid.last_tier
	var expect: int = GC.RAID_TIER_GEMS[tier] if tier >= 0 else 0
	check(not g.raid.running and ends == 1 and s.map == 1 and g.battle.mode == BattleSystem.Mode.FIELD and s.gems == gems + expect,
		"레이드 종료: 한 번만 정산, 원래 맵(1)으로 복귀 (%s)" % g.raid.last_result)


# ═════════ 대량 사냥 (한 번에 여러 마리·분당 획득량) ═════════
## 틱을 돌리며 특정 이벤트를 모은다 (이벤트 버퍼가 넘치지 않게 매 틱 비움)
func _run_collect(g: GameSession, secs: float, ev: int, dt := 0.1) -> Array:
	var out := []
	var t := 0.0
	while t < secs:
		g.tick(dt)
		t += dt
		for e in g.battle.events:
			if e.t == ev:
				out.append(e)
		g.battle.events.clear()
	return out


func t_aoe() -> void:
	for c in GC.CLASSES:
		if not (c.get("aoe", "") in ["arc", "circle", "line"] and float(c.get("aoe_r", 0.0)) > 0.0):
			check(false, "범위 기본 공격 정의 없음: %s" % c.name)
	# [클래스, 공격 지점, 범위 안 몹 위치, 범위 밖 몹 위치] — 공격하는 영웅은 (0,0)
	var cases := [
		[2, Vector2(1, 0), [Vector2(1.5, 0.8), Vector2(1.0, -1.2), Vector2(2.0, 0.3), Vector2(0.3, 1.5)], [Vector2(-1.0, 0.0), Vector2(3.6, 0.0)]],
		[1, Vector2(1, 0), [Vector2(2.5, 0.0), Vector2(1.0, 1.8), Vector2(0.0, -1.0)], [Vector2(4.0, 0.0), Vector2(1.0, -3.0)]],
		[3, Vector2(3, 0), [Vector2(1.5, 0.3), Vector2(4.5, -0.4), Vector2(5.8, 0.2)], [Vector2(2.0, 1.5), Vector2(7.5, 0.0)]],
	]
	for c in cases:
		var g := _fresh()
		var b := g.battle
		var d: Dictionary = GC.cls(c[0])
		var u: Dictionary = b.leader_unit().duplicate()
		u.def = d
		var all_pos: Array = [c[1]] + c[2] + c[3]
		var used: Array = []
		for i in b.mobs.size():
			var m: Dictionary = b.mobs[i]
			m.alive = i < all_pos.size()
			if m.alive:
				m.pos = all_pos[i]
				m.hp = m.max_hp
				used.append(m)
		b.events.clear()
		b._basic_hit(u, used[0], c[1], Vector2.ZERO, 1e12, false)
		var n_in: int = 1 + c[2].size()
		var ok := true
		for i in used.size():
			if (i < n_in) == bool(used[i].alive):
				ok = false
		var splash := b.events.filter(func(e): return e.t == BattleSystem.Ev.SPLASH)
		check(ok and splash.size() == 1 and int(splash[0].n) == n_in,
			"기본 공격 범위 (%s, %s 반경 %.2f): 대상 포함 %d마리 한 번에 처치, 범위 밖 %d마리는 무사" % [d.name, d.aoe, d.aoe_r, n_in, c[3].size()])


func t_horde() -> void:
	# 일반맵 몹은 영웅 둘레 가까운 고리에서 생겨나 처음부터 모두 영웅을 쫓는다 (몹 수 최대로 확인)
	var g := _fresh()
	g.s.mob_up = GC.MOB_UP_MAX
	g.battle.enter_map(0)
	var b := g.battle
	var u = b.leader_unit()
	var chase := 0
	var dmin := 1e9
	var dmax := 0.0
	for m in b.mobs:
		if m.state == BattleSystem.MobState.CHASE and m.target == u.slot:
			chase += 1
		var d: float = (m.pos as Vector2).distance_to(u.pos)
		dmin = minf(dmin, d)
		dmax = maxf(dmax, d)
	check(chase == b.mobs.size() and dmax <= GC.SPAWN_MAX + 0.01 and dmin >= 1.5,
		"몰려오는 몹: 입장하면 %d마리 모두 영웅 둘레 %.1f~%.1f 거리에서 생겨나 바로 추격" % [b.mobs.size(), dmin, dmax])
	# 영웅이 가만히 있어도 몹이 다가온다 (자동 사냥 끔, 공격 안 받게 무적 처리 없이 2초만)
	g.s.auto_hunt = false
	var avg0 := 0.0
	for m in b.mobs:
		avg0 += (m.pos as Vector2).distance_to(u.pos)
	avg0 /= b.mobs.size()
	_run(g, 2.0)
	var avg1 := 0.0
	var n := 0
	for m in b.mobs:
		if m.alive:
			avg1 += (m.pos as Vector2).distance_to(u.pos)
			n += 1
	avg1 /= maxi(1, n)
	check(avg1 < avg0 - 2.0, "몰려오는 몹: 가만히 서 있어도 2초 만에 평균 거리 %.1f → %.1f" % [avg0, avg1])
	# 처치하면 MOB_RESPAWN초 뒤 영웅 둘레에 다시 생긴다 (횟수 제한 없음). 영웅이 맵 반대쪽으로 가면 그 둘레에 생긴다.
	u.pos = Vector2(b.half.x - 2.0, b.half.y - 2.0)
	for m in b.mobs:
		b._kill(m, 0)
	b.events.clear()
	var spawned := _run_collect(g, GC.MOB_RESPAWN + 0.15, BattleSystem.Ev.MOB_SPAWN)
	var far := 0.0
	var ids := {}
	for m in b.mobs:
		ids[m.id] = true
		if m.alive:
			far = maxf(far, (m.pos as Vector2).distance_to(u.pos))
	check(spawned.size() == b.mobs.size() and far <= GC.SPAWN_MAX + 1.0,
		"무한 재생성: 전부 처치 → %.1f초 뒤 %d마리가 영웅 둘레(최대 %.1f 거리)에 다시 생김" % [GC.MOB_RESPAWN, spawned.size(), far])
	var rounds := 0
	for k in 5:
		for m in b.mobs:
			if m.alive:
				b._kill(m, 0)
		var sp := _run_collect(g, GC.MOB_RESPAWN + 0.15, BattleSystem.Ev.MOB_SPAWN)
		if sp.size() == b.mobs.size():
			rounds += 1
	check(rounds == 5, "무한 재생성: 전부 처치를 5번 더 반복해도 매번 %d마리 모두 다시 생김" % b.mobs.size())
	# 영웅이 멀리 걸어가도 몹은 돌아가지 않고 따라온다
	g.s.auto_hunt = false
	u.pos = Vector2(-b.half.x + 1.0, 0.0)
	b.set_input(Vector2(1, 0))
	_run(g, 3.0)
	b.set_input(Vector2.ZERO)
	var ret := 0
	var chasing := 0
	for m in b.mobs:
		if m.alive and m.state == BattleSystem.MobState.RETURN:
			ret += 1
		if m.alive and m.state == BattleSystem.MobState.CHASE:
			chasing += 1
	check(ret == 0 and chasing > 0, "몰려오는 몹: 영웅이 멀리 이동해도 돌아가는 몹 없음 (추격 %d마리)" % chasing)


func t_retreat() -> void:
	# 몹이 끝없이 몰려오는 맵에서 60초 안에 3번 쓰러지면 한 단계 낮은 일반맵으로 옮긴다
	var g := _fresh()
	var s := g.s
	var b := g.battle
	b.enter_map(1)
	var ok2 := true
	for k in GC.FIELD_DOWNS_TO_LEAVE:
		var u = b.leader_unit()
		if k < GC.FIELD_DOWNS_TO_LEAVE - 1:
			ok2 = ok2 and s.map == 1
		b._damage_hero(u, u.hp + u.shield + 1.0, -1)
		if k < GC.FIELD_DOWNS_TO_LEAVE - 1:
			_run(g, GC.HERO_REVIVE + 0.2)
	check(ok2 and s.map == 0 and b.map_id == 0 and b.mode == BattleSystem.Mode.FIELD and s.last_field == 0,
		"후퇴: 버섯 숲에서 %d초 안에 %d번 쓰러지면 초원 오솔길로 이동" % [int(GC.FIELD_DOWNS_WINDOW), GC.FIELD_DOWNS_TO_LEAVE])
	# 시간 간격이 길면 옮기지 않는다
	b.enter_map(1)
	for k in GC.FIELD_DOWNS_TO_LEAVE:
		var u2 = b.leader_unit()
		b._damage_hero(u2, u2.hp + u2.shield + 1.0, -1)
		_run(g, GC.FIELD_DOWNS_WINDOW * 0.6)
	check(s.map == 1, "후퇴: 쓰러진 간격이 %d초보다 길면 그대로" % int(GC.FIELD_DOWNS_WINDOW))


func t_heal_kill() -> void:
	var g := _fresh()
	var b := g.battle
	_run(g, 0.2)
	var u = b.leader_unit()
	u.hp = u.max_hp * 0.5
	b._kill(b.mobs[0], 0)
	check(absf(u.hp / u.max_hp - (0.5 + GC.HEAL_PER_KILL)) < 1e-6, "처치 시 회복: 최대 HP의 %d%% (50%% → %.0f%%)" % [roundi(GC.HEAL_PER_KILL * 100), u.hp / u.max_hp * 100])


func t_field_skill() -> void:
	var g := _fresh()
	var b := g.battle
	var u = b.leader_unit()
	u.pos = Vector2.ZERO
	for m in b.mobs:
		m.alive = false
	b.mobs[0].alive = true
	b.mobs[0].pos = Vector2(2.0, 0.0)
	u.ready_t = 0.0
	var lone = b._skill_target(u)
	u.ready_t = GC.FIELD_SKILL_WAIT
	var lone_late = b._skill_target(u)
	u.ready_t = 0.0
	for i in [1, 2]:
		b.mobs[i].alive = true
		b.mobs[i].pos = Vector2(2.0 + 0.5 * i, 0.4 * i)
	var pack = b._skill_target(u)
	check(lone == null and lone_late != null and pack != null,
		"일반맵 스킬: 몹 %d마리 이상 모이면 바로 사용, 한 마리뿐이면 준비 후 %.1f초 기다렸다 사용" % [GC.FIELD_SKILL_PACK, GC.FIELD_SKILL_WAIT])


func t_exp_level() -> void:
	var g := _fresh()
	var s := g.s
	var b := g.battle
	var am0: float = HeroSystem.leader_stats(s).atk_mult
	var hm0: float = HeroSystem.leader_stats(s).hp_mult
	var x0 := s.exp_total
	b._kill(b.mobs[0], 0)
	var per_kill := s.exp_total - x0
	var need := 0.0
	for lv in range(1, 11):
		need += GC.exp_to_next(lv)
	b.events.clear()
	s.exp = 0.0
	b.add_exp(need)
	var ups := _count(g, BattleSystem.Ev.LEVEL_UP)
	var ps := HeroSystem.leader_stats(s)
	check(per_kill == GC.exp_per_kill(GC.map_def(0).lv), "처치 경험치: 맵 Lv.%d 몹 1마리 = %s" % [GC.map_def(0).lv, Fmt.num(per_kill)])
	check(s.acc_level == 11 and s.exp < 1.0 and ups == 1 and absf(ps.atk_mult - am0 - 0.2) < 1e-6 and absf(ps.hp_mult - hm0 - 0.2) < 1e-6,
		"원정대 레벨: 경험치 %s → Lv.11 (알림 1번으로 합침), 공격력·HP 배수 +20%%" % Fmt.num(need))


func t_rates() -> void:
	var g := _fresh()
	var b := g.battle
	var s := g.s
	s.best_gpm[1] = 1.0          # 다른 맵의 이전 최고 기록 (신기록 알림 확인용)
	_run_collect(g, 30.0, BattleSystem.Ev.RATE_RECORD)
	var r30: Dictionary = b.rate.duplicate()
	var best30 := float(s.best_gpm[0])
	var recs := _run_collect(g, 32.0, BattleSystem.Ev.RATE_RECORD)
	b._rate_tick = 0.0
	b._update_rates(0.0)
	var sum_g := 0.0
	var sum_k := 0
	for e in b._gains:
		sum_g += e[1]
		sum_k += e[3]
	var r := b.rate
	check(not r30.full and absf(r30.secs - 30.0) < 1.1 and best30 == 0.0, "분당 획득량: 60초가 차기 전엔 %d초 기준 추정만 표시, 기록 안 함" % roundi(r30.secs))
	check(r.full and absf(r.gold - sum_g) < 0.5 and absf(r.kills - sum_k) < 0.01 and float(s.best_gpm[0]) >= r.gold - 0.5 and s.rate_map == 0 and s.rate_kpm > 0.0,
		"분당 획득량: 최근 60초 합계 = 분당 처치 %d · 골드 %s, 이 맵 최고 기록·방치 보상 기준 저장" % [sum_k, Fmt.num(sum_g)])
	check(recs.size() == 1 and float(recs[0].prev) == 1.0, "분당 골드 신기록 알림: 이전 최고(1)를 넘으면 1번 (20초 간격 제한)")


func t_offline_rate() -> void:
	var s := GameSession.new_state()
	s.last_field = 0
	s.rate_map = 0
	s.rate_kpm = 100.0
	s.rate_gpm = 1000.0
	s.rate_xpm = 500.0
	var r := GameSession.calc_offline(s, 3600.0)
	var eff := GC.OFFLINE_EFFICIENCY
	check(r.measured and r.kills == int(100 * 60 * eff) and r.gold == 1000.0 * 60 * eff and r.exp == 500.0 * 60 * eff,
		"방치 보상: 이 맵에서 잰 분당 획득량 × %d%% (1시간 = 처치 %d, 골드 %s, 경험치 %s)" % [roundi(eff * 100), r.kills, Fmt.num(r.gold), Fmt.num(r.exp)])
	s.rate_map = 1
	var r2 := GameSession.calc_offline(s, 3600.0)
	check(not r2.measured and r2.kills > 0 and r2.gold > 0 and r2.exp > 0, "방치 보상: 이 맵 기록이 없으면 전투력으로 추정 (1시간 처치 %d)" % r2.kills)


## 권장 전투력 이상인 맵에서 몹 수 최대(30마리)로 자동 사냥 3분: 동시 공격 제한 없이도 쓰러지지 않고 분당 300마리 이상
func t_mass_hunt() -> void:
	for cfg in [["new", 0], ["rich", 7], ["rich2", 7]]:
		var st: GameState = GameSession.new_state() if cfg[0] == "new" else Presets.make(cfg[0])
		st.mob_up = GC.MOB_UP_MAX
		var g := GameSession.new(st, 5)
		g.battle.enter_map(cfg[1])
		var k0 := st.stat(GameState.Stat.KILLS)
		var downs := _run_collect(g, 180.0, BattleSystem.Ev.HERO_DOWN)
		var kpm := (st.stat(GameState.Stat.KILLS) - k0) / 3.0
		var lead = HeroSystem.leader(st)
		var my := HeroSystem.solo_power(st, lead)
		check(my >= HeroSystem.rec_power(cfg[1]) and downs.size() == 0 and kpm >= 300.0,
			"대량 사냥 (%s, %s, %d마리): 전투력 %s ≥ 권장 %s → 3분 동안 쓰러짐 %d회, 분당 처치 %.0f" % [GC.cls(lead.cls).name, GC.map_def(cfg[1]).name, GC.field_mobs(st.mob_up), Fmt.num(my), Fmt.num(HeroSystem.rec_power(cfg[1])), downs.size(), kpm])


# ═════════ 좁은 사냥터·몹 수 강화·블링크 ═════════
func t_mob_up() -> void:
	var g := _fresh()
	var s := g.s
	var b := g.battle
	b.enter_map(0)
	var n0 := b.mobs.size()
	s.gold = 0.0
	var r0 := b.buy_mob_up()
	check(n0 == GC.FIELD_MOBS_BASE and r0 != "" and s.mob_up == 0 and b.mobs.size() == n0, "몹 수 강화: 시작 %d마리, 골드가 모자라면 구매 불가 (%s)" % [n0, r0])
	s.gold = 1e6
	b.events.clear()
	var cost := GC.mob_up_cost(0)
	var r1 := b.buy_mob_up()
	var ups := _count(g, BattleSystem.Ev.MOB_UP)
	var spawns := _count(g, BattleSystem.Ev.MOB_SPAWN)
	check(r1 == "" and s.mob_up == 1 and absf(s.gold - (1e6 - cost)) < 0.01 and b.mobs.size() == n0 + 1 and ups == 1 and spawns == 1,
		"몹 수 강화: %s G → %d마리, 사냥 중인 맵에 바로 1마리 추가" % [Fmt.num(cost), b.mobs.size()])
	check(GC.mob_up_cost(1) > cost and GC.mob_up_cost(GC.MOB_UP_MAX - 1) > GC.mob_up_cost(GC.MOB_UP_MAX - 2),
		"몹 수 강화: 단계마다 비용 증가 (%s → %s → … 마지막 %s)" % [Fmt.num(cost), Fmt.num(GC.mob_up_cost(1)), Fmt.num(GC.mob_up_cost(GC.MOB_UP_MAX - 1))])
	b.enter_map(1)
	check(b.mobs.size() == GC.field_mobs(1), "몹 수 강화: 다른 일반맵에도 적용 (%d마리)" % b.mobs.size())
	b.enter_map(GC.boss_map_of(0))
	var nb := b.mobs.size()
	b.buy_mob_up()
	check(s.mob_up == 2 and b.mobs.size() == nb, "몹 수 강화: 보스맵에서 사도 보스맵 몹 수는 그대로")
	s.mob_up = GC.MOB_UP_MAX
	s.gold = 1e15
	var r2 := b.buy_mob_up()
	check(r2 != "" and s.mob_up == GC.MOB_UP_MAX, "몹 수 강화: 최대 %d마리에서 멈춤" % GC.field_mobs(GC.MOB_UP_MAX))
	var s2 := GameState.from_dict(JSON.parse_string(JSON.stringify(s.to_dict())))
	check(s2.mob_up == GC.MOB_UP_MAX, "몹 수 강화: 저장/불러오기 유지")
	var old := s.to_dict()
	old.version = 4
	old.erase("mob_up")
	old.rate_map = 3
	var s3 := GameState.from_dict(JSON.parse_string(JSON.stringify(old)))
	check(GC.field_mobs(s3.mob_up) == 20 and s3.rate_map == -1 and s3.version == 6, "이전 저장(v4): 일반맵 20마리로 시작, 분당 측정은 새 사냥터에서 다시")
	# v5 저장(기본 20마리 + 강화 단계) → 같은 몹 수 유지, 새 최대 30마리를 넘으면 30마리
	var ok5 := true
	var shown := []
	for k in [0, 7, 30]:
		var d5 := s.to_dict()
		d5.version = 5
		d5.mob_up = k
		d5.rate_map = 3
		var s5 := GameState.from_dict(JSON.parse_string(JSON.stringify(d5)))
		var want := mini(20 + k, GC.field_mobs(GC.MOB_UP_MAX))
		ok5 = ok5 and GC.field_mobs(s5.mob_up) == want and s5.rate_map == -1 and s5.version == 6
		shown.append("%d→%d" % [20 + k, GC.field_mobs(s5.mob_up)])
	check(ok5, "이전 저장(v5): 몹 수 유지 (%s마리), 최대 %d마리" % [", ".join(shown), GC.field_mobs(GC.MOB_UP_MAX)])


func t_blink() -> void:
	var g := _fresh()
	var s := g.s
	var b := g.battle
	s.auto_hunt = false
	b.enter_map(0)
	var u = b.leader_unit()
	u.act = BattleSystem.Act.NONE
	u.pos = Vector2(-4, 0)
	u.blink_t = 0.0
	b.events.clear()
	var ok := b.blink(Vector2(1, 0))
	var ev := _count(g, BattleSystem.Ev.BLINK)
	var moved: float = u.pos.x + 4.0
	check(ok and ev == 1 and absf(moved - GC.BLINK_DIST) < 0.8 and absf(b.blink_wait() - GC.BLINK_CD) < 0.01,
		"블링크: 지정 방향으로 %.1f 순간이동, 재사용 대기 %.0f초" % [moved, GC.BLINK_CD])
	check(not b.blink(Vector2(1, 0)), "블링크: 재사용 대기 중에는 다시 못 씀")
	_run(g, GC.BLINK_CD + 0.1)
	u.act = BattleSystem.Act.NONE
	u.pos = Vector2(b.half.x - 1.0, 0)
	check(b.blink(Vector2(1, 0)) and u.pos.x <= b.half.x - 0.5 + 1e-4, "블링크: 사냥터 밖으로는 못 나감 (x %.2f)" % u.pos.x)
	# 방향을 주지 않으면 이동 입력 방향
	_run(g, GC.BLINK_CD + 0.1)
	u.act = BattleSystem.Act.NONE
	u.pos = Vector2(0, 0)
	b.set_input(Vector2(0, -1))
	var ok2 := b.blink()
	b.set_input(Vector2.ZERO)
	check(ok2 and u.pos.y < -GC.BLINK_DIST + 0.8, "블링크: 방향을 안 주면 이동 입력 방향 (y %.2f)" % u.pos.y)


func t_blink_auto() -> void:
	# 일반맵 자동 사냥: 공격 사거리보다 BLINK_AUTO_GAP 이상 먼 몹에게는 블링크로 붙는다 (한 번에 BLINK_DIST 이하)
	var g := _fresh()
	var bb := g.battle
	bb.enter_map(0)
	var lu = bb.leader_unit()
	lu.pos = Vector2(-bb.half.x + 1.0, 0.0)
	lu.blink_t = 0.0
	for m in bb.mobs:
		m.alive = false
		m.dead_t = 1e9
	var far_m = bb.mobs[0]
	far_m.alive = true
	far_m.pos = lu.pos + Vector2(9.0, 0.0)
	far_m.speed = 0.0
	var bl := _run_collect(g, 0.5, BattleSystem.Ev.BLINK)
	var far := 0.0
	for e in bl:
		far = maxf(far, ((e.to as Vector2) - (e.from as Vector2)).length())
	check(bl.size() == 1 and far <= GC.BLINK_DIST + 0.01 and far > 3.0, "블링크(자동): 9 거리의 몹에게 블링크로 %.1f 접근" % far)
	# 실제 사냥 1분: 몹이 다가오므로 블링크는 가끔만 쓴다
	var g1 := _fresh()
	g1.battle.enter_map(0)
	var bl1 := _run_collect(g1, 60.0, BattleSystem.Ev.BLINK)
	print("  (참고) 자동 사냥 1분 블링크 %d회" % bl1.size())
	# 보스전: 장판 예고 안에 있으면 반응 시간 뒤 블링크로 빠져나간다
	var g2 := _fresh()
	var b := g2.battle
	b.enter_map(2)
	_run(g2, 2.0)
	var boss = b.boss_unit()
	boss.pattern_t = 999.0
	var a = b.heroes[1]
	a.alive = true
	a.hp = a.max_hp
	a.act = BattleSystem.Act.NONE
	a.dodging = false
	a.blink_t = 0.0
	a.pos = Vector2(-2, 2)
	var hp0: float = a.hp
	b.teles.append({"id": 9500, "pos": a.pos, "r": GC.TELE_RADIUS, "t": GC.TELE_WINDUP, "dur": GC.TELE_WINDUP, "dmg": 1.0})
	var bl2 := _run_collect(g2, GC.TELE_WINDUP + 0.1, BattleSystem.Ev.BLINK)
	var mine := 0
	for e in bl2:
		if int(e.h) == int(a.slot):
			mine += 1
	check(mine == 1 and a.hp >= hp0 - 1e-6, "블링크(보스전): 장판 예고 안의 파티원이 블링크로 회피 (%d회)" % mine)


func t_mob_rate() -> void:
	# 같은 영웅·같은 맵에서 몹 수만 바꿔 2분씩: 몹이 많을수록 분당 처치가 늘고 쓰러지지 않아야 한다
	var res := []
	for n in [GC.FIELD_MOBS_BASE, GC.field_mobs(GC.MOB_UP_MAX)]:
		var st := GameSession.new_state()
		st.mob_up = n - GC.FIELD_MOBS_BASE
		var g := GameSession.new(st, 11)
		g.battle.enter_map(0)
		var k0 := st.stat(GameState.Stat.KILLS)
		var downs := _run_collect(g, 120.0, BattleSystem.Ev.HERO_DOWN)
		# 이 맵 기록이 없을 때의 방치 보상 추정치도 같이 계산해 둔다
		var est_st := GameState.from_dict(st.to_dict())
		est_st.rate_map = -1
		var est: float = GameSession.calc_offline(est_st, 3600.0).kills / (60.0 * GC.OFFLINE_EFFICIENCY)
		res.append([n, (st.stat(GameState.Stat.KILLS) - k0) / 2.0, downs.size(), est])
	check(res[1][1] >= res[0][1] * 3.0 and res[0][2] == 0 and res[1][2] == 0,
		"몹 수 %d → %d마리 (새 게임, 초원 오솔길 2분): 분당 처치 %.0f → %.0f, 쓰러짐 %d·%d회" % [res[0][0], res[1][0], res[0][1], res[1][1], res[0][2], res[1][2]])
	var ok := true
	for r in res:
		ok = ok and absf(r[3] / r[1] - 1.0) <= 0.25
	check(ok, "방치 보상 추정(기록 없을 때): 몹 %d마리 %.0f / 실측 %.0f, %d마리 %.0f / 실측 %.0f (±25%% 이내)" % [res[0][0], res[0][3], res[0][1], res[1][0], res[1][3], res[1][1]])


func t_migrate() -> void:
	var old := {"version": 2, "gold": 5000.0, "stage": 23, "highest_stage": 23, "kills_in_stage": 4, "auto_boss": true,
		"heroes": [{"uid": 1, "cls": 0, "rar": 1, "lv": 5}, {"uid": 2, "cls": 1, "rar": 1, "lv": 5}, {"uid": 3, "cls": 2, "rar": 1, "lv": 5},
			{"uid": 4, "cls": 3, "rar": 1, "lv": 5}, {"uid": 5, "cls": 7, "rar": 1, "lv": 5}], "party": [1, 2, 3, 4, 5], "next_uid": 6}
	var s := GameState.from_dict(JSON.parse_string(JSON.stringify(old)))
	check(s.bosses_cleared == 2 and s.map == 6 and s.party.size() == GC.MAX_PARTY and s.engrave.size() == GC.CLASSES.size(),
		"이전 저장(스테이지 23) → 지역 보스 2마리 처치로 변환, 설원 맵에서 시작, 파티 3명")


func run_core() -> void:
	var g := GameSession.new(null, 1)
	check(g.s.heroes.size() == 3 and g.s.party.size() == 3 and HeroSystem.leader(g.s).cls == 2, "새 게임: 시작 영웅 3명, 대표 검객")

	var s := GameSession.new_state()
	s.gold = 1e9
	var rng := RandomNumberGenerator.new()
	rng.seed = 7
	var c0 := HeroSystem.summon_gold_cost(s)
	HeroSystem.summon_gold(s, rng)
	check(HeroSystem.summon_gold_cost(s) > c0 and s.heroes.size() == 4 and s.party.size() == 3, "골드 소환: 영웅 추가, 비용 증가, 파티는 3명 유지")

	var counts := [0, 0, 0, 0, 0]
	for i in 100000:
		counts[HeroSystem.pick_weighted(rng, GC.NORMAL_SUMMON_RATES)] += 1
	check(absf(counts[0] / 1000.0 - 70) < 1 and absf(counts[3] / 1000.0 - 1) < 0.3 and counts[4] == 0,
		"소환 확률: 일반≈70%%, 전설≈1%%, 신화 0%% %s" % str(counts))

	var m := GameState.new()
	for i in 3:
		m.heroes.append({"uid": m.next_uid, "cls": 1, "rar": 0, "lv": i + 1})
		m.next_uid += 1
	m.party.append(1)
	var merged := HeroSystem.merge(m, 1)
	check(not merged.has("error") and merged.rar == 1 and merged.lv == 3 and m.heroes.size() == 1 and m.party.has(merged.uid),
		"조합: 3→1, 등급+1, 최고 레벨 유지, 파티 자리 유지")
	check(HeroSystem.merge(m, merged.uid).has("error"), "조합: 재료 부족 시 실패")

	var e := GameState.new()
	e.gold = 1e12
	e.stones = 100000
	e.equips.append({"uid": 1, "slot": 0, "rar": 2, "enh": 0})
	var all_ok := true
	for i in GC.MAX_ENHANCE_BY_RAR[2]:
		all_ok = all_ok and EquipSystem.enhance(e, 1) == ""
	check(all_ok and e.equips[0].enh == GC.MAX_ENHANCE_BY_RAR[2] and EquipSystem.enhance(e, 1) != "", "강화: 무실패, 등급별 최대치(영웅 +30)에서 정지")
	var lh := {"uid": 1, "cls": 0, "rar": 0, "lv": GC.MAX_LEVEL_BY_RAR[0]}
	e.heroes.append(lh)
	check(HeroSystem.level_up(e, 1) != "" and lh.lv == GC.MAX_LEVEL_BY_RAR[0], "레벨 상한: 일반 등급 Lv.%d에서 정지" % GC.MAX_LEVEL_BY_RAR[0])

	var sy := GameState.new()
	for ci in [1, 2, 3]:
		sy.heroes.append({"uid": sy.next_uid, "cls": ci, "rar": 0, "lv": 1})
		sy.party.append(sy.next_uid)
		sy.next_uid += 1
	var ps := HeroSystem.party_stats(sy)
	check(absf(ps.atk_mult - (1 + GC.SYN_MELEE_ATK)) < 1e-9 and ps.synergies.size() == 1, "시너지(3명): 근접 2+")
	var p2 := GameState.new()
	for ci in [0, 1, 7, 3]:
		p2.heroes.append({"uid": p2.next_uid, "cls": ci, "rar": 0, "lv": 1})
		p2.next_uid += 1
	p2.party = [1, 2, 3]
	check(HeroSystem.toggle_party(p2, 4).begins_with("보스 파티는 최대") and HeroSystem.set_leader(p2, 4) == "" and p2.party == [4, 1, 2],
		"파티 최대 3명, 대표 지정 시 맨 앞으로 (가득 차면 맨 뒤 제외)")
	var ps3 := HeroSystem.party_stats(p2)
	check(absf(ps3.atk_mult - (1 + GC.DIVERSITY_ATK)) < 1e-9, "시너지(3명): 역할 3종")

	var off1 := GameSession.calc_offline(GameSession.new_state(), 100 * 3600.0)
	var off2 := GameSession.calc_offline(GameSession.new_state(), GC.OFFLINE_MAX_HOURS * 3600.0)
	check(off1.gold == off2.gold and off1.secs == GC.OFFLINE_MAX_HOURS * 3600.0 and off1.gold > 0, "방치 보상: 8시간 상한")

	var g2 := GameSession.new(null, 5)
	g2.s.last_save_unix = 1000
	var before := g2.s.gold
	var rew := g2.on_resume(1000 + 3600, "2026-12-16")
	check(not rew.is_empty() and g2.s.gold > before and g2.s.last_save_unix == 4600, "복귀 시 방치 보상 지급")

	var ge := GameSession.new(null, 11)
	ge.on_resume(0, "2026-12-16")
	for i in 60 * 60:
		ge.tick(1.0 / 60)
	var has_atk := false
	var has_kill := false
	for ev in ge.battle.events:
		if ev.t == BattleSystem.Ev.HIT: has_atk = true
		if ev.t == BattleSystem.Ev.KILL: has_kill = true
	check(has_atk and has_kill and ge.battle.events.size() <= 256, "연출 이벤트: 타격·처치 발생, 최대 256개 유지 (%d)" % ge.battle.events.size())

	var sv := GameSession.new(null, 3)
	sv.s.gold = 12345.0
	sv.s.equips.append({"uid": 99, "slot": 1, "rar": 3, "enh": 4})
	sv.s.engrave[3] = 2
	sv.s.skill_stones = 4
	var json := JSON.stringify(sv.s.to_dict())
	var back := GameState.from_dict(JSON.parse_string(json))
	check(back.gold == 12345.0 and back.heroes.size() == 3 and typeof(back.heroes[0].uid) == TYPE_INT and back.equips[0].enh == 4
		and back.engrave[3] == 2 and back.skill_stones == 4, "저장: JSON 왕복 후 값·정수 타입·각인 유지")


# ═════════ 3시간 자동 플레이 시뮬레이션 ═════════
var _boss_try_t := -999.0
var _boss_try_p := 0.0
var _boss_farm_until := -1.0
var _farm_t := 0.0


func run_simulation() -> void:
	var sim := GameSession.new(null, 42)
	sim.on_resume(0, "2026-12-16")
	var t := 0.0
	var next_report := 0.0
	var last_auto := -1
	_hour_marks = [[0, 0.0], [0, 0.0], [0, 0.0], [0, 0.0]]
	print("--- 시뮬레이션 (자동 플레이 AI, 3시간) ---")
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
		if int(t) % 3600 == 0 and int(t) / 3600 < 4:
			_hour_marks[int(t) / 3600] = [sim.s.bosses_cleared, HeroSystem.power_score(sim.s)]
		if t >= next_report:
			var lead = HeroSystem.leader(sim.s)
			print("%5d분  %-10s 보스 %d  원정대 Lv%3d  몹 %2d마리  일반맵 쓰러짐 %3d  분당 처치 %4d 골드 %8s 경험치 %8s  골드 %8s  영웅 %2d  최고 %s  전투력 %8s  대표 %8s  각인석 %d 각인 %s" % [int(t / 60), GC.map_def(sim.s.map).name,
				sim.s.bosses_cleared, sim.s.acc_level, GC.field_mobs(sim.s.mob_up), _sim_downs, int(sim.s.rate_kpm), Fmt.num(sim.s.rate_gpm), Fmt.num(sim.s.rate_xpm), Fmt.num(sim.s.gold), sim.s.heroes.size(), max_rarity(sim.s), Fmt.num(HeroSystem.power_score(sim.s)),
				Fmt.num(HeroSystem.solo_power(sim.s, lead)), sim.s.skill_stones, str(sim.s.engrave)])
			next_report += 15 * 60
	_hour_marks[3] = [sim.s.bosses_cleared, HeroSystem.power_score(sim.s)]
	sim_result(sim)
	check(sim.s.bosses_cleared >= 2, "시뮬레이션: 3시간 안에 지역 보스 %d마리 처치 (2 이상)" % sim.s.bosses_cleared)
	var p := []
	for h in _hour_marks:
		p.append(h[1])
	check(p[1] > p[0] and p[2] > p[1] and p[3] > p[2], "시뮬레이션: 1·2·3시간마다 전투력 계속 상승 %s" % str(p))
	check(not is_nan(sim.s.gold) and not is_inf(sim.s.gold), "시뮬레이션: 수치 오류 없음")


func sim_result(sim: GameSession) -> void:
	var s := sim.s
	print("  누적: 처치 %d, 보스 처치 %d, 소환 %d, 조합 %d, 패스 %d단계, 도감 %d/40, 업적 수령 %s, 가이드 %d/%d, 불씨 %d, 각인석 획득 합계 %d" % [s.stat(0), s.stat(1), s.stat(2),
		s.stat(6), LiveOps.pass_tier(s), LiveOps.codex_count(s), str(s.ach_claimed), s.guide_step, LiveOps.GUIDE.size(), s.event_tokens, s.skill_stones + _engraved(s)])
	print("  보스 처치 시각(분): %s" % str(_boss_times))


func _engraved(s: GameState) -> int:
	var n := 0
	for v in s.engrave:
		n += int(v)
	return n


func max_rarity(s: GameState) -> String:
	var mr := 0
	for h in s.heroes:
		mr = maxi(mr, h.rar)
	return GC.RARITY_NAMES[mr]


var _boss_times := []
var _sim_downs := 0
var _last_cleared := 0


func auto_play(g: GameSession, t: float) -> void:
	var s := g.s
	if s.bosses_cleared != _last_cleared:
		_last_cleared = s.bosses_cleared
		_boss_times.append(int(t / 60))
	LiveOps.attend(s, g.today)
	for i in LiveOps.MISSIONS.size():
		LiveOps.claim_mission(s, i)
	LiveOps.claim_daily_bonus(s)
	for i in LiveOps.ACHIEVEMENTS.size():
		LiveOps.claim_ach(s, i)
	LiveOps.claim_pass_all(s)
	while LiveOps.guide_ready(s):
		LiveOps.claim_guide(s)
	for i in range(LiveOps.EVENT_SHOP.size() - 1, -1, -1):
		for k in 10:
			var r := LiveOps.buy_event(s, i)
			if r.begins_with("이번") or r.begins_with("축제"):
				break
	HeroSystem.merge_all(s)
	while s.legend_tickets > 0 and s.heroes.size() < GC.MAX_HEROES:
		HeroSystem.summon_ticket(s, g.rng, true)
	while s.summon_tickets > 0 and s.heroes.size() < GC.MAX_HEROES:
		HeroSystem.summon_ticket(s, g.rng, false)
	HeroSystem.merge_all(s)
	HeroSystem.auto_party(s)
	# 몹 수 강화: 지금 분당 골드 40초치 이하로 싸면 모아서라도 먼저 사고,
	# 그보다 비싸면 3분치 이하이고 가진 골드의 절반 이하일 때만 산다 (나머지는 영웅 성장에)
	var saving := false
	for k in 5:
		var mc := GC.mob_up_cost(s.mob_up)
		if s.mob_up >= GC.MOB_UP_MAX:
			break
		if mc <= s.rate_gpm * (40.0 / 60.0):
			if mc > s.gold:
				saving = true
				break
		elif mc > s.rate_gpm * 3.0 or mc > s.gold * 0.5:
			break
		g.battle.buy_mob_up()
	for k in (0 if saving else 20):
		var sc := HeroSystem.summon_gold_cost(s)
		var weakest = null
		for uid in s.party:
			var h = HeroSystem.find(s, uid)
			if h != null and h.lv < HeroSystem.max_level(h) and (weakest == null or HeroSystem.level_cost(h) < HeroSystem.level_cost(weakest)):
				weakest = h
		if s.heroes.size() < GC.MAX_HEROES - 12 and sc <= s.gold and (weakest == null or sc < HeroSystem.level_cost(weakest) * 3):
			HeroSystem.summon_gold(s, g.rng)
		elif weakest == null or HeroSystem.level_up(s, weakest.uid) != "":
			break
	while s.gems >= LiveOps.PREMIUM_10_GEMS and s.heroes.size() <= GC.MAX_HEROES - 10:
		HeroSystem.summon_gems_10(s, g.rng)
		HeroSystem.merge_all(s)
	HeroSystem.merge_all(s)
	HeroSystem.auto_party(s)
	# 스킬 각인석: 대표 → 파티 순
	for uid in s.party:
		var h = HeroSystem.find(s, uid)
		while h != null and s.skill_stones > 0 and HeroSystem.engrave_level(s, h.cls) < GC.ENGRAVE_MAX:
			HeroSystem.engrave(s, h.cls)
	EquipSystem.equip_best(s)
	for slot in 3:
		var e = EquipSystem.equipped(s, slot)
		if e != null:
			EquipSystem.enhance(s, e.uid)
	EquipSystem.salvage_all_up_to(s, 1)
	g.changed()
	if g.raid.running:
		return
	if s.raid_tickets > 0 and LiveOps.raid_unlocked(s):
		g.raid.start()
		return
	# 맵 선택: 다음 보스를 이길 만하면 도전, 막히면 가끔 이미 깬 보스맵에서 각인석 파밍, 평소에는 대표가 감당할 수 있는 가장 높은 일반맵
	var party_p := HeroSystem.power_score(s)
	var solo_p := HeroSystem.solo_power(s, HeroSystem.leader(s))
	var region := mini(s.bosses_cleared, GC.BIOMES.size() - 1)
	var bm := GC.boss_map_of(region)
	if GC.is_boss_map(s.map):
		var cur_region: int = GC.map_def(s.map).region
		var first_try := cur_region >= s.bosses_cleared
		if (first_try and s.bosses_cleared <= cur_region) and t < _boss_farm_until:
			return   # 도전 중 (실패 2회면 게임이 알아서 일반맵으로 돌려보냄)
		if not first_try and t < _boss_farm_until:
			return   # 파밍 중
	else:
		if s.bosses_cleared < GC.BIOMES.size() and party_p >= HeroSystem.rec_power(bm) * 0.9 and t - _boss_try_t > 300.0 and party_p > _boss_try_p * 1.1:
			_boss_try_t = t
			_boss_try_p = party_p
			_boss_farm_until = t + 240.0
			g.battle.enter_map(bm)
			return
		if s.bosses_cleared > 0 and t - _farm_t > 900.0:
			_farm_t = t
			_boss_farm_until = t + 180.0
			g.battle.enter_map(GC.boss_map_of(s.bosses_cleared - 1))
			return
	var best := 0
	for i in GC.MAPS.size():
		var md := GC.map_def(i)
		if md.kind == "field" and md.region <= s.bosses_cleared and solo_p >= HeroSystem.rec_power(i):
			best = i
	if s.map != best:
		g.battle.enter_map(best)
