class_name GameSession
extends RefCounted
## 게임 전체 진입점. 노드에 의존하지 않아 헤드리스 테스트가 가능하다.

const MAX_LOG := 40

var s: GameState
var battle: BattleSystem
var raid: RaidSystem
var log: Array = []
var rng := RandomNumberGenerator.new()
var now_unix: int = 0
var today: String = ""


func _init(state: GameState = null, seed_value: int = 0) -> void:
	rng.seed = seed_value if seed_value != 0 else int(Time.get_ticks_usec())
	s = state if state != null else new_state()
	s.normalize()
	battle = BattleSystem.new(s, rng, log)
	raid = RaidSystem.new(s, rng, log, battle)
	battle.on_kill = func(boss: bool):
		var n := LiveOps.on_kill(s, rng, boss)
		if n > 0:
			battle.emit({"t": BattleSystem.Ev.TOKEN, "v": n})
		if boss:
			s.pass_xp += LiveOps.PASS_XP_BOSS
	raid.on_end = func(tier: int):
		if LiveOps.event_unlocked(s) and tier >= 0:
			s.event_tokens += LiveOps.EVENT_TOKENS_RAID
	battle.restart()


static func new_state() -> GameState:
	var st := GameState.new()
	for c in [2, 0, 3]:   # 시작 영웅: 검객(대표)·수호기사·궁수
		var h := {"uid": st.next_uid, "cls": c, "rar": 0, "lv": 1}
		st.next_uid += 1
		st.heroes.append(h)
		st.party.append(h.uid)
	st.normalize()
	return st


## 앱 실행/복귀 시 호출. 방치 보상 지급, 날짜 갱신. 반환: 방치 보상 {secs, gold, stones} 또는 {}.
func on_resume(now: int, date_key: String) -> Dictionary:
	set_clock(now, date_key)
	var reward := {}
	if s.last_save_unix > 0:
		var elapsed := float(now - s.last_save_unix)
		if elapsed >= GC.OFFLINE_MIN_SECONDS:
			reward = calc_offline(s, elapsed)
			s.gold += reward.gold
			s.stones += reward.stones
			battle.add_exp(reward.exp)
			log.append("방치 보상: %s 동안 골드 +%s, 경험치 +%s, 강화석 +%d" % [Fmt.time(reward.secs), Fmt.num(reward.gold), Fmt.num(reward.exp), reward.stones])
	s.last_save_unix = now
	battle.mark_dirty()
	return reward


func set_clock(now: int, date_key: String) -> void:
	now_unix = now
	if date_key != today:
		today = date_key
		RaidSystem.refresh_tickets(s, date_key)
		LiveOps.refresh_day(s, date_key)


## 방치 보상: 마지막 일반맵에서 1분을 꽉 채워 잰 분당 획득량 × 시간 × 효율.
## 그 맵에서 잰 기록이 없으면 대표 영웅의 예상 DPS로 한 마리씩 잡는다고 보고 보수적으로 추정한다.
static func calc_offline(st: GameState, elapsed: float) -> Dictionary:
	var secs := minf(elapsed, GC.OFFLINE_MAX_HOURS * 3600.0)
	var r := {"secs": secs, "gold": 0.0, "exp": 0.0, "stones": 0, "kills": 0, "measured": false}
	var md := GC.map_def(st.last_field)
	var kpm := 0.0
	var gpm := 0.0
	var xpm := 0.0
	if st.rate_map == st.last_field and st.rate_kpm > 0.0:
		kpm = st.rate_kpm
		gpm = st.rate_gpm
		xpm = st.rate_xpm
		r.measured = true
	else:
		# 이 맵 기록이 없으면 대표 영웅 공격력으로 추정: 몹 한 마리가 다시 나와 쓰러지기까지 =
		# 재등장 대기 + 다가오고 모이는 시간(OFFLINE_CYCLE, 측정으로 맞춤) + 처치 시간 (기본 몹 수 기준),
		# 몹 수 강화분은 OFFLINE_MOB_EXP 제곱으로 덜 늘리고, 권장 전투력에 못 미치면 그 비율만큼 줄인다
		var ps := HeroSystem.leader_stats(st)
		var dps := HeroSystem.estimated_dps(ps)
		if dps <= 0:
			return r
		var cycle := GC.MOB_RESPAWN + GC.OFFLINE_CYCLE + GC.mob_hp(md.lv) / dps
		var mob_k := pow(float(GC.field_mobs(st.mob_up)) / GC.FIELD_MOBS_BASE, GC.OFFLINE_MOB_EXP)
		kpm = 60.0 * GC.FIELD_MOBS_BASE / cycle * mob_k * clampf(HeroSystem.stats_power(ps) / HeroSystem.field_rec_power(md.lv), 0.0, 1.0)
		gpm = kpm * GC.gold_per_kill(md.lv)
		xpm = kpm * GC.exp_per_kill(md.lv)
	var mins := secs / 60.0 * GC.OFFLINE_EFFICIENCY
	var kills := kpm * mins
	var salvage := 0.0
	for i in md.drop.size():
		salvage += md.drop[i] / 100.0 * GC.SALVAGE_STONES[i]
	r.kills = int(kills)
	r.gold = floorf(gpm * mins)
	r.exp = floorf(xpm * mins)
	r.stones = int(floorf(kills * GC.EQUIP_DROP_CHANCE * salvage))
	return r


func tick(dt: float) -> void:
	battle.tick(dt)
	while log.size() > MAX_LOG:
		log.pop_front()


func changed() -> void:
	battle.mark_dirty()
