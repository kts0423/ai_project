class_name RaidSystem
extends RefCounted
## 레이드: 하루 입장권 N장. 보스 파티(최대 3명)가 레이드 투기장에서 제한시간 동안 준 피해로 보상 단계를 정한다.
## 전투 자체는 BattleSystem(레이드 모드)이 처리한다 — 이동·장판 회피·스킬이 일반 보스전과 같다.
## 최고 단계면 레이드 레벨 상승.

var last_tier := -1
var last_result := ""
var on_end: Callable
var s: GameState
var rng: RandomNumberGenerator
var log: Array
var battle: BattleSystem

var running: bool:
	get: return battle.mode == BattleSystem.Mode.RAID
var time_left: float:
	get: return battle.boss_time if running else 0.0
var damage: float:
	get: return battle.raid_damage
var boss_hp: float:
	get: return battle.raid_hp


func _init(state: GameState, r: RandomNumberGenerator, l: Array, b: BattleSystem) -> void:
	s = state
	rng = r
	log = l
	battle = b
	battle.on_raid_end = _finish


static func raid_hp(level: int) -> float:
	return GC.RAID_BASE_HP * pow(GC.RAID_HP_GROWTH, level - 1)


static func refresh_tickets(state: GameState, date_key: String) -> void:
	if state.raid_ticket_date != date_key:
		state.raid_ticket_date = date_key
		state.raid_tickets = GC.RAID_TICKETS


func start() -> String:
	if running:
		return "이미 진행 중입니다."
	if s.raid_tickets <= 0:
		return "오늘의 입장권을 모두 사용했습니다."
	if s.party.is_empty():
		return "파티에 영웅이 없습니다."
	s.raid_tickets -= 1
	s.add_stat(GameState.Stat.RAIDS)
	battle.start_raid(raid_hp(s.raid_level), s.raid_level)
	log.append("레이드 Lv.%d 시작! 30초 동안 최대 피해를 주세요." % s.raid_level)
	return ""


static func tier_for(ratio: float) -> int:
	var tier := -1
	for i in GC.RAID_TIERS.size():
		if ratio >= GC.RAID_TIERS[i]:
			tier = i
	return tier


func current_tier() -> int:
	return tier_for(damage / boss_hp)


func _finish(dmg: float) -> void:
	var hp := raid_hp(s.raid_level)
	var tier := tier_for(dmg / hp)
	last_tier = tier
	if on_end.is_valid():
		on_end.call(tier)
	if tier < 0:
		last_result = "보상 없음 (피해 %d%%)" % floori(dmg / hp * 100)
		log.append("레이드 종료: " + last_result)
		return
	var gems: int = GC.RAID_TIER_GEMS[tier]
	var st: int = GC.RAID_TIER_STONES[tier]
	s.gems += gems
	s.stones += st
	var msg := "%d단계 달성! 보석 +%d, 강화석 +%d" % [tier + 1, gems, st]
	if tier >= 2:
		var rates := [0.0, 40.0, 40.0, 17.0, 3.0] if tier >= 4 else [0.0, 60.0, 30.0, 10.0, 0.0]
		var e = EquipSystem.drop(s, rng, rates, log)
		if e != null:
			msg += ", 장비"
			battle.mark_dirty()
	if tier == GC.RAID_TIERS.size() - 1:
		s.raid_level += 1
		msg += " → 레이드 Lv.%d 해금" % s.raid_level
	last_result = msg
	log.append("레이드 종료: " + msg)
