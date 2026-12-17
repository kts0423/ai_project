class_name EquipSystem
extends RefCounted
## 장비 드랍·장착·무실패 강화·분해.

static func find(s: GameState, uid: int):
	for e in s.equips:
		if e.uid == uid:
			return e
	return null


static func equipped(s: GameState, slot: int):
	var uid: int = s.equipped[slot]
	return null if uid == 0 else find(s, uid)


static func is_equipped(s: GameState, e: Dictionary) -> bool:
	return s.equipped[e.slot] == e.uid


## 무기·갑옷은 배수(0.1 = +10%), 장신구는 치명타 확률 절대값.
static func bonus(e: Dictionary) -> float:
	return GC.EQUIP_BASE[e.slot] * GC.RARITY_STAT_MULT[e.rar] * (1.0 + GC.ENHANCE_PER_LEVEL * e.enh)


static func bonus_text(e: Dictionary) -> String:
	var b := bonus(e)
	match int(e.slot):
		0: return "공격력 +%d%%" % roundi(b * 100)
		1: return "HP +%d%%" % roundi(b * 100)
	return "치명타 +%.1f%%p" % (b * 100)


static func display_name(e: Dictionary) -> String:
	return "[%s] %s%s" % [GC.RARITY_NAMES[e.rar], GC.SLOT_NAMES[e.slot], (" +%d" % e.enh) if e.enh > 0 else ""]


## 장비 생성. 보관함이 가득 차면 즉시 분해. 빈 슬롯이면 자동 장착.
static func drop(s: GameState, rng: RandomNumberGenerator, rates: Array, log: Array):
	var e := {"uid": s.next_uid, "slot": rng.randi_range(0, 2), "rar": HeroSystem.pick_weighted(rng, rates), "enh": 0}
	s.next_uid += 1
	if s.equips.size() >= GC.MAX_EQUIPS:
		var st: int = GC.SALVAGE_STONES[e.rar]
		s.stones += st
		log.append("보관함 가득: %s 자동 분해 (강화석 +%d)" % [display_name(e), st])
		return null
	s.equips.append(e)
	log.append("장비 획득: " + display_name(e))
	if s.equipped[e.slot] == 0:
		s.equipped[e.slot] = e.uid
	return e


static func equip(s: GameState, uid: int) -> void:
	var e = find(s, uid)
	if e != null:
		s.equipped[e.slot] = e.uid


static func max_enhance(e: Dictionary) -> int:
	return GC.MAX_ENHANCE_BY_RAR[e.rar]


static func enhance_gold(e: Dictionary) -> float:
	return floorf(GC.ENHANCE_GOLD_BASE * (e.rar + 1) * pow(GC.ENHANCE_GOLD_GROWTH, e.enh))


static func enhance_stones(e: Dictionary) -> int:
	return 1 + int(e.enh / 3)


## 강화는 실패가 없다.
static func enhance(s: GameState, uid: int) -> String:
	var e = find(s, uid)
	if e == null:
		return "장비를 찾을 수 없습니다."
	if e.enh >= max_enhance(e):
		return "%s 등급 최대 강화입니다." % GC.RARITY_NAMES[e.rar]
	var g := enhance_gold(e)
	var st := enhance_stones(e)
	if s.gold < g:
		return "골드가 부족합니다."
	if s.stones < st:
		return "강화석이 부족합니다."
	s.gold -= g
	s.stones -= st
	e.enh += 1
	s.add_stat(GameState.Stat.ENHANCES)
	return ""


static func salvage(s: GameState, uid: int) -> String:
	var e = find(s, uid)
	if e == null:
		return "장비를 찾을 수 없습니다."
	if is_equipped(s, e):
		return "장착 중인 장비는 분해할 수 없습니다."
	s.equips.erase(e)
	s.stones += GC.SALVAGE_STONES[e.rar] + int(e.enh / 2)
	return ""


static func salvage_all_up_to(s: GameState, max_rar: int) -> int:
	var gained := 0
	for i in range(s.equips.size() - 1, -1, -1):
		var e: Dictionary = s.equips[i]
		if e.rar > max_rar or is_equipped(s, e):
			continue
		var st: int = GC.SALVAGE_STONES[e.rar] + int(e.enh / 2)
		gained += st
		s.stones += st
		s.equips.remove_at(i)
	return gained


## 슬롯별로 가장 좋은 장비 장착.
static func equip_best(s: GameState) -> void:
	for slot in 3:
		var best = null
		for e in s.equips:
			if e.slot == slot and (best == null or bonus(e) > bonus(best)):
				best = e
		if best != null:
			s.equipped[slot] = best.uid
