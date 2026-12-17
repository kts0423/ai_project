class_name HeroSystem
extends RefCounted
## 영웅 소환·조합·레벨업·편성·능력치.

static func pick_weighted(rng: RandomNumberGenerator, weights: Array) -> int:
	var total := 0.0
	for w in weights:
		total += w
	var roll := rng.randf() * total
	for i in weights.size():
		if weights[i] <= 0.0:
			continue
		if roll < weights[i]:
			return i
		roll -= weights[i]
	for i in range(weights.size() - 1, -1, -1):
		if weights[i] > 0.0:
			return i
	return 0


static func find(s: GameState, uid: int):
	for h in s.heroes:
		if h.uid == uid:
			return h
	return null


static func summon_gold_cost(s: GameState) -> float:
	return floorf(minf(GC.SUMMON_BASE_GOLD * pow(GC.SUMMON_COST_GROWTH, s.summon_count), GC.SUMMON_COST_CAP))


static func _create(s: GameState, cls_id: int, rar: int) -> Dictionary:
	var h := {"uid": s.next_uid, "cls": cls_id, "rar": rar, "lv": 1}
	s.next_uid += 1
	s.heroes.append(h)
	if s.party.size() < GC.MAX_PARTY:
		s.party.append(h.uid)
	s.add_stat(GameState.Stat.SUMMONS)
	_codex(s, cls_id, rar)
	return h


static func _codex(s: GameState, cls_id: int, rar: int) -> void:
	while s.codex.size() < GC.CLASSES.size():
		s.codex.append(0)
	s.codex[cls_id] = int(s.codex[cls_id]) | (1 << rar)


## 골드 일반 소환. 실패 시 {"error": 사유}.
static func summon_gold(s: GameState, rng: RandomNumberGenerator) -> Dictionary:
	if s.heroes.size() >= GC.MAX_HEROES:
		return {"error": "영웅 보관함이 가득 찼습니다."}
	var cost := summon_gold_cost(s)
	if s.gold < cost:
		return {"error": "골드가 부족합니다."}
	s.gold -= cost
	s.summon_count += 1
	return _create(s, rng.randi_range(0, GC.CLASSES.size() - 1), pick_weighted(rng, GC.NORMAL_SUMMON_RATES))


## 보석 고급 소환 (희귀 이상 확정).
static func summon_gems(s: GameState, rng: RandomNumberGenerator) -> Dictionary:
	if s.heroes.size() >= GC.MAX_HEROES:
		return {"error": "영웅 보관함이 가득 찼습니다."}
	if s.gems < GC.PREMIUM_SUMMON_GEMS:
		return {"error": "보석이 부족합니다."}
	s.gems -= GC.PREMIUM_SUMMON_GEMS
	return _premium_roll(s, rng)


## 7회차: 고급 소환 1회 판정 (천장: PREMIUM_PITY회 안에 전설 이상 확정)
static func _premium_roll(s: GameState, rng: RandomNumberGenerator) -> Dictionary:
	var rar := pick_weighted(rng, GC.PREMIUM_SUMMON_RATES)
	s.premium_pity += 1
	if s.premium_pity >= LiveOps.PREMIUM_PITY and rar < GC.Rar.LEGEND:
		rar = GC.Rar.LEGEND
	if rar >= GC.Rar.LEGEND:
		s.premium_pity = 0
	return _create(s, rng.randi_range(0, GC.CLASSES.size() - 1), rar)


## 7회차: 고급 10연 소환 (10% 할인)
static func summon_gems_10(s: GameState, rng: RandomNumberGenerator) -> Array:
	if s.heroes.size() + 10 > GC.MAX_HEROES:
		return [{"error": "영웅 보관함에 10칸이 필요합니다. (조합으로 정리하세요)"}]
	if s.gems < LiveOps.PREMIUM_10_GEMS:
		return [{"error": "보석이 부족합니다."}]
	s.gems -= LiveOps.PREMIUM_10_GEMS
	var out := []
	for i in 10:
		out.append(_premium_roll(s, rng))
	return out


## 7회차: 골드 소환 최대 n회
static func summon_gold_multi(s: GameState, rng: RandomNumberGenerator, n: int) -> Array:
	var out := []
	for i in n:
		var h := summon_gold(s, rng)
		if h.has("error"):
			if out.is_empty():
				out.append(h)
			break
		out.append(h)
	return out


## 7회차: 소환권 (legend=전설 확정, 아니면 영웅 85% / 전설 15%)
static func summon_ticket(s: GameState, rng: RandomNumberGenerator, legend: bool) -> Dictionary:
	if s.heroes.size() >= GC.MAX_HEROES:
		return {"error": "영웅 보관함이 가득 찼습니다."}
	if (s.legend_tickets if legend else s.summon_tickets) <= 0:
		return {"error": "소환권이 없습니다."}
	if legend:
		s.legend_tickets -= 1
	else:
		s.summon_tickets -= 1
	var rar := GC.Rar.LEGEND if legend or rng.randf() < 0.15 else GC.Rar.EPIC
	return _create(s, rng.randi_range(0, GC.CLASSES.size() - 1), rar)


## 8회차: 조합 가능한 모든 묶음을 낮은 등급부터 조합. 반환: 조합 횟수
static func merge_all(s: GameState) -> int:
	var n := 0
	for r in GC.Rar.MYTHIC:
		var again := true
		while again:
			again = false
			for h in s.heroes:
				if h.rar == r and can_merge(s, h):
					if not merge(s, h.uid).has("error"):
						n += 1
						again = true
					break
	return n


## 8회차: 파티 영웅을 싼 레벨업부터 골드가 허용하는 만큼 (최대 max_steps회)
static func level_party_auto(s: GameState, max_steps: int) -> int:
	var n := 0
	while n < max_steps:
		var best = null
		for uid in s.party:
			var h = find(s, uid)
			if h != null and h.lv < max_level(h) and (best == null or level_cost(h) < level_cost(best)):
				best = h
		if best == null or level_up(s, best.uid) != "":
			break
		n += 1
	return n


## 자동 편성: 대표(일반맵 출전) = 혼자 싸울 때 가장 강한 영웅, 보스 파티 나머지 2명은 탱커 1명 우선 + 전투력 순
static func auto_party(s: GameState) -> void:
	var list := s.heroes.duplicate()
	s.party.clear()
	if list.is_empty():
		return
	var best = null
	var best_p := -1.0
	for h in list:
		var p := solo_power(s, h)
		if p > best_p:
			best_p = p
			best = h
	s.party.append(best.uid)
	list.sort_custom(func(a, b): return hero_power(a) > hero_power(b))
	var has_tank: bool = GC.cls(list[0].cls).role == GC.Role.TANK
	for h in list:
		if s.party.has(h.uid):
			has_tank = has_tank or GC.cls(h.cls).role == GC.Role.TANK
	if not has_tank:
		for h in list:
			if GC.cls(h.cls).role == GC.Role.TANK and not s.party.has(h.uid):
				s.party.append(h.uid)
				break
	for h in list:
		if s.party.size() >= GC.MAX_PARTY:
			break
		if not s.party.has(h.uid):
			s.party.append(h.uid)


## 대표 영웅 (일반맵에 출전하는 1명 = 파티 맨 앞)
static func leader(s: GameState):
	for uid in s.party:
		var h = find(s, uid)
		if h != null:
			return h
	return null


## 대표 지정: 파티 맨 앞으로. 파티 밖 영웅이면 파티에 넣고(가득 차면 맨 뒤를 뺌) 맨 앞에 둔다.
static func set_leader(s: GameState, uid: int) -> String:
	if find(s, uid) == null:
		return "영웅을 찾을 수 없습니다."
	s.party.erase(uid)
	s.party.insert(0, uid)
	while s.party.size() > GC.MAX_PARTY:
		s.party.pop_back()
	return ""


static func can_merge(s: GameState, h: Dictionary) -> bool:
	if h.rar >= GC.Rar.MYTHIC:
		return false
	var n := 0
	for x in s.heroes:
		if x.cls == h.cls and x.rar == h.rar:
			n += 1
	return n >= GC.MERGE_COUNT


## 같은 클래스·등급 3명 → 다음 등급 1명. 최고 레벨 유지, 파티 자리 승계.
static func merge(s: GameState, uid: int) -> Dictionary:
	var target = find(s, uid)
	if target == null:
		return {"error": "영웅을 찾을 수 없습니다."}
	if target.rar >= GC.Rar.MYTHIC:
		return {"error": "최고 등급입니다."}
	var mats: Array = [target]
	for pass_i in 2:
		for h in s.heroes:
			if mats.size() >= GC.MERGE_COUNT:
				break
			if mats.has(h) or h.cls != target.cls or h.rar != target.rar:
				continue
			if pass_i == 0 and s.party.has(h.uid):
				continue
			mats.append(h)
	if mats.size() < GC.MERGE_COUNT:
		return {"error": "같은 클래스·등급 영웅이 %d명 필요합니다." % GC.MERGE_COUNT}
	var lv := 1
	var party_idx := -1
	for m in mats:
		lv = maxi(lv, m.lv)
		var idx := s.party.find(m.uid)
		if idx >= 0 and (party_idx < 0 or idx < party_idx):
			party_idx = idx
	for m in mats:
		s.party.erase(m.uid)
		s.heroes.erase(m)
	var r := {"uid": s.next_uid, "cls": target.cls, "rar": target.rar + 1, "lv": lv}
	s.next_uid += 1
	s.heroes.append(r)
	s.add_stat(GameState.Stat.MERGES)
	_codex(s, r.cls, r.rar)
	if party_idx >= 0:
		s.party.insert(mini(party_idx, s.party.size()), r.uid)
	elif s.party.size() < GC.MAX_PARTY:
		s.party.append(r.uid)
	return r


static func max_level(h: Dictionary) -> int:
	return GC.MAX_LEVEL_BY_RAR[h.rar]


static func level_cost(h: Dictionary) -> float:
	return floorf(GC.LEVEL_COST_BASE * (h.rar + 1) * pow(GC.LEVEL_COST_GROWTH, h.lv - 1))


static func level_up(s: GameState, uid: int) -> String:
	var h = find(s, uid)
	if h == null:
		return "영웅을 찾을 수 없습니다."
	if h.lv >= max_level(h):
		return "%s 등급 최대 레벨입니다. 조합으로 등급을 올리세요." % GC.RARITY_NAMES[h.rar]
	var c := level_cost(h)
	if s.gold < c:
		return "골드가 부족합니다."
	s.gold -= c
	h.lv += 1
	s.add_stat(GameState.Stat.LEVEL_UPS)
	return ""


static func toggle_party(s: GameState, uid: int) -> String:
	if s.party.has(uid):
		if s.party.size() <= 1:
			return "출전할 영웅이 최소 1명 필요합니다."
		s.party.erase(uid)
		return ""
	if find(s, uid) == null:
		return "영웅을 찾을 수 없습니다."
	if s.party.size() >= GC.MAX_PARTY:
		return "보스 파티는 최대 %d명입니다." % GC.MAX_PARTY
	s.party.append(uid)
	return ""


# ═════════ 스킬 각인 (보스맵에서 낮은 확률로 얻는 각인석 사용) ═════════
static func engrave_level(s: GameState, cls_id: int) -> int:
	return int(s.engrave[cls_id]) if cls_id < s.engrave.size() else 0


## 스킬 위력 배수 (각인 단계당 +60%)
static func engrave_mult(lv: int) -> float:
	return 1.0 + GC.ENGRAVE_POWER * lv


## 재사용 대기 배수 (단계당 -6%)
static func engrave_cd(lv: int) -> float:
	return 1.0 - GC.ENGRAVE_CD * lv


## 스킬 범위 배수 (단계당 +10%)
static func engrave_area(lv: int) -> float:
	return 1.0 + GC.ENGRAVE_AREA * lv


## 여러 번 때리는 스킬의 타격 수 (운석·순간이동·화살비 등): 2단계마다 +1
static func engrave_hits(base: int, lv: int) -> int:
	return base + lv / 2


static func engrave(s: GameState, cls_id: int) -> String:
	while s.engrave.size() < GC.CLASSES.size():
		s.engrave.append(0)
	if s.engrave[cls_id] >= GC.ENGRAVE_MAX:
		return "이미 최대 각인 단계입니다."
	if s.skill_stones <= 0:
		return "스킬 각인석이 없습니다. (보스맵에서 낮은 확률로 획득)"
	s.skill_stones -= 1
	s.engrave[cls_id] += 1
	return "%s 각인 %d단계! 스킬 위력 +%d%%" % [GC.cls(cls_id).skill, s.engrave[cls_id], roundi(GC.ENGRAVE_POWER * 100 * s.engrave[cls_id])]


static func hero_atk(h: Dictionary) -> float:
	return GC.cls(h.cls).atk * GC.RARITY_STAT_MULT[h.rar] * pow(GC.LEVEL_STAT_GROWTH, h.lv - 1)


static func hero_hp(h: Dictionary) -> float:
	return GC.cls(h.cls).hp * GC.RARITY_STAT_MULT[h.rar] * pow(GC.LEVEL_STAT_GROWTH, h.lv - 1)


static func hero_power(h: Dictionary) -> float:
	return hero_atk(h) / GC.cls(h.cls).interval * 10.0 + hero_hp(h)


## 출전 영웅 능력치: 시너지(2명 이상일 때) + 도감 + 장비 + 스킬 각인.
## 반환: {max_hp, crit, skill_mult, heal_mult, atk_mult, hp_mult, has_tank, members:[{hero,def,atk,hp,elv}], synergies:[]}
static func unit_stats(s: GameState, uids: Array) -> Dictionary:
	var ps := {"max_hp": 0.0, "crit": GC.BASE_CRIT, "skill_mult": 1.0, "heal_mult": 1.0, "atk_mult": 1.0, "hp_mult": 1.0,
		"has_tank": false, "members": [], "synergies": []}
	var roles := [0, 0, 0, 0, 0]
	var list := []
	for uid in uids:
		var h = find(s, uid)
		if h == null:
			continue
		list.append(h)
		roles[GC.cls(h.cls).role] += 1
	if roles[GC.Role.TANK] >= 2:
		ps.hp_mult += GC.SYN_TANK_HP
		ps.synergies.append("탱커 2+: HP +%d%%" % roundi(GC.SYN_TANK_HP * 100))
	if roles[GC.Role.MELEE] >= 2:
		ps.atk_mult += GC.SYN_MELEE_ATK
		ps.synergies.append("근접 2+: 공격력 +%d%%" % roundi(GC.SYN_MELEE_ATK * 100))
	if roles[GC.Role.RANGED] >= 2:
		ps.crit += GC.SYN_RANGED_CRIT
		ps.synergies.append("원거리 2+: 치명타 +%d%%" % roundi(GC.SYN_RANGED_CRIT * 100))
	if roles[GC.Role.MAGIC] >= 2:
		ps.skill_mult += GC.SYN_MAGIC_SKILL
		ps.synergies.append("마법 2+: 스킬 피해 +%d%%" % roundi(GC.SYN_MAGIC_SKILL * 100))
	if roles[GC.Role.SUPPORT] >= 2:
		ps.heal_mult += GC.SYN_SUPPORT_HEAL
		ps.synergies.append("지원 2+: 회복량 +%d%%" % roundi(GC.SYN_SUPPORT_HEAL * 100))
	var distinct := 0
	for r in roles:
		if r > 0:
			distinct += 1
	if distinct >= GC.DIVERSITY_ROLES:
		ps.atk_mult += GC.DIVERSITY_ATK
		ps.synergies.append("역할 %d종: 공격력 +%d%%" % [GC.DIVERSITY_ROLES, roundi(GC.DIVERSITY_ATK * 100)])
	ps.has_tank = roles[GC.Role.TANK] > 0
	var ab := acc_bonus(s)
	if ab > 0:
		ps.atk_mult += ab
		ps.hp_mult += ab
		ps.synergies.append("원정대 Lv.%d: 공격력·HP +%d%%" % [s.acc_level, roundi(ab * 100)])
	var cb := LiveOps.codex_bonus(s)
	if cb > 0:
		ps.atk_mult += cb
		ps.hp_mult += cb
		ps.synergies.append("도감: 공격력·HP +%d%%" % roundi(cb * 100))
	for slot in 3:
		var e = EquipSystem.equipped(s, slot)
		if e == null:
			continue
		var b := EquipSystem.bonus(e)
		if slot == 0:
			ps.atk_mult += b
		elif slot == 1:
			ps.hp_mult += b
		else:
			ps.crit += b
	ps.crit = minf(ps.crit, 0.8)
	for h in list:
		var d: Dictionary = GC.cls(h.cls)
		var m := {"hero": h, "def": d, "atk": hero_atk(h) * ps.atk_mult, "hp": hero_hp(h) * ps.hp_mult, "elv": engrave_level(s, h.cls)}
		ps.members.append(m)
		ps.max_hp += m.hp
	return ps


## 보스 파티 (최대 3명)
static func party_stats(s: GameState) -> Dictionary:
	return unit_stats(s, s.party)


## 일반맵 출전 (대표 1명)
static func leader_stats(s: GameState) -> Dictionary:
	var h = leader(s)
	return unit_stats(s, [h.uid] if h != null else [])


static func estimated_dps(ps: Dictionary) -> float:
	var dps := 0.0
	for m in ps.members:
		dps += m.atk / m.def.interval
		if m.def.stype == GC.Skill.DAMAGE:
			dps += m.atk * m.def.power * ps.skill_mult * engrave_mult(m.elv) / (m.def.cd * engrave_cd(m.elv))
	return dps * (1.0 + ps.crit * (GC.CRIT_DAMAGE - 1.0))


static func stats_power(ps: Dictionary) -> float:
	return floorf(estimated_dps(ps) * 10.0 + ps.max_hp)


## 전투력 (보스 파티 기준)
static func power_score(s: GameState) -> float:
	return stats_power(party_stats(s))


## 혼자 싸울 때 전투력 (일반맵 기준)
static func solo_power(s: GameState, h: Dictionary) -> float:
	return stats_power(unit_stats(s, [h.uid]))


## 원정대 레벨 보너스 (공격력·HP 배수에 더함)
static func acc_bonus(s: GameState) -> float:
	return GC.ACC_LEVEL_BONUS * (s.acc_level - 1)


## 권장 전투력: 일반맵 = 대부분의 클래스가 기본 공격 한 번에 몹을 쓰러뜨리고, 무리에 둘러싸여도 버티는 수준 (대표 1명 기준)
## (전투력 P인 영웅의 1회 공격력은 클래스에 따라 약 0.035P~0.057P)
static func field_rec_power(lv: int) -> float:
	return floorf(GC.mob_hp(lv) * 18.0 + GC.mob_atk(lv) * 25.0)


## 권장 전투력: 보스맵 = 제한시간 안에 여유 있게 처치하고 보스 공격을 몇 번 버티는 수준 (파티 기준)
static func boss_rec_power(lv: int) -> float:
	return floorf(GC.mob_hp(lv) * GC.BOSS_HP_MULT / 42.0 * 10.0 + GC.mob_atk(lv) * GC.BOSS_ATK_MULT * 10.0)


static func rec_power(map_id: int) -> float:
	var md := GC.map_def(map_id)
	return boss_rec_power(md.lv) if md.kind == "boss" else field_rec_power(md.lv)
