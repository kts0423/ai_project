extends RefCounted
## 판 안에서 레벨업 때 고르는 강화(무기 / 패시브 / 조합 진화) 데이터와 적용 로직.

const MAX_WEAPON_SLOTS := 6

## partner: 진화에 필요한 패시브. evo: 진화 후 이름
const WEAPONS := {
	"star": {"name": "별사탕 톡톡", "max": 5, "color": Color("ffd36e"), "partner": "lucky",
		"desc": "가장 가까운 적에게 별사탕을 쏴요",
		"evo": "은하수 별사탕", "evo_desc": "별사탕이 더 많이, 더 세게! 맞히면 작은 별 3개로 분열해요"},
	"orbit": {"name": "빙글 쿠키", "max": 5, "color": Color("e9a86b"), "partner": "heart",
		"desc": "쿠키가 주위를 빙글빙글 돌며 부딪혀요",
		"evo": "하트 쿠키 성벽", "evo_desc": "쿠키 8개가 두 겹으로 돌고, 부딪힐 때마다 체력을 회복해요"},
	"pulse": {"name": "콩콩 파동", "max": 5, "color": Color("8fd3ff"), "partner": "might",
		"desc": "주변에 파동을 퍼뜨려 피해를 주고 밀어내요",
		"evo": "대지의 북소리", "evo_desc": "파동이 두 번 연달아 울리고, 맞은 적을 잠시 기절시켜요"},
	"bolt": {"name": "번개 도토리", "max": 5, "color": Color("c7a2ff"), "partner": "haste",
		"desc": "근처의 무작위 적에게 번개가 떨어져요",
		"evo": "천둥 폭풍", "evo_desc": "번개가 적 사이를 4번 튕기며 연쇄 감전시켜요"},
	"balloon": {"name": "팡팡 풍선", "max": 5, "color": Color("ff8fab"), "partner": "regen",
		"desc": "풍선 폭탄을 던져 넓은 범위에 폭발을 일으켜요",
		"evo": "축제 폭죽", "evo_desc": "폭발이 작은 폭죽 4개로 다시 터져요"},
	"boomerang": {"name": "리본 부메랑", "max": 5, "color": Color("ff9edb"), "partner": "swift",
		"desc": "이동 방향으로 날아갔다 돌아오며 모두 관통해요",
		"evo": "회오리 리본", "evo_desc": "커다란 리본 4개가 사방으로 회오리치며 날아가요"},
	"frost": {"name": "눈송이 오라", "max": 5, "color": Color("a8e6ff"), "partner": "magnet",
		"desc": "주변 적을 느리게 만들고 계속 피해를 줘요",
		"evo": "눈보라 결계", "evo_desc": "범위가 넓어지고, 주기적으로 적을 꽁꽁 얼려요"},
	"beam": {"name": "무지개 빔", "max": 5, "color": Color("b8f2a0"), "partner": "wisdom",
		"desc": "가까운 적 방향으로 관통하는 빔을 쏴요",
		"evo": "프리즘 레이저", "evo_desc": "세 갈래 무지개 레이저를 한꺼번에 발사해요"},
	"petal": {"name": "꽃잎 회오리", "max": 5, "color": Color("ffb7d5"), "partner": "bloom",
		"desc": "꽃잎 회오리가 앞으로 나아가며 적을 빨아들이고 계속 베어요",
		"evo": "벚꽃 폭풍", "evo_desc": "커다란 회오리가 주위를 소용돌이치며 넓게 휩쓸어요"},
	"meteor": {"name": "별똥별", "max": 5, "color": Color("ffa36e"), "partner": "focus",
		"desc": "하늘에서 별똥별이 떨어져 넓게 폭발해요",
		"evo": "유성우", "evo_desc": "별똥별이 두 배로 쏟아지고, 떨어진 자리가 불타며 작은 별이 튀어요"},
	"bubble": {"name": "비눗방울 감옥", "max": 5, "color": Color("9fe6ff"), "partner": "armor",
		"desc": "비눗방울이 적을 가둬 멈추게 한 뒤 퐁! 터져요",
		"evo": "무지개 거품", "evo_desc": "더 큰 방울이 터지면서 작은 방울 3개가 다시 퍼져요"},
	"spirit": {"name": "꼬마 정령", "max": 5, "color": Color("fff0a0"), "partner": "greed",
		"desc": "정령이 따라다니며 적을 쫓아가는 별빛을 쏴요",
		"evo": "정령 합창단", "evo_desc": "정령 4마리가 관통하는 별빛을 쏘고, 맞히면 분열해요"},
	"honey": {"name": "꿀단지", "max": 5, "color": Color("ffc24d"), "partner": "sweet",
		"desc": "꿀단지를 던져 끈적한 꿀 웅덩이를 만들어요. 밟은 적은 느려지고 계속 피해를 받아요",
		"evo": "꿀 폭포", "evo_desc": "커다란 꿀 웅덩이가 주변 적을 가운데로 끌어당겨요"},
}
const WEAPON_ORDER := ["star", "orbit", "pulse", "bolt", "balloon", "boomerang", "frost", "beam",
	"petal", "meteor", "bubble", "spirit", "honey"]

## amount: 일반 등급 1회 적용량. pct: 표시할 때 % 로 보여줄지
const PASSIVES := {
	"might": {"name": "든든한 밥심", "max": 5, "color": Color("ff8a8a"), "amount": 0.15, "fmt": "공격력 +%s%%", "pct": true},
	"haste": {"name": "부지런한 손", "max": 5, "color": Color("9be3c0"), "amount": 0.08, "fmt": "무기 쿨타임 -%s%%", "pct": true},
	"swift": {"name": "가벼운 발", "max": 5, "color": Color("a8d8ff"), "amount": 0.10, "fmt": "이동 속도 +%s%%", "pct": true},
	"heart": {"name": "말랑 하트", "max": 5, "color": Color("ffa3c4"), "amount": 20.0, "fmt": "최대 체력 +%s (즉시 회복)", "pct": false},
	"magnet": {"name": "끌어당김", "max": 5, "color": Color("d0b3ff"), "amount": 0.30, "fmt": "획득 범위 +%s%%", "pct": true},
	"lucky": {"name": "네잎클로버", "max": 5, "color": Color("b6e388"), "amount": 0.08, "fmt": "치명타 확률 +%s%%", "pct": true},
	"regen": {"name": "따끈한 차", "max": 5, "color": Color("f7c59f"), "amount": 0.6, "fmt": "초당 체력 회복 +%s", "pct": false},
	"wisdom": {"name": "반짝 지혜", "max": 5, "color": Color("fff07a"), "amount": 0.12, "fmt": "경험치 획득 +%s%%", "pct": true},
	"bloom": {"name": "꽃내음", "max": 5, "color": Color("ffc4e1"), "amount": 0.10, "fmt": "스킬 범위 +%s%%", "pct": true},
	"focus": {"name": "반짝 눈빛", "max": 5, "color": Color("ffcf8a"), "amount": 0.25, "fmt": "치명타 피해 +%s%%", "pct": true},
	"armor": {"name": "말랑 방패", "max": 5, "color": Color("b5d8f5"), "amount": 0.06, "fmt": "받는 피해 -%s%%", "pct": true},
	"greed": {"name": "복주머니", "max": 5, "color": Color("ffe08a"), "amount": 0.15, "fmt": "코인 획득 +%s%%", "pct": true},
	"sweet": {"name": "달콤 사탕", "max": 5, "color": Color("ffb3d9"), "amount": 0.25, "fmt": "회복량 +%s%% (하트·간식·재생)", "pct": true},
}

const RARITIES := [
	{"id": "legend", "name": "전설", "mult": 2.0, "chance": 0.06, "color": Color("ffb627")},
	{"id": "rare", "name": "희귀", "mult": 1.5, "chance": 0.24, "color": Color("4fa3ff")},
	{"id": "normal", "name": "일반", "mult": 1.0, "chance": 1.0, "color": Color("b9a89a")},
]
const EVO_RARITY := {"id": "evo", "name": "조합", "mult": 1.0, "chance": 0.0, "color": Color("ff6fd8")}

const STAT_LABELS := {"dmg": "피해", "cd": "쿨타임", "count": "개수", "pierce": "관통", "radius": "범위",
	"range": "사거리", "slow": "감속", "length": "길이", "size": "크기", "trap": "가두기"}


static func weapon_stats(id: String, lv: int, evolved: bool = false) -> Dictionary:
	var l := float(lv - 1)
	var s: Dictionary = {}
	match id:
		"star":
			s = {"dmg": 12.0 * (1.0 + 0.35 * l), "cd": 0.7 * pow(0.88, l), "count": 1 + int(lv >= 3) + int(lv >= 5),
				"pierce": int(lv >= 4), "speed": 660.0}
			if evolved:
				s["dmg"] *= 1.6
				s["count"] += 2
				s["pierce"] = 2
				s["cd"] *= 0.8
		"orbit":
			s = {"dmg": 8.0 * (1.0 + 0.3 * l), "count": 1 + lv, "radius": 90.0 + 10.0 * l, "spin": 3.0 + 0.25 * l, "size": 15.0}
			if evolved:
				s["dmg"] *= 1.5
				s["count"] = 8
				s["radius"] *= 1.15
				s["size"] = 19.0
		"pulse":
			s = {"dmg": 15.0 * (1.0 + 0.35 * l), "cd": 3.0 * pow(0.88, l), "radius": 150.0 + 25.0 * l}
			if evolved:
				s["dmg"] *= 1.6
				s["radius"] *= 1.2
		"bolt":
			s = {"dmg": 25.0 * (1.0 + 0.35 * l), "cd": 2.2 * pow(0.9, l), "count": 1 + int(lv / 2.0)}
			if evolved:
				s["dmg"] *= 1.5
				s["cd"] *= 0.8
		"balloon":
			s = {"dmg": 30.0 * (1.0 + 0.35 * l), "cd": 2.6 * pow(0.9, l), "count": 1 + int(lv / 3.0), "radius": 90.0 + 10.0 * l}
			if evolved:
				s["count"] += 1
				s["dmg"] *= 1.3
		"boomerang":
			s = {"dmg": 14.0 * (1.0 + 0.3 * l), "cd": 1.8 * pow(0.9, l), "count": 1 + int(lv / 3.0), "range": 320.0 + 20.0 * l, "size": 18.0}
			if evolved:
				s["dmg"] *= 1.5
				s["count"] = 4
				s["range"] *= 1.2
				s["size"] = 28.0
		"frost":
			s = {"dmg": 5.0 * (1.0 + 0.3 * l), "radius": 110.0 + 15.0 * l, "slow": 0.35 + 0.05 * l}
			if evolved:
				s["dmg"] *= 1.5
				s["radius"] *= 1.35
		"beam":
			s = {"dmg": 22.0 * (1.0 + 0.35 * l), "cd": 2.8 * pow(0.9, l), "length": 520.0 + 30.0 * l, "width": 22.0 + 3.0 * l}
			if evolved:
				s["dmg"] *= 1.4
				s["width"] *= 1.5
		"petal":
			s = {"dmg": 7.0 * (1.0 + 0.3 * l), "cd": 3.0 * pow(0.9, l), "count": 1 + int(lv / 2.0), "radius": 62.0 + 6.0 * l,
				"life": 3.0}
			if evolved:
				s["dmg"] *= 1.5
				s["count"] += 1
				s["radius"] *= 1.4
				s["life"] = 4.0
		"meteor":
			s = {"dmg": 38.0 * (1.0 + 0.35 * l), "cd": 3.0 * pow(0.9, l), "count": 1 + int(lv / 2.0), "radius": 85.0 + 8.0 * l}
			if evolved:
				s["count"] *= 2
				s["dmg"] *= 1.3
		"bubble":
			s = {"dmg": 20.0 * (1.0 + 0.3 * l), "cd": 2.4 * pow(0.9, l), "count": 1 + int(lv / 2.0), "size": 22.0 + 2.0 * l,
				"trap": 1.2 + 0.1 * l}
			if evolved:
				s["dmg"] *= 1.4
				s["size"] *= 1.3
		"honey":
			s = {"dmg": 6.0 * (1.0 + 0.3 * l), "cd": 3.2 * pow(0.9, l), "count": 1 + int(lv / 3.0), "radius": 70.0 + 8.0 * l,
				"slow": 0.4 + 0.04 * l}
			if evolved:
				s["radius"] *= 1.5
				s["dmg"] *= 1.5
		"spirit":
			s = {"dmg": 10.0 * (1.0 + 0.3 * l), "cd": 1.1 * pow(0.9, l), "count": 1 + int(lv / 3.0), "pierce": 0, "speed": 520.0}
			if evolved:
				s["dmg"] *= 1.4
				s["count"] = 4
				s["pierce"] = 2
	return s


static func _fmt_stat(key: String, v) -> String:
	if key == "cd":
		return "%.2f초" % v
	if key == "slow":
		return "%d%%" % int(round(v * 100.0))
	if typeof(v) == TYPE_FLOAT:
		return str(int(round(v)))
	return str(v)


## 다음 레벨에서 무엇이 바뀌는지 구체적으로 보여줍니다.
static func weapon_desc(id: String, next_lv: int) -> String:
	if next_lv <= 1:
		return WEAPONS[id]["desc"]
	var a := weapon_stats(id, next_lv - 1)
	var b := weapon_stats(id, next_lv)
	var parts: Array[String] = []
	for k in STAT_LABELS:
		if a.has(k) and _fmt_stat(k, a[k]) != _fmt_stat(k, b[k]):
			parts.append("%s %s→%s" % [STAT_LABELS[k], _fmt_stat(k, a[k]), _fmt_stat(k, b[k])])
	var txt := ", ".join(parts)
	if next_lv == int(WEAPONS[id]["max"]):
		txt += "\n최대 레벨! %s 보유 시 조합 가능" % PASSIVES[WEAPONS[id]["partner"]]["name"]
	return txt


## 새 스킬 카드에 짝 패시브(진화 재료)와 보유 여부를 붙입니다.
static func _partner_hint(player, id: String, cur: int) -> String:
	if cur > 0:
		return ""
	var pid: String = WEAPONS[id]["partner"]
	var has: bool = player != null and int(player.passives.get(pid, 0)) > 0
	return "\n짝 패시브: %s %s" % [PASSIVES[pid]["name"], "(보유 중!)" if has else ""]


static func passive_desc(id: String, mult: float) -> String:
	var d: Dictionary = PASSIVES[id]
	var v: float = d["amount"] * mult
	var s: String
	if d["pct"]:
		s = str(int(round(v * 100.0)))
	elif v == round(v):
		s = str(int(v))
	else:
		s = "%.1f" % v
	var txt: String = d["fmt"] % s
	for wid in WEAPON_ORDER:
		if WEAPONS[wid]["partner"] == id:
			txt += "\n조합 재료: %s" % WEAPONS[wid]["name"]
	return txt


## 지금 능력치 → 고른 뒤 능력치 (예: "\n공격력 ×1.20 → ×1.32")
static func passive_preview(player, id: String, mult: float) -> String:
	if player == null:
		return ""
	var a: float = PASSIVES[id]["amount"] * mult
	var x := func(v: float) -> String: return "×%.2f" % v
	var pc := func(v: float) -> String: return "%d%%" % int(round(v * 100.0))
	var n := func(v: float) -> String: return str(int(round(v)))
	var row: Array
	match id:
		"might":
			row = ["공격력", x.call(player.damage_mult), x.call(player.damage_mult + a)]
		"haste":
			row = ["재사용 감소", pc.call(1.0 - player.cooldown_mult), pc.call(1.0 - player.cooldown_mult * (1.0 - a))]
		"swift":
			row = ["이동 속도", n.call(player.speed), n.call(player.speed * (1.0 + a))]
		"heart":
			row = ["최대 체력", n.call(player.max_hp), n.call(player.max_hp + a)]
		"magnet":
			row = ["줍기 범위", n.call(player.magnet), n.call(player.magnet * (1.0 + a))]
		"lucky":
			row = ["치명타 확률", pc.call(player.crit_chance), pc.call(player.crit_chance + a)]
		"regen":
			row = ["초당 회복", "%.1f" % player.regen, "%.1f" % (player.regen + a)]
		"wisdom":
			row = ["경험치", x.call(player.xp_mult), x.call(player.xp_mult + a)]
		"bloom":
			row = ["스킬 범위", x.call(player.area_mult), x.call(player.area_mult + a)]
		"focus":
			row = ["치명타 피해", x.call(player.crit_mult), x.call(player.crit_mult + a)]
		"armor":
			row = ["피해 감소", pc.call(player.armor), pc.call(minf(0.6, player.armor + a))]
		"sweet":
			row = ["회복량", x.call(player.heal_mult), x.call(player.heal_mult + a)]
		"greed":
			row = ["코인 획득", x.call(player.coin_mult), x.call(player.coin_mult + a)]
		_:
			return ""
	return "\n%s %s → %s" % row


static func _roll_rarity() -> Dictionary:
	var r := randf()
	var acc := 0.0
	for rar in RARITIES:
		acc += rar["chance"]
		if r < acc:
			return rar
	return RARITIES[RARITIES.size() - 1]


## 조합 진화가 가능한 무기 목록
static func available_evolutions(player) -> Array[String]:
	var out: Array[String] = []
	for id in WEAPON_ORDER:
		if player.evolved.has(id):
			continue
		var lv: int = player.weapons.get(id, 0)
		if lv >= int(WEAPONS[id]["max"]) and int(player.passives.get(WEAPONS[id]["partner"], 0)) > 0:
			out.append(id)
	return out


static func evolution_choice(id: String) -> Dictionary:
	var w: Dictionary = WEAPONS[id]
	return {"type": "evolve", "id": id, "name": w["evo"], "color": w["color"],
		"desc": "%s + %s\n%s" % [w["name"], PASSIVES[w["partner"]]["name"], w["evo_desc"]],
		"rarity": EVO_RARITY, "level_text": "진화!"}


## 레벨업 선택지 n개를 뽑습니다. 진화 가능하면 1장은 반드시 진화 카드입니다.
static func roll_choices(player, n: int = 3, force_evo: bool = false) -> Array:
	var out: Array = []
	var evos := available_evolutions(player)
	if not evos.is_empty() and (force_evo or randf() < 0.85):
		evos.shuffle()
		out.append(evolution_choice(evos[0]))
	var owned_weapons: int = player.weapons.size()
	var pool: Array = []
	for id in WEAPON_ORDER:
		var lv: int = player.weapons.get(id, 0)
		if player.banned.has(id):
			continue
		if lv == 0 and owned_weapons >= MAX_WEAPON_SLOTS:
			continue
		if lv < int(WEAPONS[id]["max"]):
			pool.append({"type": "weapon", "id": id, "w": 1.5 if lv > 0 else 1.0})
	for id in PASSIVES:
		var lv: int = player.passives.get(id, 0)
		if player.banned.has(id):
			continue
		if lv < int(PASSIVES[id]["max"]):
			var w := 1.0
			# 진화 재료가 되는 패시브는 조금 더 잘 나오게
			for wid in player.weapons:
				if WEAPONS[wid]["partner"] == id and lv == 0:
					w = 1.6
			pool.append({"type": "passive", "id": id, "w": w})
	while out.size() < n and not pool.is_empty():
		var total := 0.0
		for p in pool:
			total += p["w"]
		var r := randf() * total
		var idx := 0
		for i in pool.size():
			r -= pool[i]["w"]
			if r <= 0.0:
				idx = i
				break
		out.append(_make_choice(player, pool[idx]))
		pool.remove_at(idx)
	if out.is_empty():
		out.append({"type": "snack", "id": "snack", "name": "말랑 떡 간식", "desc": "체력 40 회복 + 코인 10", "color": Color("ffd1dc"),
			"rarity": RARITIES[2], "level_text": "보너스"})
	return out


static func _make_choice(player, p: Dictionary) -> Dictionary:
	var id: String = p["id"]
	if p["type"] == "weapon":
		var cur: int = player.weapons.get(id, 0)
		var w: Dictionary = WEAPONS[id]
		return {"type": "weapon", "id": id, "name": w["name"], "color": w["color"],
			"desc": weapon_desc(id, cur + 1) + _partner_hint(player, id, cur), "rarity": RARITIES[2],
			"level_text": "새 스킬!" if cur == 0 else "Lv.%d → %d" % [cur, cur + 1]}
	var curp: int = player.passives.get(id, 0)
	var rar := _roll_rarity()
	var pd: Dictionary = PASSIVES[id]
	return {"type": "passive", "id": id, "name": pd["name"], "color": pd["color"],
		"desc": passive_desc(id, rar["mult"]) + passive_preview(player, id, rar["mult"]), "rarity": rar, "mult": rar["mult"],
		"level_text": "Lv.%d → %d" % [curp, curp + 1]}


static func apply_choice(player, ch: Dictionary) -> void:
	match ch["type"]:
		"weapon":
			player.weapons[ch["id"]] = int(player.weapons.get(ch["id"], 0)) + 1
		"passive":
			player.passives[ch["id"]] = int(player.passives.get(ch["id"], 0)) + 1
			apply_passive(player, ch["id"], ch["mult"])
		"evolve":
			player.evolved[ch["id"]] = true
		"snack":
			player.heal(40.0 * player.heal_mult)


static func apply_passive(player, id: String, mult: float) -> void:
	var a: float = PASSIVES[id]["amount"] * mult
	match id:
		"might":
			player.damage_mult += a
		"haste":
			player.cooldown_mult *= (1.0 - a)
		"swift":
			player.speed *= (1.0 + a)
		"heart":
			player.max_hp += a
			player.heal(a)
		"magnet":
			player.magnet *= (1.0 + a)
		"lucky":
			player.crit_chance += a
		"regen":
			player.regen += a
		"wisdom":
			player.xp_mult += a
		"bloom":
			player.area_mult += a
		"focus":
			player.crit_mult += a
		"armor":
			player.armor = minf(0.6, player.armor + a)
		"greed":
			player.coin_mult += a
		"sweet":
			player.heal_mult += a
