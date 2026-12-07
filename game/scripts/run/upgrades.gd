extends RefCounted
## 판 안에서 레벨업 때 고르는 강화(무기 / 패시브) 데이터와 적용 로직.

const WEAPONS := {
	"star": {"name": "별사탕 톡톡", "max": 8, "color": Color("ffd36e"), "desc": "가장 가까운 적에게 별사탕을 쏴요"},
	"orbit": {"name": "빙글 쿠키", "max": 6, "color": Color("e9a86b"), "desc": "쿠키가 주위를 빙글빙글 돌며 부딪혀요"},
	"pulse": {"name": "콩콩 파동", "max": 6, "color": Color("8fd3ff"), "desc": "주변에 파동을 퍼뜨려 피해를 주고 밀어내요"},
	"bolt": {"name": "번개 도토리", "max": 6, "color": Color("c7a2ff"), "desc": "근처의 무작위 적에게 번개가 떨어져요"},
}
const WEAPON_ORDER := ["star", "orbit", "pulse", "bolt"]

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
}

const RARITIES := [
	{"id": "legend", "name": "전설", "mult": 2.0, "chance": 0.06, "color": Color("ffb627")},
	{"id": "rare", "name": "희귀", "mult": 1.5, "chance": 0.24, "color": Color("4fa3ff")},
	{"id": "normal", "name": "일반", "mult": 1.0, "chance": 1.0, "color": Color("b9a89a")},
]

const STAT_LABELS := {"dmg": "피해", "cd": "쿨타임", "count": "개수", "pierce": "관통", "radius": "범위"}


static func weapon_stats(id: String, lv: int) -> Dictionary:
	var l := float(lv - 1)
	match id:
		"star":
			return {"dmg": 10.0 * (1.0 + 0.3 * l), "cd": 0.85 * pow(0.9, l), "count": 1 + int(lv / 3.0), "pierce": int(lv / 4.0), "speed": 640.0}
		"orbit":
			return {"dmg": 8.0 * (1.0 + 0.25 * l), "count": 1 + lv, "radius": 90.0 + 8.0 * l, "spin": 3.0 + 0.2 * l}
		"pulse":
			return {"dmg": 15.0 * (1.0 + 0.3 * l), "cd": 3.0 * pow(0.9, l), "radius": 150.0 + 22.0 * l}
		"bolt":
			return {"dmg": 25.0 * (1.0 + 0.3 * l), "cd": 2.2 * pow(0.92, l), "count": 1 + int(lv / 2.0)}
	return {}


static func _fmt_stat(key: String, v) -> String:
	if key == "cd":
		return "%.2f초" % v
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
	return ", ".join(parts)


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
	return d["fmt"] % s


static func _roll_rarity() -> Dictionary:
	var r := randf()
	var acc := 0.0
	for rar in RARITIES:
		acc += rar["chance"]
		if r < acc:
			return rar
	return RARITIES[RARITIES.size() - 1]


## 레벨업 선택지 n개를 뽑습니다. 각 선택지는 Dictionary.
static func roll_choices(player, n: int = 3) -> Array:
	var pool: Array = []
	for id in WEAPON_ORDER:
		var lv: int = player.weapons.get(id, 0)
		if lv < WEAPONS[id]["max"]:
			pool.append({"type": "weapon", "id": id, "w": 1.4 if lv > 0 else 1.0})
	for id in PASSIVES:
		var lv: int = player.passives.get(id, 0)
		if lv < PASSIVES[id]["max"]:
			pool.append({"type": "passive", "id": id, "w": 1.0})
	var out: Array = []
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
			"desc": weapon_desc(id, cur + 1), "rarity": RARITIES[2],
			"level_text": "새 무기!" if cur == 0 else "Lv.%d → %d" % [cur, cur + 1]}
	var curp: int = player.passives.get(id, 0)
	var rar := _roll_rarity()
	var pd: Dictionary = PASSIVES[id]
	return {"type": "passive", "id": id, "name": pd["name"], "color": pd["color"],
		"desc": passive_desc(id, rar["mult"]), "rarity": rar, "mult": rar["mult"],
		"level_text": "Lv.%d → %d" % [curp, curp + 1]}


static func apply_choice(player, ch: Dictionary) -> void:
	match ch["type"]:
		"weapon":
			player.weapons[ch["id"]] = int(player.weapons.get(ch["id"], 0)) + 1
		"passive":
			player.passives[ch["id"]] = int(player.passives.get(ch["id"], 0)) + 1
			apply_passive(player, ch["id"], ch["mult"])
		"snack":
			player.heal(40.0)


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
