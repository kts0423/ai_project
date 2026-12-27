## 입은 옷과 방어구(부위마다 하나). 노드가 아닌 데이터 객체. 수치는 data/items.json의 "wear", 맞는 부위와 상한은 data/survival.json의 "armor".
## 막은 피해만큼 내구도가 닳는다(내구도 = 막을 수 있는 피해의 합). 다 닳으면 부서져 없어진다.
class_name WornGear
extends RefCounted

signal changed

## 입는 칸 = 몸의 부위(위에서 아래로)와 배낭을 메는 등. 얼굴(방독면)은 맞는 부위가 아니다
const SLOTS: Array[String] = ["head", "face", "body", "hands", "legs", "feet", "back"]
const SLOT_NAMES := {"head": "머리", "face": "얼굴", "body": "몸통", "hands": "팔·손", "legs": "다리", "feet": "발", "back": "등"}
## 피해 갈래와 설명에 쓰는 이름
const DAMAGE_TYPES := {"claw": "좀비 공격", "blunt": "충격", "blast": "총알·폭발", "acid": "산성"}

var cfg: Dictionary
## 맞은 부위와 출혈·감염 막기를 굴린다. 다른 난수 순서에 끼어들지 않게 따로 둔다.
var rng := RandomNumberGenerator.new()

var _worn: Dictionary = {}  # 칸 -> {"id": String, "dur": int}
var _fray: Dictionary = {}  # 칸 -> 아직 1이 안 된 닳음


func _init(armor_cfg: Dictionary = {}) -> void:
	cfg = armor_cfg if not armor_cfg.is_empty() else DataFiles.load_dict("res://data/survival.json")["armor"]


# ---------------------------------------------------------------- 입고 벗기

## 이 물건을 입는 칸. 입는 것이 아니면 "".
static func slot_of(item_id: String) -> String:
	return str(ItemDB.get_wear(item_id).get("slot", ""))


## 배낭인가(닳지 않는다).
static func is_pack(item_id: String) -> bool:
	return ItemDB.get_wear(item_id).has("slots")


## 방독면처럼 필터로 숨을 거르는 것인가. 내구도 = 필터가 가장 독한 공기에서 버티는 초 + 1(1이면 다 된 것).
static func is_filter(item_id: String) -> bool:
	return bool(ItemDB.get_wear(item_id).get("filter", false))


## 얼굴에 쓴 방독면의 필터가 남은 시간(초, 가장 독한 공기 기준). 안 썼거나 다 됐으면 0.
func filter_left() -> int:
	var w := get_worn("face")
	return int(w["dur"]) - 1 if not w.is_empty() and is_filter(w["id"]) else 0


## 필터를 sec초만큼 쓴다. 다 돼도 방독면은 남는다.
func use_filter(sec: float) -> void:
	if filter_left() <= 0:
		return
	var fray: float = _fray.get("face", 0.0) + sec
	var spent := int(fray)
	_fray["face"] = fray - spent
	if spent > 0:
		_worn["face"]["dur"] = maxi(1, int(_worn["face"]["dur"]) - spent)
		changed.emit()


## 새 필터로 간다.
func refill_filter() -> void:
	var w := get_worn("face")
	if not w.is_empty() and is_filter(w["id"]):
		w["dur"] = ItemDB.get_max_durability(w["id"])
		_fray.erase("face")
		changed.emit()


func get_worn(slot: String) -> Dictionary:
	return _worn.get(slot, {})


func worn_id(slot: String) -> String:
	return str(get_worn(slot).get("id", ""))


func is_empty() -> bool:
	return _worn.is_empty()


## 입는다. 그 칸에 있던 것을 돌려준다(없었으면 빈 Dictionary). 입는 것이 아니면 받은 것을 그대로 돌려준다.
func put_on(item: Dictionary) -> Dictionary:
	var id := str(item.get("id", ""))
	var slot := slot_of(id)
	if slot.is_empty():
		return item
	var before := get_worn(slot)
	var mx := ItemDB.get_max_durability(id)
	_worn[slot] = {"id": id, "dur": clampi(int(item.get("dur", mx)), 1, mx)}
	_fray.erase(slot)
	changed.emit()
	return before


func take_off(slot: String) -> Dictionary:
	var before := get_worn(slot)
	if not before.is_empty():
		_worn.erase(slot)
		_fray.erase(slot)
		changed.emit()
	return before


## 남은 내구도 비율 0~1. 빈 칸은 -1.
func condition(slot: String) -> float:
	var w := get_worn(slot)
	return float(w["dur"]) / maxi(1, ItemDB.get_max_durability(w["id"])) if not w.is_empty() else -1.0


## 가장 많이 닳은 칸. 모두 멀쩡하거나 입은 것이 없으면 "".
func most_worn_slot() -> String:
	var best := ""
	for slot in SLOTS:
		if is_filter(worn_id(slot)):  # 필터는 고치는 것이 아니라 간다
			continue
		var c := condition(slot)
		if c >= 0.0 and c < 1.0 and (best.is_empty() or c < condition(best)):
			best = slot
	return best


## 최대 내구도의 ratio만큼 되살린다. 고친 뒤의 비율.
func repair(slot: String, ratio: float) -> float:
	var w := get_worn(slot)
	if w.is_empty():
		return -1.0
	var mx := ItemDB.get_max_durability(w["id"])
	w["dur"] = mini(mx, int(w["dur"]) + ceili(mx * ratio))
	_fray.erase(slot)
	changed.emit()
	return condition(slot)


# ---------------------------------------------------------------- 막기

## 한 부위가 그 갈래의 피해를 막는 비율(0~상한). 재킷처럼 여러 부위를 덮는 것은 덮는 정도(covers)만큼 겹친다.
func protection(part: String, type: String) -> float:
	return minf(_combined(part, func(w: Dictionary) -> float: return float(w.get("protect", {}).get(type, 0.0))), float(cfg["max_protect"]))


## 물려도 출혈·감염을 막을 확률.
func guard(part: String) -> float:
	return minf(_combined(part, func(w: Dictionary) -> float: return float(w.get("guard", 0.0))), float(cfg["max_guard"]))


func _combined(part: String, value: Callable) -> float:
	var through := 1.0
	for slot: String in _worn:
		var w := ItemDB.get_wear(_worn[slot]["id"])
		through *= 1.0 - _cover(w, part) * float(value.call(w))
	return 1.0 - through


static func _cover(wear: Dictionary, part: String) -> float:
	return 1.0 if str(wear.get("slot", "")) == part else float(wear.get("covers", {}).get(part, 0.0))


## 맞은 방식(armor.hits의 이름)으로 피해를 막는다. 모르는 방식은 막지 못한다.
## 결과: damage(몸이 받는 피해), blocked, part(가장 크게 맞은 부위), hard(단단한 것이 막음), broken(부서진 아이템 id들), worn_out(거의 망가진 id들)
func absorb(amount: float, hit: String) -> Dictionary:
	var res := {"damage": amount, "blocked": 0.0, "part": "", "hard": false, "broken": PackedStringArray(), "worn_out": PackedStringArray()}
	var spec: Dictionary = cfg["hits"].get(hit, {})
	if spec.is_empty() or amount <= 0.0:
		return res
	var shares: Dictionary = _shares(spec)
	for part: String in shares:
		if str(res["part"]).is_empty() or shares[part] > shares[res["part"]]:
			res["part"] = part
	if _worn.is_empty():
		return res
	var type := str(spec["type"])
	for part: String in shares:
		var blocked := amount * float(shares[part]) * protection(part, type)
		if blocked > 0.0:
			res["blocked"] += blocked
			_wear_down(part, type, blocked, res)
	res["damage"] = amount - float(res["blocked"])
	if res["blocked"] > 0.0:
		changed.emit()
	return res


## 맞은 부위 -> 피해 몫. spread면 모든 부위가 나눠 받고, 아니면 한 부위를 뽑는다.
func _shares(spec: Dictionary) -> Dictionary:
	var weights: Dictionary = spec["parts"]
	var total := 0.0
	for part: String in weights:
		total += float(weights[part])
	var out := {}
	if bool(spec.get("spread", false)):
		for part: String in weights:
			out[part] = float(weights[part]) / total
		return out
	var roll := rng.randf() * total
	for part: String in weights:
		roll -= float(weights[part])
		if roll <= 0.0:
			return {part: 1.0}
	return {weights.keys()[-1]: 1.0}


## 그 부위를 덮은 것들이 막은 몫만큼 닳는다.
func _wear_down(part: String, type: String, blocked: float, res: Dictionary) -> void:
	var parts := {}
	var sum := 0.0
	for slot: String in _worn:
		var w := ItemDB.get_wear(_worn[slot]["id"])
		var p := _cover(w, part) * float(w.get("protect", {}).get(type, 0.0))
		if p > 0.0:
			parts[slot] = p
			sum += p
			res["hard"] = res["hard"] or bool(w.get("hard", false))
	for slot: String in parts:
		var item: Dictionary = _worn[slot]
		var was := condition(slot)
		var fray: float = _fray.get(slot, 0.0) + blocked * parts[slot] / sum
		item["dur"] = int(item["dur"]) - int(fray)
		_fray[slot] = fray - int(fray)
		if int(item["dur"]) <= 0:
			res["broken"].append(item["id"])
			_worn.erase(slot)
			_fray.erase(slot)
		elif was > float(cfg["warn_at"]) and condition(slot) <= float(cfg["warn_at"]):
			res["worn_out"].append(item["id"])


# ---------------------------------------------------------------- 추위·비·걸음

func _sum(key: String) -> float:
	var out := 0.0
	for slot: String in _worn:
		out += float(ItemDB.get_wear(_worn[slot]["id"]).get(key, 0.0))
	return out


## 독이 살갗에 닿지 않게 막는 정도 0~1(방호복, 비옷).
func skin_guard() -> float:
	return clampf(_sum("skin"), 0.0, 1.0)


## 추위를 막아 주는 정도(°C).
func cold_guard() -> float:
	return _sum("cold")


## 멘 배낭이 늘려 주는 가방 칸 수.
func extra_slots() -> int:
	return int(_sum("slots"))


## 비를 막는 정도 0~1.
func rain_guard() -> float:
	return clampf(_sum("rain"), 0.0, 1.0)


## 더위를 막아 주는 정도(°C, 챙 넓은 모자).
func heat_guard() -> float:
	return _sum("heat")


## 입은 채로 느끼는 기온. 추우면 옷이 덜어 주되 comfort보다 덥게 만들지는 않고, 젖으면(wet 0~1) 덜 따뜻하다.
## hot보다 더우면 두꺼운 옷이 짐이 되고 햇볕을 가리는 모자가 덜어 준다(hot 아래로 시원해지지는 않는다).
func felt_temperature(ambient_c: float, comfort: float, wet := 0.0, hot := INF) -> float:
	if ambient_c > hot:
		return maxf(hot, ambient_c + cold_guard() * float(cfg["stuffy"]) - heat_guard())
	if ambient_c >= comfort:
		return ambient_c
	return minf(comfort, ambient_c + cold_guard() * (1.0 - float(cfg["wet_loss"]) * clampf(wet, 0.0, 1.0)))


func speed_multiplier() -> float:
	return clampf(1.0 + _sum("speed"), 0.5, 1.0)


## 1인칭 손에 보이는 색 {"glove": Color, "sleeve": Color}(입은 것만).
func look() -> Dictionary:
	var out := {}
	for slot: String in _worn:
		var colors: Dictionary = ItemDB.get_wear(_worn[slot]["id"]).get("look", {})
		for key: String in colors:
			out[key] = Color.from_string(str(colors[key]), Color.GRAY)
	return out


# ---------------------------------------------------------------- 설명·저장

## 입는 물건 설명 두 줄(인벤토리 창).
static func describe(item_id: String) -> String:
	var w := ItemDB.get_wear(item_id)
	if w.is_empty():
		return ""
	var guards: PackedStringArray = []
	for type: String in DAMAGE_TYPES:
		var p := float(w.get("protect", {}).get(type, 0.0))
		if p > 0.0:
			guards.append("%s −%d%%" % [L.t(DAMAGE_TYPES[type]), roundi(p * 100.0)])
	var rest: PackedStringArray = [L.t(SLOT_NAMES[w["slot"]])]
	if w.has("slots"):
		guards.append(L.t("가방 +%d칸") % int(w["slots"]))
	if w.has("filter"):
		guards.append(L.t("독한 공기를 거름 (필터 %d분)") % roundi(ItemDB.get_max_durability(item_id) / 60.0))
	if w.has("skin"):
		guards.append(L.t("살갗에 닿는 독 −%d%%") % roundi(float(w["skin"]) * 100.0))
	rest.append_array(comfort_text(float(w.get("cold", 0.0)), float(w.get("rain", 0.0)), 1.0 + float(w.get("speed", 0.0)), float(w.get("heat", 0.0))))
	return "%s\n%s" % [" · ".join(guards), " · ".join(rest)]


## 추위·더위·비·걸음 글(0인 것은 뺀다).
static func comfort_text(cold: float, rain: float, speed: float, heat := 0.0) -> PackedStringArray:
	var out: PackedStringArray = []
	if heat > 0.0:
		out.append(L.t("더위 %s°C 막음") % String.num(heat, 1).trim_suffix(".0"))
	if cold > 0.0:
		out.append(L.t("추위 %s°C 막음") % String.num(cold, 1).trim_suffix(".0"))
	if rain > 0.0:
		out.append(L.t("비 %d%% 막음") % roundi(rain * 100.0))
	if speed < 1.0:
		out.append(L.t("걸음 −%d%%") % roundi((1.0 - speed) * 100.0))
	return out


func to_dict() -> Dictionary:
	return _worn.duplicate(true)


## 예전 저장(없음)은 아무것도 안 입은 상태. 없어진 아이템이나 칸이 안 맞는 것은 버린다.
func from_dict(data: Variant) -> void:
	_worn.clear()
	_fray.clear()
	if data is Dictionary:
		for slot: String in SLOTS:
			var w: Variant = data.get(slot)
			if not w is Dictionary or slot_of(str(w.get("id", ""))) != slot:
				continue
			var mx := ItemDB.get_max_durability(w["id"])
			_worn[slot] = {"id": str(w["id"]), "dur": clampi(int(w.get("dur", mx)), 1, mx)}
	changed.emit()
