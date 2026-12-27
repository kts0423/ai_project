## 총에 단 부착물. 총 종류마다 한 벌이라 같은 총이 여러 자루여도 함께 쓰고, 그 총이 가방에서 모두 없어지면 부착물은 가방에 남는다.
## 부착물의 힘은 data/items.json part {slot, noise, reach, steady, aim_time, reload, aim}, 총마다 달 수 있는 것은 gun.parts {부착물: 이 총에서만 다른 값}.
class_name GunKit
extends RefCounted

## 다는 자리(화면에 늘어놓는 순서)와 이름
const SLOTS := ["muzzle", "sight", "mag"]
const SLOT_NAMES := {"muzzle": "총구", "sight": "조준", "mag": "탄창"}

var fitted: Dictionary = {}  # 총 id -> {자리: 부착물 id}
var _stats: Dictionary = {}  # 총 id -> 부착물을 반영한 총 수치(바뀔 때까지 다시 쓴다)


static func fits(gun: String, part: String) -> bool:
	return (ItemDB.get_gun(gun).get("parts", {}) as Dictionary).has(part) and not ItemDB.get_part(part).is_empty()


static func slot_of(part: String) -> String:
	return str(ItemDB.get_part(part).get("slot", ""))


## 이 총에 있는 자리들.
static func slots_for(gun: String) -> Array:
	var have := {}
	for part: String in ItemDB.get_gun(gun).get("parts", {}):
		have[slot_of(part)] = true
	return SLOTS.filter(func(s: String) -> bool: return have.has(s))


func get_part(gun: String, slot: String) -> String:
	return str(fitted.get(gun, {}).get(slot, ""))


## 총에 단 것들(자리 순서).
func parts_of(gun: String) -> Array:
	return SLOTS.map(func(s: String) -> String: return get_part(gun, s)).filter(func(id: String) -> bool: return not id.is_empty())


## 부착물 하나를 단다(part = ""이면 뗀다). 그 자리에 있던 것을 돌려준다.
func put(gun: String, slot: String, part: String) -> String:
	var before := get_part(gun, slot)
	if not fitted.has(gun):
		fitted[gun] = {}
	if part.is_empty():
		fitted[gun].erase(slot)
	else:
		fitted[gun][slot] = part
	if fitted[gun].is_empty():
		fitted.erase(gun)
	_stats.erase(gun)
	return before


## 이 총에 단 것을 모두 떼어 돌려준다.
func strip(gun: String) -> Array:
	var out := parts_of(gun)
	fitted.erase(gun)
	_stats.erase(gun)
	return out


## 부착물을 반영한 총 수치. 단 것이 없으면 원래 수치 그대로.
func stats(gun: String) -> Dictionary:
	var base := ItemDB.get_gun(gun)
	if base.is_empty() or not fitted.has(gun):
		return base
	if not _stats.has(gun):
		_stats[gun] = _build(gun, base)
	return _stats[gun]


func _build(gun: String, base: Dictionary) -> Dictionary:
	var g := base.duplicate(true)
	var aim: Dictionary = g.get("aim", {})
	for id: String in parts_of(gun):
		var p := ItemDB.get_part(id)
		g.merge(base["parts"][id], true)
		g["noise"] = float(g["noise"]) * float(p.get("noise", 1.0))
		g["reload"] = float(g["reload"]) * float(p.get("reload", 1.0))
		if g.has("falloff"):
			var reach := float(p.get("reach", 1.0))
			g["falloff"] = [float(g["falloff"][0]) * reach, float(g["falloff"][1]) * reach, g["falloff"][2]]
		if not aim.is_empty():
			aim["spread"] = float(aim.get("spread", 0.5)) * float(p.get("steady", 1.0))
			aim["time"] = float(aim.get("time", 0.2)) * float(p.get("aim_time", 1.0))
			aim.merge(p.get("aim", {}), true)
	g["aim"] = aim
	return g


## 먼 거리에서 약해지는 정도(1 = 제 위력). falloff = [제 위력이 나는 거리, 가장 약해지는 거리, 그때 비율].
static func reach_ratio(gun: Dictionary, distance: float) -> float:
	if not gun.has("falloff"):
		return 1.0
	var f: Array = gun["falloff"]
	return lerpf(1.0, float(f[2]), clampf(inverse_lerp(float(f[0]), float(f[1]), distance), 0.0, 1.0))


func to_dict() -> Dictionary:
	return fitted.duplicate(true)


## 저장에서 되돌린다. 모르는 총·부착물과 맞지 않는 것은 버린다.
func from_dict(d: Variant) -> void:
	fitted.clear()
	_stats.clear()
	if not d is Dictionary:
		return
	for gun: String in d:
		if not d[gun] is Dictionary:
			continue
		for slot: String in d[gun]:
			var part := str(d[gun][slot])
			if fits(gun, part) and slot_of(part) == slot:
				put(gun, slot, part)
