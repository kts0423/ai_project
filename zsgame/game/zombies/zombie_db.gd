## 좀비 종류 데이터(data/zombies.json).
class_name ZombieDB
extends RefCounted

const PATH := "res://data/zombies.json"
const REQUIRED := ["health", "wander_speed", "chase_speed", "damage", "attack_range", "attack_cooldown", "sight_range", "fov_deg", "hearing_multiplier", "bleed_chance"]

const SPECIAL_KINDS := ["scream", "explode", "spit", "armor", "boss", "night", "regen", "gas"]
## special 안의 기술 묶음과 꼭 있어야 하는 값(ZombieSkills)
const SKILL_KEYS := {
	"ranged": ["kind", "range", "cooldown", "speed", "damage", "radius"],
	"slam": ["radius", "structure_damage"],
	"armor": ["health", "block", "front_deg"],
	"enrage": ["at", "speed"],
	"regen": ["delay", "per_sec"],
	"lunge": ["range", "speed", "time", "cooldown"],
	"light": ["speed", "damage", "burn_per_sec"],
	"climb": ["speed", "wire_damage", "stun", "wire_wear", "tries"],
}

static var _types: Dictionary = {}


static func types() -> Dictionary:
	if _types.is_empty():
		var d := DataFiles.load_dict(PATH)
		var t: Variant = d.get("types", {})
		_types = t if typeof(t) == TYPE_DICTIONARY else {}
	return _types


static func get_type(id: String) -> Dictionary:
	return types().get(id, {})


## 화면에 보일 이름.
static func display_name(id: String) -> String:
	return L.t(str(get_type(id).get("name", id)))


static func validate() -> PackedStringArray:
	var errors: PackedStringArray = []
	for id: String in types():
		var t: Dictionary = types()[id]
		for k: String in REQUIRED:
			if not t.has(k):
				errors.append("%s: %s 없음" % [id, k])
		if t.has("special"):
			var sp: Variant = t["special"]
			if typeof(sp) != TYPE_DICTIONARY or not str(sp.get("kind", "")) in SPECIAL_KINDS:
				errors.append("%s: 알 수 없는 특수 능력" % id)
				continue
			for k: String in ["radius", "seconds", "strength"] if sp["kind"] == "gas" else []:
				if not sp.has(k):
					errors.append("%s: 독가스 %s 없음" % [id, k])
			for skill: String in SKILL_KEYS:
				for k: String in SKILL_KEYS[skill]:
					if sp.has(skill) and not (sp[skill] as Dictionary).has(k):
						errors.append("%s: %s에 %s 없음" % [id, skill, k])
		for l: Variant in t.get("loot", []):
			if not ItemDB.has_item(str(l.get("item", ""))):
				errors.append("%s: 없는 전리품 %s" % [id, l.get("item")])
	return errors


## 밤에만 나오는 종류인가(밝으면 약해지고 햇빛에 탄다).
static func is_nocturnal(id: String) -> bool:
	return str((get_type(id).get("special", {}) as Dictionary).get("kind", "")) == "night"


## 나올 비중. 밤에는 night_weight가 있으면 그것을 쓴다.
static func weight(id: String, night: bool) -> float:
	var t := get_type(id)
	return float(t["night_weight"] if night and t.has("night_weight") else t.get("spawn_weight", 0))


## 비중대로 종류를 고른다. late = 아직 나오지 않을 종류(ZombieSpawner.late_types).
static func pick_weighted(rng: RandomNumberGenerator, night := false, late: Array = []) -> String:
	var total := 0.0
	var ids := types().keys().filter(func(id: String) -> bool: return not late.has(id))
	for id: String in ids:
		total += weight(id, night)
	var r := rng.randf() * total
	for id: String in ids:
		r -= weight(id, night)
		if r <= 0.0:
			return id
	return ids[0]
