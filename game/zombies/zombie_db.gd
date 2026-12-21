## 좀비 종류 데이터(data/zombies.json).
class_name ZombieDB
extends RefCounted

const PATH := "res://data/zombies.json"
const REQUIRED := ["health", "wander_speed", "chase_speed", "damage", "attack_range", "attack_cooldown", "sight_range", "fov_deg", "hearing_multiplier", "bleed_chance"]

const SPECIAL_KINDS := ["scream", "explode", "spit", "armor", "boss"]
## special 안의 기술 묶음과 꼭 있어야 하는 값(ZombieSkills)
const SKILL_KEYS := {
	"ranged": ["kind", "range", "cooldown", "speed", "damage", "radius"],
	"slam": ["radius", "structure_damage"],
	"armor": ["health", "block", "front_deg"],
	"enrage": ["at", "speed"],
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
			for skill: String in SKILL_KEYS:
				for k: String in SKILL_KEYS[skill]:
					if sp.has(skill) and not (sp[skill] as Dictionary).has(k):
						errors.append("%s: %s에 %s 없음" % [id, skill, k])
		for l: Variant in t.get("loot", []):
			if not ItemDB.has_item(str(l.get("item", ""))):
				errors.append("%s: 없는 전리품 %s" % [id, l.get("item")])
	return errors


## spawn_weight 비율로 종류를 고른다.
static func pick_weighted(rng: RandomNumberGenerator) -> String:
	var total := 0.0
	for id: String in types():
		total += float(types()[id].get("spawn_weight", 0))
	var r := rng.randf() * total
	for id: String in types():
		r -= float(types()[id].get("spawn_weight", 0))
		if r <= 0.0:
			return id
	return types().keys()[0]
