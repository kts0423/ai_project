## 무장 과학자 데이터(data/scientists.json) 읽기·확인.
class_name ScientistDB
extends RefCounted

const PATH := "res://data/scientists.json"
const MODEL_DIR := "res://assets/models/"
const REQUIRED := ["name", "health", "walk_speed", "run_speed", "sight_range", "fov_deg", "hearing", "armor", "keep", "outfit", "gun", "loot"]
const GUN_REQUIRED := ["model", "sound", "damage", "burst", "interval", "rest", "spread_deg", "range", "far", "magazine", "reload", "noise"]

static var _cfg: Dictionary = {}


static func cfg() -> Dictionary:
	if _cfg.is_empty():
		_cfg = DataFiles.load_dict(PATH)
	return _cfg


static func types() -> Dictionary:
	return cfg().get("types", {})


static func get_type(id: String) -> Dictionary:
	return types().get(id, {})


static func display_name(id: String) -> String:
	return L.t(str(get_type(id).get("name", id)))


static func senses(key: String) -> Variant:
	return cfg()["senses"][key]


static func squad(key: String) -> float:
	return float(cfg()["squad"][key])


static func aim(key: String) -> float:
	return float(cfg()["aim"][key])


static func outfit_path(id: String) -> String:
	return MODEL_DIR + "quaternius_survivors/outfits/%s.png" % str(get_type(id).get("outfit", ""))


## 데이터 오류 목록(시험·자체 점검용).
static func validate() -> PackedStringArray:
	var errors: PackedStringArray = []
	if types().is_empty():
		return PackedStringArray(["파일 없음 " + PATH])
	if not ResourceLoader.exists(MODEL_DIR + str(cfg()["model"]["scene"])):
		errors.append("모델 없음")
	for id: String in types():
		var t := get_type(id)
		for k: String in REQUIRED:
			if not t.has(k):
				errors.append("%s: %s 없음" % [id, k])
		for k: String in GUN_REQUIRED:
			if not (t.get("gun", {}) as Dictionary).has(k):
				errors.append("%s: gun %s 없음" % [id, k])
		if not Sfx.has_sound(str(t.get("gun", {}).get("sound", ""))):
			errors.append("%s: 총소리 없음" % id)
		if not ResourceLoader.exists(outfit_path(id)):
			errors.append("%s: 옷 텍스처 없음" % id)
		for l: Dictionary in t.get("loot", []):
			if not ItemDB.has_item(str(l.get("item", ""))):
				errors.append("%s: 없는 전리품 %s" % [id, l.get("item")])
	return errors


## 자리 설정(facilities.json·metro.json "guards")의 오류.
static func validate_posts(tag: String, guards: Array) -> PackedStringArray:
	var errors: PackedStringArray = []
	for g: Dictionary in guards:
		if get_type(str(g.get("type", ""))).is_empty():
			errors.append("%s: 모르는 과학자 %s" % [tag, g.get("type")])
		if not g.get("at") is Array or not (g["at"] as Array).size() in [2, 3]:
			errors.append("%s: at은 [x, z(, 높이)]" % tag)
	return errors
