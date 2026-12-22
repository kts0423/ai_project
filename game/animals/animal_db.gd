## 동물 데이터(data/animals.json) 읽기·확인.
class_name AnimalDB
extends RefCounted

const PATH := "res://data/animals.json"
const REQUIRED := ["name", "models", "health", "body", "hit", "head_radius", "walk_speed", "run_speed", "walk_ref", "run_ref", "turn", "eye", "mood", "sight", "wander", "yield", "cuts", "sounds", "spawn"]
const MOODS := ["timid", "steady", "hunter", "warner"]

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


static func spawn_cfg() -> Dictionary:
	return cfg()["spawn"]


## 이 도구로 시체에서 얻는 비율(칼 = 1).
static func butcher_share(tool: String) -> float:
	var b: Dictionary = cfg()["butcher"]
	return float((b["tools"] as Dictionary).get(tool, b["other"]))


## 말이 먹는 것인가: {fed, health, stamina}. 아니면 {}.
static func feed(item: String) -> Dictionary:
	return (get_type("horse").get("feed", {}) as Dictionary).get(item, {})


static func preload_models() -> void:
	for id: String in types():
		for m: String in get_type(id)["models"]:
			Beasts.preload_model(m)
			Beasts.preload_model(m + str(get_type(id).get("saddled_suffix", "")))


## 데이터 오류 목록(시험·자체 점검용).
static func validate() -> PackedStringArray:
	var errors: PackedStringArray = []
	if types().is_empty():
		return PackedStringArray(["파일 없음 " + PATH])
	for id: String in types():
		var t := get_type(id)
		for k: String in REQUIRED:
			if not t.has(k):
				errors.append("%s: %s 없음" % [id, k])
		if not MOODS.has(t.get("mood", "")):
			errors.append("%s: 모르는 성격 %s" % [id, t.get("mood")])
		for m: String in t.get("models", []):
			for name: String in [m, m + str(t.get("saddled_suffix", ""))]:
				if not Beasts.exists(name):
					errors.append("%s: 모델 없음 %s" % [id, name])
		for item: String in (t.get("yield", {}) as Dictionary).keys() + (t.get("feed", {}) as Dictionary).keys():
			if not ItemDB.has_item(item):
				errors.append("%s: 없는 아이템 %s" % [id, item])
		var sounds: Array = (t.get("sounds", {}) as Dictionary).values()
		for k: String in ["attack", "call"]:
			if t.has(k):
				sounds.append(t[k]["sound"])
		for s: String in sounds:
			if s != "" and not Sfx.has_sound(s):
				errors.append("%s: 소리 없음 %s" % [id, s])
	return errors
