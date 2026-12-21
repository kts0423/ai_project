## 생존자 데이터(data/survivors.json) 읽기·확인. 처음 쓸 때 한 번 읽는다(메인 스레드).
class_name SurvivorDB
extends RefCounted

const PATH := "res://data/survivors.json"
const MODEL_DIR := "res://assets/models/"

static var _cfg: Dictionary = {}


static func cfg() -> Dictionary:
	if _cfg.is_empty():
		_cfg = DataFiles.load_dict(PATH)
	return _cfg


static func characters() -> Array:
	var keys: Array = (cfg().get("characters", {}) as Dictionary).keys()
	keys.sort()
	return keys


static func roles() -> Array:
	var keys: Array = (cfg().get("roles", {}) as Dictionary).keys()
	keys.sort()
	return keys


static func character(id: String) -> Dictionary:
	return cfg().get("characters", {}).get(id, {})


static func role(id: String) -> Dictionary:
	return cfg().get("roles", {}).get(id, {})


static func value(key: String, fallback: Variant) -> Variant:
	return cfg().get(key, fallback)


## 씨앗으로 역할·모델을 고른다(같은 마을은 언제나 같은 사람).
static func pick(seed_value: int) -> Dictionary:
	var cs := characters()
	var rs := roles()
	if cs.is_empty() or rs.is_empty():
		return {}
	var h := absi(seed_value)
	return {"character": cs[h % cs.size()], "role": rs[(h / 7) % rs.size()]}


## 데이터 오류 목록(시험·자체 점검용).
static func validate() -> PackedStringArray:
	var errors: PackedStringArray = []
	var c := cfg()
	if c.is_empty():
		return PackedStringArray(["파일 없음 " + PATH])
	for id: String in characters():
		var ch := character(id)
		if not ResourceLoader.exists(MODEL_DIR + str(ch.get("scene", ""))):
			errors.append("모델 없음: %s" % id)
		if str(ch.get("name", "")) == "":
			errors.append("이름 없음: %s" % id)
	for id: String in roles():
		var r := role(id)
		if (r.get("greeting", []) as Array).is_empty():
			errors.append("인사말 없음: %s" % id)
		var offers: Array = r.get("offers", [])
		if offers.is_empty():
			errors.append("교환 없음: %s" % id)
		for i in offers.size():
			var o: Dictionary = offers[i]
			for side in ["give", "get"]:
				var items: Dictionary = o.get(side, {})
				if items.is_empty():
					errors.append("%s %d: %s 없음" % [id, i, side])
				for item: String in items:
					if not ItemDB.has_item(item) or int(items[item]) <= 0:
						errors.append("%s %d: 모르는 아이템·수량 %s" % [id, i, item])
			if int(o.get("stock", 0)) <= 0:
				errors.append("%s %d: stock 0" % [id, i])
	return errors
