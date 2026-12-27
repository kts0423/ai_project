## 작물 정의(data/crops.json) 읽기·확인.
class_name CropDB
extends RefCounted

const PATH := "res://data/crops.json"
const MODELS := "res://assets/models/farm/"

static var _cfg: Dictionary = {}


static func cfg() -> Dictionary:
	if _cfg.is_empty():
		_cfg = DataFiles.load_dict(PATH)
	return _cfg


static func ids() -> Array:
	return (cfg()["crops"] as Dictionary).keys()


static func has(id: String) -> bool:
	return (cfg()["crops"] as Dictionary).has(id)


static func get_crop(id: String) -> Dictionary:
	return cfg()["crops"].get(id, {})


## 이 아이템을 심으면 나는 작물("" = 심을 수 없음).
static func of_seed(item: String) -> String:
	for id: String in ids():
		if str(get_crop(id)["seed"]) == item:
			return id
	return ""


## 이 아이템을 거두는 작물("" = 작물이 아님).
static func of_item(item: String) -> String:
	for id: String in ids():
		if str(get_crop(id)["item"]) == item:
			return id
	return ""


static func crop_name(id: String) -> String:
	return ItemDB.get_display_name(str(get_crop(id).get("item", "")))


static func fertilizer() -> String:
	return str(cfg()["fertilizer"]["item"])


static func rate(place: String) -> float:
	return float(cfg()["rate"][place])


## 자람 정도에 맞는 모양의 순서 0~2.
static func stage(frac: float) -> int:
	var at: Array = cfg()["stages"]
	for i in range(at.size() - 1, -1, -1):
		if frac >= float(at[i]):
			return i
	return 0


static func validate() -> PackedStringArray:
	var errors: PackedStringArray = []
	if cfg().is_empty():
		return PackedStringArray(["파일 없음 " + PATH])
	if not ItemDB.has_item(fertilizer()):
		errors.append("없는 거름 %s" % fertilizer())
	for id: String in ids():
		var c := get_crop(id)
		for k: String in ["seed", "item"]:
			if not ItemDB.has_item(str(c.get(k, ""))):
				errors.append("%s: 없는 아이템 %s" % [id, c.get(k)])
		for k: String in ["yield", "grow_sec"]:
			if float(c.get(k, 0.0)) <= 0.0:
				errors.append("%s: %s는 0보다 커야 함" % [id, k])
		for model: String in (c["models"] as Array) + [c["pile"]]:
			if not ResourceLoader.exists(MODELS + model + ".res"):
				errors.append("%s: 모델 없음 %s" % [id, model])
		if (c["models"] as Array).size() != (cfg()["stages"] as Array).size():
			errors.append("%s: 자람 단계와 모델 수가 다름" % id)
	return errors
