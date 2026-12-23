## 재활용기가 물건에서 되찾는 재료(data/recycle.json). 장비의 재료는 제작법에서 읽고, 재료가 다시 장비면 끝까지 푼다(저격총 → 소총 → 철판).
class_name RecycleDB
extends RefCounted

const PATH := "res://data/recycle.json"

static var _cfg: Dictionary = {}
static var _parts: Dictionary = {}


static func cfg() -> Dictionary:
	if _cfg.is_empty():
		_cfg = DataFiles.load_dict(PATH)
	return _cfg


static func rate(place: String) -> float:
	return float(cfg().get("rates", {}).get(place, 0.0))


## 물건 하나에 든 재료 전체 {재료: 수}. 뜯을 수 없으면 {}.
static func parts(item: String) -> Dictionary:
	if not _parts.has(item):
		_parts[item] = {} if (cfg().get("skip", []) as Array).has(item) or (cfg().get("materials", []) as Array).has(item) else _find(item)
	return _parts[item]


static func _find(item: String) -> Dictionary:
	var own: Dictionary = cfg().get("items", {}).get(item, {})
	if not own.is_empty():
		return own
	for id: String in CraftingDB.get_recipe_ids():
		var r := CraftingDB.get_recipe(id)
		if r["outputs"].size() != 1 or int(r["outputs"].get(item, 0)) != 1 or not str(r.get("station", "")).is_empty():
			continue
		var out := {}
		for m: String in r["inputs"]:
			var n := int(r["inputs"][m])
			if (cfg()["materials"] as Array).has(m):
				out[m] = int(out.get(m, 0)) + n
			else:
				var deep := _find(m)
				for k: String in deep:
					out[k] = int(out.get(k, 0)) + int(deep[k]) * n
		return out
	return {}


## 재활용기에서 나오는 것 {재료: 수}(1보다 적은 것은 버려짐).
static func yields(item: String, place: String) -> Dictionary:
	var out := {}
	var all := parts(item)
	for m: String in all:
		var n := floori(int(all[m]) * rate(place) + 0.0001)
		if n > 0:
			out[m] = n
	return out


static func validate() -> PackedStringArray:
	var out: PackedStringArray = []
	if cfg().is_empty():
		out.append("파일 없음 " + PATH)
	for list: Array in [cfg().get("materials", []), cfg().get("skip", []), cfg().get("items", {}).keys()]:
		for id: String in list:
			if not ItemDB.has_item(id):
				out.append("recycle: 모르는 아이템 " + id)
	for id: String in cfg().get("items", {}):
		for m: String in cfg()["items"][id]:
			if not (cfg()["materials"] as Array).has(m):
				out.append("recycle: %s의 재료 %s" % [id, m])
	return out
