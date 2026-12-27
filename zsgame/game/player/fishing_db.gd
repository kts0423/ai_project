## 낚시 수치(data/fishing.json). 상태 없이 읽기만 한다.
class_name FishingDB
extends RefCounted

const PATH := "res://data/fishing.json"

static var _data: Dictionary = {}


static func cfg() -> Dictionary:
	if _data.is_empty():
		_data = DataFiles.load_dict(PATH)
	return _data


static func is_rod(item: String) -> bool:
	return not item.is_empty() and item == cfg()["rod"]


## 이 자리의 물: "river" 강, "coast" 얕은 바다, "deep" 깊은 바다. 낚을 수 없으면 "".
static func water_at(g: TerrainGen, p: Vector3) -> String:
	if g == null or g.island == null or not g.atlas.basement_at(p).is_empty():
		return ""
	var d := g.water_depth(p.x, p.z)
	if d < float(cfg()["cast"]["depth"]):
		return ""
	if g.island.river_surface(p.x, p.z) > g.island.sea + 0.02:
		return "river"
	return "deep" if d >= float(cfg()["deep_from"]) else "coast"


## 이 물에서 이 미끼로 하나 뽑는다: catch 목록의 한 항목.
static func pick(water: String, bait: String, rng: RandomNumberGenerator) -> Dictionary:
	var list: Array = cfg()["catch"][water]
	var sum := 0.0
	for e: Dictionary in list:
		sum += weight_of(e, bait)
	var r := rng.randf() * sum
	for e: Dictionary in list:
		r -= weight_of(e, bait)
		if r <= 0.0:
			return e
	return list.back()


static func weight_of(e: Dictionary, bait: String) -> float:
	return float(e["weight"]) * float((e.get("bait", {}) as Dictionary).get(bait, 1.0))


## 지금 입질이 잦은 정도(1 = 보통): 새벽·해 질 녘, 비 오는 날.
static func activity(hour: float, wet: bool) -> float:
	var f: Dictionary = cfg()["faster"]
	var k := 1.0
	for span: Array in [f["dawn_hours"], f["dusk_hours"]]:
		if hour >= float(span[0]) and hour <= float(span[1]):
			k *= float(f["twilight"])
	return k * (float(f["rain"]) if wet else 1.0)


static func validate() -> PackedStringArray:
	var errors: PackedStringArray = []
	if not ItemDB.has_durability(cfg()["rod"]):
		errors.append("낚시: 낚싯대 아이템")
	for b: String in cfg()["bait_order"]:
		if not (cfg()["baits"] as Dictionary).has(b) or not (b.is_empty() or ItemDB.has_item(b)):
			errors.append("낚시: 미끼 %s" % b)
	for water: String in ["river", "coast", "deep"]:
		for e: Dictionary in cfg()["catch"][water]:
			if not ItemDB.has_item(e["item"]) or int(e["n"]) < 1 or float(e["weight"]) <= 0.0:
				errors.append("낚시 %s: %s" % [water, e["item"]])
	return errors
