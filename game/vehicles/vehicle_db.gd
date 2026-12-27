## 고쳐서 모는 차의 수치(data/vehicles.json). 상태 없이 읽기만 한다.
class_name VehicleDB
extends RefCounted

const PATH := "res://data/vehicles.json"
const BOAT_PATH := "res://data/boats.json"
const HELI_PATH := "res://data/helis.json"

static var _data: Dictionary = {}
static var _boats: Dictionary = {}
static var _helis: Dictionary = {}


static func cfg() -> Dictionary:
	if _data.is_empty():
		_data = DataFiles.load_dict(PATH)
	return _data


static func kinds() -> Array:
	return (cfg()["vehicles"] as Dictionary).keys()


static func boat_cfg() -> Dictionary:
	if _boats.is_empty():
		_boats = DataFiles.load_dict(BOAT_PATH)
	return _boats


static func boat_kinds() -> Array:
	return (boat_cfg()["boats"] as Dictionary).keys()


static func is_boat(kind: String) -> bool:
	return (boat_cfg()["boats"] as Dictionary).has(kind)


## 이 아이템으로 띄우는 배의 종류("" = 배가 아님).
static func boat_of_item(item: String) -> String:
	for kind: String in boat_kinds():
		if get_def(kind)["kit"] == item:
			return kind
	return ""


static func heli_cfg() -> Dictionary:
	if _helis.is_empty():
		_helis = DataFiles.load_dict(HELI_PATH)
	return _helis


static func heli_kinds() -> Array:
	return (heli_cfg()["helis"] as Dictionary).keys()


static func is_heli(kind: String) -> bool:
	return (heli_cfg()["helis"] as Dictionary).has(kind)


## 이 아이템을 풀면 나오는 헬기의 종류("" = 헬기가 아님).
static func heli_of_item(item: String) -> String:
	for kind: String in heli_kinds():
		if get_def(kind)["kit"] == item:
			return kind
	return ""


static func has(kind: String) -> bool:
	return is_boat(kind) or is_heli(kind) or (cfg()["vehicles"] as Dictionary).has(kind)


static func get_def(kind: String) -> Dictionary:
	if is_heli(kind):
		return heli_cfg()["helis"][kind]
	return boat_cfg()["boats"][kind] if is_boat(kind) else (cfg()["vehicles"] as Dictionary).get(kind, {})


static func display_name(kind: String) -> String:
	return L.t(str(get_def(kind)["name"]))


static func fuel_item() -> String:
	return cfg()["fuel_item"]


static func plate_item() -> String:
	return cfg()["plate_item"]


## 버려진 차에 남아 있는 부품 {아이템: 수}. 같은 차는 언제 봐도 같다.
static func found_parts(kind: String, seed_value: int) -> Dictionary:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([seed_value, "parts"])
	var d := get_def(kind)
	var out := {}
	for item: String in d["parts"]:
		var r: Array = d["found"][item]
		out[item] = rng.randi_range(int(r[0]), int(r[1]))
	return out


static func found_fuel(kind: String, seed_value: int) -> float:
	var r: Array = get_def(kind)["start_fuel"]
	return float(absi(hash([seed_value, "fuel"])) % (int(r[1]) - int(r[0]) + 1) + int(r[0]))


## "타이어 2/4 · 자동차 배터리 0/1": 아직 모자란 부품만.
static func missing_text(kind: String, parts: Dictionary) -> String:
	var need: Dictionary = get_def(kind)["parts"]
	var out: PackedStringArray = []
	for item: String in need:
		if int(parts.get(item, 0)) < int(need[item]):
			out.append("%s %d/%d" % [ItemDB.get_display_name(item), int(parts.get(item, 0)), int(need[item])])
	return " · ".join(out)


static func validate() -> PackedStringArray:
	var errors: PackedStringArray = []
	for item: String in [fuel_item(), plate_item()]:
		if not ItemDB.has_item(item):
			errors.append("차: 없는 아이템 %s" % item)
	for kind: String in kinds():
		var d := get_def(kind)
		if not LootDB.has_container(kind):
			errors.append("차 %s: 버려진 차량 종류가 아님" % kind)
		for item: String in d["parts"]:
			if not ItemDB.has_item(item) or not (d["found"] as Dictionary).has(item):
				errors.append("차 %s: 부품 %s" % [kind, item])
		var parts := VehicleView.load_parts(d["model"])
		for need: String in ["body", "glass", "lamp", "tail", "steer"]:
			if not parts.has(need):
				errors.append("차 %s: 모델 조각 %s 없음" % [kind, need])
		for w: Array in d["wheels"]:
			if not parts.has(w[3]):
				errors.append("차 %s: 바퀴 모양 %s 없음" % [kind, w[3]])
		if (d["wheels"] as Array).size() * 2 != int(d["parts"]["car_tire"]) and not (kind == "car_truck" and int(d["parts"]["car_tire"]) == 6):
			errors.append("차 %s: 바퀴 수와 타이어 수" % kind)
	for kind: String in boat_kinds():
		var d := get_def(kind)
		if bool(d["wreck"]) and not LootDB.has_container(kind):
			errors.append("배 %s: 버려진 차량 종류가 아님" % kind)
		for item: String in (d["parts"] as Dictionary).keys() + [d["kit"], d["fix"][0]]:
			if not ItemDB.has_item(item):
				errors.append("배 %s: 없는 아이템 %s" % [kind, item])
		var parts := VehicleView.load_parts(d["model"])
		for need: String in ["body", "steer"] + ([] if bool(d["row"]) else ["glass", "lamp", "tail", "motor"]):
			if not parts.has(need):
				errors.append("배 %s: 모델 조각 %s 없음" % [kind, need])
	for kind: String in heli_kinds():
		var d := get_def(kind)
		if not LootDB.has_container(kind):
			errors.append("헬기 %s: 버려진 차량 종류가 아님" % kind)
		for item: String in (d["parts"] as Dictionary).keys() + [d["kit"]]:
			if not ItemDB.has_item(item):
				errors.append("헬기 %s: 없는 아이템 %s" % [kind, item])
		var parts := VehicleView.load_parts(d["model"])
		for need: String in ["body", "glass", "lamp", "tail", "steer", "lever", "rotor", "tail_rotor"]:
			if not parts.has(need):
				errors.append("헬기 %s: 모델 조각 %s 없음" % [kind, need])
	return errors
