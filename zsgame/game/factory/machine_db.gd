## 자동화 기계·컨베이어 정의(data/machines.json).
## 건설 비용·내구도는 structures.json(부품 class "machine")에, 동작 값은 여기에 둔다.
extends Node

const DEFAULT_PATH := "res://data/machines.json"
const DEFAULT_LINK_RANGE := 3.5

var machines: Dictionary = {}
var conveyor: Dictionary = {}
var default_link_range := DEFAULT_LINK_RANGE
var load_errors: PackedStringArray = []


func _ready() -> void:
	if machines.is_empty():
		load_from_dict(DataFiles.load_dict(DEFAULT_PATH))


func load_from_dict(d: Dictionary) -> bool:
	machines.clear()
	load_errors = []
	default_link_range = float(d.get("default_link_range", DEFAULT_LINK_RANGE))
	var c: Variant = d.get("conveyor", {})
	conveyor = c if typeof(c) == TYPE_DICTIONARY else {}
	if conveyor.is_empty():
		load_errors.append("conveyor 정의 없음")
	elif not ItemDB.has_item(str(conveyor.get("cost_item", ""))):
		load_errors.append("conveyor: 없는 재료 %s" % conveyor.get("cost_item"))
	for k: String in ["max_length", "speed", "spacing"]:
		if float(conveyor.get(k, 0.0)) <= 0.0:
			load_errors.append("conveyor: %s는 0보다 커야 함" % k)
	var list: Variant = d.get("machines", {})
	if typeof(list) != TYPE_DICTIONARY:
		load_errors.append("machines 객체 없음")
		list = {}
	for id: String in list:
		var m: Variant = list[id]
		if typeof(m) != TYPE_DICTIONARY:
			load_errors.append("%s: 객체가 아님" % id)
			continue
		var errs := _validate(id, m)
		if not errs.is_empty():
			load_errors.append_array(errs)
			continue
		machines[id] = m
	for e in load_errors:
		push_warning(e)
	return load_errors.is_empty()


func _validate(id: String, m: Dictionary) -> PackedStringArray:
	var e: PackedStringArray = []
	var size: Variant = m.get("size", [])
	if typeof(size) != TYPE_ARRAY or size.size() != 3:
		e.append("%s: size [x,y,z] 필요" % id)
	for k: String in ["power_in", "power_out", "cycle", "buffer", "capacity", "range", "damage", "interval"]:
		if m.has(k) and float(m[k]) <= 0.0:
			e.append("%s: %s는 0보다 커야 함" % [id, k])
	for dict_key: String in ["fuel", "produce", "bonus"]:
		var dd: Variant = m.get(dict_key, {})
		if typeof(dd) != TYPE_DICTIONARY:
			e.append("%s: %s 형식 오류" % [id, dict_key])
			continue
		for item: String in dd:
			if not ItemDB.has_item(item) or float(dd[item]) <= 0.0:
				e.append("%s: %s의 잘못된 아이템 %s" % [id, dict_key, item])
	if m.has("battery"):
		for k: String in ["capacity", "rate"]:
			if float(m["battery"].get(k, 0.0)) <= 0.0:
				e.append("%s: battery.%s는 0보다 커야 함" % [id, k])
	if m.has("vein"):
		for kind: String in m["vein"].get("kinds", {}):
			if not ItemDB.has_item(str(m["vein"]["kinds"][kind])):
				e.append("%s: vein의 잘못된 아이템 %s" % [id, m["vein"]["kinds"][kind]])
	if m.has("next"):
		for item: String in m["next"].get("cost", {}):
			if not ItemDB.has_item(item):
				e.append("%s: next의 잘못된 아이템 %s" % [id, item])
	if m.has("produce") and not m.has("cycle"):
		e.append("%s: produce에는 cycle 필요" % id)
	if m.has("ammo") and not ItemDB.has_item(str(m["ammo"])):
		e.append("%s: 없는 탄약 %s" % [id, m["ammo"]])
	if m.has("station") and CraftingDB.get_station_recipe_ids(str(m["station"]), bool(m.get("hand_recipes", false))).is_empty():
		e.append("%s: %s 제작법이 없음" % [id, m["station"]])
	return e


func has_machine(type: String) -> bool:
	return machines.has(type)


func get_def(type: String) -> Dictionary:
	return machines.get(type, {})


func machine_name(type: String) -> String:
	return L.t(str(get_def(type).get("name", type)))


## 작업대의 단계(1~3). 작업대가 아니면 0.
func bench_level(type: String) -> int:
	return int(get_def(type).get("workbench", 0))


func top_bench() -> int:
	var top := 0
	for id: String in machines:
		top = maxi(top, bench_level(id))
	return top


## 놓인 기계를 그 자리에서 다음 단계로 키울 때 {type, cost}. 없으면 {}.
func next_stage(type: String) -> Dictionary:
	return get_def(type).get("next", {})


func size_of(type: String) -> Vector3:
	var s: Array = get_def(type).get("size", [1, 1, 1])
	return Vector3(float(s[0]), float(s[1]), float(s[2]))


func color_of(type: String) -> Color:
	return Color.from_string(str(get_def(type).get("color", "#777777")), Color.GRAY)


func link_range(type: String) -> float:
	return float(get_def(type).get("link_range", default_link_range))


## 기계가 만들 수 있는 제작법 목록(제련기·자동 제작기).
func recipes_for(type: String) -> PackedStringArray:
	var d := get_def(type)
	if not d.has("station"):
		return PackedStringArray()
	return CraftingDB.get_station_recipe_ids(str(d["station"]), bool(d.get("hand_recipes", false)))


func conveyor_cost(length: float) -> Dictionary:
	var n := maxi(int(conveyor.get("min_cost", 1)), ceili(length * float(conveyor.get("cost_per_m", 0.5))))
	return {str(conveyor.get("cost_item", "scrap_metal")): n}
