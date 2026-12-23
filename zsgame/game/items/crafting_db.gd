## 제작법 데이터베이스(data/recipes.json). 제작 자체는 전부-또는-전무로 처리한다.
## station이 있는 제작법(제련기·자동 제작기 전용)은 손 제작 목록에 나오지 않는다.
extends Node

const DEFAULT_PATH := "res://data/recipes.json"

var _recipes: Dictionary = {}
var _order: PackedStringArray = []
var _all_order: PackedStringArray = []
var load_errors: PackedStringArray = []


func _ready() -> void:
	if _recipes.is_empty():
		load_from_dict(DataFiles.load_dict(DEFAULT_PATH))


func load_from_dict(data: Dictionary) -> bool:
	_recipes.clear()
	_order = []
	_all_order = []
	load_errors = []
	var list: Variant = data.get("recipes")
	if typeof(list) != TYPE_ARRAY:
		load_errors.append("recipes 배열 없음")
		return false
	for r: Variant in list:
		if typeof(r) != TYPE_DICTIONARY:
			continue
		var id := str(r.get("id", ""))
		var inputs := _int_map(r.get("inputs"))
		var outputs := _int_map(r.get("outputs"))
		var bad := id.is_empty() or _recipes.has(id) or inputs.is_empty() or outputs.is_empty()
		for item: String in inputs.keys() + outputs.keys():
			if not ItemDB.has_item(item):
				load_errors.append("제작법 %s: 없는 아이템 %s" % [id, item])
				bad = true
		if bad:
			load_errors.append("잘못된 제작법: %s" % id)
			continue
		var station := str(r.get("station", ""))
		var time := float(r.get("time", 0.0))
		if time < 0.0:
			load_errors.append("제작법 %s: 시간이 음수" % id)
			continue
		_recipes[id] = {"id": id, "inputs": inputs, "outputs": outputs, "station": station, "time": time}
		if r.has("name"):
			_recipes[id]["name"] = str(r["name"])
		_all_order.append(id)
		if station.is_empty():
			_order.append(id)
	for e in load_errors:
		push_warning(e)
	return load_errors.is_empty()


static func _int_map(v: Variant) -> Dictionary:
	var out := {}
	if typeof(v) == TYPE_DICTIONARY:
		for k: Variant in v:
			var n := int(v[k])
			if n > 0:
				out[str(k)] = n
	return out


## 손으로 만들 수 있는 제작법(작업대 불필요).
func get_recipe_ids() -> PackedStringArray:
	return _order


## 기계(station)가 만들 수 있는 제작법. include_hand면 손 제작법도 포함(자동 제작기).
func get_station_recipe_ids(station: String, include_hand := false) -> PackedStringArray:
	# 기계 전용 제작법을 먼저, 손 제작법을 뒤에
	var out: PackedStringArray = []
	for id in _all_order:
		if _recipes[id]["station"] == station:
			out.append(id)
	if include_hand:
		out.append_array(_order)
	return out


func is_hand_recipe(id: String) -> bool:
	return _recipes.has(id) and str(_recipes[id]["station"]).is_empty()


## 기계에서 한 번 만드는 데 걸리는 시간(초). 정하지 않았으면 default_sec.
func recipe_time(id: String, default_sec := 5.0) -> float:
	var t := float(get_recipe(id).get("time", 0.0))
	return t if t > 0.0 else default_sec


func get_recipe(id: String) -> Dictionary:
	return _recipes.get(id, {})


func get_display_name(id: String) -> String:
	var r := get_recipe(id)
	if r.is_empty():
		return id
	if r.has("name"):  # 같은 것을 만드는 제작법이 여럿일 때 구분하는 이름
		return L.t(str(r["name"]))
	var names: PackedStringArray = []
	for item: String in r["outputs"]:
		var n: int = r["outputs"][item]
		names.append(ItemDB.get_display_name(item) + ("" if n == 1 else " x%d" % n))
	return ", ".join(names)


func describe_inputs(id: String) -> String:
	var r := get_recipe(id)
	var parts: PackedStringArray = []
	for item: String in r.get("inputs", {}):
		parts.append("%s %d" % [ItemDB.get_display_name(item), r["inputs"][item]])
	return " + ".join(parts)


func has_inputs(inv: Inventory, id: String) -> bool:
	var r := get_recipe(id)
	if r.is_empty():
		return false
	for item: String in r["inputs"]:
		if inv.count_item(item) < int(r["inputs"][item]):
			return false
	return true


## 재료를 빼고 결과물을 넣는다. 재료 부족이나 결과물 넣을 칸 부족이면 아무것도 바꾸지 않고 false.
func craft(inv: Inventory, id: String) -> bool:
	if not has_inputs(inv, id):
		return false
	var r := get_recipe(id)
	var backup := inv.to_dict()
	for item: String in r["inputs"]:
		inv.remove_item(item, int(r["inputs"][item]))
	for item: String in r["outputs"]:
		if inv.add_item(item, int(r["outputs"][item])) > 0:
			inv.from_dict(backup)
			return false
	return true
