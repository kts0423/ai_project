## 제작법 데이터베이스(data/recipes.json). 제작 자체는 전부-또는-전무로 처리한다.
extends Node

const DEFAULT_PATH := "res://data/recipes.json"

var _recipes: Dictionary = {}
var _order: PackedStringArray = []
var load_errors: PackedStringArray = []


func _ready() -> void:
	if _recipes.is_empty():
		load_from_dict(DataFiles.load_dict(DEFAULT_PATH))


func load_from_dict(data: Dictionary) -> bool:
	_recipes.clear()
	_order = []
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
		_recipes[id] = {"id": id, "inputs": inputs, "outputs": outputs}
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


func get_recipe_ids() -> PackedStringArray:
	return _order


func get_recipe(id: String) -> Dictionary:
	return _recipes.get(id, {})


func get_display_name(id: String) -> String:
	var r := get_recipe(id)
	if r.is_empty():
		return id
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
