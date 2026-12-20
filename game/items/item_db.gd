## 아이템 정의 데이터베이스. data/items.json에서 읽는다(데이터 기반).
## Inventory는 이 객체의 has_item / get_max_stack만 사용한다(의존성 주입 가능).
extends Node

const DEFAULT_PATH := "res://data/items.json"
## 총 설정 필수 항목. pellets(한 번에 나가는 탄 수), spread_deg(퍼짐), headshot(머리 배율), sound, recoil은 선택.
const GUN_KEYS := ["damage", "range", "cooldown", "magazine", "reload", "ammo", "noise"]

var _items: Dictionary = {}
var load_errors: PackedStringArray = []


func _ready() -> void:
	if _items.is_empty():
		load_from_file(DEFAULT_PATH)


## 성공하면 true. 실패 사유는 load_errors에 남는다.
func load_from_file(path: String) -> bool:
	var text := FileAccess.get_file_as_string(path)
	if text.is_empty():
		load_errors = ["파일을 읽을 수 없음: %s (%s)" % [path, error_string(FileAccess.get_open_error())]]
		push_error(load_errors[0])
		return false
	return load_from_json_text(text)


func load_from_json_text(text: String) -> bool:
	_items.clear()
	load_errors = []
	var data: Variant = JSON.parse_string(text)
	if typeof(data) != TYPE_DICTIONARY or not data.has("items") or typeof(data["items"]) != TYPE_ARRAY:
		load_errors.append("items.json 형식 오류: 최상위에 items 배열이 필요")
		push_error(load_errors[-1])
		return false
	for raw: Variant in data["items"]:
		if typeof(raw) != TYPE_DICTIONARY:
			load_errors.append("아이템 항목이 객체가 아님")
			continue
		var id := str(raw.get("id", ""))
		if id.is_empty():
			load_errors.append("id 없는 아이템")
			continue
		if _items.has(id):
			load_errors.append("중복 id: %s" % id)
			continue
		var max_stack := int(raw.get("max_stack", 1))
		if max_stack < 1:
			load_errors.append("max_stack < 1: %s" % id)
			continue
		_items[id] = {
			"id": id,
			"name": str(raw.get("name", id)),
			"category": str(raw.get("category", "misc")),
			"max_stack": max_stack,
			"weight": float(raw.get("weight", 0.0)),
			"color": Color.from_string(str(raw.get("color", "#b0b0b0")), Color(0.7, 0.7, 0.7)),
			"use": _dict_or_empty(raw.get("use")),
			"weapon": _dict_or_empty(raw.get("weapon")),
			"tool": _dict_or_empty(raw.get("tool")),
			"gun": _dict_or_empty(raw.get("gun")),
		}
	for id: String in _items:
		var g: Dictionary = _items[id]["gun"]
		if g.is_empty():
			continue
		for k in GUN_KEYS:
			if not g.has(k):
				load_errors.append("%s: 총 설정에 %s 없음" % [id, k])
		if not _items.has(str(g.get("ammo", ""))):
			load_errors.append("%s: 없는 탄약 %s" % [id, g.get("ammo", "")])
		if int(g.get("magazine", 0)) < 1 or int(g.get("pellets", 1)) < 1:
			load_errors.append("%s: 탄창·산탄 수는 1 이상" % id)
	for e in load_errors:
		push_warning(e)
	return load_errors.is_empty()


static func _dict_or_empty(v: Variant) -> Dictionary:
	return v if typeof(v) == TYPE_DICTIONARY else {}


func has_item(id: String) -> bool:
	return _items.has(id)


func get_item(id: String) -> Dictionary:
	return _items.get(id, {})


func get_max_stack(id: String) -> int:
	return int(_items[id]["max_stack"]) if _items.has(id) else 0


func get_display_name(id: String) -> String:
	return L.t(str(_items[id]["name"])) if _items.has(id) else id


func get_color(id: String) -> Color:
	return _items[id]["color"] if _items.has(id) else Color(1, 0, 1)


func get_all_ids() -> PackedStringArray:
	return PackedStringArray(_items.keys())


## 먹기·마시기·치료 효과. 없으면 빈 Dictionary.
func get_use_effects(id: String) -> Dictionary:
	return _items[id]["use"] if _items.has(id) else {}


## 무기 능력치(damage, range, cooldown, stamina, noise). 무기가 아니면 빈 Dictionary.
func get_weapon(id: String) -> Dictionary:
	return _items[id]["weapon"] if _items.has(id) else {}


func get_tool(id: String) -> Dictionary:
	return _items[id]["tool"] if _items.has(id) else {}


## 총 능력치(damage, pellets, spread_deg, range, cooldown, magazine, reload, ammo, noise, headshot). 총이 아니면 빈 Dictionary.
func get_gun(id: String) -> Dictionary:
	return _items[id]["gun"] if _items.has(id) else {}


func is_gun(id: String) -> bool:
	return not get_gun(id).is_empty()
