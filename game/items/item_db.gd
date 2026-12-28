## 아이템 정의 데이터베이스. data/items.json에서 읽는다(데이터 기반).
## Inventory는 이 객체의 has_item / get_max_stack만 사용한다(의존성 주입 가능).
extends Node

const DEFAULT_PATH := "res://data/items.json"
## 총 설정 필수 항목. pellets(한 번에 나가는 탄 수), spread_deg(퍼짐), headshot(머리 배율), sound, recoil은 선택.
const GUN_KEYS := ["range", "speed", "cooldown", "magazine", "reload", "ammo", "noise"]  # 여기에 damage(볼트를 쏘는 석궁은 damage 대신 bolts). speed = 탄속(초속 m)
const BOW_KEYS := ["draw", "min_draw", "speed", "cooldown", "stamina", "noise", "arrows"]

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
			"order": _items.size(),
			"name": str(raw.get("name", id)),
			"category": str(raw.get("category", "misc")),
			"max_stack": max_stack,
			"weight": float(raw.get("weight", 0.0)),
			"color": Color.from_string(str(raw.get("color", "#b0b0b0")), Color(0.7, 0.7, 0.7)),
			"use": _dict_or_empty(raw.get("use")),
			"weapon": _dict_or_empty(raw.get("weapon")),
			"tool": _dict_or_empty(raw.get("tool")),
			"gun": _dict_or_empty(raw.get("gun")),
			"throw": _dict_or_empty(raw.get("throw")),
			"bow": _dict_or_empty(raw.get("bow")),
			"arrow": _dict_or_empty(raw.get("arrow")),
			"hurl": _dict_or_empty(raw.get("hurl")),
			"part": _dict_or_empty(raw.get("part")),
			"wear": _dict_or_empty(raw.get("wear")),
			"durability": maxi(0, int(raw.get("durability", 0))),
			"build_tool": str(raw.get("build_tool", "")),
		}
		if _items[id]["durability"] > 0 and max_stack != 1:
			load_errors.append("%s: 내구도가 있는 물건은 max_stack 1이어야 함" % id)
	for id: String in _items:
		var g: Dictionary = _items[id]["gun"]
		if g.is_empty():
			continue
		for k in GUN_KEYS + ["bolts" if g.has("bolts") else "damage"]:
			if not g.has(k):
				load_errors.append("%s: 총 설정에 %s 없음" % [id, k])
		if not _items.has(str(g.get("ammo", ""))):
			load_errors.append("%s: 없는 탄약 %s" % [id, g.get("ammo", "")])
		if int(g.get("magazine", 0)) < 1 or int(g.get("pellets", 1)) < 1:
			load_errors.append("%s: 탄창·산탄 수는 1 이상" % id)
		for a: Variant in g.get("bolts", []):
			if not _items.has(str(a)) or not _items[str(a)]["arrow"].has("damage"):
				load_errors.append("%s: 없는 볼트 %s" % [id, a])
		for part: String in g.get("parts", {}):
			if not _items.has(part) or not GunKit.SLOTS.has(str(_items[part]["part"].get("slot", ""))):
				load_errors.append("%s: 없는 부착물 %s" % [id, part])
	for id: String in _items:
		var b: Dictionary = _items[id]["bow"]
		if b.is_empty():
			continue
		for k in BOW_KEYS:
			if not b.has(k):
				load_errors.append("%s: 활 설정에 %s 없음" % [id, k])
		for a: Variant in b.get("arrows", []):
			if not _items.has(str(a)) or not _items[str(a)]["arrow"].has("damage"):
				load_errors.append("%s: 없는 화살 %s" % [id, a])
	for id: String in _items:
		var w: Dictionary = _items[id]["wear"]
		if w.is_empty():
			continue
		if not WornGear.SLOTS.has(str(w.get("slot", ""))):
			load_errors.append("%s: 없는 입는 칸 %s" % [id, w.get("slot", "")])
		if int(_items[id]["durability"]) <= 0:
			load_errors.append("%s: 입는 물건은 내구도가 있어야 함" % id)
	for e in load_errors:
		push_warning(e)
	return load_errors.is_empty()


static func _dict_or_empty(v: Variant) -> Dictionary:
	return v if typeof(v) == TYPE_DICTIONARY else {}


func has_item(id: String) -> bool:
	return _items.has(id)


func get_item(id: String) -> Dictionary:
	return _items.get(id, {})


## items.json에 적힌 차례(목록을 늘어놓을 때).
func order_of(id: String) -> int:
	return int(_items[id]["order"]) if _items.has(id) else _items.size()


func get_max_stack(id: String) -> int:
	return int(_items[id]["max_stack"]) if _items.has(id) else 0


func get_display_name(id: String) -> String:
	return L.t(str(_items[id]["name"])) if _items.has(id) else id


func get_color(id: String) -> Color:
	return _items[id]["color"] if _items.has(id) else Color(1, 0, 1)


const ICON_DIR := "res://assets/icons/items/"
var _icons: Dictionary = {}  # id -> ImageTexture 또는 null
var _icon_images: Dictionary = {}  # id -> Image 또는 null


## 아이콘 그림(64×64 RGBA, CPU에 있는 Image). 아이콘 PNG는 "Image"로 가져오므로(.import importer=image)
## 칸 그림을 합성할 때 GPU에서 텍스처를 되읽지 않는다(Vulkan에서 되읽기는 프레임을 멈출 수 있음). 없으면 null.
func get_icon_image(id: String) -> Image:
	if not _icon_images.has(id):
		var path := ICON_DIR + id + ".png"
		var img: Image = load(path) as Image if ResourceLoader.exists(path) else null
		if img != null:
			img.convert(Image.FORMAT_RGBA8)
		_icon_images[id] = img
	return _icon_images[id]


## 인벤토리·제작 창 아이콘(tools/gen_item_icons.tscn로 만든 그림). 없으면 null.
func get_icon(id: String) -> Texture2D:
	if not _icons.has(id):
		var img := get_icon_image(id)
		_icons[id] = ImageTexture.create_from_image(img) if img != null else null
	return _icons[id]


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


## 손에 들거나 바로 쓰는 물건인가(빠른 칸에 둘 만한 것). 재료·탄약은 아니다.
func is_handy(id: String) -> bool:
	if not _items.has(id):
		return false
	var it: Dictionary = _items[id]
	return not (it["use"].is_empty() and it["weapon"].is_empty() and it["tool"].is_empty() and it["gun"].is_empty() and it["bow"].is_empty() and it["throw"].is_empty() and str(it["build_tool"]).is_empty())


## 건축 도구 종류: "plan"(설계도), "hammer"(망치). 아니면 "".
func get_build_tool(id: String) -> String:
	return str(_items[id]["build_tool"]) if _items.has(id) else ""


## 그 종류의 건축 도구 아이템 이름(id). 없으면 "".
func find_build_tool(tool: String) -> String:
	for id: String in _items:
		if _items[id]["build_tool"] == tool:
			return id
	return ""


## 활 능력치(draw = 다 당기는 시간, min_draw = 쏠 수 있는 최소 당김, speed, arrows = 쓸 수 있는 화살 …). 활이 아니면 빈 Dictionary.
func get_bow(id: String) -> Dictionary:
	return _items[id]["bow"] if _items.has(id) else {}


## 화살 능력치(damage, pierce = 방어판을 뚫는 피해, break = 부러질 확률). 화살이 아니면 빈 Dictionary.
func get_arrow(id: String) -> Dictionary:
	return _items[id]["arrow"] if _items.has(id) else {}


## 던져서 꽂는 무기(창)의 던졌을 때 수치(damage, pierce, speed, headshot, stamina, cooldown, noise, wear = 한 번에 닳는 양, depth = 박히는 깊이, aim). 아니면 빈 Dictionary.
func get_hurl(id: String) -> Dictionary:
	return _items[id]["hurl"] if _items.has(id) else {}


## 총 부착물의 수치(slot과 바꾸는 값, GunKit 참고). 부착물이 아니면 빈 Dictionary.
func get_part(id: String) -> Dictionary:
	return _items[id]["part"] if _items.has(id) else {}


## 총 능력치(damage, pellets, spread_deg, range, cooldown, magazine, reload, ammo, noise, headshot). 총이 아니면 빈 Dictionary.
func get_gun(id: String) -> Dictionary:
	return _items[id]["gun"] if _items.has(id) else {}


func is_gun(id: String) -> bool:
	return not get_gun(id).is_empty()


## 던지는 물건의 수치(speed, fuse, radius, 피해, push, noise, cooldown, stamina). 아니면 빈 Dictionary.
func get_throwable(id: String) -> Dictionary:
	return _items[id]["throw"] if _items.has(id) else {}


## 입는 물건의 수치(slot, covers, protect, guard, cold, rain, speed, look). 아니면 빈 Dictionary.
func get_wear(id: String) -> Dictionary:
	return _items[id]["wear"] if _items.has(id) else {}


## 최대 내구도(쓸 때마다 1씩 닳고 0이면 부서짐). 내구도가 없는 물건은 0.
func get_max_durability(id: String) -> int:
	return int(_items[id]["durability"]) if _items.has(id) else 0


func has_durability(id: String) -> bool:
	return get_max_durability(id) > 0
