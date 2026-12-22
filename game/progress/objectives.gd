## 새 게임 첫 목표 안내(data/objectives.json). 플레이어의 자식 노드로, 이루면 다음 목표로 넘어간다.
## active = false면 아무것도 표시하지 않는다(예전 세이브·시험 기본값).
class_name Objectives
extends Node

const DEFAULT_PATH := "res://data/objectives.json"
const KINDS := ["have_item", "crafted", "equipped", "looted", "built", "researched"]

const V33_PLAN_STEP := 4

static var _list: Array = []

var active := false
var step := 0


static func list() -> Array:
	if _list.is_empty():
		_list = DataFiles.load_dict(DEFAULT_PATH).get("objectives", [])
	return _list


## 데이터 점검(빈 배열이면 정상).
static func validate() -> PackedStringArray:
	var out: PackedStringArray = []
	for o: Dictionary in list():
		var kind := str(o.get("kind", ""))
		if not KINDS.has(kind):
			out.append("%s: 모르는 종류 %s" % [o.get("id", "?"), kind])
		if kind in ["have_item", "equipped"] and not ItemDB.has_item(str(o.get("item", ""))):
			out.append("%s: 없는 아이템 %s" % [o.get("id", "?"), o.get("item", "")])
		if kind == "crafted" and CraftingDB.get_recipe(str(o.get("recipe", ""))).is_empty():
			out.append("%s: 없는 제작법 %s" % [o.get("id", "?"), o.get("recipe", "")])
		if kind == "built" and not (StructureDB.menu.has(str(o.get("type", ""))) or StructureDB.machine_menu.has(str(o.get("type", "")))):
			out.append("%s: 없는 건축물 %s" % [o.get("id", "?"), o.get("type", "")])
	return out


func _ready() -> void:
	EventBus.inventory_changed.connect(func(_inv: Variant) -> void: _check_state())
	EventBus.equipped_changed.connect(func(_id: String) -> void: _check_state())
	EventBus.item_crafted.connect(func(r: String) -> void: _on_event("crafted", r))
	EventBus.container_looted.connect(func() -> void: _on_event("looted", ""))
	EventBus.structure_built.connect(func(t: String) -> void: _on_event("built", t))
	EventBus.tech_unlocked.connect(func(t: String) -> void: _on_event("researched", t))


func start_new() -> void:
	active = true
	step = 0
	_check_state()
	EventBus.objective_changed.emit()


func current() -> Dictionary:
	return list()[step] if active and step < list().size() else {}


func is_finished() -> bool:
	return active and step >= list().size()


## HUD 표시 문장. 없으면 "".
func display_text() -> String:
	if not active:
		return ""
	var o := current()
	if o.is_empty():
		return L.t("목표 완료! 이제 자유롭게 살아남으세요")
	var text := L.t("목표 %d/%d: %s") % [step + 1, list().size(), L.t(o["text"])]
	if str(o["kind"]) == "have_item":
		text += " (%d/%d)" % [mini(_count(str(o["item"])), int(o["count"])), int(o["count"])]
	return text + "\n" + InputSetup.fill_keys(L.t(str(o.get("hint", ""))))


func _player() -> Player:
	return get_parent() as Player


func _count(item: String) -> int:
	var p := _player()
	return p.inventory.count_item(item) if p != null and p.inventory != null else 0


## 지금 상태로 이미 이루어진 목표를 확인하고 넘어간다(순서보다 먼저 해 둔 것도 인정).
func _check_state() -> void:
	var guard := 0
	while active and guard < 20:
		guard += 1
		var o := current()
		if o.is_empty():
			return
		if not _already_done(o):
			return
		_advance()


func _already_done(o: Dictionary) -> bool:
	var p := _player()
	if p == null:
		return false
	match str(o["kind"]):
		"have_item":
			return _count(str(o["item"])) >= int(o["count"])
		"equipped":
			return p.equipped_id == str(o["item"])
		"crafted":  # 만든 것(또는 이미 가진 것)이 있으면
			for item: String in CraftingDB.get_recipe(str(o["recipe"])).get("outputs", {}):
				if _count(item) > 0 or p.equipped_id == item:
					return true
		"researched":
			return p.tech.enabled and p.tech.unlocked.size() > TechDB.start_techs().size()
		"built":
			var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem if is_inside_tree() else null
			if bs != null:
				for piece: StructurePiece in bs.pieces.values():
					if is_instance_valid(piece) and piece.type == str(o["type"]):
						return true
	return false


func _on_event(kind: String, value: String) -> void:
	var o := current()
	if o.is_empty() or str(o["kind"]) != kind:
		return
	match kind:
		"crafted":
			if value != str(o["recipe"]):
				return
		"built":
			if value != str(o["type"]):
				return
	_advance()
	_check_state()


func _advance() -> void:
	EventBus.notification.emit(L.t("목표 완료: %s") % L.t(current()["text"]))
	step += 1
	Sfx.play_ui("craft_done")
	EventBus.objective_changed.emit()


func to_dict() -> Dictionary:
	return {"active": active, "step": step, "id": str(current().get("id", ""))}


func from_dict(d: Variant) -> void:
	active = false
	step = 0
	if typeof(d) == TYPE_DICTIONARY:
		active = bool(d.get("active", false))
		step = clampi(int(d.get("step", 0)), 0, list().size())
		if active and d.has("id"):
			# 목표가 늘거나 순서가 바뀌어도 하던 목표를 이어 간다(다 끝냈으면 끝)
			step = list().size()
			for i in list().size():
				if str(list()[i]["id"]) == str(d["id"]):
					step = i
		elif not d.has("id") and step >= V33_PLAN_STEP:
			step = mini(step + 1, list().size())  # v0.32까지의 저장: '건축 설계도 만들기'가 없던 순서
	EventBus.objective_changed.emit()
