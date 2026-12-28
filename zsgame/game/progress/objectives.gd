## 기지를 키워 가는 목표 안내(data/objectives.json). 첫날의 생존부터 강철 요새까지 장(chapter)으로 나뉜다. 플레이어의 자식 노드로, 이루면 다음 목표로 넘어간다.
## or_built = 이것이 이미 지어져 있어도 이룬 것으로 친다.
## side = 해도 되고 안 해도 되는 목표. 보일 때 아직 이루지 못한 다음 목표(way_on)를 먼저 이루면 그냥 지나간다.
## active = false면 아무것도 표시하지 않는다(예전 세이브·시험 기본값).
class_name Objectives
extends Node

const DEFAULT_PATH := "res://data/objectives.json"
const KINDS := ["have_item", "crafted", "equipped", "looted", "built", "researched", "tier", "comfort", "places", "settlers", "have_any", "car", "heli", "sea_places", "cave_ore"]

const V33_PLAN_STEP := 4
const V59_COUNT := 10  # v0.59까지의 저장은 첫날 목표 10개가 전부였다

static var _list: Array = []

var active := false
var step := 0
var way_on := ""  # 곁가지 목표를 지나가게 해 주는 목표 id
var shown_count := 0  ## 남의 방에서: 방장이 센, 지금 목표의 물건을 모은 수


static func index_of(id: String) -> int:
	for i in list().size():
		if str(list()[i]["id"]) == id:
			return i
	return -1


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
		if kind in ["have_item", "equipped", "cave_ore"] and not ItemDB.has_item(str(o.get("item", ""))):
			out.append("%s: 없는 아이템 %s" % [o.get("id", "?"), o.get("item", "")])
		for item: String in o.get("items", []):
			if not ItemDB.has_item(item):
				out.append("%s: 없는 아이템 %s" % [o.get("id", "?"), item])
		if kind == "crafted" and CraftingDB.get_recipe(str(o.get("recipe", ""))).is_empty():
			out.append("%s: 없는 제작법 %s" % [o.get("id", "?"), o.get("recipe", "")])
		for t: String in [str(o.get("type", "")) if kind == "built" else "", str(o.get("or_built", ""))]:
			if not t.is_empty() and not StructureDB.has_piece(t) and t != StructureDB.CONVEYOR:
				out.append("%s: 없는 건축물 %s" % [o.get("id", "?"), t])
		if kind == "tier" and not StructureDB.tier_order.has(str(o.get("tier", ""))):
			out.append("%s: 없는 등급 %s" % [o.get("id", "?"), o.get("tier", "")])
	return out


func _ready() -> void:
	if _player() != null and not _player().is_local:  # 다른 화면의 사람의 목표는 그 사람의 컴퓨터가 센다
		return
	EventBus.inventory_changed.connect(func(_inv: Variant) -> void: _check_state())
	EventBus.equipped_changed.connect(func(_id: String) -> void: _check_state())
	EventBus.item_crafted.connect(func(r: String) -> void: _on_event("crafted", r))
	EventBus.container_looted.connect(func() -> void: _on_event("looted", ""))
	EventBus.structure_built.connect(func(t: String) -> void: _on_event("built", t))
	EventBus.tech_unlocked.connect(func(t: String) -> void: _on_event("researched", t))
	EventBus.structure_upgraded.connect(_on_upgraded)
	EventBus.place_found.connect(_on_place)
	EventBus.settlers_changed.connect(_on_settlers)
	EventBus.came_home.connect(func(_c: float) -> void: _on_comfort())
	EventBus.structure_built.connect(func(_t: String) -> void: _on_comfort())


func start_new() -> void:
	active = true
	step = 0
	way_on = ""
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
	var c := chapter_at(step)
	var text := "%s %d/%d: %s" % [L.t(c["name"]), step - int(c["from"]) + 1, c["count"], L.t(o["text"])]
	match str(o["kind"]):
		"have_item":
			text += " (%d/%d)" % [mini(_count(str(o["item"])), int(o["count"])), int(o["count"])]
		"comfort":
			text += " (%d/%d)" % [mini(_comfort(), int(o["count"])), int(o["count"])]
		"places":
			text += " (%d/%d)" % [mini(_places_found(), int(o["count"])), int(o["count"])]
		"tier":
			text += " (%d/%d)" % [mini(_tier_count(str(o["tier"])), int(o["count"])), int(o["count"])]
	text += "\n" + InputSetup.fill_keys(L.t(str(o.get("hint", ""))))
	if not way_on.is_empty():
		text += "\n" + L.t("(건너뛰어도 됨. 다음: %s)") % L.t(list()[index_of(way_on)]["text"])
	return text


## 이 목표가 든 장 {name, from(첫 목표 번호), count}.
static func chapter_at(index: int) -> Dictionary:
	var out := {"name": "", "from": 0, "count": 0}
	for i in list().size():
		if list()[i].has("chapter"):
			if i > index:
				break
			out = {"name": str(list()[i]["chapter"]), "from": i, "count": 0}
		out["count"] += 1
	return out


func _buildings() -> BuildingSystem:
	return get_tree().get_first_node_in_group("building_system") as BuildingSystem if is_inside_tree() else null


## 이 등급 이상인 건축 부품 수.
func _tier_count(tier: String) -> int:
	var bs := _buildings()
	var n := 0
	if bs != null:
		var need := StructureDB.tier_order.find(tier)
		for piece: StructurePiece in bs.pieces.values():
			if is_instance_valid(piece) and StructureDB.tiers_for(piece.type).size() > 1 and StructureDB.tier_order.find(piece.tier) >= need:
				n += 1
	return n


## 지어져 있는가. 작업대는 더 높은 단계도 인정하고, 컨베이어는 이어진 것이 있으면 된다.
func _is_built(type: String) -> bool:
	if type == StructureDB.CONVEYOR:
		var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem if is_inside_tree() else null
		return fs != null and not fs.sim.links.is_empty()
	var bs := _buildings()
	if bs != null:
		for piece: StructurePiece in bs.pieces.values():
			if is_instance_valid(piece) and _same_built(piece.type, type):
				return true
	return false


static func _same_built(have: String, want: String) -> bool:
	var level := MachineDB.bench_level(want)
	return have == want or (level > 0 and MachineDB.bench_level(have) >= level)


func _player() -> Player:
	return get_parent() as Player


## 남의 방에 와 있으면 방장이 센 것을 보여 주기만 한다.
func _is_shown_only() -> bool:
	return _player() != null and _player().mirror


## 함께 하는 사람들의 가방을 모두 센다: 목표는 방의 것이다.
func _count(item: String) -> int:
	var p := _player()
	if p == null or p.inventory == null:
		return 0
	if _is_shown_only():
		return shown_count
	var n := 0
	for q in _together(p):
		n += q.inventory.count_item(item)
	return n


static func _together(p: Player) -> Array[Player]:
	var me: Array[Player] = [p]
	return Players.all() if Net.is_host() and p.is_local else me


## 지금 목표의 물건을 모은 수(모으는 목표가 아니면 0).
func gathered() -> int:
	return _count(str(current()["item"])) if str(current().get("kind", "")) in ["have_item", "cave_ore"] else 0


## 방장: 손님이 한 일을 목표에 넣는다.
func count_in(kind: String, value: String) -> void:
	_on_event(kind, value)


func recheck() -> void:
	_check_state()


## 지금 상태로 이미 이루어진 목표를 확인하고 넘어간다(순서보다 먼저 해 둔 것도 인정).
func _check_state() -> void:
	if _is_shown_only():
		return
	var guard := 0
	while active and guard < 60:
		guard += 1
		var o := current()
		if o.is_empty():
			return
		if o.get("side", false) and way_on.is_empty():
			way_on = _next_undone()
			EventBus.objective_changed.emit()
		if _already_done(o):
			_advance()
		elif o.get("side", false) and (way_on.is_empty() or _already_done(list()[index_of(way_on)])):
			_pass_by()
		else:
			return


## 이 뒤에서 아직 이루지 못한 첫 번째 (곁가지가 아닌) 목표.
func _next_undone() -> String:
	for i in range(step + 1, list().size()):
		if not list()[i].get("side", false) and not _already_done(list()[i]):
			return str(list()[i]["id"])
	return ""


## 곁가지 목표를 하지 않고 지나간다.
func _pass_by() -> void:
	step += 1
	way_on = ""
	EventBus.objective_changed.emit()


func _already_done(o: Dictionary) -> bool:
	var p := _player()
	if p == null:
		return false
	if o.has("or_built") and _is_built(str(o["or_built"])):
		return true
	match str(o["kind"]):
		"have_item":
			return _count(str(o["item"])) >= int(o["count"])
		"cave_ore":  # 동굴이 없는 예전 월드에서는 건너뛴다
			var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
			return cm == null or cm.gen == null or cm.gen.atlas.caves().is_empty() or _count(str(o["item"])) >= int(o["count"])
		"equipped":
			return _together(p).any(func(q: Player) -> bool: return q.equipped_id == str(o["item"]))
		"crafted":  # 만든 것(또는 이미 가진 것)이 있으면
			for item: String in CraftingDB.get_recipe(str(o["recipe"])).get("outputs", {}):
				if _count(item) > 0 or p.equipped_id == item:
					return true
		"researched":
			return _together(p).any(func(q: Player) -> bool: return q.tech.enabled and q.tech.unlocked.size() > TechDB.start_techs().size())
		"built":
			return _is_built(str(o["type"]))
		"comfort":
			return _comfort() >= int(o["count"])
		"tier":
			return _tier_count(str(o["tier"])) >= int(o["count"])
		"places":  # 볼거리가 없는 예전 월드에서는 건너뛴다
			var ps := PlaceSystem.find(get_tree())
			var gen := ps.current_gen() if ps != null else null
			return gen == null or gen.atlas.places().is_empty() or _places_found() >= int(o["count"])
		"settlers":
			var home := SettlerSystem.find(get_tree())
			return home == null or home.people.size() >= int(o["count"])
		"have_any":
			return (o["items"] as Array).any(func(item: String) -> bool: return _count(item) > 0)
		"car":
			var cars := VehicleSystem.find(get_tree())
			return cars == null or cars.all().any(func(v: Vehicle) -> bool: return not v is Boat and not v is Heli and v.is_complete() and v.fuel > 0.0)
		"heli":
			var helis := VehicleSystem.find(get_tree())
			return helis == null or helis.all().any(func(v: Vehicle) -> bool: return v is Heli and v.is_complete() and v.fuel > 0.0)
		"sea_places":  # 앞바다 볼거리가 없는 예전 월드에서는 건너뛴다
			var ps := PlaceSystem.find(get_tree())
			var gen := ps.current_gen() if ps != null else null
			return gen == null or not gen.atlas.places().any(PlaceSystem.is_at_sea) or ps.sea_found(gen) >= int(o["count"])
	return false


func _places_found() -> int:
	var ps := PlaceSystem.find(get_tree()) if is_inside_tree() else null
	return ps.found_count() if ps != null else 0


func _on_settlers() -> void:
	if str(current().get("kind", "")) == "settlers" or not way_on.is_empty():
		_check_state()
		EventBus.objective_changed.emit()


func _on_place(_id: String) -> void:
	if str(current().get("kind", "")) in ["places", "sea_places"] or not way_on.is_empty():
		_check_state()
		EventBus.objective_changed.emit()


func _comfort() -> int:
	var p := _player()
	return roundi(p.stats.comfort) if p != null else 0


## 가구를 놓았거나 집에 들어왔을 때 아늑함을 다시 보여 준다.
func _on_comfort() -> void:
	if str(current().get("kind", "")) != "comfort":
		return
	_player().senses.refresh_comfort()
	_check_state()
	EventBus.objective_changed.emit()


## 등급을 올릴 때마다: 다 채웠으면 넘어가고, 아니면 개수를 다시 보여 준다.
func _on_upgraded(_piece: Node) -> void:
	if str(current().get("kind", "")) == "tier" or not way_on.is_empty():
		_check_state()
		EventBus.objective_changed.emit()


func _on_event(kind: String, value: String) -> void:
	var o := current()
	if o.is_empty() or _is_shown_only():
		return
	if o.get("side", false):  # 곁가지를 두고 다음 목표를 먼저 이룬 것인가
		if _event_does(o, kind, value):
			_finish_step()
		elif way_on.is_empty():
			_check_state()
		elif _event_does(list()[index_of(way_on)], kind, value):
			step = index_of(way_on)
			way_on = ""
			_finish_step()
		return
	if _event_does(o, kind, value):
		_finish_step()


func _event_does(o: Dictionary, kind: String, value: String) -> bool:
	if str(o["kind"]) != kind:
		return false
	match kind:
		"crafted":
			if value != str(o["recipe"]):
				return false
		"built":
			if not _same_built(value, str(o["type"])) and value != str(o.get("or_built", "")):
				return false
	return true


func _finish_step() -> void:
	_advance()
	_check_state()


func _advance() -> void:
	_player().tell(L.t("목표 완료: %s") % L.t(current()["text"]))
	var before := chapter_at(step)
	step += 1
	way_on = ""
	if step == int(before["from"]) + int(before["count"]):
		_player().tell(L.t("기지 발전: '%s' 완료") % L.t(before["name"]))
	_player().hear("craft_done")
	EventBus.objective_changed.emit()


func to_dict() -> Dictionary:
	var d := {"active": active, "step": step, "id": str(current().get("id", ""))}
	if not way_on.is_empty():
		d["way_on"] = way_on
	return d


func from_dict(d: Variant) -> void:
	active = false
	step = 0
	way_on = ""
	if typeof(d) == TYPE_DICTIONARY:
		active = bool(d.get("active", false))
		step = clampi(int(d.get("step", 0)), 0, list().size())
		if active and d.has("id"):
			# 목표가 늘거나 순서가 바뀌어도 하던 목표를 이어 간다(다 끝냈으면 끝)
			step = V59_COUNT if str(d["id"]).is_empty() and int(d.get("step", 0)) == V59_COUNT else list().size()
			for i in list().size():
				if str(list()[i]["id"]) == str(d["id"]):
					step = i
		elif not d.has("id") and step >= V33_PLAN_STEP:
			step = mini(step + 1, list().size())  # v0.32까지의 저장: '건축 설계도 만들기'가 없던 순서
	if typeof(d) == TYPE_DICTIONARY and current().get("side", false) and index_of(str(d.get("way_on", ""))) > step:
		way_on = str(d["way_on"])
	EventBus.objective_changed.emit()
