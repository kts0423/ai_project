## 기술(연구) 정의(data/tech.json). 무엇이 어떤 기술로 해금되는지만 안다. 플레이어별 해금 상태는 TechState.
extends Node

const DEFAULT_PATH := "res://data/tech.json"
const KINDS := ["recipes", "pieces", "machines", "tiers"]

var techs: Dictionary = {}  # id -> {id, name, desc, cost, requires, start, unlocks}
var order: PackedStringArray = []
var workbench_range := 4.0
var _unlocked_by: Dictionary = {}  # "종류/id" -> 기술 id
var load_errors: PackedStringArray = []


func _ready() -> void:
	if techs.is_empty():
		load_from_dict(DataFiles.load_dict(DEFAULT_PATH))


func load_from_dict(d: Dictionary) -> bool:
	techs.clear()
	order = []
	_unlocked_by.clear()
	load_errors = []
	workbench_range = float(d.get("workbench_range", 4.0))
	for raw: Variant in d.get("techs", []):
		if typeof(raw) != TYPE_DICTIONARY:
			continue
		var id := str(raw.get("id", ""))
		if id.is_empty() or techs.has(id):
			load_errors.append("잘못되거나 중복된 기술 id: %s" % id)
			continue
		var t := {
			"id": id,
			"name": str(raw.get("name", id)),
			"desc": str(raw.get("desc", "")),
			"cost": CraftingDB._int_map(raw.get("cost")),
			"requires": PackedStringArray(raw.get("requires", [])),
			"start": bool(raw.get("start", false)),
			"bench": maxi(1, int(raw.get("bench", 1))),
			"at": Vector2i(int(raw["at"][0]), int(raw["at"][1])) if raw.get("at") is Array and raw["at"].size() == 2 else Vector2i(-1, -1),
			"unlocks": {},
		}
		var u: Dictionary = raw.get("unlocks", {}) if raw.get("unlocks") is Dictionary else {}
		for kind: String in KINDS:
			t["unlocks"][kind] = PackedStringArray(u.get(kind, []))
			for x: String in t["unlocks"][kind]:
				var key := kind + "/" + x
				if _unlocked_by.has(key):
					load_errors.append("%s를 두 기술이 해금: %s, %s" % [key, _unlocked_by[key], id])
				_unlocked_by[key] = id
		techs[id] = t
		order.append(id)
	for id in order:
		for r: String in techs[id]["requires"]:
			if not techs.has(r):
				load_errors.append("%s: 없는 선행 기술 %s" % [id, r])
			elif techs[r]["bench"] > techs[id]["bench"]:
				load_errors.append("%s: 선행 기술 %s가 더 높은 작업대를 요구" % [id, r])
	for e in load_errors:
		push_warning(e)
	return load_errors.is_empty()


func has_tech(id: String) -> bool:
	return techs.has(id)


func get_tech(id: String) -> Dictionary:
	return techs.get(id, {})


func tech_name(id: String) -> String:
	return L.t(str(techs[id]["name"])) if techs.has(id) else id


## 이것을 해금하는 기술 id. 어느 기술에도 없으면 ""(처음부터 사용 가능).
func unlocked_by(kind: String, id: String) -> String:
	return str(_unlocked_by.get(kind + "/" + id, ""))


## 이 기술을 연구하는 데 필요한 작업대 단계(1~3).
func bench_of(id: String) -> int:
	return int(techs[id]["bench"]) if techs.has(id) else 1


func start_techs() -> PackedStringArray:
	var out: PackedStringArray = []
	for id in order:
		if techs[id]["start"]:
			out.append(id)
	return out


## 데이터 점검: 가리키는 것이 실제로 있는가, 게임의 제작법·부품·기계·강화 등급이 모두 어떤 기술에 들어 있는가.
func validate() -> PackedStringArray:
	var out := load_errors.duplicate()
	for id in order:
		if techs[id]["bench"] > MachineDB.top_bench():
			out.append("%s: 없는 작업대 단계 %d" % [id, techs[id]["bench"]])
	var cells := {}
	for id in order:
		if techs[id]["start"]:
			continue
		var at: Vector2i = techs[id]["at"]
		if at.x < 0 or cells.has(at):
			out.append("%s: 기술 나무의 자리가 없거나 겹침 %s" % [id, at])
		cells[at] = id
		for r: String in techs[id]["requires"]:
			if techs.has(r) and not techs[r]["start"] and techs[r]["at"].x >= at.x:
				out.append("%s: 선행 기술 %s가 왼쪽에 있지 않음" % [id, r])
	for id in order:
		var u: Dictionary = techs[id]["unlocks"]
		for r: String in u["recipes"]:
			if CraftingDB.get_recipe(r).is_empty():
				out.append("%s: 없는 제작법 %s" % [id, r])
		for p: String in u["pieces"]:
			if not StructureDB.menu.has(p) and not StructureDB.outer_menu.has(p):
				out.append("%s: 건축 메뉴에 없는 부품 %s" % [id, p])
		for m: String in u["machines"]:
			if not StructureDB.machine_menu.has(m):
				out.append("%s: 기계 메뉴에 없는 기계 %s" % [id, m])
		for tr: String in u["tiers"]:
			if not StructureDB.tier_order.has(tr):
				out.append("%s: 없는 등급 %s" % [id, tr])
		for item: String in techs[id]["cost"]:
			if not ItemDB.has_item(item):
				out.append("%s: 없는 재료 %s" % [id, item])
	for r: String in CraftingDB._all_order:
		if unlocked_by("recipes", r).is_empty() and not BlueprintDB.has(r):
			out.append("어느 기술에도 없는 제작법 %s" % r)
	for p: String in StructureDB.menu + StructureDB.outer_menu:
		if unlocked_by("pieces", p).is_empty():
			out.append("어느 기술에도 없는 부품 %s" % p)
	for m: String in StructureDB.machine_menu:
		if unlocked_by("machines", m).is_empty():
			out.append("어느 기술에도 없는 기계 %s" % m)
	return out
