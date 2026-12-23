## 전리품 표와 파밍 상자 종류(data/loot.json).
## 표의 always = 굴림과 따로 언제나 들어 있는 것(열쇠처럼 없으면 막히는 물건). 상자 종류에도 적을 수 있다(같은 표를 쓰는 상자 가운데 하나만 다를 때).
## 같은 시드면 같은 결과가 나온다(상자마다 시드를 고정해 저장·불러오기 후에도 같은 내용).
extends Node

const DEFAULT_PATH := "res://data/loot.json"

var _tables: Dictionary = {}
var _containers: Dictionary = {}
var load_errors: PackedStringArray = []


func _ready() -> void:
	if _tables.is_empty():
		load_from_dict(DataFiles.load_dict(DEFAULT_PATH))


func load_from_dict(data: Dictionary) -> bool:
	_tables.clear()
	_containers.clear()
	load_errors = []
	var tables: Variant = data.get("tables")
	var containers: Variant = data.get("containers")
	if typeof(tables) != TYPE_DICTIONARY or typeof(containers) != TYPE_DICTIONARY:
		load_errors.append("tables·containers 객체가 필요")
		push_warning(load_errors[0])
		return false
	for tid: String in tables:
		var t: Variant = tables[tid]
		if typeof(t) != TYPE_DICTIONARY or typeof(t.get("entries")) != TYPE_ARRAY:
			load_errors.append("전리품 표 %s: entries 배열 없음" % tid)
			continue
		var entries := _read_entries(tid, t["entries"], 0.0)
		var always := _read_entries(tid, t.get("always", []), 1.0)
		var rolls: Variant = t.get("rolls", [1, 1])
		var r0 := 1
		var r1 := 1
		if typeof(rolls) == TYPE_ARRAY and rolls.size() == 2:
			r0 = int(rolls[0])
			r1 = int(rolls[1])
		if entries.is_empty() or r0 < 1 or r1 < r0:
			load_errors.append("전리품 표 %s: 항목 없음 또는 rolls 오류" % tid)
			continue
		_tables[tid] = {"entries": entries, "rolls": Vector2i(r0, r1), "always": always, "empty_chance": clampf(float(t.get("empty_chance", 0.0)), 0.0, 1.0)}
	for kind: String in containers:
		var c: Variant = containers[kind]
		if typeof(c) != TYPE_DICTIONARY or not _tables.has(str(c.get("table", ""))):
			load_errors.append("상자 %s: 없는 전리품 표" % kind)
			continue
		var s: Variant = c.get("size", [1, 1, 1])
		if typeof(s) != TYPE_ARRAY or s.size() != 3:
			load_errors.append("상자 %s: size 오류" % kind)
			continue
		_containers[kind] = {
			"name": str(c.get("name", kind)),
			"table": str(c["table"]),
			"always": _read_entries(kind, c.get("always", []), 1.0),
			"size": Vector3(float(s[0]), float(s[1]), float(s[2])),
			"color": Color.from_string(str(c.get("color", "#777777")), Color.GRAY),
			"view_distance": float(c.get("view_distance", 45.0)),
		}
	for e in load_errors:
		push_warning(e)
	return load_errors.is_empty()


## 항목 목록을 읽는다. default_weight = weight를 적지 않았을 때의 값(0이면 꼭 적어야 함).
func _read_entries(tid: String, raw: Array, default_weight: float) -> Array:
	var out: Array = []
	for e: Variant in raw:
		if typeof(e) != TYPE_DICTIONARY:
			continue
		var item := str(e.get("item", ""))
		var w := float(e.get("weight", default_weight))
		var mn := int(e.get("min", 1))
		var mx := int(e.get("max", mn))
		if not ItemDB.has_item(item) or w <= 0.0 or mn < 1 or mx < mn:
			load_errors.append("전리품 표 %s: 잘못된 항목 %s" % [tid, item])
			continue
		out.append({"item": item, "weight": w, "min": mn, "max": mx})
	return out


func has_container(kind: String) -> bool:
	return _containers.has(kind)


## 굴림과 상관없이 늘 들어 있는 물건이 있는 상자인가.
func has_always(kind: String) -> bool:
	var c := container_def(kind)
	return not c.is_empty() and not ((c["always"] as Array) + (_tables[c["table"]]["always"] as Array)).is_empty()


func container_def(kind: String) -> Dictionary:
	return _containers.get(kind, {})


func get_table_ids() -> Array:
	return _tables.keys()


## 표에서 나올 수 있는 항목 목록([{item, weight, min, max}], 언제나 든 것 포함, 없으면 빈 배열).
func table_entries(table_id: String) -> Array:
	var t: Dictionary = _tables.get(table_id, {})
	return (t.get("entries", []) as Array) + (t.get("always", []) as Array)


## 표에서 굴린 결과. [{"item": id, "qty": n}] (같은 아이템은 합침, 순서 고정)
func roll(table_id: String, rng: RandomNumberGenerator, also: Array = []) -> Array:
	var t: Dictionary = _tables.get(table_id, {})
	if t.is_empty():
		return []
	var counts := {}
	var order: Array = []
	for e: Dictionary in t["always"] + also:
		_add(counts, order, e, rng)
	if rng.randf() < float(t["empty_chance"]):
		return _listed(counts, order)
	var entries: Array = t["entries"]
	var total := 0.0
	for e: Dictionary in entries:
		total += float(e["weight"])
	var rolls: Vector2i = t["rolls"]
	for i in rng.randi_range(rolls.x, rolls.y):
		var pick := rng.randf() * total
		for e: Dictionary in entries:
			pick -= float(e["weight"])
			if pick <= 0.0:
				_add(counts, order, e, rng)
				break
	return _listed(counts, order)


func _add(counts: Dictionary, order: Array, e: Dictionary, rng: RandomNumberGenerator) -> void:
	var id: String = e["item"]
	if not counts.has(id):
		counts[id] = 0
		order.append(id)
	counts[id] += rng.randi_range(int(e["min"]), int(e["max"]))


func _listed(counts: Dictionary, order: Array) -> Array:
	var out: Array = []
	for id: String in order:
		out.append({"item": id, "qty": int(counts[id])})
	return out


func roll_for_container(kind: String, seed_value: int) -> Array:
	var def := container_def(kind)
	if def.is_empty():
		return []
	var rng := RandomNumberGenerator.new()
	rng.seed = seed_value
	return roll(str(def["table"]), rng, def["always"])
