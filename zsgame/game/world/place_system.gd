## 탐험 기록(열린 월드의 "Places" 노드, 저장됨): 작은 볼거리의 발견, 쌍안경으로 살피기, 숨긴 물건 쪽지.
## - 볼거리는 가까이 가면 발견되어 이름과 함께 지도에 남는다. 감시탑·등대에서 둘러보면 둘레의 볼거리가 "?"로 드러난다.
## - 쪽지를 읽으면 들판 한 곳이 지도에 ×로 표시되고, 그 자리에 묻힌 상자가 있다. 뒤지면 표시가 사라진다.
class_name PlaceSystem
extends Node3D

const PERSIST_KEY := "places"
const GROUP := "place_system"
const TICK := 0.4
const SPOTTED := 1
const FOUND := 2
## 다 꺼낸 상자가 남아 있는 거리(m)
const EMPTY_KEEP := 40.0
const STASH_COLOR := Color(1.0, 0.45, 0.35)
const SPOT_COLOR := Color(1.0, 0.95, 0.7)
## 쌍안경으로 본 볼거리가 나침반에 나오는 거리(m)
const COMPASS_RANGE := 700.0

## 볼거리 id -> SPOTTED(지도에 ?) 또는 FOUND(발견)
var known: Dictionary = {}
## 쫓고 있는 숨긴 물건 {번호: {at: Vector2, state: 상자 상태}}
var stashes: Dictionary = {}
## 지금까지 읽은 쪽지 수(다음 자리의 시드)와 파낸 수
var notes_read := 0
var dug := 0
var _nodes: Dictionary = {}  # 번호 -> LootContainer
var _left := 0.0


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")


static func find(tree: SceneTree) -> PlaceSystem:
	return tree.get_first_node_in_group(GROUP) as PlaceSystem


func current_gen() -> TerrainGen:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null else null


func _physics_process(delta: float) -> void:
	_left -= delta
	if _left > 0.0:
		return
	_left = TICK
	var gen := current_gen()
	if gen != null:
		for p in Players.all():
			update(gen, p)


## player가 선 곳을 본다: 새 볼거리 찾기, 가까운 숨긴 물건 놓기.
func update(gen: TerrainGen, player: Player) -> void:
	var here := player.global_position
	if not Net.is_guest() and not gen.atlas.places().is_empty() and gen.atlas.basement_at(here).is_empty():
		var f := gen.atlas.place_at(here.x, here.z, float(PlaceGen.cfg()["discover"]))
		if not f.is_empty() and known.get(f["id"], 0) != FOUND:
			_discover(gen, f)
	for n: int in stashes:
		var at: Vector2 = stashes[n]["at"]
		var near := at.distance_to(Vector2(here.x, here.z)) < float(PlaceGen.cfg()["stash"]["spawn"])
		if near and not _nodes.has(n):
			_place_stash(gen, n)
		elif not near and _nodes.has(n) and Players.flat_gap(Players.spots(), at) >= float(PlaceGen.cfg()["stash"]["spawn"]):
			_drop_node(n)
	for n: int in _nodes.keys():  # 다 꺼낸 빈 상자는 멀어지면 치운다
		if not stashes.has(n) and Players.distance((_nodes[n] as Node3D).global_position) > EMPTY_KEEP:
			_drop_node(n)


func _drop_node(n: int) -> void:
	(_nodes[n] as Node).queue_free()
	_nodes.erase(n)


func _discover(gen: TerrainGen, f: Dictionary) -> void:
	known[f["id"]] = FOUND
	Players.tell_all(func(_p: Player) -> String: return L.t("발견: %s (볼거리 %d/%d). %s") % [L.t(f["name"]), found_count(), gen.atlas.places().size(), L.t(f["def"]["note"])])
	EventBus.place_found.emit(f["id"])
	Players.hear_all("discover")


func found_count() -> int:
	return known.values().count(FOUND)


## 배로 가는 앞바다의 볼거리인가.
static func is_at_sea(f: Dictionary) -> bool:
	return str(f["def"]["where"]) in ["islet", "sea"]


func sea_found(gen: TerrainGen) -> int:
	return gen.atlas.places().filter(func(f: Dictionary) -> bool: return is_at_sea(f) and known.get(f["id"], 0) == FOUND).size()


## 종류별 발견 수 [{kind, name, note, color, found, spotted, total}] (자료에 적힌 순서).
func tally(gen: TerrainGen) -> Array:
	var out: Array = []
	for kind: String in PlaceGen.kinds():
		var d: Dictionary = PlaceGen.kinds()[kind]
		var e := {"kind": kind, "name": d["name"], "note": d["note"], "color": Color.from_string(str(d["mark"]), Color.WHITE), "found": 0, "spotted": 0, "total": 0}
		for f: Dictionary in gen.atlas.places():
			if f["kind"] == kind:
				e["total"] += 1
				e["found"] += 1 if known.get(f["id"], 0) == FOUND else 0
				e["spotted"] += 1 if known.get(f["id"], 0) == SPOTTED else 0
		out.append(e)
	return out


## 높은 곳에서 둘러본다: reach(m) 안의 모르는 볼거리를 지도에 드러낸다. 새로 드러난 수.
func look_around(gen: TerrainGen, from: Vector3, reach: float) -> int:
	var n := 0
	for f: Dictionary in gen.atlas.places():
		if not known.has(f["id"]) and (f["center"] as Vector2).distance_to(Vector2(from.x, from.z)) <= reach:
			known[f["id"]] = SPOTTED
			n += 1
	return n


## 아직 모르는 앞바다 볼거리 가운데 가까운 것 하나를 드러낸다. 없으면 {}.
func reveal_sea(gen: TerrainGen, from: Vector2) -> Dictionary:
	var best := {}
	for f: Dictionary in gen.atlas.places():
		if known.has(f["id"]) or not is_at_sea(f):
			continue
		if best.is_empty() or from.distance_to(f["center"]) < from.distance_to(best["center"]):
			best = f
	if not best.is_empty():
		known[best["id"]] = SPOTTED
	return best


## 아직 모르는 볼거리 가운데 reach(m) 안에서 가장 가까운 것 하나를 드러낸다(전진 기지의 정찰). 없으면 {}.
func reveal_near(gen: TerrainGen, from: Vector3, reach: float) -> Dictionary:
	var here := Vector2(from.x, from.z)
	var best := {}
	for f: Dictionary in gen.atlas.places():
		if known.has(f["id"]) or here.distance_to(f["center"]) > reach:
			continue
		if best.is_empty() or here.distance_to(f["center"]) < here.distance_to(best["center"]):
			best = f
	if not best.is_empty():
		known[best["id"]] = SPOTTED
	return best


## 지도에 그릴 표시(MapView.markers 형식).
func map_markers(gen: TerrainGen) -> Array:
	var out: Array = []
	for f: Dictionary in gen.atlas.places():
		var k := int(known.get(f["id"], 0))
		if k == FOUND:
			out.append({"pos": f["center"], "color": Color.from_string(str(f["def"]["mark"]), Color.WHITE), "size": 4.5, "label": L.t(f["name"]), "label_zoom": 2.0})
		elif k == SPOTTED:
			out.append({"pos": f["center"], "color": SPOT_COLOR, "size": 7.0, "glyph": "?"})
	for n: int in stashes:
		out.append({"pos": stashes[n]["at"], "color": STASH_COLOR, "size": 7.0, "glyph": "×", "label": L.t("숨긴 물건")})
	return out


## 나침반 표시(CompassBar.marks 형식): 쫓고 있는 숨긴 물건과 COMPASS_RANGE 안의 아직 안 가 본 볼거리.
func compass_marks(gen: TerrainGen, from: Vector2) -> Array:
	var out: Array = []
	for f: Dictionary in gen.atlas.places():
		if known.get(f["id"], 0) == SPOTTED and from.distance_to(f["center"]) < COMPASS_RANGE:
			out.append(_mark(from, f["center"], "?", SPOT_COLOR))
	for n: int in stashes:
		out.append(_mark(from, stashes[n]["at"], "×", STASH_COLOR))
	return out


static func _mark(from: Vector2, to: Vector2, glyph: String, color: Color) -> Dictionary:
	var d := to - from
	return {"deg": roundf(fposmod(rad_to_deg(atan2(d.x, -d.y)), 360.0)), "color": color, "glyph": glyph}


# ---------------------------------------------------------------- 숨긴 물건

func can_read() -> bool:
	return stashes.size() < int(PlaceGen.cfg()["stash"]["max"])


## 쪽지 한 장을 읽는다. 표시한 자리(월드 XZ), 알맞은 곳이 없으면 INF.
func read_note(gen: TerrainGen, from: Vector2) -> Vector2:
	var at := PlaceGen.stash_spot(gen, from, hash([gen.seed_value, notes_read, "stash"]))
	if at == Vector2.INF:
		return at
	stashes[notes_read] = {"at": at, "state": {}}
	notes_read += 1
	return at


func _place_stash(gen: TerrainGen, n: int) -> void:
	var at: Vector2 = stashes[n]["at"]
	var lc := LootContainer.new()
	lc.kind = "stash"
	lc.node_id = "stash_%d" % n
	lc.loot_seed = hash([gen.seed_value, n, "stash box"])
	lc.name = "Stash_%d" % n
	lc.position = Vector3(at.x, gen.height(at.x, at.y) - 0.04, at.y)
	lc.rotation.y = float(posmod(lc.loot_seed, 628)) * 0.01
	if not (stashes[n]["state"] as Dictionary).is_empty():
		lc.preset_state(stashes[n]["state"])
	add_child(lc)
	lc.contents_changed.connect(_on_stash_changed.bind(n))
	_nodes[n] = lc


func _on_stash_changed(lc: LootContainer, n: int) -> void:
	if not stashes.has(n) or not lc.searched:
		return
	stashes[n]["state"] = lc.save_state()
	if lc.is_empty_looted():  # 다 꺼냈으면 표시를 지운다(빈 상자는 떠날 때까지 남음)
		stashes.erase(n)
		dug += 1


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var list := {}
	for n: int in stashes:
		list[str(n)] = {"x": stashes[n]["at"].x, "z": stashes[n]["at"].y, "state": (stashes[n]["state"] as Dictionary).duplicate(true)}
	return {"known": known.duplicate(), "stashes": list, "notes": notes_read, "dug": dug}


## 이 기록이 생기기 전 저장: 비운다.
func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	known.clear()
	stashes.clear()
	for lc: LootContainer in _nodes.values():
		lc.queue_free()
	_nodes.clear()
	var k: Variant = d.get("known", {})
	if typeof(k) == TYPE_DICTIONARY:
		for id: String in k:
			known[id] = clampi(int(k[id]), SPOTTED, FOUND)
	var s: Variant = d.get("stashes", {})
	if typeof(s) == TYPE_DICTIONARY:
		for n: String in s:
			var st: Variant = s[n].get("state", {})
			stashes[int(n)] = {"at": Vector2(float(s[n]["x"]), float(s[n]["z"])), "state": st if typeof(st) == TYPE_DICTIONARY else {}}
	notes_read = int(d.get("notes", 0))
	dug = int(d.get("dug", 0))


# ---------------------------------------------------------------- 함께 하기(NetSites)

func net_parts() -> Dictionary:
	var out := {"count": [notes_read, dug]}
	for id: String in known:
		out["k:" + id] = known[id]
	var list: Dictionary = save_state()["stashes"]
	for n: String in list:
		out["s:" + n] = list[n]
	return out


func follow(what: String, d: Variant, _at: float) -> void:
	var id := what.substr(2)
	if what == "count" and d is Array and (d as Array).size() == 2:
		notes_read = int(d[0])
		dug = int(d[1])
	elif what.begins_with("k:"):
		if d is int:
			known[id] = clampi(d, SPOTTED, FOUND)
		else:
			known.erase(id)
	elif what.begins_with("s:"):
		var n := int(id)
		var state: Dictionary = {"searched": true, "items": []}  # 표시가 사라진 것은 다 꺼낸 것
		if d is Dictionary and d.get("state") is Dictionary:
			state = d["state"]
			stashes[n] = {"at": Vector2(float(d.get("x", 0.0)), float(d.get("z", 0.0))), "state": state}
		else:
			stashes.erase(n)
		if _nodes.has(n):
			(_nodes[n] as LootContainer).follow(state)
