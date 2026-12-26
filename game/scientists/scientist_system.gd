## 무장 과학자를 세우고 거두는 곳(열린 월드의 "Scientists" 노드, 저장됨).
## - 시설(facilities.json)과 지하철역(metro.json)의 guards 자리마다 한 명씩, 플레이어가 다가오면 세운다. 시설 하나가 한 분대다.
## - 쓰러진 자리는 respawn_days 뒤에 다시 찬다. 분대가 경계 중이던 곳은 저장했다 불러와도 수색을 이어 간다.
class_name ScientistSystem
extends Node3D

const GROUP := "scientist_system"
const PERSIST_KEY := "scientists"
const TICK := 0.25
const SPAWN_RANGE := 90.0
const SPAWN_RANGE_BELOW := 52.0  # 지하·지하철역
const SPAWN_MIN := 24.0
const DESPAWN := 125.0
const MAX_ALIVE := 18

@export var enabled := true
## 시험이 과학자 없이 돌게 할 때 끈다
static var allowed := true

var cover: CoverMap
var squads: Dictionary = {}  # 시설 id -> ScientistSquad
var killed: Dictionary = {}  # 자리 이름 -> 쓰러진 날
## 시험용: 세운 적 있는 몸의 수(다시 쓰는지 확인)
var made := 0
var _by_post: Dictionary = {}  # 자리 이름 -> Scientist
var _pool: Array[Scientist] = []
var _left := 0.0
var _standing := 0  # 서 있는 사람 수


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	cover = CoverMap.new(get_tree())
	EventBus.noise_emitted.connect(_on_noise)
	EventBus.structure_nav_changed.connect(cover.forget)


static func find(tree: SceneTree) -> ScientistSystem:
	return tree.get_first_node_in_group(GROUP) as ScientistSystem


func active() -> Array[Scientist]:
	var out: Array[Scientist] = []
	for s in _pool:
		if s.is_active() and not s.is_dead():
			out.append(s)
	return out


func squad_of(id: String, deck: CargoShip = null) -> ScientistSquad:
	if not squads.has(id):
		squads[id] = ScientistSquad.new(id, deck.cover if deck != null else cover)
	return squads[id]


func at_post(key: String) -> Scientist:
	return _by_post.get(key)


func _physics_process(delta: float) -> void:
	if Net.is_guest():  # 누가 어디에 설지는 방장이 정한다
		return
	if cover.pending() > 0:
		cover.step(get_world_3d().direct_space_state)
	for q: ScientistSquad in squads.values():
		if not q.members.is_empty():
			if q.cover != cover and q.cover.pending() > 0:
				q.cover.step(get_world_3d().direct_space_state)
			q.tick(delta)
	_left -= delta
	if _left > 0.0:
		return
	_left = TICK
	var spots := Players.spots()
	if spots.is_empty():
		return
	var people := Players.living()
	if people.size() < _standing:  # 누가 쓰러졌다: 둘레에 서 있는 사람이 없는 분대는 싸움을 그친다
		for q: ScientistSquad in squads.values():
			if not people.any(func(p: Player) -> bool: return p.global_position.distance_to(q.last_seen) < SPAWN_RANGE):
				q.stand_down()
	_standing = people.size()
	_clean_up(spots)
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if enabled and allowed and cm != null and not people.is_empty():
		_fill_posts(cm.gen, spots)


func _clean_up(spots: PackedVector3Array) -> void:
	for s in _pool:
		if not s.is_active():
			continue
		var key: String = s.post["key"]
		if s.is_dead():
			if _by_post.get(key) == s:
				killed[key] = WorldTime.day
				_by_post.erase(key)
			if s.corpse_left <= 0.0:
				s.deactivate()
		elif Players.gap(spots, s.global_position) > DESPAWN or s.global_position.y < -300.0:
			_by_post.erase(key)
			s.deactivate()
	for q: ScientistSquad in squads.values():
		if q.contact and q.members.is_empty():  # 모두 쓰러졌거나 멀어졌다
			q.contact = false


## 가까운 빈자리에 한 번에 한 명씩 세운다(끊김 방지).
func _fill_posts(gen: TerrainGen, spots: PackedVector3Array) -> void:
	var events := SiteEvents.find(get_tree())
	for f: Dictionary in gen.atlas.facilities() + gen.atlas.metro_stations() + gen.atlas.places() + ExtraSites.all(get_tree()):
		var guards: Array = f["def"].get("guards", [])
		if guards.is_empty() or (events != null and events.is_overrun(f["id"])) or Players.flat_gap(spots, f["center"]) > SPAWN_RANGE + (f["lhalf"] as Vector2).length():
			continue
		for i in guards.size():
			var wave := int(guards[i].get("wave", 0))
			if wave > CrateHold.waves_called(f["id"]):  # 아직 부르지 않은 지원 병력
				continue
			var key := "%s#%d" % [f["id"], i]
			if _by_post.has(key) or (killed.has(key) and WorldTime.day - int(killed[key]) < int(ScientistDB.get_type(guards[i]["type"]).get("respawn_days", ScientistDB.cfg()["respawn_days"]))):
				continue
			var p := make_post(f, i)
			var d := Players.flat_gap(spots, Vector2(p["pos"].x, p["pos"].z))
			if d < (0.0 if wave > 0 or ScientistDB.get_type(guards[i]["type"]).has("ally") else SPAWN_MIN) or d > (SPAWN_RANGE_BELOW if guards[i]["at"].size() > 2 and float(guards[i]["at"][2]) < 0.0 else SPAWN_RANGE):
				continue
			if active().size() >= MAX_ALIVE:
				return
			var q := squad_of(f["id"], f.get("deck"))
			if not _place(p, q.cover):
				continue
			killed.erase(key)
			_by_post[key] = spawn(guards[i]["type"], p, q)
			if wave > 0:  # 경보를 듣고 나왔으니 이미 싸울 태세다
				q.last_seen = Players.nearest(p["pos"]).global_position
				_by_post[key].rush_out()
				if not q.contact:
					q.begin_search()
			return


## 자리 설정 → 월드 좌표 {key, pos, yaw, patrol, fixed}.
static func make_post(f: Dictionary, i: int) -> Dictionary:
	var g: Dictionary = f["def"]["guards"][i]
	var at: Array = g["at"]
	var y := float(at[2]) if at.size() > 2 else 0.0
	var patrol: Array = []
	for q: Array in g.get("patrol", []):
		patrol.append(_world(f, q[0], q[1], y))
	var out := {
		"key": "%s#%d" % [f["id"], i], "pos": _world(f, at[0], at[1], y),
		"yaw": float(f["yaw"]) + PI + deg_to_rad(float(g.get("yaw", 0.0))),  # 0 = 정문(+Z) 쪽
		"patrol": patrol, "fixed": bool(g.get("fixed", false)), "below": y < 0.0,
	}
	if g.has("gate"):  # 지원 병력은 닫혀 있던 방에서 나와 제자리로 간다
		out["spawn"] = _world(f, g["gate"][0], g["gate"][1], float(g["gate"][2]))
	return out


static func _world(f: Dictionary, x: float, z: float, y: float) -> Vector3:
	var w := FacilityGen.to_world(f, Vector2(x, z))
	return Vector3(w.x, float(f["pad_h"]) + y, w.y)


## 자리를 걸을 수 있는 바닥에 맞춘다. 아직 지형·길이 준비되지 않았으면 false.
func _place(p: Dictionary, on: CoverMap) -> bool:
	if not on.is_ready_at(p["pos"]):
		return false
	if p["fixed"]:
		return true
	for k: String in ["pos", "spawn"]:
		if not p.has(k):
			continue
		var on_nav: Variant = on.snap(p[k], 2.5, 2.5)
		if on_nav == null:
			return false
		p[k] = (on_nav as Vector3) + Vector3.UP * 0.05
	on.request(p["pos"], 9.0)
	return true


## 한 명 세운다(쉬는 몸이 있으면 다시 쓴다).
func spawn(type_id: String, p: Dictionary, q: ScientistSquad, seed_value := 0) -> Scientist:
	var s: Scientist = null
	for c in _pool:
		if not c.is_active() and (s == null or c.type_id == type_id):
			s = c
	if s == null:
		s = Scientist.new()
		s.position = p["pos"]
		add_child(s)
		_pool.append(s)
		made += 1
	s.activate(type_id, p, q, seed_value)
	return s


## 소리를 모두에게 전한다. 자기들이 낸 총소리와 좀비 소리에는 놀라지 않는다.
func _on_noise(pos: Vector3, radius: float) -> void:
	if Net.is_guest():
		return
	var list := active()
	if list.is_empty():
		return
	for s in list:
		if s.global_position.distance_squared_to(pos) < 1.0:
			return
	for n in get_tree().get_nodes_in_group("zombies"):
		var z := n as Zombie
		if z != null and z.is_active() and z.global_position.distance_squared_to(pos) < 0.25:
			return
	for s in list:
		s.hear(pos, radius)


## 사라진 장소(ExtraSites)의 기록을 지운다. 아직 서 있는 이들은 멀어지면 저절로 물러난다.
func forget(id: String) -> void:
	for key: String in killed.keys():
		if key.get_slice("#", 0) == id:
			killed.erase(key)


## 배의 모습이 없어졌다: 서 있던 이들까지 모두 거둔다(쓰러진 기록은 남긴다).
func dismiss(id: String) -> void:
	for s in _pool:
		if s.is_active() and str(s.post["key"]).get_slice("#", 0) == id:
			if s.is_dead():
				killed[s.post["key"]] = WorldTime.day
			_by_post.erase(s.post["key"])
			s.deactivate()
	squads.erase(id)


## 그 장소의 분대에 플레이어의 자리를 알린다(경보).
func alarm(id: String, at: Vector3) -> void:
	if not squads.has(id):
		return
	var q := squad_of(id)
	q.last_seen = at
	for m in q.alive():
		m.engage()
	q.begin_search()


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var list: Array = []
	for s in active():
		list.append(s.save_state())
	var alerts := {}
	for id: String in squads:
		var q: ScientistSquad = squads[id]
		if (q.contact or q.search_left > 0.0) and not q.members.is_empty():
			alerts[id] = [q.last_seen.x, q.last_seen.y, q.last_seen.z]
	var gone := killed.duplicate()
	for s in _pool:  # 아직 시체가 누워 있는 자리
		if s.is_dead():
			gone[s.post["key"]] = WorldTime.day
	return {"guards": list, "killed": gone, "alerts": alerts}


## 과학자가 없던 때(v0.47 이전)의 저장.
func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	for s in _pool:
		s.deactivate()
	_by_post.clear()
	squads.clear()
	killed.clear()
	cover.cells.clear()
	_standing = 0
	var k: Variant = d.get("killed")
	if k is Dictionary:
		for key: String in k:
			killed[key] = int(k[key])
	var list: Variant = d.get("guards")
	if not list is Array:
		return
	for e: Variant in list:
		if e is Dictionary and not ScientistDB.get_type(str(e.get("type", ""))).is_empty():
			var p := _post_named(str(e.get("post", "")))
			if not p.is_empty() and not _by_post.has(p["key"]):
				var s := spawn(e["type"], p, squad_of(str(p["key"]).get_slice("#", 0), p.get("deck")))
				s.load_state(e)
				_by_post[p["key"]] = s
	var alerts: Variant = d.get("alerts")
	if alerts is Dictionary:
		for id: String in alerts:
			var at: Variant = alerts[id]
			if squads.has(id) and at is Array and (at as Array).size() == 3:
				var q := squad_of(id)
				q.last_seen = Vector3(at[0], at[1], at[2])
				for m in q.alive():
					m.engage()
				q.begin_search()


func _post_named(key: String) -> Dictionary:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null:
		return {}
	for f: Dictionary in cm.gen.atlas.facilities() + cm.gen.atlas.metro_stations() + cm.gen.atlas.places() + ExtraSites.all(get_tree()):
		if key.get_slice("#", 0) == f["id"] and int(key.get_slice("#", 1)) < (f["def"].get("guards", []) as Array).size():
			var p := make_post(f, int(key.get_slice("#", 1)))
			p["deck"] = f.get("deck")
			return p
	return {}
