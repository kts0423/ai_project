## 떠다니는 화물(열린 월드의 "Flotsam" 노드, 저장됨): 깊은 바다의 칸마다 사흘에 한 번씩 새로 정해지는 상자가 물에 떠 있다.
## 자리와 내용은 시드·칸·날짜로 정해지므로, 손댄 상자의 상태만 저장한다.
class_name FlotsamSystem
extends Node3D

const GROUP := "flotsam_system"
const PERSIST_KEY := "flotsam"
const CELL := 170.0
const CHANCE := 0.3
const PERIOD_DAYS := 3
const NEAR := 210.0
const FAR := 270.0
const MIN_DEPTH := 3.0
const SINK := 0.3  # 물에 잠긴 만큼(m)
const TICK := 0.5

## 손댄 상자 "칸x,칸z,시기" -> 상자 상태
var touched: Dictionary = {}
var _nodes: Dictionary = {}  # 같은 이름 -> LootContainer
var _left := 0.0
var _time := 0.0


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")


static func find(tree: SceneTree) -> FlotsamSystem:
	return tree.get_first_node_in_group(GROUP) as FlotsamSystem


static func period() -> int:
	return floori((WorldTime.day - 1) / float(PERIOD_DAYS))


## 이 칸에 떠 있는 상자의 자리(XZ). 없으면 INF.
static func spot(g: TerrainGen, cell: Vector2i, when: int) -> Vector2:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([g.seed_value, cell, when, "flotsam"])
	if rng.randf() > CHANCE:
		return Vector2.INF
	var at := (Vector2(cell) + Vector2(rng.randf_range(0.15, 0.85), rng.randf_range(0.15, 0.85))) * CELL
	if g.island.river_surface(at.x, at.y) > -INF or g.water_depth(at.x, at.y) < MIN_DEPTH or not g.atlas.place_at(at.x, at.y, 4.0).is_empty():
		return Vector2.INF
	var edge := Rect2(g.island.origin, Vector2.ONE * g.island.n * g.island.cell).grow(-150.0)
	return at if edge.has_point(at) else Vector2.INF


func _physics_process(delta: float) -> void:
	_time += delta
	for key: String in _nodes:
		var lc: LootContainer = _nodes[key]
		lc.position.y = float(lc.get_meta("level")) - SINK + 0.05 * sin(_time * 1.2 + lc.position.x)
	_left -= delta
	if _left > 0.0:
		return
	_left = TICK
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null and cm.gen != null and cm.gen.island != null:
		for here in Players.spots():
			update(cm.gen, here)


func update(g: TerrainGen, here: Vector3) -> void:
	var p := Vector2(here.x, here.z)
	for key: String in _nodes.keys():
		var lc: LootContainer = _nodes[key]
		if Vector2(lc.position.x, lc.position.z).distance_to(p) > FAR and Players.all().all(func(q: Player) -> bool: return q.is_local or Vector2(lc.position.x - q.global_position.x, lc.position.z - q.global_position.z).length() > FAR):
			lc.queue_free()
			_nodes.erase(key)
	var when := period()
	var c := Vector2i((p / CELL).floor())
	for dx in range(-2, 3):
		for dz in range(-2, 3):
			var cell := c + Vector2i(dx, dz)
			var key := "%d,%d,%d" % [cell.x, cell.y, when]
			if _nodes.has(key) or _is_done(key):
				continue
			var at := spot(g, cell, when)
			if at != Vector2.INF and at.distance_to(p) < NEAR:
				_place(g, key, cell, at, when)


func _is_done(key: String) -> bool:
	var st: Variant = touched.get(key)
	return st is Dictionary and bool(st.get("searched", false)) and (st.get("items", []) as Array).is_empty()


func _place(g: TerrainGen, key: String, cell: Vector2i, at: Vector2, when: int) -> void:
	var lc := LootContainer.new()
	lc.kind = "flotsam"
	lc.node_id = "flotsam_" + key
	lc.loot_seed = hash([g.seed_value, cell, when, "flotsam box"])
	var level := g.water_level(at.x, at.y)
	lc.set_meta("level", level)
	lc.position = Vector3(at.x, level - SINK, at.y)
	lc.rotation = Vector3(0.09, float(posmod(lc.loot_seed, 628)) * 0.01, -0.07)
	if touched.has(key):
		lc.preset_state(touched[key])
	add_child(lc)
	lc.contents_changed.connect(_on_changed.bind(key))
	_nodes[key] = lc


func _on_changed(lc: LootContainer, key: String) -> void:
	if lc.searched:
		touched[key] = lc.save_state()


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var when := "," + str(period())
	var out := {}
	for key: String in touched:  # 지난 시기의 상자는 다시 나오지 않는다
		if key.ends_with(when):
			out[key] = (touched[key] as Dictionary).duplicate(true)
	return {"touched": out}


func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	touched.clear()
	for lc: LootContainer in _nodes.values():
		lc.queue_free()
	_nodes.clear()
	var t: Variant = d.get("touched")
	if t is Dictionary:
		for key: String in t:
			if t[key] is Dictionary:
				touched[key] = t[key]


# ---------------------------------------------------------------- 함께 하기(NetSites)

func net_parts() -> Dictionary:
	return save_state()["touched"]


func follow(key: String, d: Variant, _at: float) -> void:
	if not d is Dictionary:
		touched.erase(key)
		return
	touched[key] = d
	if _nodes.has(key):
		(_nodes[key] as LootContainer).follow(d)
