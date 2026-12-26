## 동물을 풀어 놓고 거두는 곳(열린 월드의 "Animals" 노드, 저장됨).
## 플레이어 둘레의 보이지 않는 먼 곳에, 그 땅(바이옴)에 맞는 무리를 이따금 세운다. 몸은 다시 쓴다.
## 한 번이라도 탔거나 안장을 얹은 말은 멀어지면 자리만 기억했다가(stable) 돌아가면 그 자리에 다시 세운다.
class_name AnimalSystem
extends Node3D

const GROUP := "animal_system"
const PERSIST_KEY := "animals"
const DETAIL_SEC := 0.25
const FUR_BUDGET := 4
const FUR_DISTANCE := 15.0
const SHADOW_BUDGET := 8
const SHADOW_DISTANCE := 28.0
const HOLD_RANGE := 100.0  # 기억해 둔 말을 다시 세우는 거리

@export var enabled := true
## 시험이 동물 없이 돌게 할 때 끈다
static var allowed := true

var stable: Array = []  # 멀리 두고 온 내 말들의 저장 상태
var _pool: Array[Animal] = []
var _next_herd := 1
var _wait: Dictionary = {}  # 종류 -> 다음 무리까지 남은 시간
var _left := 0.0
var _detail_left := 0.0
var _rng := RandomNumberGenerator.new()


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	EventBus.noise_emitted.connect(_on_noise)


static func find(tree: SceneTree) -> AnimalSystem:
	return tree.get_first_node_in_group(GROUP) as AnimalSystem


## 살아 있는 동물들. type이 있으면 그 종류만.
func active(type := "") -> Array[Animal]:
	var out: Array[Animal] = []
	for a in _pool:
		if a.is_active() and not a.is_dead() and (type == "" or a.type_id == type):
			out.append(a)
	return out


## 내 말들이 있는 곳(지도 표시).
func owned_horses() -> Array[Vector3]:
	var out: Array[Vector3] = []
	for a in active("horse"):
		if a.ride.owned:
			out.append(a.global_position)
	for d: Dictionary in stable:
		out.append(_pos_of(d))
	return out


func _physics_process(delta: float) -> void:
	var spots := Players.spots()
	if spots.is_empty():
		return
	_detail_left -= delta
	if _detail_left <= 0.0:
		_detail_left = DETAIL_SEC
		if Net.is_guest():  # 누가 언제 나타날지는 방장이 정한다
			_update_detail(spots[0])
			return
		_clean_up(spots)
		_update_detail(spots[0])
		_bring_back(spots)
	if Net.is_guest():
		return
	var parties := Players.leaders().filter(func(p: Player) -> bool: return not p.stats.dead)
	if not (enabled and allowed) or parties.is_empty():
		return
	for id: String in _wait.keys():
		_wait[id] -= delta
	_left -= delta
	if _left <= 0.0:
		_left = float(AnimalDB.spawn_cfg()["interval"])
		for p: Player in parties:
			try_spawn(p)


func _clean_up(spots: PackedVector3Array) -> void:
	var far := float(AnimalDB.spawn_cfg()["despawn_distance"])
	for a in _pool:
		if not a.is_active():
			continue
		if a.is_dead():
			if a.corpse_left <= 0.0 or Players.gap(spots, a.global_position) > far:
				a.deactivate()
		elif a.is_ridden():
			continue
		elif Players.gap(spots, a.global_position) > far or a.global_position.y < -300.0:
			if a.ride != null and a.ride.owned:
				stable.append(a.save_state())
			a.deactivate()


## 두고 온 말 곁으로 돌아가면 다시 세운다(땅이 준비된 뒤).
func _bring_back(spots: PackedVector3Array) -> void:
	for i in stable.size():
		var d: Dictionary = stable[i]
		var at := _pos_of(d)
		if Players.gap(spots, at) < HOLD_RANGE and _land_ready(at):
			stable.remove_at(i)
			_restore(d)
			return


## 가까운 몇 마리만 그림자와 털을 그린다.
func _update_detail(here: Vector3) -> void:
	var near: Array = []
	for a in _pool:
		if a.is_active():
			near.append([a.global_position.distance_to(here), a])
	near.sort_custom(func(x: Array, y: Array) -> bool: return x[0] < y[0])
	var fur := 0
	for i in near.size():
		var a := near[i][1] as Animal
		var d: float = near[i][0]
		var hairy: bool = a.cfg.get("fur", false) and d < FUR_DISTANCE and fur < FUR_BUDGET
		if hairy:
			fur += 1
		a.figure.set_detail(i < SHADOW_BUDGET and d < SHADOW_DISTANCE, str(Settings.get_value("quality")) if hairy else "")


# ---------------------------------------------------------------- 무리 세우기

## 한 무리를 세워 본다. 세운 수.
func try_spawn(player: Player) -> int:
	var c := AnimalDB.spawn_cfg()
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null or cm.gen == null or not cm.gen.atlas.basement_at(player.global_position).is_empty() or _near(active(), player.global_position).size() >= int(c["max_wild"]):
		return 0
	var at: Variant = _pick_spot(player, cm)
	if at == null:
		return 0
	var type := pick_type(cm.gen.biome((at as Vector3).x, (at as Vector3).z), player, at)
	return spawn_group(type, at) if type != "" else 0


## 여럿이 떨어져 다니면 그 둘레의 짐승만 센다(한 무리면 모두).
func _near(list: Array[Animal], at: Vector3) -> Array[Animal]:
	if Players.leaders().size() < 2:
		return list
	return list.filter(func(a: Animal) -> bool: return a.global_position.distance_to(at) < float(AnimalDB.spawn_cfg()["despawn_distance"]))


## 이 땅에 나올 수 있는 종류 가운데 하나("" = 없음).
func pick_type(biome: String, player: Player, at: Vector3) -> String:
	var c := AnimalDB.spawn_cfg()
	var weights := {}
	for id: String in AnimalDB.types():
		var t := AnimalDB.get_type(id)
		var s: Dictionary = t["spawn"]
		var w := float((s["biomes"] as Dictionary).get(biome, 0.0))
		if w <= 0.0 or float(_wait.get(id, 0.0)) > 0.0 or _wild_count(id, at) >= int(s["max"]):
			continue
		if t["mood"] in ["hunter", "warner"] and WorldTime.day <= int(c["calm_days"]) and Vector2(at.x - player.waking.spawn_position.x, at.z - player.waking.spawn_position.z).length() < float(c["calm_radius"]):
			continue  # 첫날 시작한 곳 둘레에는 맹수가 없다
		weights[id] = w * (float(s.get("night", 1.0)) if WorldTime.is_night() else 1.0)
	return TerrainGen.pick_weighted(_rng, weights) if not weights.is_empty() else ""


## at 둘레에 이미 있는 이 종류의 수.
func _wild_count(type: String, at: Vector3) -> int:
	var n := 0
	for a in _near(active(type), at):
		if a.ride == null or not a.ride.owned:
			n += 1
	return n


## 무리 둘레의 자리: 멀고, 걸을 수 있고, 마을·시설·거점·기지가 아니고, 바로 앞에서 불쑥 나타나지 않는 곳.
func _pick_spot(player: Player, cm: ChunkManager) -> Variant:
	var c := AnimalDB.spawn_cfg()
	var here := player.global_position
	for attempt in 6:
		var a := _rng.randf() * TAU
		var r := _rng.randf_range(float(c["min_distance"]), float(c["max_distance"]))
		var p := here + Vector3(cos(a), 0, sin(a)) * r
		p.y = cm.gen.height(p.x, p.z)
		if not _land_ready(p):
			continue
		var on := ground_at(p)
		if Vector2(on.x - p.x, on.z - p.z).length() > 4.0 or absf(on.y - cm.gen.height(on.x, on.z)) > 1.5:
			continue
		if Players.distance(on) < float(c["min_distance"]) * 0.85 or not is_wild_place(cm.gen, on):
			continue
		var to := on - here
		if r < 68.0 and to.normalized().dot(player.get_aim_direction()) > 0.4 and not AreaHit.is_covered(get_world_3d().direct_space_state, player.get_eye_position(), on + Vector3.UP):
			continue
		return on
	return null


func is_wild_place(gen: TerrainGen, p: Vector3) -> bool:
	if gen.atlas.in_town(p.x, p.z) or not gen.atlas.facility_at(p.x, p.z, 25.0).is_empty() or not gen.atlas.station_at(p.x, p.z, 15.0).is_empty() or SafeZone.covers(gen, p):
		return false
	if gen.water_level(p.x, p.z) > p.y:
		return false
	var clear := float(AnimalDB.spawn_cfg()["base_clear"])
	for s in get_tree().get_nodes_in_group("structures"):
		if (s as Node3D).global_position.distance_to(p) < clear:
			return false
	return true


func spawn_group(type: String, at: Vector3) -> int:
	var s: Dictionary = AnimalDB.get_type(type)["spawn"]
	var n := mini(_rng.randi_range(int(s["group"][0]), int(s["group"][1])), int(s["max"]) - _wild_count(type, at))
	if type == "wolf" and WorldTime.is_night():
		n = mini(maxi(n, 3), int(s["max"]) - _wild_count(type, at))
	if s.has("early") and WorldTime.day <= int(s["early"][0]):  # 창 하나로 다니는 첫 며칠에는 작은 무리만
		n = mini(n, int(s["early"][1]))
	_wait[type] = float(s["every"]) * _rng.randf_range(0.7, 1.3)
	_next_herd += 1
	for i in n:
		var a := TAU * i / maxi(n, 1)
		var p := ground_at(at + Vector3(cos(a), 0, sin(a)) * (0.0 if i == 0 else 3.0))
		spawn(type, p + Vector3.UP * 0.05, _next_herd)
	return maxi(n, 0)


## 한 마리 세운다(쉬는 몸이 있으면 다시 쓴다).
func spawn(type: String, pos: Vector3, herd := 0, seed_value := 0, model := "") -> Animal:
	var a: Animal = null
	for c in _pool:
		if not c.is_active() and (a == null or c.type_id == type):
			a = c
	if a == null:
		a = Animal.new()
		a.position = to_local(pos) if is_inside_tree() else pos
		add_child(a)
		_pool.append(a)
	if herd == 0:
		_next_herd += 1
		herd = _next_herd
	a.activate(type, pos, herd, seed_value if seed_value != 0 else _rng.randi(), model)
	return a


# ---------------------------------------------------------------- 땅

func _land_ready(p: Vector3) -> bool:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null:
		return true
	var chunk := cm.chunk_at(p)
	return chunk != null and chunk.is_nav_synced()


## 가장 가까운 걸을 수 있는 점. 그 점이 든 청크만 본다(지도 전체를 훑으면 느리다).
func ground_at(p: Vector3) -> Vector3:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:
		p.y = cm.gen.height(p.x, p.z)
		var chunk := cm.chunk_at(p)
		return NavigationServer3D.region_get_closest_point(chunk.nav_region.get_rid(), p) if chunk != null and chunk.is_nav_synced() else p
	var map := get_world_3d().navigation_map
	return NavigationServer3D.map_get_closest_point(map, p) if NavigationServer3D.map_get_iteration_id(map) > 0 else p


## 맹수가 다가가지 않는 곳: 안전 거점, 타오르는 모닥불 곁.
func is_off_limits(p: Vector3) -> bool:
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	if fs != null and fs.warmth_at(p) > Animal.FIRE_FEAR:
		return true
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm != null and SafeZone.covers(cm.gen, p)


func _on_noise(pos: Vector3, radius: float) -> void:
	if radius < 18.0 or Net.is_guest():
		return
	for a in active():
		a.hear(pos, radius)


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var list: Array = []
	for a in _pool:
		if a.is_active() and not (a.is_dead() and a.corpse_left <= 0.0):
			list.append(a.save_state())
	return {"animals": list, "stable": stable.duplicate(true)}


## 동물이 없던 때(v0.55 이전)의 저장.
func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	for a in _pool:
		a.deactivate()
	stable.clear()
	_wait.clear()
	var far: Variant = d.get("stable")
	if far is Array:
		for e: Variant in far:
			if _is_saved(e):
				stable.append(e)
	var list: Variant = d.get("animals")
	if not list is Array:
		return
	for e: Variant in list:
		if not _is_saved(e):
			continue
		_next_herd = maxi(_next_herd, int(e.get("herd", 0)))
		var a := _restore(e)
		if bool(e.get("ridden", false)) and a.ride != null:
			_remount.call_deferred(a)


func _is_saved(e: Variant) -> bool:
	if not e is Dictionary or AnimalDB.get_type(str(e.get("type", ""))).is_empty():
		return false
	var at: Variant = e.get("position")
	return at is Array and (at as Array).size() == 3


static func _pos_of(d: Dictionary) -> Vector3:
	var at: Array = d["position"]
	return Vector3(at[0], at[1], at[2])


func _restore(d: Dictionary) -> Animal:
	var a := spawn(str(d["type"]), _pos_of(d) + Vector3.UP * 0.05, int(d.get("herd", 0)), 0, str(d.get("model", "")))
	a.load_state(d)
	return a


## 탄 채로 저장했으면 모두 불러온 다음 다시 태운다.
func _remount(horse: Animal) -> void:
	var player := Players.me()
	if player != null and horse.is_active() and not horse.is_dead() and player.global_position.distance_to(horse.global_position) < 4.0:
		horse.ride.mount(player)
