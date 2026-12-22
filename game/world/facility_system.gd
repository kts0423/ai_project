## 큰 시설의 상태(열린 월드의 "Facilities" 노드, 저장됨): 주둔 좀비와 비상 발전기.
## - 주둔 좀비: 시설마다 정해진 자리에 서 있다. 플레이어가 다가오면 세우고, 죽은 자리는 RESPAWN_DAYS 뒤에 다시 채운다.
## - 비상 발전기(군사시설): 수리 도구로 고쳐 시동을 걸면 정해진 시간 동안 사이렌이 울리며 좀비가 몰려온다. 버티면 무기고 셔터가 열린다(계속 열려 있음).
## - 발전소: 준비(연료·밸브)를 마치고 시동을 걸어 버티면 며칠 동안 돈다(run_days). 도는 동안 섬의 가로등이 모두 켜지고 전력 인입함이 전기를 낸다.
class_name FacilitySystem
extends Node

const PERSIST_KEY := "facilities"
const GROUP := "facility_system"
const TICK := 0.25
const RESPAWN_DAYS := 4
## 이 거리 안으로 오면 주둔 좀비를 세운다(좀비를 내리는 거리 110m보다 작게)
const SPAWN_RANGE := 85.0
## 다시 채울 때 플레이어 눈앞에 나타나지 않게
const SPAWN_MIN := 24.0
const POWER_OFF := "off"
const POWER_STARTING := "starting"
const POWER_ON := "on"

## 시설 id -> {power, left(남은 시동 시간), repaired, killed: {자리 번호: 죽은 날}, steps: {끝낸 준비}, until(멈출 때, 일)}
var states: Dictionary = {}
var _posts: Dictionary = {}  # 시설 id -> {자리 번호: Zombie}
var _left := 0.0
var _siren_left := 0.0
var _told := -1


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	_warm_up()


## 시설에만 있는 상자·차량 모델을 걷는 중이 아니라 시작할 때 읽어 둔다(한꺼번에 읽으면 약 20ms 끊김).
static func _warm_up() -> void:
	var defs: Dictionary = DataFiles.load_dict(FacilityGen.DATA_PATH)
	var kinds := {}
	for id: String in defs:
		if id.begins_with("_"):
			continue
		for v: Array in defs[id].get("vehicles", []):
			kinds[v[0]] = true
		for p: Array in defs[id].get("props", []):
			ModelLibrary.prop_parts(p[0])
		var types := {}
		for b: Dictionary in defs[id]["buildings"]:
			types[b["type"]] = true
		for t: String in types:
			var shape := FacilityShapes.build(t, 1, "warm_", Transform3D())
			for c: Dictionary in shape["containers"]:
				kinds[c["kind"]] = true
			for m: Dictionary in shape["mesh"].values():
				SurfaceMaterials.get_material(str(m.get("texture", "")), 0.0, m.get("tint", Color.WHITE))
	for k: String in kinds:
		if LootDB.has_container(k):
			ModelLibrary.container_parts(k, LootDB.container_def(k)["size"])


static func find(tree: SceneTree) -> FacilitySystem:
	return tree.get_first_node_in_group(GROUP) as FacilitySystem


func state_of(id: String) -> Dictionary:
	if not states.has(id):
		states[id] = {"power": POWER_OFF, "left": 0.0, "repaired": false, "killed": {}, "steps": {}, "until": 0.0}
	return states[id]


func power(id: String) -> String:
	return str(state_of(id)["power"])


func _physics_process(delta: float) -> void:
	var player := get_tree().get_first_node_in_group("player") as Player
	var gen := _gen()
	if player == null or gen == null:
		return
	for f: Dictionary in gen.facilities():
		if power(f["id"]) == POWER_STARTING:
			_run_startup(f, player, delta)
	_left -= delta
	if _left > 0.0:
		return
	_left = TICK
	for f: Dictionary in gen.facilities():
		_check_run_out(f)
		_keep_garrison(f, player)


func _gen() -> TerrainGen:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null else null


func _spawner() -> ZombieSpawner:
	return get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner


# ---------------------------------------------------------------- 주둔 좀비

func _keep_garrison(f: Dictionary, player: Player) -> void:
	var sp := _spawner()
	if sp == null or not sp.enabled:
		return
	var id: String = f["id"]
	var posts: Dictionary = _posts.get_or_add(id, {})
	var killed: Dictionary = state_of(id)["killed"]
	for k: String in posts.keys():
		var z: Zombie = posts[k]
		if z.post != _post_key(id, k):  # 멀어져 내려갔거나 다른 데 다시 쓰임
			posts.erase(k)
		elif z.is_dead():
			killed[k] = WorldTime.day
			posts.erase(k)
	var here := Vector2(player.global_position.x, player.global_position.z)
	if here.distance_to(f["center"]) > SPAWN_RANGE + (f["lhalf"] as Vector2).length():
		return
	var list: Array = f["def"].get("residents", [])
	for i in list.size():
		var k := str(i)
		if posts.has(k):
			continue
		if killed.has(k):
			if WorldTime.day - int(killed[k]) < RESPAWN_DAYS:
				continue
		var at := FacilityGen.to_world(f, Vector2(list[i][1], list[i][2]))
		var d := here.distance_to(at)
		if d > SPAWN_RANGE or d < SPAWN_MIN:
			continue
		var p := Vector3(at.x, f["pad_h"], at.y)
		var chunk := (get_tree().get_first_node_in_group("chunk_manager") as ChunkManager).chunk_at(p)
		if chunk == null or not chunk.is_nav_synced():
			continue
		var on_nav := NavigationServer3D.region_get_closest_point(chunk.nav_region.get_rid(), p)
		if on_nav.distance_to(p) > 3.0:
			continue
		if sp.active_count() >= sp.hard_cap:
			return
		var z := sp.spawn(str(list[i][0]), on_nav + Vector3.UP * 0.05)
		z.post = _post_key(id, k)
		posts[k] = z
		killed.erase(k)
		return  # 한 번에 하나씩(끊김 방지)


static func _post_key(id: String, k: String) -> String:
	return "%s#%s" % [id, k]


## 지금 서 있는 주둔 좀비 수(시험·점검용).
func garrison_count(id: String) -> int:
	return (_posts.get(id, {}) as Dictionary).size()


# ---------------------------------------------------------------- 비상 발전기

func power_cfg(f: Dictionary) -> Dictionary:
	return f["def"]["power"]


## 시동을 건다. 이미 돌고 있으면 false.
func start_generator(id: String) -> bool:
	var st := state_of(id)
	if st["power"] != POWER_OFF:
		return false
	var f := _facility(id)
	if f.is_empty():
		return false
	st["power"] = POWER_STARTING
	st["repaired"] = true
	st["left"] = float(power_cfg(f)["seconds"])
	_siren_left = 0.0
	_told = -1
	EventBus.facility_power_changed.emit(id, POWER_STARTING)
	EventBus.notification.emit(L.t(str(power_cfg(f)["texts"]["start"])) % int(st["left"]))
	return true


## 아직 안 한 준비 [{id, name, needs}].
func missing_steps(id: String) -> Array:
	var f := _facility(id)
	if f.is_empty():
		return []
	return (power_cfg(f).get("steps", []) as Array).filter(func(s: Dictionary) -> bool: return not has_step(id, s["id"]))


func has_step(id: String, step: String) -> bool:
	return bool((state_of(id)["steps"] as Dictionary).get(step, false))


## 준비에 드는 물건 {아이템: 수}.
func step_needs(id: String, step: String) -> Dictionary:
	var f := _facility(id)
	if not f.is_empty():
		for s: Dictionary in power_cfg(f).get("steps", []):
			if s["id"] == step:
				return s.get("needs", {})
	return {}


func do_step(id: String, step: String) -> void:
	state_of(id)["steps"][step] = true
	EventBus.facility_power_changed.emit(id, power(id))


## 지금(일 단위, 시각 포함).
static func now_days() -> float:
	return WorldTime.day + WorldTime.hour / 24.0


## 연료가 떨어진 발전소를 세운다. 다음에는 준비부터 다시 해야 한다.
func _check_run_out(f: Dictionary) -> void:
	var st := state_of(f["id"])
	if st["power"] != POWER_ON or not power_cfg(f).has("run_days") or now_days() < float(st["until"]):
		return
	st["power"] = POWER_OFF
	st["steps"] = {}
	EventBus.facility_power_changed.emit(f["id"], POWER_OFF)
	EventBus.notification.emit(L.t(str(power_cfg(f)["texts"]["end"])))


## 섬 전력망에 전기가 들어오는지(발전소가 도는지).
func grid_on() -> bool:
	return grid_days_left() > 0.0


## 전력망이 앞으로 며칠 더 도는지(안 돌면 0).
func grid_days_left() -> float:
	var gen := _gen()
	if gen != null:
		for f: Dictionary in gen.facilities():
			if power_cfg(f).has("run_days") and power(f["id"]) == POWER_ON:
				return maxf(float(state_of(f["id"])["until"]) - now_days(), 0.0)
	return 0.0


func _facility(id: String) -> Dictionary:
	var gen := _gen()
	if gen != null:
		for f: Dictionary in gen.facilities():
			if f["id"] == id:
				return f
	return {}


## 발전기 자리(월드).
func generator_position(f: Dictionary) -> Vector3:
	for b: Dictionary in f["def"]["buildings"]:
		if b["type"] == str(power_cfg(f).get("at", "generator")):
			var w := FacilityGen.to_world(f, Vector2(b["pos"][0], b["pos"][1]))
			return Vector3(w.x, f["pad_h"], w.y)
	return Vector3(f["center"].x, f["pad_h"], f["center"].y)


func _run_startup(f: Dictionary, player: Player, delta: float) -> void:
	var id: String = f["id"]
	var st := state_of(id)
	var pc := power_cfg(f)
	var at := generator_position(f)
	if player.stats.dead or player.global_position.distance_to(at) > float(pc["leave_distance"]):
		st["power"] = POWER_OFF
		EventBus.facility_power_changed.emit(id, POWER_OFF)
		EventBus.notification.emit(L.t(str(pc["texts"]["stop"])))
		return
	var total := float(pc["seconds"])
	var before := total - float(st["left"])
	st["left"] = float(st["left"]) - delta
	var after := total - float(st["left"])
	for w: Array in pc["waves"]:  # [초, {종류: 수}]
		if float(w[0]) >= before and float(w[0]) < after:
			_send_wave(at, w[1], player)
	_siren_left -= delta
	if _siren_left <= 0.0:
		_siren_left = 4.0
		Sfx.play("siren", at + Vector3.UP * 3.0)
		EventBus.noise_emitted.emit(at, float(pc["noise"]))
	var sec := ceili(float(st["left"]))
	if sec != _told and sec > 0 and (sec % 15 == 0 or sec == 5):
		_told = sec
		EventBus.notification.emit(L.t(str(pc["texts"]["tick"])) % sec)
	if float(st["left"]) <= 0.0:
		st["power"] = POWER_ON
		st["left"] = 0.0
		if pc.has("run_days"):
			st["until"] = now_days() + float(pc["run_days"])
		EventBus.facility_power_changed.emit(id, POWER_ON)
		EventBus.notification.emit(L.t(str(pc["texts"]["done"])))


func _send_wave(at: Vector3, types: Dictionary, player: Player) -> void:
	var sp := _spawner()
	if sp == null:
		return
	for t: String in types:
		for i in int(types[t]):
			var z := sp.try_spawn_ring(at, 26.0, 42.0, t)
			if z == null:
				continue
			z.hunting = true
			z.last_known_pos = player.global_position


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	return {"states": states.duplicate(true)}


## 시설이 없던 때(v0.43 이전)의 저장: 모두 처음 상태.
func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	states = {}
	_posts = {}
	var s: Variant = d.get("states", {})
	if typeof(s) == TYPE_DICTIONARY:
		for id: String in s:
			var e: Variant = s[id]
			if typeof(e) != TYPE_DICTIONARY:
				continue
			var st := state_of(id)
			st["power"] = str(e.get("power", POWER_OFF)) if str(e.get("power", "")) in [POWER_OFF, POWER_STARTING, POWER_ON] else POWER_OFF
			st["left"] = maxf(float(e.get("left", 0.0)), 0.0)
			st["repaired"] = bool(e.get("repaired", false))
			st["until"] = float(e.get("until", 0.0))
			if typeof(e.get("steps")) == TYPE_DICTIONARY:
				for k: String in e["steps"]:
					st["steps"][k] = bool(e["steps"][k])
			if typeof(e.get("killed")) == TYPE_DICTIONARY:
				for k: String in e["killed"]:
					st["killed"][k] = int(e["killed"][k])
	_relink.call_deferred()
	for id: String in states:
		EventBus.facility_power_changed.emit(id, power(id))
	if states.is_empty():
		EventBus.facility_power_changed.emit("", POWER_OFF)


## 저장에서 되살아난 주둔 좀비를 다시 제자리와 잇는다(두 번 세우지 않게).
func _relink() -> void:
	var sp := _spawner()
	if sp == null:
		return
	for z in sp.get_active():
		var parts := z.post.split("#")
		if parts.size() == 2:
			(_posts.get_or_add(parts[0], {}) as Dictionary)[parts[1]] = z
