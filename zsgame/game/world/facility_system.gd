## 큰 시설의 상태(열린 월드의 "Facilities" 노드, 저장됨): 주둔 좀비(지하철역·터널 포함)와 비상 발전기.
## - 주둔 좀비: 시설마다 정해진 자리에 서 있다. 플레이어가 다가오면 세우고, 죽은 자리는 RESPAWN_DAYS 뒤에 다시 채운다.
## - 비상 발전기(군사시설): 수리 도구로 고쳐 시동을 걸면 정해진 시간 동안 사이렌이 울리며 좀비가 몰려온다. 버티면 무기고 셔터가 열린다(계속 열려 있음).
## - 발전소: 준비(연료·밸브)를 마치고 시동을 걸어 버티면 며칠 동안 돈다(run_days). 도는 동안 섬의 가로등이 모두 켜지고 전력 인입함이 전기를 낸다.
## - 산업단지: 원료를 넣고 송풍 밸브를 열어 고로를 돌리면 철판이 쏟아진다(yield). 대도시: 은행 금고에 드릴을 달아 버티면 문이 열린다.
## - 노천 광산: 거대 굴착기는 정해진 시간 없이 연료가 있는 동안 돈다(DigWork).
## - 연구시설: 카드로 문을 열고(준비 "keep" = 다시 멈춰도 남음) 비상 전원을 켠 뒤, 시료를 넣고 배양을 버티면 백신이 나온다(yield).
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
## 버티기 때 좀비가 나오는 자리와 플레이어 사이 최소 거리
const GATE_MIN := 7.0
## 지하철역의 좀비를 세우는 거리(역은 길가에 있어 지나칠 때마다 세우지 않게)
const STATION_RANGE := 48.0
## 작은 볼거리의 좀비를 세우는 거리
const PLACE_RANGE := 62.0
## 터널 좀비 자리의 상태 이름
const TUNNEL_ID := "metro_tunnel"
## 이 준비를 마치면 시설 천장등이 켜진다
const LIGHTS_STEP := "breaker"
const POWER_OFF := "off"
const POWER_STARTING := "starting"
const POWER_ON := "on"

## 시설 id -> {power, left(남은 시동 시간), repaired, killed: {자리 번호: 죽은 날}, steps: {끝낸 준비}, until(멈출 때, 일), yield(꺼내 가지 않은 결과물 수), ran(한 번이라도 돌았는지)}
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
			_note_kinds(shape, kinds)
		for i in (Underground.summary(defs[id]).get("levels", []) as Array).size():
			_note_kinds(Underground.build_level(defs[id], i, 1, "warm_", Transform3D()), kinds)
	for kind: String in PlaceGen.kinds():
		var def: Dictionary = PlaceGen.kinds()[kind]
		for v: Array in def["vehicles"]:
			kinds[v[0]] = true
		for p: Array in def["props"]:
			ModelLibrary.prop_parts(p[0])
		for e: Array in def.get("cave", {}).get("fill", []):
			if e[0] == "box":
				kinds[e[1]] = true
			elif e[0] == "ore":
				ResourceNode.visual_variants(e[1])
		for b: Dictionary in def["buildings"]:
			_note_kinds(FacilityShapes.build(b["type"], 1, "warm_", Transform3D()), kinds)
	kinds["stash"] = true
	var metro := MetroMap.station_def("")
	_note_kinds(FacilityShapes.build("metro_entrance", 1, "warm_", Transform3D()), kinds)
	for i in (Underground.summary(metro).get("levels", []) as Array).size():
		_note_kinds(Underground.build_level(metro, i, 1, "warm_", Transform3D()), kinds)
	for r: String in MetroMap.cfg()["rooms"]:
		for e: Array in MetroMap.cfg()["rooms"][r].get("loot", []) if not r.begins_with("_") else []:
			kinds[e[0]] = true
	for k: String in kinds:
		if LootDB.has_container(k):
			ModelLibrary.container_parts(k, LootDB.container_def(k)["size"])


static func _note_kinds(shape: Dictionary, kinds: Dictionary) -> void:
	for c: Dictionary in shape["containers"]:
		kinds[c["kind"]] = true
	for m: Dictionary in shape["mesh"].values():
		SurfaceMaterials.get_material(str(m.get("texture", "")), 0.0, m.get("tint", Color.WHITE))


static func find(tree: SceneTree) -> FacilitySystem:
	return tree.get_first_node_in_group(GROUP) as FacilitySystem


func state_of(id: String) -> Dictionary:
	if not states.has(id):
		states[id] = {"power": POWER_OFF, "left": 0.0, "repaired": false, "killed": {}, "steps": {}, "until": 0.0, "yield": 0, "ran": false}
	return states[id]


func power(id: String) -> String:
	return str(state_of(id)["power"])


func _physics_process(delta: float) -> void:
	var gen := _gen()
	var spots := Players.spots()
	if spots.is_empty() or gen == null:
		return
	if Net.is_guest():
		_count_down(delta)
		return
	for f: Dictionary in gen.atlas.facilities():
		if power(f["id"]) == POWER_STARTING:
			if DigWork.is_dig(f):
				DigWork.run(self, f, Players.nearest(generator_position(f)), delta)
			else:
				_run_startup(f, Players.nearest(generator_position(f)), delta)
	_left -= delta
	if _left > 0.0:
		return
	_left = TICK
	for f: Dictionary in gen.atlas.facilities():
		_check_run_out(f)
		_keep_garrison(f, spots)
	for s: Dictionary in gen.atlas.metro_stations():
		_keep_garrison(s, spots, STATION_RANGE)
	for p: Dictionary in gen.atlas.places():
		_keep_garrison(p, spots, PLACE_RANGE)
	for x: Dictionary in ExtraSites.all(get_tree()):
		_keep_garrison(x, spots)
	_keep_tunnel(gen, spots)


func _gen() -> TerrainGen:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null else null


func _spawner() -> ZombieSpawner:
	return get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner


# ---------------------------------------------------------------- 주둔 좀비

## spots = 사람들이 선 자리. 누구 하나라도 가까우면 세운다.
func _keep_garrison(f: Dictionary, spots: PackedVector3Array, reach := SPAWN_RANGE) -> void:
	if Players.flat_gap(spots, f["center"]) > reach + (f["lhalf"] as Vector2).length():
		_note_losses(f["id"])
		return
	var list: Array = []
	for r: Array in f.get("residents", f["def"].get("residents", [])):
		var at := FacilityGen.to_world(f, Vector2(r[1], r[2]))
		list.append([r[0], Vector3(at.x, float(f["pad_h"]) + (float(r[3]) if r.size() > 3 else 0.0), at.y)])  # 넷째 값 = 지하 높이
	_keep_posts(f["id"], list + _more_posts(list, f), spots, dark_line(f))


## 여럿이 함께 오면 자리마다 고르게 몇 마리를 더 세운다. 셋째 값 = 곁에 설 원래 자리의 번호. 보스 자리는 늘리지 않는다.
static func _more_posts(list: Array, f: Dictionary) -> Array:
	var people := PartyScale.near(Vector3(f["center"].x, float(f["pad_h"]), f["center"].y), SPAWN_RANGE + (f["lhalf"] as Vector2).length())
	var common := range(list.size()).filter(func(i: int) -> bool: return not bool(ZombieDB.get_type(str(list[i][0])).get("boss", false)))
	var n := mini(common.size(), roundi(common.size() * (PartyScale.of("garrison", people) - 1.0)))
	var out: Array = []
	for j in n:
		var i: int = common[j * common.size() / n]
		out.append([list[i][0], (list[i][1] as Vector3) + Vector3(1.3, 0, 0).rotated(Vector3.UP, i * 2.4), i])
	return out


## 이 높이보다 아래면 낮에도 어둡다(동굴만. 연구시설과 지하철은 전등이 있다).
static func dark_line(f: Dictionary) -> float:
	return float(f["pad_h"]) - Underground.BELOW if f.has("cave") else -INF


## 터널과 옆방의 좀비: 지하철 안에 사람이 있을 때만 세운다.
func _keep_tunnel(gen: TerrainGen, spots: PackedVector3Array) -> void:
	var m := gen.atlas.metro()
	if m == null:
		return
	var inside: PackedVector3Array = []
	for p in spots:
		if not m.space_at(p, 4.0).is_empty() or MetroMap.sees_tracks(gen, p):
			inside.append(p)
	if inside.is_empty():
		_note_losses(TUNNEL_ID)
		return
	_keep_posts(TUNNEL_ID, m.posts, inside)


## 죽었거나 내려간 좀비의 자리를 정리한다.
func _note_losses(id: String) -> Dictionary:
	var posts: Dictionary = _posts.get_or_add(id, {})
	for k: String in posts.keys():
		var z: Zombie = posts[k]
		if z.post != _post_key(id, k):  # 멀어져 내려갔거나 다른 데 다시 쓰임
			posts.erase(k)
		elif z.is_dead():
			state_of(id)["killed"][k] = WorldTime.day
			posts.erase(k)
	return posts


## list = [[종류, 자리(월드), (더 세우는 자리면) 원래 자리의 번호], …]. 가까운 빈자리에 하나씩 세운다.
func _keep_posts(id: String, list: Array, spots: PackedVector3Array, dark := -INF) -> void:
	var sp := _spawner()
	if sp == null or not sp.enabled:
		return
	var posts := _note_losses(id)
	var killed: Dictionary = state_of(id)["killed"]
	for i in list.size():
		var k := str(i)
		if list[i].size() > 2:  # 함께 온 사람 수만큼 더 세우는 자리: 원래 자리가 이미 비워졌으면 세우지 않는다
			k = "%d+" % int(list[i][2])
			if killed.has(str(list[i][2])):
				continue
		if posts.has(k):
			continue
		if killed.has(k):
			if WorldTime.day - int(killed[k]) < RESPAWN_DAYS:
				continue
		var p: Vector3 = list[i][1]
		var d := Players.flat_gap(spots, Vector2(p.x, p.z))
		if d > SPAWN_RANGE or d < SPAWN_MIN:
			continue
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
		z.dark_below = dark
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


## 비상 발전기가 이 시설의 장치인가. 대도시 검문소의 발전기처럼 다른 장치(은행 드릴)로 도는 곳에서는 장식일 뿐이다.
func runs_on_generator(id: String) -> bool:
	var f := facility(id)
	return not f.is_empty() and str(power_cfg(f).get("at", "generator")) == "generator" and (power_cfg(f).get("steps", []) as Array).is_empty()


## 시동을 건다. 이미 돌고 있으면 false.
func start_generator(id: String) -> bool:
	var st := state_of(id)
	if st["power"] != POWER_OFF:
		return false
	var f := facility(id)
	if f.is_empty() or DigWork.is_dig(f):
		return false
	st["power"] = POWER_STARTING
	st["repaired"] = true
	st["left"] = float(power_cfg(f)["seconds"])
	_siren_left = 0.0
	_told = -1
	EventBus.facility_power_changed.emit(id, POWER_STARTING)
	Players.tell_all(func(_p: Player) -> String: return L.t(str(power_cfg(f)["texts"]["start"])) % int(st["left"]))
	return true


## 아직 안 한 준비 [{id, name, needs}].
func missing_steps(id: String) -> Array:
	var f := facility(id)
	if f.is_empty():
		return []
	return (power_cfg(f).get("steps", []) as Array).filter(func(s: Dictionary) -> bool: return not has_step(id, s["id"]))


func has_step(id: String, step: String) -> bool:
	return bool((state_of(id)["steps"] as Dictionary).get(step, false))


func _step_def(id: String, step: String) -> Dictionary:
	var f := facility(id)
	if not f.is_empty():
		for s: Dictionary in power_cfg(f).get("steps", []):
			if s["id"] == step:
				return s
	return {}


## 준비에 드는 물건 {아이템: 수}.
func step_needs(id: String, step: String) -> Dictionary:
	return _step_def(id, step).get("needs", {})


func step_name(id: String, step: String) -> String:
	return str(_step_def(id, step).get("name", ""))


## 조작대에 뜨는 글.
func lever_text(id: String) -> String:
	var f := facility(id)
	return str(power_cfg(f)["texts"].get("lever", "")) if not f.is_empty() else ""


## 꺼내 갈 수 있는 결과물(백신) 수.
func yield_left(id: String) -> int:
	return int(state_of(id)["yield"])


## 결과물 아이템. 없는 시설이면 "".
func yield_item(id: String) -> String:
	var f := facility(id)
	return str(power_cfg(f).get("yield", {}).get("item", "")) if not f.is_empty() else ""


## 결과물 통에 뜨는 글(%d = 남은 수).
func yield_text(id: String) -> String:
	var f := facility(id)
	return str(power_cfg(f).get("yield", {}).get("text", "[E] 백신 꺼내기 (%d개)")) if not f.is_empty() else ""


func take_yield(id: String, n: int) -> void:
	state_of(id)["yield"] = maxi(yield_left(id) - n, 0)
	EventBus.facility_power_changed.emit(id, power(id))


## 한 번이라도 끝까지 돌렸는지.
func has_run(id: String) -> bool:
	return bool(state_of(id)["ran"])


func do_step(id: String, step: String) -> void:
	state_of(id)["steps"][step] = true
	EventBus.facility_power_changed.emit(id, power(id))
	var done := str(_step_def(id, step).get("done", ""))
	if not done.is_empty():
		Players.tell_all(func(_p: Player) -> String: return L.t(done))


## 지금(일 단위, 시각 포함).
static func now_days() -> float:
	return WorldTime.day + WorldTime.hour / 24.0


## 다 돈 시설을 세운다. 다음에는 준비부터 다시 해야 한다("keep"인 준비는 남는다).
func _check_run_out(f: Dictionary) -> void:
	var st := state_of(f["id"])
	if st["power"] != POWER_ON or not power_cfg(f).has("run_days") or now_days() < float(st["until"]):
		return
	st["power"] = POWER_OFF
	_drop_steps(f)
	EventBus.facility_power_changed.emit(f["id"], POWER_OFF)
	Players.tell_all(func(_p: Player) -> String: return L.t(str(power_cfg(f)["texts"]["end"])))


## 섬 전력망에 전기가 들어오는지(발전소가 도는지).
func grid_on() -> bool:
	return grid_days_left() > 0.0


## 전력망이 앞으로 며칠 더 도는지(안 돌면 0).
func grid_days_left() -> float:
	var gen := _gen()
	if gen != null:
		for f: Dictionary in gen.atlas.facilities():
			if bool(power_cfg(f).get("grid", false)) and power(f["id"]) == POWER_ON:
				return maxf(float(state_of(f["id"])["until"]) - now_days(), 0.0)
	return 0.0


func facility(id: String) -> Dictionary:
	var gen := _gen()
	if gen != null:
		for f: Dictionary in gen.atlas.facilities():
			if f["id"] == id:
				return f
	return {}


## 발전기 자리(월드).
func generator_position(f: Dictionary) -> Vector3:
	if power_cfg(f).has("pos"):  # 지하에 있는 장치: [x, 높이, z]
		var p: Array = power_cfg(f)["pos"]
		return (f["xform"] as Transform3D) * Vector3(p[0], p[1], p[2])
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
		Players.tell_all(func(_p: Player) -> String: return L.t(str(pc["texts"]["stop"])))
		return
	var total := float(pc["seconds"])
	var before := total - float(st["left"])
	st["left"] = float(st["left"]) - delta
	var after := total - float(st["left"])
	for w: Array in pc["waves"]:  # [초, {종류: 수}]
		if float(w[0]) >= before and float(w[0]) < after:
			send_wave(f, at, w[1], player)
	_siren_left -= delta
	if _siren_left <= 0.0:
		_siren_left = 4.0
		Net.world.sound("siren", at + Vector3.UP * 3.0)
		EventBus.noise_emitted.emit(at, float(pc["noise"]))
	var sec := ceili(float(st["left"]))
	if sec != _told and sec > 0 and (sec % 15 == 0 or sec == 5):
		_told = sec
		Players.tell_all(func(_p: Player) -> String: return L.t(str(pc["texts"]["tick"])) % sec)
	if float(st["left"]) <= 0.0:
		st["power"] = POWER_ON
		st["left"] = 0.0
		st["ran"] = true
		if pc.has("yield"):
			st["yield"] = yield_left(id) + int(pc["yield"]["count"])
		if pc.has("run_days"):
			st["until"] = now_days() + float(pc["run_days"])
		EventBus.facility_power_changed.emit(id, POWER_ON)
		Players.tell_all(func(_p: Player) -> String: return L.t(str(pc["texts"]["done"])))


## 시설 상태가 바뀌었다고 장치·조명·소리에 알린다.
func changed(id: String) -> void:
	EventBus.facility_power_changed.emit(id, power(id))


func send_wave(f: Dictionary, at: Vector3, types: Dictionary, player: Player) -> void:
	var sp := _spawner()
	if sp == null:
		return
	for t: String in power_cfg(f).get("announce", []):
		if types.has(t):
			Players.tell_all(func(_p: Player) -> String: return L.t("새로운 위협 — %s: %s") % [ZombieDB.display_name(t), L.t(str(ZombieDB.get_type(t).get("hint", "")))])
	var gates := wave_gates(f, player.global_position)
	var n := 0
	for t: String in types:
		for i in int(types[t]):
			var z: Zombie = null
			if gates.is_empty():
				z = sp.try_spawn_ring(at, 26.0, 42.0, t)
			elif sp.active_count() < sp.hard_cap:
				# 한 자리에 겹쳐 나오지 않게 자리를 돌아가며 쓰고 둥글게 벌린다
				z = sp.spawn(t, gates[n % gates.size()] + Vector3.UP * 0.05 + Vector3.RIGHT.rotated(Vector3.UP, n * 2.4) * 0.9)
				n += 1
			if z == null:
				continue
			z.hunting = true
			z.last_known_pos = player.global_position


## 좀비가 나올 정해진 자리(지하의 격리실 등, 월드). 플레이어 눈앞은 빼되 모두 가까우면 가장 먼 곳. 정해지지 않은 시설은 [].
func wave_gates(f: Dictionary, player_pos: Vector3) -> Array[Vector3]:
	var all: Array[Vector3] = []
	for g: Array in power_cfg(f).get("gates", []):  # [x, 높이, z]
		all.append((f["xform"] as Transform3D) * Vector3(g[0], g[1], g[2]))
	all.sort_custom(func(a: Vector3, b: Vector3) -> bool: return a.distance_squared_to(player_pos) > b.distance_squared_to(player_pos))
	var far := all.filter(func(p: Vector3) -> bool: return p.distance_to(player_pos) >= GATE_MIN)
	return far if not far.is_empty() else all.slice(0, 1)


# ---------------------------------------------------------------- 다시 채움·사건

## 상자가 다시 찰 때(Restock): 버티기로 열어 둔 문을 도로 잠근다. 며칠씩 도는 장치가 지금 돌고 있으면 그대로 둔다.
func lock_again(id: String) -> void:
	var f := facility(id)
	var st := state_of(id)
	if f.is_empty() or st["power"] == POWER_STARTING or (st["power"] == POWER_ON and power_cfg(f).has("run_days")):
		return
	st["power"] = POWER_OFF
	st["ran"] = false
	_drop_steps(f)
	EventBus.facility_power_changed.emit(id, POWER_OFF)


func _drop_steps(f: Dictionary) -> void:
	for s: Dictionary in power_cfg(f).get("steps", []):
		if not bool(s.get("keep", false)):
			(state_of(f["id"])["steps"] as Dictionary).erase(s["id"])


func name_of(id: String) -> String:
	return str(facility(id).get("name", ""))


## 사라진 장소(ExtraSites)의 기록을 지운다.
func forget(id: String) -> void:
	_note_losses(id)
	states.erase(id)
	_posts.erase(id)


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
			_read(state_of(id), e)
	_relink.call_deferred()
	for id: String in states:
		EventBus.facility_power_changed.emit(id, power(id))
	if states.is_empty():
		EventBus.facility_power_changed.emit("", POWER_OFF)


func _read(st: Dictionary, e: Dictionary) -> void:
	st["power"] = str(e.get("power", POWER_OFF)) if str(e.get("power", "")) in [POWER_OFF, POWER_STARTING, POWER_ON] else POWER_OFF
	st["left"] = maxf(float(e.get("left", 0.0)), 0.0)
	st["repaired"] = bool(e.get("repaired", false))
	st["until"] = float(e.get("until", 0.0))
	st["yield"] = maxi(int(e.get("yield", 0)), 0)
	st["ran"] = bool(e.get("ran", st["power"] == POWER_ON))
	DigWork.load_into(st, e)
	if typeof(e.get("steps")) == TYPE_DICTIONARY:
		for k: String in e["steps"]:
			st["steps"][k] = bool(e["steps"][k])
	if typeof(e.get("killed")) == TYPE_DICTIONARY:
		for k: String in e["killed"]:
			st["killed"][k] = int(e["killed"][k])


# ---------------------------------------------------------------- 함께 하기(NetSites)

## 손대지 않은 시설은 빼고. 좀비 자리(killed)는 방장만 안다. 굴착기가 도는 동안의 연료와 광석은 흐르는 것(flow)으로.
func net_parts() -> Dictionary:
	var out := {}
	for id: String in states:
		var d: Dictionary = (states[id] as Dictionary).duplicate(true)
		d.erase("killed")
		if d["power"] == POWER_OFF and not d["repaired"] and not d["ran"] and d["steps"].is_empty() and d["yield"] == 0 and float(d.get("fuel", 0.0)) == 0.0 and str(d.get("pick", "")).is_empty():
			continue
		if d["power"] == POWER_STARTING and d.has("fuel"):
			d["flow"] = {"fuel": d["fuel"], "bin": d.get("bin", {}), "dug": d.get("dug", 0.0)}
			for k: String in ["fuel", "bin", "dug"]:
				d.erase(k)
		out[id] = d
	return out


func follow(id: String, d: Variant, _at: float) -> void:
	states.erase(id)
	if d is Dictionary:
		_read(state_of(id), (d as Dictionary).merged(d["flow"]) if d.get("flow") is Dictionary else d)
	EventBus.facility_power_changed.emit(id, power(id))


## 손님의 화면: 남은 시간과 연료를 세기만 한다. 다 되었다는 것은 방장이 알린다.
func _count_down(delta: float) -> void:
	for id: String in states:
		if power(id) != POWER_STARTING:
			continue
		var f := facility(id)
		if DigWork.is_dig(f):
			DigWork.burn(self, f, minf(delta, maxf(DigWork.seconds_left(self, f) - 0.5, 0.0)))
		else:
			states[id]["left"] = maxf(float(states[id]["left"]) - delta, minf(float(states[id]["left"]), 0.1))


## 저장에서 되살아난 주둔 좀비를 다시 제자리와 잇는다(두 번 세우지 않게).
func _relink() -> void:
	var sp := _spawner()
	if sp == null:
		return
	for z in sp.get_active():
		var parts := z.post.split("#")
		if parts.size() == 2:
			(_posts.get_or_add(parts[0], {}) as Dictionary)[parts[1]] = z
			for f: Dictionary in _gen().atlas.caves() if _gen() != null else []:
				if f["id"] == parts[0]:
					z.dark_below = dark_line(f)
