## 좀비 스포너: 플레이어 주변 일정 거리(시야 밖이 되기 쉬운 거리)에 좀비를 유지한다.
## 개체 재사용(풀링): 죽거나 멀어진 좀비는 지우지 않고 비활성화했다가 다시 쓴다.
class_name ZombieSpawner
extends Node3D

const TOO_HIGH := 30.0  # 땅에서 이보다 높이 날고 있으면 발밑에 좀비를 만들지 않는다(m)
const PERCH := 1.0  # 땅에서 이보다 높은 곳은 내려오는 길이 있을 때만 생김
const ZOMBIE_SCENE := preload("res://game/zombies/zombie.tscn")
const PERSIST_KEY := "zombies"

@export var enabled := true
@export var max_alive := 10
@export var spawn_interval := 2.5
@export var min_distance := 25.0
@export var max_distance := 45.0
@export var despawn_distance := 110.0
@export var rng_seed := 0
## 밤에는 최대 수를 이 배율만큼 늘린다(시간에 따른 위험도).
@export var night_multiplier := 1.5
## 날이 갈수록 떠도는 좀비가 늘어난다(data/raids.json wandering.by_day). 오픈월드에서만 켠다.
@export var grows_by_day := false
## 비명·습격으로 늘어나도 이 수를 넘지 않는다(성능 상한)
@export var hard_cap := 120
## 그림자를 그리는 좀비 수(플레이어에서 가까운 순, shadow_distance 안). 몰려들 때 그림자 비용이 모델 수만큼 늘지 않게.
@export var shadow_budget := 16
@export var shadow_distance := 25.0
const SHADOW_UPDATE_SEC := 0.25
var _shadow_left := 0.0
static var _by_day: Array = []
static var _from_day: Dictionary = {}
## 둘레에서 쓰러뜨린 떠도는 좀비 수: 마을과 대도시처럼 좀비가 몰린 곳에서는 그만큼 한동안 덜 생겨서 싸워 치운 보람이 있다(raids.json wandering.calm). 시간이 지나거나 멀리 가면 풀린다.
## 사람마다 따로 센다: 사람(번호, 이 화면의 사람은 0) -> [수, 세기 시작한 자리]
var _calms := {}
static var _calm: Dictionary = {}
var calmed: float:  # 이 화면의 사람 둘레에서 쓰러뜨린 수
	get:
		return _calm_of(null)[0]
	set(v):
		_calm_of(null)[0] = v

## 지금까지 새로 만든 인스턴스 수(풀링 확인용)
var instantiated_count := 0
## 좀비가 던진 산성 침·돌
var projectiles := ZombieProjectiles.new()
var _all: Array[Zombie] = []
var _spawn_left := 0.0
var _rng := RandomNumberGenerator.new()


func _ready() -> void:
	add_to_group("persist")
	add_to_group("zombie_spawner")
	projectiles.name = "Projectiles"
	add_child(projectiles)
	if rng_seed != 0:
		_rng.seed = rng_seed
	EventBus.zombie_screamed.connect(_on_scream)


func get_active() -> Array[Zombie]:
	var out: Array[Zombie] = []
	for z in _all:
		if z.is_active() and not z.is_dead():
			out.append(z)
	return out


func _calm_of(who: Player) -> Array:
	return _calms.get_or_add(0 if who == null or who.is_local else who.get_instance_id(), [0.0, Vector3.INF])


## who의 둘레에 있을 떠도는 좀비 수.
func current_max(who: Player = Players.me()) -> int:
	var dense := town_multiplier(who)
	var full := max_alive * (night_multiplier if WorldTime.is_night() else 1.0) * dense * (day_multiplier(WorldTime.day) if grows_by_day else 1.0) * (PartyScale.of("wander", PartyScale.near(who.global_position, Players.PARTY_RANGE)) if who != null else 1.0)
	return int(round(full if dense <= 1.0 else maxf(full - _calm_of(who)[0], full * float(_calm.get("least", 0.0)))))


## 떠도는 좀비가 쓰러질 때마다 센다. 자리를 지키던 것과 습격·장치 소리에 몰려온 것은 빼고.
## fell = 새로 쓰러진 좀비. who의 둘레(내려가는 거리 안)에서 쓰러진 것만 친다. 혼자면 모두 그 사람 것이다.
func _tick_calm(here: Vector3, delta: float, who: Player = null, fell := _newly_fallen()) -> void:
	if _calm.is_empty():
		_calm = DataFiles.load_dict(RaidDirector.PATH)["wandering"]["calm"]
	var c := _calm_of(who)
	c[0] = maxf(0.0, c[0] - delta / float(_calm["refill_sec"]))
	if c[0] <= 0.0 or here.distance_to(c[1]) > float(_calm["radius"]):
		c[0] = 0.0
		c[1] = here
	for z in fell:
		if who == null or who.is_local and _calms.size() == 1 or z.global_position.distance_to(here) < despawn_distance:
			c[0] = minf(c[0] + 1.0, max_alive * 3.0)


## 쓰러졌는데 아직 세지 않은 떠도는 좀비.
func _newly_fallen() -> Array[Zombie]:
	var out: Array[Zombie] = []
	for z in _all:
		if z.is_dead() and not z.counted:
			z.counted = true
			if z.post.is_empty() and not z.hunting:
				out.append(z)
	return out


## 그날의 떠도는 좀비 배율: 표에 적힌 날 사이는 고르게 이어지고, 마지막 날 뒤로는 그대로.
static func day_multiplier(day: int) -> float:
	if _by_day.is_empty():
		_by_day = DataFiles.load_dict(RaidDirector.PATH)["wandering"]["by_day"]
	var out := float(_by_day[0][1])
	for i in range(1, _by_day.size()):
		var a: Array = _by_day[i - 1]
		var b: Array = _by_day[i]
		out = lerpf(float(a[1]), float(b[1]), clampf(inverse_lerp(float(a[0]), float(b[0]), float(day)), 0.0, 1.0)) if day > int(a[0]) else out
	return out


## 이날에는 아직 떠돌아다니지 않는 종류(raids.json wandering.from_day). 시설·동굴에 자리 잡은 것과 습격은 상관없다.
static func late_types(day: int) -> Array:
	if _from_day.is_empty():
		_from_day = DataFiles.load_dict(RaidDirector.PATH)["wandering"]["from_day"]
	return _from_day.keys().filter(func(id: String) -> bool: return day < int(_from_day[id]))


## who가 있는 곳의 떠도는 좀비 배율. 마을 안이면 더 많다(물자가 많은 대신 위험). data/world.json roads.town.zombie_multiplier
func town_multiplier(player: Player = Players.me()) -> float:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if player == null or cm == null or cm.gen.roads == null:
		return 1.0
	var p := player.global_position
	if cm.gen.atlas.in_metro(p) or not cm.gen.atlas.cave_at(p).is_empty():  # 지하철과 동굴에는 정해진 자리의 좀비만 있다
		return 0.0
	var f := cm.gen.atlas.facility_at(p.x, p.z, 12.0)
	if not f.is_empty():  # 시설에는 주둔 좀비가 따로 있어 떠도는 좀비는 줄인다
		return float(f["def"].get("wander_multiplier", 1.0))
	if not cm.gen.atlas.in_town(p.x, p.z):
		return 1.0
	return float(cm.gen.cfg["roads"]["town"].get("zombie_multiplier", 1.0))


func active_count() -> int:
	return get_active().size()


func _physics_process(delta: float) -> void:
	if Net.is_guest():  # 누가 언제 나타날지는 방장이 정한다
		_tick_shadows(delta)
		return
	var people := Players.all()
	var spots := Players.spots()
	for z in _all:
		if z.is_dead() and z.corpse_left <= 0.0:
			z.deactivate()
		elif z.is_active() and not z.is_dead() and not spots.is_empty() and Players.gap(spots, z.global_position) > despawn_distance:
			if z.hunting:  # 멀리 따돌린 습격 무리는 막아 낸 것이 아니라 물러간 것
				var raid := get_tree().get_first_node_in_group("raid_director") as RaidDirector
				if raid != null:
					raid.left_early += 1
			z.deactivate()
	if grows_by_day and not people.is_empty():
		var fell := _newly_fallen()
		for p in people:
			_tick_calm(p.global_position, delta, p, fell)
	_tick_shadows(delta)
	if not enabled or people.is_empty():
		return
	_spawn_left -= delta
	if _spawn_left <= 0.0:
		_spawn_left = spawn_interval
		var parties := Players.leaders()
		for p in parties:  # 떨어져 다니는 무리마다 따로 채운다
			if (active_count() if parties.size() == 1 else _count_near(p, parties)) < current_max(p):
				try_spawn_near(p.global_position)


func _tick_shadows(delta: float) -> void:
	_shadow_left -= delta
	if _shadow_left <= 0.0 and Players.me() != null:
		_shadow_left = SHADOW_UPDATE_SEC
		update_shadows(Players.me().global_position)


## p의 무리에게 더 가까운 좀비 수.
func _count_near(p: Player, parties: Array[Player]) -> int:
	return get_active().filter(func(z: Zombie) -> bool:
		var d := z.global_position.distance_to(p.global_position)
		return parties.all(func(q: Player) -> bool: return q == p or z.global_position.distance_to(q.global_position) >= d)).size()


## 가까운 shadow_budget마리만 그림자를 켠다(0.25초마다).
func update_shadows(center: Vector3) -> void:
	var near: Array = []  # [거리², 좀비]
	var lim := shadow_distance * shadow_distance
	for z in _all:
		if not z.is_active():
			continue
		var d2 := z.global_position.distance_squared_to(center)
		if d2 <= lim:
			near.append([d2, z])
		else:
			z.figure.set_shadow(false)
	near.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
	for i in near.size():
		(near[i][1] as Zombie).figure.set_shadow(i < shadow_budget)


## center 주변 고리 영역에서 길찾기 가능한 지점을 골라 생성. 실패하면 null.
func try_spawn_near(center: Vector3) -> Zombie:
	return try_spawn_ring(center, min_distance, max_distance)


## center 둘레 r_min~r_max 고리에서 길찾기 가능한 지점에 생성. type이 비면 가중치로 고른다.
func try_spawn_ring(center: Vector3, r_min: float, r_max: float, type := "") -> Zombie:
	if active_count() >= hard_cap:
		return null
	var map := get_world_3d().navigation_map
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem
	if type.is_empty() and cm != null and center.y - cm.gen.height(center.x, center.z) > TOO_HIGH:
		return null
	for attempt in 8:
		var a := _rng.randf() * TAU
		var r := _rng.randf_range(r_min, r_max)
		var cand := center + Vector3(cos(a) * r, 0, sin(a) * r)
		var p := _closest_nav_point(map, cand)
		if p == Vector3.ZERO and cand.length() > 1.0:
			continue
		var d := Vector2(p.x - center.x, p.z - center.z).length()
		if d < r_min * 0.8 or d > r_max * 1.2:
			continue
		if type.is_empty() and Players.all().size() > 1 and Players.distance(p) < r_min * 0.8:  # 다른 사람 코앞에 생기지 않는다
			continue
		if cm != null and SafeZone.covers(cm.gen, p):  # 거점 안에서는 생기지 않는다
			continue
		if cm != null and p.y > cm.gen.height(p.x, p.z) + PERCH and not _leads_to(map, p, center):  # 큰 트럭 위나 외딴 지붕에 갇혀 생기지 않는다
			continue
		if bs != null and bs.walled_in(p):  # 높은 담으로 둘러싼 마당 안에서는 생기지 않는다
			continue
		if type.is_empty() and cm != null and _on_islet(cm.gen, p):  # 떠도는 좀비는 앞바다의 작은 섬까지 오지 못한다(섬에 자리 잡은 좀비만 있다)
			continue
		return spawn(type if not type.is_empty() else ZombieDB.pick_weighted(_rng, WorldTime.is_night(), late_types(WorldTime.day) if grows_by_day else []), p + Vector3.UP * 0.05)
	return null


## p에서 center까지 걸어서 이어지는지.
static func _leads_to(map: RID, p: Vector3, center: Vector3) -> bool:
	var path := NavigationServer3D.map_get_path(map, p, center, true)
	return not path.is_empty() and path[path.size() - 1].distance_to(center) < 3.0


static func _on_islet(gen: TerrainGen, p: Vector3) -> bool:
	return gen.island != null and not gen.island.islet_at(p.x, p.z).is_empty()


## cand에서 가장 가까운 걸을 수 있는 점. 지도 전체를 훑으면 한 번에 0.5ms라서, 그 점이 든 청크만 본다.
func _closest_nav_point(map: RID, cand: Vector3) -> Vector3:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:
		var chunk := cm.chunk_at(cand)
		if chunk != null and chunk.is_nav_synced():
			return NavigationServer3D.region_get_closest_point(chunk.nav_region.get_rid(), cand)
	if NavigationServer3D.map_get_iteration_id(map) == 0:  # 게임을 막 시작해 길찾기 지도가 아직 없다
		return Vector3.ZERO
	return NavigationServer3D.map_get_closest_point(map, cand)


## 비명꾼이 부른 좀비: 비명 지른 곳 둘레에 생겨 그곳으로 온다(습격 중이면 습격 좀비로).
func _on_scream(pos: Vector3, calls: int, source: Node) -> void:
	for i in calls:
		var z := try_spawn_ring(pos, 14.0, 22.0, "walker")
		if z == null:
			continue
		z.hunting = source != null and is_instance_valid(source) and bool(source.get("hunting"))
		z.hear_noise(pos, 100.0)


## 종류와 위치를 지정해 생성(재사용 우선).
func spawn(type_id: String, pos: Vector3, seed_value: int = 0, model := -1) -> Zombie:
	var z: Zombie = null
	for c in _all:
		if not c.is_active():
			z = c
			break
	if z == null:
		z = ZOMBIE_SCENE.instantiate()
		# 트리에 넣기 전에 위치를 정한다(원점에 잠깐 생긴 몸체가 다른 물체를 밀어내지 않게)
		z.position = to_local(pos) if is_inside_tree() else pos
		add_child(z)
		_all.append(z)
		instantiated_count += 1
	z.activate(type_id, pos, seed_value if seed_value != 0 else _rng.randi(), model)
	return z


func despawn_all() -> void:
	for z in _all:
		z.deactivate()
	projectiles.clear()


func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var list: Array = []
	for z in get_active():
		list.append(z.save_state())
	return {"zombies": list}


func load_state(d: Dictionary) -> void:
	despawn_all()
	_calms.clear()
	for e: Variant in d.get("zombies", []):
		if typeof(e) != TYPE_DICTIONARY or typeof(e.get("position")) != TYPE_ARRAY or e["position"].size() != 3:
			continue
		var pos := Vector3(float(e["position"][0]), float(e["position"][1]), float(e["position"][2]))
		spawn(str(e.get("type", "walker")), pos).load_state(e)
	_spawn_left = spawn_interval
