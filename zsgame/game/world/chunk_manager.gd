## 사람들 주변 청크만 불러오고 먼 청크는 내린다(월드 스트리밍).
## 다른 화면의 사람 둘레는 규칙(발밑 땅·길찾기)에 필요한 만큼만(GUEST_RADIUS) 올리고, 이 화면에서 멀면 그리지 않는다.
## 지형 계산은 작업 스레드에서 하고, 노드 생성은 프레임당 1개로 제한해 끊김을 줄인다.
## 내린 청크의 자원 상태는 메모리에 남기고 저장 파일에도 넣는다.
class_name ChunkManager
extends Node3D

const PERSIST_KEY := "chunks"

const GUEST_RADIUS := 2

@export var view_radius := 3
@export var update_interval := 0.25

var gen: TerrainGen
## 먼 산과 바다(섬 월드만 그림)
var horizon := Horizon.new()
var cfg: Dictionary
var chunks: Dictionary = {}  # Vector2i -> TerrainChunk
var states: Dictionary = {}  # "cx,cz" -> {resource_id: state}
## 월드가 흘러간 시간(초). 내려간 청크의 자원도 그동안 다시 자란 것으로 친다.
var clock := 0.0
var _left_at: Dictionary = {}  # "cx,cz" -> 내릴 때의 clock
var _pending: Dictionary = {}  # Vector2i -> true (생성 대기·진행 중)
var _results: Dictionary = {}  # Vector2i -> data
## 청크 완성을 여러 프레임으로 나눈다(길찾기 원본은 작업 스레드, 지면 충돌·굽기 시작은 다음 프레임들). false = v0.25까지 방식(비교 측정용).
var split_finish := true
## 지면 충돌·첫 길찾기 굽기를 아직 안 한 청크(한 프레임에 한 가지씩 마무리)
var _collision_queue: Array[Vector2i] = []
## 내린 청크는 트리에서 바로 빼고, 지우기(메모리 해제)는 프레임마다 조금씩 한다. 경계를 넘을 때 7개 안팎을
## 한꺼번에 지우면 한 프레임이 10ms 넘게 길어졌다. false = v0.26까지 방식(그 프레임 끝에 모두 지움, 비교 측정용).
var spread_free := true
## 한 프레임에 청크를 지우는 데 쓸 시간(µs). 넘으면 다음 프레임으로(적어도 하나는 지움).
const FREE_BUDGET_USEC := 1500
## 지우기는 청크 마무리(인스턴스·충돌·굽기 시작)가 없는 프레임에만 한다. 다만 이만큼 쌓이면 그 프레임에도 지운다.
const FREE_QUEUE_MAX := 12
var _free_queue: Array[Node] = []
var _queue: Array[Vector2i] = []
var _mutex := Mutex.new()
var _sem := Semaphore.new()
var _thread: Thread
var _quit := false
var _left := 0.0
var _center := Vector2i.ZERO  # 이 화면의 사람이 선 청크
var _guests: Array[Vector2i] = []  # 다른 화면의 사람들이 선 청크
var _nav_template: NavigationMesh
var loaded_count_total := 0
var unloaded_count_total := 0
## 건축물이 바뀐 청크: Vector2i -> 남은 시간(초). 잠깐 모았다가 한 번에 다시 굽는다(연달아 지을 때 굽기 횟수 절약).
var _nav_dirty: Dictionary = {}
## 건축물이 바뀌어 풀 가림을 다시 계산할 청크(다음 물리 프레임에 한 번에)
## 건축물이 바뀌어 풀 가림을 다시 볼 청크 → 바뀐 범위(월드 XZ, 넓이 0 = 전부)
var _grass_dirty: Dictionary = {}
var _grass_level := -1
var _grass_queue: Array = []  # [Vector2i, grass_src] (작업 스레드)
var _grass_results: Dictionary = {}  # Vector2i -> 칸 배열
## 청크 사각형이 플레이어에서 이 거리(m) 안이면 풀을 만들고, GRASS_FAR보다 멀어지면 내린다(먼 청크는 풀이 안 보임).
const GRASS_NEAR := Grass.MAX_RANGE + Grass.TILE * 0.75 + 4.0
const GRASS_FAR := GRASS_NEAR + 40.0

## 건축물이 바뀐 뒤 길찾기 메시를 다시 굽기까지 기다리는 시간(초)
const NAV_REBAKE_DELAY := 0.3


func _ready() -> void:
	add_to_group("persist")
	add_to_group("chunk_manager")
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]
	view_radius = int(Settings.get_value("view_radius"))
	Settings.changed.connect(_on_settings_changed)
	var start := SaveSystem.take_start_world()
	gen = TerrainGen.new(cfg, {}, start[0] if start[0] > 0 else TerrainGen.LATEST_WORLD, start[1])
	add_child(horizon)
	horizon.setup(gen)
	_nav_template = NavigationMesh.new()
	_nav_template.agent_radius = 0.5
	_nav_template.agent_max_slope = 40.0
	_nav_template.agent_max_climb = 0.5
	_nav_template.border_size = 1.0
	_nav_template.edge_max_error = 1.0
	# 기운 굴이 청크 경계를 지나면 양쪽 가장자리의 높이가 0.25m쯤 어긋나, 기본 여유(0.25m)로는 한쪽 방향만 이어지기도 한다
	NavigationServer3D.map_set_edge_connection_margin(get_world_3d().navigation_map, 0.4)
	EventBus.structure_nav_changed.connect(_on_structure_nav_changed)
	_grass_level = int(Settings.get_value("grass"))
	Grass.set_level(_grass_level)
	Grass.warm_up(self)
	for kind: String in HarvestDB.kinds():  # 나무·광맥 모양과 베어 낸 모양(하나에 최대 20ms)을 걷는 중이 아니라 시작할 때 만들어 둔다
		for vi in ResourceNode.visual_variants(kind).size():
			ModelLibrary.resource_far(kind, vi)
			if HarvestDB.is_tree(kind):
				ResourceNode.cut_meshes(kind, vi)
	# 지형 계산 전용 스레드 하나(작업 순서가 예측 가능하고 엔진 작업 풀과 섞이지 않음)
	_thread = Thread.new()
	_thread.start(_worker_loop)


func _worker_loop() -> void:
	while true:
		_sem.wait()
		_mutex.lock()
		if _quit:
			_mutex.unlock()
			return
		# 풀 작업(플레이어 바로 둘레)을 먼 청크 만들기보다 먼저 한다
		var grass_job: Array = _grass_queue.pop_front() if not _grass_queue.is_empty() else []
		var has_job := grass_job.is_empty() and not _queue.is_empty()
		var c := Vector2i.ZERO
		if has_job:
			c = _queue.pop_front()
		var g := gen  # 불러오기로 월드 판이 바뀌면 gen이 교체되므로 작업 시작 때의 것을 쓴다
		_mutex.unlock()
		if not grass_job.is_empty():
			var gc: Vector2i = grass_job[0]
			var tiles := Grass.place(g, gc.x, gc.y, grass_job[1])
			_mutex.lock()
			if g == gen:
				_grass_results[gc] = tiles
			_mutex.unlock()
			continue
		if not has_job:
			continue
		var data := ChunkBuilder.build_chunk(g, c.x, c.y)
		# 길찾기 원본(지형·자원·건물 등)도 여기서 만들어 메인 스레드 일을 줄인다(건축물은 완성 때 더함)
		if split_finish:
			data["nav_src"] = TerrainChunk.nav_source_base(data)
		_mutex.lock()
		if g == gen:
			_results[c] = data
		_mutex.unlock()


func _exit_tree() -> void:
	_mutex.lock()
	_quit = true
	_queue.clear()
	_grass_queue.clear()
	_mutex.unlock()
	_sem.post()
	if _thread != null and _thread.is_started():
		_thread.wait_to_finish()
	_pending.clear()
	# 길찾기 굽기는 기다리지 않는다. 노드를 건드리지 않고, 결과를 받을 청크가 없으면 엔진이 버리며, 프로그램이 꺼질 때는 엔진이 기다린다.
	# (다 됐다는 표시는 메인 스레드의 다음 프레임에야 지워지므로 여기서 기다리면 제한 시간을 늘 다 채운다)
	free_pending_now()


static func key(c: Vector2i) -> String:
	return "%d,%d" % [c.x, c.y]


## 시작할 때 플레이어 주변 청크를 바로(동기) 만든다. 이 동안 화면은 멈춰 있다.
func load_around_now(pos: Vector3, radius: int = 1) -> void:
	var center := gen.chunk_of(pos)
	for dz in range(-radius, radius + 1):
		for dx in range(-radius, radius + 1):
			var c := center + Vector2i(dx, dz)
			if not chunks.has(c):
				_instantiate(ChunkBuilder.build_chunk(gen, c.x, c.y))
			else:
				(chunks[c] as TerrainChunk).build_ground_collision()
				(chunks[c] as TerrainChunk).start_nav_bake()


## pos가 든 청크. 아직 없으면 null.
func chunk_at(pos: Vector3) -> TerrainChunk:
	return chunks.get(gen.chunk_of(pos)) as TerrainChunk


func wanted_chunks(pos: Vector3, radius := view_radius) -> Array[Vector2i]:
	var center := gen.chunk_of(pos)
	var out: Array[Vector2i] = []
	for dz in range(-radius, radius + 1):
		for dx in range(-radius, radius + 1):
			if dx * dx + dz * dz <= radius * radius + 1:
				out.append(center + Vector2i(dx, dz))
	out.sort_custom(func(a: Vector2i, b: Vector2i) -> bool: return (a - center).length_squared() < (b - center).length_squared())
	return out


func _physics_process(delta: float) -> void:
	clock += delta
	_process_nav_dirty(delta)
	_process_grass_dirty()
	_left -= delta
	var worked := false
	var spots := Players.spots()
	if not spots.is_empty():
		if _left <= 0.0:
			_left = update_interval
			worked = update_streaming(spots[0], spots.slice(1)) > 0
			update_grass(spots[0])
		worked = _finish_one() or worked
		_finish_grass()
	if not worked or _free_queue.size() > FREE_QUEUE_MAX:
		_free_some()


## 플레이어 둘레 청크에 풀을 만들라고(작업 스레드) 맡기고, 멀어진 청크의 풀은 내린다.
func update_grass(pos: Vector3) -> void:
	var on := Grass.level_fraction(_grass_level) > 0.0 and pos.y - gen.height(pos.x, pos.z) < GRASS_NEAR  # 헬기로 높이 날 때는 보이지 않는 풀을 만들지 않는다
	for c: Vector2i in chunks:
		var chunk: TerrainChunk = chunks[c]
		var d := _chunk_distance(c, pos)
		if chunk.grass_state == TerrainChunk.GRASS_NONE and on and d <= GRASS_NEAR and not chunk.grass_src.is_empty():
			chunk.grass_state = TerrainChunk.GRASS_REQUESTED
			_mutex.lock()
			_grass_queue.append([c, chunk.grass_src])
			_mutex.unlock()
			_sem.post()
		elif chunk.grass_state == TerrainChunk.GRASS_BUILT and d > GRASS_FAR:
			chunk.clear_grass()


## 끝난 풀 작업 하나를 청크에 넣는다(프레임당 하나).
func _finish_grass() -> void:
	var done := Vector2i.ZERO
	var tiles: Variant = null
	_mutex.lock()
	for c: Vector2i in _grass_results:
		done = c
		tiles = _grass_results[c]
		break
	if tiles != null:
		_grass_results.erase(done)
	_mutex.unlock()
	if tiles == null:
		return
	var chunk: TerrainChunk = chunks.get(done)
	if chunk != null and chunk.grass_state == TerrainChunk.GRASS_REQUESTED:
		var t0 := Time.get_ticks_usec() if TerrainChunk.profile else 0
		chunk.build_grass(tiles, structure_solids_for(done))
		if TerrainChunk.profile:
			TerrainChunk.prof_add("TOTAL_grass", Time.get_ticks_usec() - t0)


## 청크 c를 바로(동기) 풀까지 만든다(시험·캡처용).
func build_grass_now(c: Vector2i) -> void:
	var chunk: TerrainChunk = chunks.get(c)
	if chunk != null and chunk.grass_state != TerrainChunk.GRASS_BUILT and not chunk.grass_src.is_empty():
		chunk.build_grass(Grass.place(gen, c.x, c.y, chunk.grass_src), structure_solids_for(c))


## 플레이어(XZ)에서 청크 사각형까지 수평 거리(안이면 0).
func _chunk_distance(c: Vector2i, pos: Vector3) -> float:
	var o := gen.chunk_origin(c.x, c.y)
	var dx := maxf(maxf(o.x - pos.x, pos.x - (o.x + gen.chunk_size)), 0.0)
	var dz := maxf(maxf(o.z - pos.z, pos.z - (o.z + gen.chunk_size)), 0.0)
	return sqrt(dx * dx + dz * dz)


## 주변 청크 생성을 맡기고 먼 청크를 내린다. 내린 청크 수를 돌려준다. others = 다른 화면의 사람들이 선 자리(내 둘레를 다 맡긴 다음 맡긴다).
func update_streaming(pos: Vector3, others: PackedVector3Array = []) -> int:
	var wanted := wanted_chunks(pos)
	_center = gen.chunk_of(pos)
	_guests.clear()
	for at in others:
		_guests.append(gen.chunk_of(at))
		wanted.append_array(wanted_chunks(at, GUEST_RADIUS))
	var wanted_set := {}
	for c in wanted:
		wanted_set[c] = true
		if not chunks.has(c) and not _pending.has(c):
			_pending[c] = true
			_mutex.lock()
			_queue.append(c)
			_mutex.unlock()
			_sem.post()
	# 한 칸 여유(히스테리시스)를 두고 먼 청크를 내린다. 아직 시작 안 한 먼 작업은 취소.
	_mutex.lock()
	for i in range(_queue.size() - 1, -1, -1):
		if not wanted_set.has(_queue[i]):
			_pending.erase(_queue[i])
			_queue.remove_at(i)
	_mutex.unlock()
	var removed := 0
	for c: Vector2i in chunks.keys():
		if not is_seen(c) and not _is_guest_land(c):
			var t0 := Time.get_ticks_usec() if TerrainChunk.profile else 0
			unload(c)
			removed += 1
			if TerrainChunk.profile:
				TerrainChunk.prof_add("TOTAL_unload", Time.get_ticks_usec() - t0)
		elif chunks[c].visible != is_seen(c):
			chunks[c].visible = is_seen(c)
			horizon.mark_dirty()
	return removed


## 이 화면의 사람에게 보이는 청크인가(불러오는 거리에 한 칸 여유를 둔 안쪽).
func is_seen(c: Vector2i) -> bool:
	return (c - _center).length_squared() <= (view_radius + 1) * (view_radius + 1) + 1


func _is_guest_land(c: Vector2i) -> bool:
	return _guests.any(func(g: Vector2i) -> bool: return (c - g).length_squared() <= (GUEST_RADIUS + 1) * (GUEST_RADIUS + 1) + 1)


## 그리고 있는 청크들(먼 산이 이 자리만 비운다).
func seen_chunks() -> Dictionary:
	if _guests.is_empty():
		return chunks
	var out := {}
	for c: Vector2i in chunks:
		if chunks[c].visible:
			out[c] = chunks[c]
	return out


## 청크 마무리 한 가지를 한다. 한 일이 있으면 true.
func _finish_one() -> bool:
	# 지난 프레임들에 만든 청크의 마무리부터: 지면 충돌 → 길찾기 굽기 시작(한 프레임에 무거운 일 하나)
	while not _collision_queue.is_empty():
		var cc: Vector2i = _collision_queue[0]
		var ch: TerrainChunk = chunks.get(cc)
		if ch == null:
			_collision_queue.pop_front()
			continue
		var t1 := Time.get_ticks_usec() if TerrainChunk.profile else 0
		if ch.has_pending_buildings():
			ch.build_late()
			if TerrainChunk.profile:
				TerrainChunk.prof_add("TOTAL_late_building", Time.get_ticks_usec() - t1)
			return true
		if ch.has_pending_collision():
			ch.build_ground_collision()
			if TerrainChunk.profile:
				TerrainChunk.prof_add("TOTAL_collision", Time.get_ticks_usec() - t1)
			return true
		_collision_queue.pop_front()
		if ch.has_pending_bake():
			ch.start_nav_bake()
			if TerrainChunk.profile:
				TerrainChunk.prof_add("TOTAL_bake_call", Time.get_ticks_usec() - t1)
			return true
	var done: Vector2i
	var data: Dictionary = {}
	_mutex.lock()
	for c: Vector2i in _results:
		done = c
		data = _results[c]
		break
	if not data.is_empty():
		_results.erase(done)
	_mutex.unlock()
	if data.is_empty():
		return false
	_pending.erase(done)
	if chunks.has(done):
		return false
	var t0 := Time.get_ticks_usec() if TerrainChunk.profile else 0
	_instantiate(data, split_finish)
	if split_finish:
		_collision_queue.append(done)
	if TerrainChunk.profile:
		TerrainChunk.prof_add("TOTAL_instantiate", Time.get_ticks_usec() - t0)
	return true


func _instantiate(data: Dictionary, defer_collision := false) -> TerrainChunk:
	var c := Vector2i(data["cx"], data["cz"])
	var chunk := TerrainChunk.new()
	chunk.defer_collision = defer_collision
	chunk.set_meta("chunk_size", gen.chunk_size)
	var regrown := _catch_up(key(c))
	chunk.setup(data, gen, states.get(key(c), {}), _nav_template, structure_solids_for(c))
	chunk._pt("")
	add_child(chunk)
	chunk._pt("enter_tree")
	chunks[c] = chunk
	if not _guests.is_empty():
		chunk.visible = is_seen(c)
	for r in chunk.resources:
		r.hide_if_built_over()
		if regrown.has(r.node_id) and not Net.is_guest() and r.is_built_over():
			r.set_remaining(0)
			r.respawn_left = float(HarvestDB.cfg()["respawn_retry"])
	for lc in chunk.containers:  # 내려가 있던 사이에 다시 찬 상자
		if not lc.is_changed() and states.get(key(c), {}).has(lc.node_id):
			Net.world.note(NetWorld.THINGS, thing_key(c, lc.node_id))
	loaded_count_total += 1
	horizon.mark_dirty()
	return chunk


## 내려가 있던 시간만큼 그 청크 자원의 다시 생기는 시간을 보낸다. 다 지난 것은 저장 상태에서 지우고(= 새것) 그 id들을 돌려준다.
func _catch_up(k: String) -> PackedStringArray:
	var regrown: PackedStringArray = []
	if not states.has(k) or Net.is_guest():
		_left_at.erase(k)
		return regrown
	var passed := clock - float(_left_at.get(k, clock))
	_left_at[k] = clock
	if passed <= 0.0:
		return regrown
	var st: Dictionary = states[k]
	for id: String in st.keys():
		var e: Dictionary = st[id]
		if e.has("respawn_left") and int(e.get("remaining", 0)) <= 0:
			e["respawn_left"] = float(e["respawn_left"]) - passed
			if float(e["respawn_left"]) <= 0.0:
				st.erase(id)
				regrown.append(id)
				Net.world.note(NetWorld.THINGS, k + "/" + id)
	if st.is_empty():
		states.erase(k)
	return regrown


## 잠처럼 시간을 건너뛸 때: 올라와 있는 자원과 내려간 청크 모두 seconds만큼 보낸다.
func skip_time(seconds: float) -> void:
	clock += seconds
	for c: Vector2i in chunks:
		for r: ResourceNode in chunks[c].resources:
			r.skip_time(seconds)


func unload(c: Vector2i) -> void:
	var chunk: TerrainChunk = chunks.get(c)
	if chunk == null:
		return
	var st := chunk.collect_states()
	if st.is_empty():
		states.erase(key(c))
	else:
		states[key(c)] = st
		_left_at[key(c)] = clock
	chunks.erase(c)
	horizon.mark_dirty()
	_nav_dirty.erase(c)
	_grass_dirty.erase(c)
	remove_child(chunk)
	if spread_free:
		_free_queue.append(chunk)
	else:
		chunk.queue_free()
	unloaded_count_total += 1


## 내려 둔 청크를 정해진 시간(FREE_BUDGET_USEC) 안에서 지운다(적어도 하나).
func _free_some() -> void:
	if _free_queue.is_empty():
		return
	var t0 := Time.get_ticks_usec()
	while not _free_queue.is_empty():
		var n: Node = _free_queue.pop_front()
		if is_instance_valid(n):
			n.free()
		if Time.get_ticks_usec() - t0 >= FREE_BUDGET_USEC:
			break
	if TerrainChunk.profile:
		TerrainChunk.prof_add("TOTAL_free", Time.get_ticks_usec() - t0)


## 지우기를 기다리는 청크 수(시험용).
func free_pending_count() -> int:
	return _free_queue.size()


## 기다리는 청크를 지금 모두 지운다(월드를 닫을 때).
func free_pending_now() -> void:
	for n in _free_queue:
		if is_instance_valid(n):
			n.free()
	_free_queue.clear()


## 서 있는 칸이 있고 지면 충돌까지 만들어졌는가.
func is_ready_around(pos: Vector3) -> bool:
	var ch: TerrainChunk = chunks.get(gen.chunk_of(pos))
	return ch != null and not ch.has_pending_collision() and not ch.has_pending_buildings()


func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	for k: String in states.keys():
		_catch_up(k)
	var all := states.duplicate(true)
	for c: Vector2i in chunks:
		var st: Dictionary = chunks[c].collect_states()
		if st.is_empty():
			all.erase(key(c))
		else:
			all[key(c)] = st
	return {"seed": gen.seed_value, "states": all, "world": gen.world_version}


func load_state(d: Dictionary) -> void:
	# 도로·마을이 생기기 전(v0.14까지) 저장은 "world"가 없다 → 그때 지형 그대로(판 1) 다시 만든다.
	# 그래야 예전에 지은 기지 밑으로 도로가 지나가거나 땅 높이가 바뀌지 않는다.
	var v := int(d.get("world", 1))
	var s_seed := int(d.get("seed", gen.seed_value)) if v >= 3 else -1
	if v != gen.world_version or (v >= 3 and s_seed != gen.seed_value):
		rebuild_world(v, s_seed)
	var s: Variant = d.get("states", {})
	states = s if typeof(s) == TYPE_DICTIONARY else {}
	_left_at.clear()
	for k: String in states:
		_left_at[k] = clock
	# 불러온 상태를 지금 올라와 있는 청크에도 적용
	for c: Vector2i in chunks:
		var st: Dictionary = states.get(key(c), {})
		chunks[c]._late_states = st
		for r: ResourceNode in chunks[c].resources:
			if st.has(r.node_id):
				r.load_state(st[r.node_id])
			else:
				r.set_remaining(r.capacity)
		for lc: LootContainer in chunks[c].containers:
			lc.load_state(st.get(lc.node_id, {}))


# ---------------------------------------------------------------- 함께 하기: 자원과 상자 하나하나

## 청크에 놓인 것의 이름표 "청크x,청크z/번호".
static func thing_key(c: Vector2i, id: String) -> String:
	return "%s/%s" % [key(c), id]


static func _chunk_in(name_tag: String) -> Vector2i:
	var c := name_tag.get_slice("/", 0).split_floats(",")
	return Vector2i(int(c[0]), int(c[1])) if c.size() == 2 else Vector2i(1 << 30, 0)


## 이름표의 자원이나 상자. 그 청크가 올라와 있지 않으면 null.
func find_thing(name_tag: String) -> Node:
	var chunk: TerrainChunk = chunks.get(_chunk_in(name_tag))
	return chunk.thing(name_tag.get_slice("/", 1)) if chunk != null else null


## 지금 상태(저장 형식에 약점 자리를 더한 것). 처음 그대로면 null.
func thing_state(name_tag: String) -> Variant:
	var n := find_thing(name_tag)
	if n == null:
		return states.get(name_tag.get_slice("/", 0), {}).get(name_tag.get_slice("/", 1))
	var out: Variant = n.call("save_state") if n.call("is_changed") else null
	if n is ResourceNode and (n as ResourceNode).weak_active:
		out = n.call("save_state").merged({"untouched": out == null})
		out["weak"] = [n.get("weak_pos"), n.get("weak_normal")]
	return out


## 손님: 방장이 보낸 상태들을 따른다. 올라오지 않은 청크의 것은 적어 두었다가 올라올 때 쓴다.
func follow(part: Dictionary) -> void:
	for name_tag: Variant in part:
		if not name_tag is String or not (name_tag as String).contains("/"):
			continue
		var st: Variant = part[name_tag]
		var k: String = name_tag.get_slice("/", 0)
		var id: String = name_tag.get_slice("/", 1)
		if st is Dictionary and not bool(st.get("untouched", false)):
			(states.get_or_add(k, {}) as Dictionary)[id] = st
		elif states.has(k):
			(states[k] as Dictionary).erase(id)
			if states[k].is_empty():
				states.erase(k)
		var n := find_thing(name_tag)
		if n == null:
			continue
		n.call("load_state", st if st is Dictionary else {})
		if n is ResourceNode and (n as ResourceNode).remaining > 0 and st is Dictionary and st.get("weak") is Array and st["weak"].size() == 2 and st["weak"][0] is Vector3 and st["weak"][1] is Vector3:
			(n as ResourceNode).show_weak(st["weak"][0], st["weak"][1])


## 바뀐 자원과 상자 모두를 한 줄씩(양쪽 월드 견주기).
func things_print() -> Array:
	var all: Dictionary = save_state()["states"]
	var out: Array = []
	for k: String in all:
		for id: String in all[k]:
			var e: Dictionary = all[k][id]
			out.append("%s/%s %d %s" % [k, id, int(e.get("remaining", -1)), " ".join((e.get("items", []) as Array).map(func(i: Dictionary) -> String: return "%s:%d" % [i["item"], int(i["qty"])]))])
	return out


## 월드 판을 바꿔 지형 생성기를 새로 만들고, 올라와 있던 청크를 모두 내린다(상태는 불러온 저장이 대신함).
func rebuild_world(version: int, island_seed := -1) -> void:
	_mutex.lock()
	_queue.clear()
	_results.clear()
	_collision_queue.clear()
	_grass_queue.clear()
	_grass_results.clear()
	gen = TerrainGen.new(cfg, {}, version, island_seed)
	_mutex.unlock()
	horizon.setup(gen)
	_pending.clear()
	_nav_dirty.clear()
	_grass_dirty.clear()
	for c: Vector2i in chunks.keys():
		var chunk: TerrainChunk = chunks[c]
		remove_child(chunk)
		chunk.queue_free()
	chunks.clear()


# ---------------------------------------------------------------- 건축물 → 길찾기

## 청크 c의 굽기 범위(경계 여유 포함)에 걸친 건축물 덩어리들 [{verts(청크 기준), n, walkable}](PieceShapes 형식).
## within(월드 XZ)을 주면 그 안에 걸친 것만.
func structure_solids_for(c: Vector2i, within := Rect2()) -> Array:
	var out: Array = []
	if not is_inside_tree():
		return out
	var o := gen.chunk_origin(c.x, c.y)
	var rect := _nav_rect(c)
	if within.size != Vector2.ZERO:
		rect = rect.intersection(within)
	var to_local := Transform3D(Basis(), -o)
	for n in get_tree().get_nodes_in_group("structures"):
		var piece := n as StructurePiece
		if piece == null or piece.is_queued_for_deletion() or not piece.nav_rect().intersects(rect):
			continue
		var walkable := piece.is_nav_walkable()
		for b: Dictionary in piece.nav_solids():
			out.append({"verts": to_local * (b["verts"] as PackedVector3Array), "n": b["n"], "walkable": walkable})
	return out


## 청크 길찾기 굽기에 영향을 주는 범위(월드 XZ): 청크 + 굽기 여유 + 장애물 넓힘 폭.
func _nav_rect(c: Vector2i) -> Rect2:
	var o := gen.chunk_origin(c.x, c.y)
	return Rect2(o.x, o.z, gen.chunk_size, gen.chunk_size).grow(_nav_template.border_size + TerrainChunk.STRUCTURE_NAV_MARGIN + 0.5)


func _on_structure_nav_changed(area: Rect2) -> void:
	var all := area.size == Vector2.ZERO
	for c: Vector2i in chunks:
		if all or _nav_rect(c).intersects(area):
			_nav_dirty[c] = NAV_REBAKE_DELAY
			var was: Rect2 = _grass_dirty.get(c, area)
			_grass_dirty[c] = Rect2() if all or was.size == Vector2.ZERO else was.merge(area)
			if all:  # 불러온 건물 자리에 새로 생긴 광맥이 겹치면 숨긴다
				for r: ResourceNode in chunks[c].resources:
					r.hide_if_built_over()


## 건축물이 바뀐 청크의 풀 가림을 다시 계산한다(한 프레임에 여러 번 바뀌어도 한 번만).
func _process_grass_dirty() -> void:
	if _grass_dirty.is_empty():
		return
	for c: Vector2i in _grass_dirty:
		var chunk: TerrainChunk = chunks.get(c)
		if chunk != null:
			var area: Rect2 = _grass_dirty[c]
			if area.size == Vector2.ZERO:
				chunk.update_grass_cover(structure_solids_for(c))
			else:
				var o := gen.chunk_origin(c.x, c.y)
				chunk.update_grass_cover(structure_solids_for(c, area.grow(Grass.TILE + 2.0)), Rect2(area.position - Vector2(o.x, o.z), area.size))
	_grass_dirty.clear()


## 기다린 시간이 지난 청크를 다시 굽는다. 원본을 모으는 데 몇 ms씩 들어 한 프레임에 한 청크만 시작한다. 첫 메시가 아직 서버에 안 들어갔거나 굽는 중이면 다음으로 미룬다.
func _process_nav_dirty(delta: float) -> void:
	var started := false
	for c: Vector2i in _nav_dirty.keys():
		var left: float = _nav_dirty[c] - delta
		var chunk: TerrainChunk = chunks.get(c)
		if chunk == null:
			_nav_dirty.erase(c)
			continue
		if left > 0.0 or started or not chunk.is_nav_current() or chunk.nav_rebaking:
			_nav_dirty[c] = left
			continue
		_nav_dirty.erase(c)
		started = true
		chunk.rebake_nav(structure_solids_for(c))


## 다시 굽기를 기다리거나, 구운 메시가 아직 길찾기 서버 지역에 들어가지 않은 청크가 있는지(시험용).
func nav_rebuild_pending() -> bool:
	if not _nav_dirty.is_empty():
		return true
	for c: Vector2i in chunks:
		var chunk: TerrainChunk = chunks[c]
		if chunk.nav_rebaking or (chunk.nav_ready and not chunk.is_nav_current()):
			return true
	return false


func _on_settings_changed() -> void:
	view_radius = int(Settings.get_value("view_radius"))
	var level := int(Settings.get_value("grass"))
	if level != _grass_level:
		_grass_level = level
		Grass.set_level(level)
		for c: Vector2i in chunks:
			(chunks[c] as TerrainChunk).apply_grass_level(level)
