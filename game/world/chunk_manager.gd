## 플레이어 주변 청크만 불러오고 먼 청크는 내린다(월드 스트리밍).
## 지형 계산은 작업 스레드에서 하고, 노드 생성은 프레임당 1개로 제한해 끊김을 줄인다.
## 내린 청크의 자원 상태는 메모리에 남기고 저장 파일에도 넣는다.
class_name ChunkManager
extends Node3D

const PERSIST_KEY := "chunks"

@export var view_radius := 3
@export var update_interval := 0.25

var gen: TerrainGen
var cfg: Dictionary
var chunks: Dictionary = {}  # Vector2i -> TerrainChunk
var states: Dictionary = {}  # "cx,cz" -> {resource_id: state}
var _pending: Dictionary = {}  # Vector2i -> true (생성 대기·진행 중)
var _results: Dictionary = {}  # Vector2i -> data
var _queue: Array[Vector2i] = []
var _mutex := Mutex.new()
var _sem := Semaphore.new()
var _thread: Thread
var _quit := false
var _left := 0.0
var _nav_template: NavigationMesh
var loaded_count_total := 0
var unloaded_count_total := 0
## 건축물이 바뀐 청크: Vector2i -> 남은 시간(초). 잠깐 모았다가 한 번에 다시 굽는다(연달아 지을 때 굽기 횟수 절약).
var _nav_dirty: Dictionary = {}

## 건축물이 바뀐 뒤 길찾기 메시를 다시 굽기까지 기다리는 시간(초)
const NAV_REBAKE_DELAY := 0.3


func _ready() -> void:
	add_to_group("persist")
	add_to_group("chunk_manager")
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]
	view_radius = int(Settings.get_value("view_radius"))
	Settings.changed.connect(_on_settings_changed)
	gen = TerrainGen.new(cfg)
	_nav_template = NavigationMesh.new()
	_nav_template.agent_radius = 0.5
	_nav_template.agent_max_slope = 40.0
	_nav_template.agent_max_climb = 0.5
	_nav_template.border_size = 1.0
	_nav_template.edge_max_error = 1.0
	EventBus.structure_nav_changed.connect(_on_structure_nav_changed)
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
		var has_job := not _queue.is_empty()
		var c := Vector2i.ZERO
		if has_job:
			c = _queue.pop_front()
		var g := gen  # 불러오기로 월드 판이 바뀌면 gen이 교체되므로 작업 시작 때의 것을 쓴다
		_mutex.unlock()
		if not has_job:
			continue
		var data := g.build_chunk(c.x, c.y)
		_mutex.lock()
		if g == gen:
			_results[c] = data
		_mutex.unlock()


func _exit_tree() -> void:
	_mutex.lock()
	_quit = true
	_queue.clear()
	_mutex.unlock()
	_sem.post()
	if _thread != null and _thread.is_started():
		_thread.wait_to_finish()
	_pending.clear()
	TerrainChunk.wait_all_bakes()


func key(c: Vector2i) -> String:
	return "%d,%d" % [c.x, c.y]


## 시작할 때 플레이어 주변 청크를 바로(동기) 만든다. 이 동안 화면은 멈춰 있다.
func load_around_now(pos: Vector3, radius: int = 1) -> void:
	var center := gen.chunk_of(pos)
	for dz in range(-radius, radius + 1):
		for dx in range(-radius, radius + 1):
			var c := center + Vector2i(dx, dz)
			if not chunks.has(c):
				_instantiate(gen.build_chunk(c.x, c.y))


func wanted_chunks(pos: Vector3) -> Array[Vector2i]:
	var center := gen.chunk_of(pos)
	var out: Array[Vector2i] = []
	for dz in range(-view_radius, view_radius + 1):
		for dx in range(-view_radius, view_radius + 1):
			if dx * dx + dz * dz <= view_radius * view_radius + 1:
				out.append(center + Vector2i(dx, dz))
	out.sort_custom(func(a: Vector2i, b: Vector2i) -> bool: return (a - center).length_squared() < (b - center).length_squared())
	return out


func _physics_process(delta: float) -> void:
	_process_nav_dirty(delta)
	_left -= delta
	var player := get_tree().get_first_node_in_group("player") as Node3D
	if player == null:
		return
	if _left <= 0.0:
		_left = update_interval
		update_streaming(player.global_position)
	_finish_one()


func update_streaming(pos: Vector3) -> void:
	var wanted := wanted_chunks(pos)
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
	var center := gen.chunk_of(pos)
	var unload_r2 := (view_radius + 1) * (view_radius + 1) + 1
	_mutex.lock()
	for i in range(_queue.size() - 1, -1, -1):
		if not wanted_set.has(_queue[i]):
			_pending.erase(_queue[i])
			_queue.remove_at(i)
	_mutex.unlock()
	for c: Vector2i in chunks.keys():
		if (c - center).length_squared() > unload_r2:
			unload(c)


func _finish_one() -> void:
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
		return
	_pending.erase(done)
	if not chunks.has(done):
		_instantiate(data)


func _instantiate(data: Dictionary) -> TerrainChunk:
	var c := Vector2i(data["cx"], data["cz"])
	var chunk := TerrainChunk.new()
	chunk.set_meta("chunk_size", gen.chunk_size)
	chunk.setup(data, gen, states.get(key(c), {}), _nav_template, structure_boxes_for(c))
	add_child(chunk)
	chunks[c] = chunk
	loaded_count_total += 1
	return chunk


func unload(c: Vector2i) -> void:
	var chunk: TerrainChunk = chunks.get(c)
	if chunk == null:
		return
	var st := chunk.collect_states()
	if st.is_empty():
		states.erase(key(c))
	else:
		states[key(c)] = st
	chunks.erase(c)
	_nav_dirty.erase(c)
	remove_child(chunk)
	chunk.queue_free()
	unloaded_count_total += 1


func is_ready_around(pos: Vector3) -> bool:
	return chunks.has(gen.chunk_of(pos))


func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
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
	if v != gen.world_version:
		rebuild_world(v)
	var s: Variant = d.get("states", {})
	states = s if typeof(s) == TYPE_DICTIONARY else {}
	# 불러온 상태를 지금 올라와 있는 청크에도 적용
	for c: Vector2i in chunks:
		var st: Dictionary = states.get(key(c), {})
		for r: ResourceNode in chunks[c].resources:
			if st.has(r.node_id):
				r.load_state(st[r.node_id])
			else:
				r.set_remaining(r.capacity)
		for lc: LootContainer in chunks[c].containers:
			lc.load_state(st.get(lc.node_id, {}))


## 월드 판을 바꿔 지형 생성기를 새로 만들고, 올라와 있던 청크를 모두 내린다(상태는 불러온 저장이 대신함).
func rebuild_world(version: int) -> void:
	_mutex.lock()
	_queue.clear()
	_results.clear()
	gen = TerrainGen.new(cfg, {}, version)
	_mutex.unlock()
	_pending.clear()
	_nav_dirty.clear()
	for c: Vector2i in chunks.keys():
		var chunk: TerrainChunk = chunks[c]
		remove_child(chunk)
		chunk.queue_free()
	chunks.clear()


# ---------------------------------------------------------------- 건축물 → 길찾기

## 청크 c의 굽기 범위(경계 여유 포함)에 걸친 건축물 상자들 [{size, xform(청크 기준), walkable}].
func structure_boxes_for(c: Vector2i) -> Array:
	var out: Array = []
	if not is_inside_tree():
		return out
	var o := gen.chunk_origin(c.x, c.y)
	var rect := _nav_rect(c)
	var to_local := Transform3D(Basis(), -o)
	for n in get_tree().get_nodes_in_group("structures"):
		var piece := n as StructurePiece
		if piece == null or piece.is_queued_for_deletion() or not piece.nav_rect().intersects(rect):
			continue
		var walkable := piece.is_nav_walkable()
		for b: Dictionary in piece.nav_boxes():
			out.append({"size": b["size"], "xform": to_local * (b["xform"] as Transform3D), "walkable": walkable})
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


## 기다린 시간이 지난 청크를 다시 굽는다. 첫 메시가 아직 서버에 안 들어갔거나 굽는 중이면 다음으로 미룬다.
func _process_nav_dirty(delta: float) -> void:
	for c: Vector2i in _nav_dirty.keys():
		var left: float = _nav_dirty[c] - delta
		var chunk: TerrainChunk = chunks.get(c)
		if chunk == null:
			_nav_dirty.erase(c)
			continue
		if left > 0.0 or not chunk.is_nav_current() or chunk.nav_rebaking:
			_nav_dirty[c] = left
			continue
		_nav_dirty.erase(c)
		chunk.rebake_nav(structure_boxes_for(c))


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
