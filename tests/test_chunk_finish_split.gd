extends TestCase
## v0.26 이동 중 끊김 줄이기: 청크 완성을 여러 프레임으로 나눈다.
## 길찾기 원본은 작업 스레드에서, 지면 충돌·첫 길찾기 굽기 시작은 다음 프레임들에서. 결과(충돌·길찾기)는 예전과 같아야 한다.

const C := Vector3(400, 0, -300)


func _cm() -> ChunkManager:
	var cm := ChunkManager.new()
	add_child(cm)
	return cm


func _ground_body(ch: TerrainChunk) -> StaticBody3D:
	return ch.get_node_or_null("GroundBody") as StaticBody3D


## 작업 스레드 결과가 나올 때까지 기다린다(실제 시간).
func _wait_result(cm: ChunkManager, c: Vector2i) -> bool:
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 20000:
		cm._mutex.lock()
		var ready := cm._results.has(c)
		cm._mutex.unlock()
		if ready:
			return true
		await get_tree().process_frame
	return false


## 건축물 덩어리 하나(ChunkManager.structure_solids_for와 같은 형식).
func _solid(size: Vector3, center: Vector3, walkable: bool) -> Dictionary:
	var b := PieceShapes.box(size, center)
	return {"verts": b["verts"], "n": b["n"], "walkable": walkable}


func test_streamed_chunk_finishes_over_three_frames() -> void:
	var cm := _cm()
	var c := cm.gen.chunk_of(C)
	cm._pending[c] = true
	cm._mutex.lock()
	cm._queue.append(c)
	cm._mutex.unlock()
	cm._sem.post()
	assert_true(await _wait_result(cm, c), "작업 스레드가 청크를 만듦")
	cm._mutex.lock()
	var data: Dictionary = cm._results[c]
	cm._mutex.unlock()
	assert_true(data.get("nav_src") is NavigationMeshSourceGeometryData3D, "길찾기 원본도 작업 스레드에서")
	assert_true((data["nav_src"] as NavigationMeshSourceGeometryData3D).has_data(), "원본에 지면이 들어 있음")
	# 1프레임: 청크 노드(지면 모양·자원·건물)만
	cm._finish_one()
	var ch: TerrainChunk = cm.chunks.get(c)
	assert_true(ch != null, "청크 생김")
	assert_true(ch.has_pending_collision(), "지면 충돌은 아직")
	assert_true(_ground_body(ch) == null)
	assert_true(ch.has_pending_bake(), "길찾기 굽기도 아직")
	assert_false(cm.is_ready_around(cm.gen.chunk_origin(c.x, c.y) + Vector3(5, 0, 5)), "충돌 전에는 준비 안 됨")
	# 2프레임: 지면 충돌
	cm._finish_one()
	assert_false(ch.has_pending_collision())
	assert_true(_ground_body(ch) != null, "지면 충돌 생김")
	assert_true(ch.has_pending_bake(), "굽기는 다음 프레임")
	assert_true(cm.is_ready_around(cm.gen.chunk_origin(c.x, c.y) + Vector3(5, 0, 5)))
	# 3프레임: 길찾기 굽기 시작 → 비동기로 완성
	cm._finish_one()
	assert_false(ch.has_pending_bake())
	var t0 := Time.get_ticks_msec()
	while not ch.nav_ready and Time.get_ticks_msec() - t0 < 20000:
		await get_tree().process_frame
	assert_true(ch.nav_ready, "길찾기 지역 생김")
	assert_true(cm._collision_queue.is_empty(), "마무리 대기 비움")


func test_split_and_direct_give_same_collision_and_nav() -> void:
	var cm := _cm()
	var c := cm.gen.chunk_of(C)
	var data := ChunkBuilder.build_chunk(cm.gen, c.x, c.y)
	var direct := cm._instantiate(data)
	assert_false(direct.has_pending_collision(), "바로 만들기는 충돌까지")
	assert_false(direct.has_pending_bake(), "바로 만들기는 굽기 시작까지")
	var faces_direct := ((_ground_body(direct).get_child(0) as CollisionShape3D).shape as ConcavePolygonShape3D).get_faces()
	# 같은 청크를 나눠 만들기(작업 스레드 원본 사용)로
	cm.unload(c)
	var data2 := ChunkBuilder.build_chunk(cm.gen, c.x, c.y)
	data2["nav_src"] = TerrainChunk.nav_source_base(data2)
	var split := cm._instantiate(data2, true)
	split.build_ground_collision()
	split.start_nav_bake()
	var faces_split := ((_ground_body(split).get_child(0) as CollisionShape3D).shape as ConcavePolygonShape3D).get_faces()
	assert_eq(faces_split.size(), faces_direct.size(), "지면 충돌 삼각형 수 같음")
	assert_true(faces_split == faces_direct, "지면 충돌 같음")
	# 길찾기 원본: 작업 스레드(기본) + 건축물 = 예전 한 번에 만들기와 같은 내용
	var boxes := [_solid(Vector3(2, 3, 0.2), Vector3(10, cm.gen.height(C.x + 10, C.z) + 1.5, 10), false),
		_solid(Vector3(3, 0.2, 3), Vector3(20, cm.gen.height(C.x + 20, C.z) + 0.1, 20), true)]
	var nm1 := NavigationMesh.new()
	var whole := TerrainChunk.nav_source(data2, nm1, cm.gen.chunk_size, boxes)
	var parts := TerrainChunk.nav_source_base(data2)
	var nm2 := NavigationMesh.new()
	TerrainChunk.set_bake_bounds(nm2, cm.gen.chunk_size)
	TerrainChunk.add_structures_to_source(parts, boxes)
	assert_true(whole.get_vertices() == parts.get_vertices(), "정점 같음")
	assert_true(whole.get_indices() == parts.get_indices(), "삼각형 같음")
	assert_eq(whole.get_projected_obstructions().size(), parts.get_projected_obstructions().size(), "장애물 수 같음")
	assert_gt(parts.get_projected_obstructions().size(), 0)
	assert_true(nm1.filter_baking_aabb.is_equal_approx(nm2.filter_baking_aabb), "굽기 범위 같음")
	var t0 := Time.get_ticks_msec()
	while not split.nav_ready and Time.get_ticks_msec() - t0 < 20000:
		await get_tree().process_frame
	assert_true(split.nav_ready, "나눠 만든 청크도 길찾기 완성")


func test_load_around_now_finishes_pending_chunk_immediately() -> void:
	var cm := _cm()
	var c := cm.gen.chunk_of(C)
	var data := ChunkBuilder.build_chunk(cm.gen, c.x, c.y)
	data["nav_src"] = TerrainChunk.nav_source_base(data)
	var ch := cm._instantiate(data, true)
	cm._collision_queue.append(c)
	assert_true(ch.has_pending_collision())
	# 플레이어가 그 칸으로 순간이동하면(불러오기 등) 바로 마무리
	cm.load_around_now(C, 0)
	assert_false(ch.has_pending_collision(), "서 있는 칸은 바로 충돌")
	assert_false(ch.has_pending_bake(), "굽기도 시작")
	assert_true(cm.is_ready_around(C))
	cm._finish_one()
	assert_true(cm._collision_queue.is_empty(), "이미 끝난 칸은 대기에서 빠짐")


func test_unloaded_pending_chunk_is_skipped() -> void:
	var cm := _cm()
	var c := cm.gen.chunk_of(C)
	var data := ChunkBuilder.build_chunk(cm.gen, c.x, c.y)
	cm._instantiate(data, true)
	cm._collision_queue.append(c)
	cm.unload(c)
	cm._finish_one()
	assert_true(cm._collision_queue.is_empty(), "내린 청크는 건너뜀")


func test_old_mode_still_finishes_in_one_frame() -> void:
	var cm := _cm()
	cm.split_finish = false
	var c := cm.gen.chunk_of(C)
	cm._pending[c] = true
	cm._mutex.lock()
	cm._queue.append(c)
	cm._mutex.unlock()
	cm._sem.post()
	assert_true(await _wait_result(cm, c))
	cm._finish_one()
	var ch: TerrainChunk = cm.chunks.get(c)
	assert_true(ch != null and not ch.has_pending_collision() and not ch.has_pending_bake(), "예전 방식(비교용)은 한 번에")
	assert_true(cm._collision_queue.is_empty())


func test_player_lands_on_streamed_ground() -> void:
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	var player: Player = world.get_node("Player")
	player.use_device_input = false
	var cm: ChunkManager = world.get_node("ChunkManager")
	await physics_frames(20)
	# 멀리 순간이동: 서 있는 칸은 바로, 나머지는 나눠서 → 몇 초 뒤 둘레 청크가 모두 충돌까지 완성
	var far := Vector3(-330, 0, -350)
	while absf(cm.gen.height(far.x + 2.0, far.z) - cm.gen.height(far.x - 2.0, far.z)) > 0.3 \
			or absf(cm.gen.height(far.x, far.z + 2.0) - cm.gen.height(far.x, far.z - 2.0)) > 0.3:
		far.x -= 1.0  # 비탈에서 미끄러지지 않을 평평한 곳
	far.y = cm.gen.height(far.x, far.z) + 0.3
	cm.load_around_now(far, 0)
	player.global_position = far
	player.velocity = Vector3.ZERO
	var t0 := Time.get_ticks_msec()
	var done := false
	while Time.get_ticks_msec() - t0 < 25000 and not done:
		await get_tree().physics_frame
		done = true
		for c in cm.wanted_chunks(far):
			var ch: TerrainChunk = cm.chunks.get(c)
			done = done and ch != null and not ch.has_pending_collision() and not ch.has_pending_bake()
	assert_true(done, "둘레 청크가 모두 충돌·굽기 시작까지")
	await physics_frames(20)
	assert_true(player.is_on_floor(), "땅 위에 섬")
	assert_almost(player.global_position.y, cm.gen.height(far.x, far.z), 0.3)
	world.queue_free()
	await process_frames(2)


func test_worker_source_gets_current_structures_and_bounds() -> void:
	var cm := _cm()
	var c := cm.gen.chunk_of(C)
	var data := ChunkBuilder.build_chunk(cm.gen, c.x, c.y)
	data["nav_src"] = TerrainChunk.nav_source_base(data)
	var base_obs := (data["nav_src"] as NavigationMeshSourceGeometryData3D).get_projected_obstructions().size()
	var o := cm.gen.chunk_origin(c.x, c.y)
	var wall := _solid(Vector3(2, 3, 0.2), Vector3(10, cm.gen.height(o.x + 10, o.z + 10) + 1.5, 10), false)
	var ch := TerrainChunk.new()
	ch.defer_collision = true
	ch.set_meta("chunk_size", cm.gen.chunk_size)
	ch.setup(data, cm.gen, {}, cm._nav_template, [wall])
	cm.add_child(ch)
	assert_true(ch.has_pending_bake())
	var nm: NavigationMesh = ch._pending_bake[0]
	var src: NavigationMeshSourceGeometryData3D = ch._pending_bake[1]
	assert_eq(src.get_projected_obstructions().size(), base_obs + 1, "완성 때 지금의 건축물(벽)을 더함")
	var b := nm.border_size
	assert_true(nm.filter_baking_aabb.is_equal_approx(AABB(Vector3(-b, -200, -b), Vector3(cm.gen.chunk_size + 2.0 * b, 400, cm.gen.chunk_size + 2.0 * b))), "굽기 범위를 청크 경계+테두리로")
	ch.build_ground_collision()
	ch.start_nav_bake()
	var t0 := Time.get_ticks_msec()
	while not ch.nav_ready and Time.get_ticks_msec() - t0 < 20000:
		await get_tree().process_frame
	assert_true(ch.nav_ready)


## v0.27: 내린 청크는 바로 트리에서 빠지고, 지우기는 다음 프레임들에 나눠 한다.
func test_unloaded_chunks_leave_tree_now_and_free_later() -> void:
	var cm := _cm()
	var base := cm.gen.chunk_of(C)
	var made: Array[TerrainChunk] = []
	for i in 3:
		var c := base + Vector2i(i, 0)
		made.append(cm._instantiate(ChunkBuilder.build_chunk(cm.gen, c.x, c.y)))
	for i in 3:
		cm.unload(base + Vector2i(i, 0))
	for ch in made:
		assert_false(ch.is_inside_tree(), "내린 즉시 트리에서 빠짐")
		assert_true(is_instance_valid(ch), "그 프레임에는 아직 안 지움")
	assert_eq(cm.free_pending_count(), 3)
	cm._free_some()
	assert_lt(cm.free_pending_count(), 3, "한 번에 적어도 하나는 지움")
	assert_false(is_instance_valid(made[0]), "먼저 내린 것부터 지움")
	var t0 := Time.get_ticks_msec()
	while cm.free_pending_count() > 0 and Time.get_ticks_msec() - t0 < 5000:
		await get_tree().physics_frame
	assert_eq(cm.free_pending_count(), 0, "플레이어가 없어도 프레임마다 지워 나감")
	for ch in made:
		assert_false(is_instance_valid(ch), "모두 지워짐")


func test_free_waits_for_frames_without_finishing_work() -> void:
	var cm := _cm()
	var base := cm.gen.chunk_of(C)
	var ch := cm._instantiate(ChunkBuilder.build_chunk(cm.gen, base.x, base.y))
	cm.unload(base)
	# 플레이어가 있으면 청크 마무리를 하는 프레임에는 지우지 않는다
	var p := Node3D.new()
	p.add_to_group("player")
	add_child(p)
	p.global_position = C
	cm._left = 999.0
	var c2 := base + Vector2i(1, 0)
	cm._mutex.lock()
	cm._results[c2] = ChunkBuilder.build_chunk(cm.gen, c2.x, c2.y)
	cm._mutex.unlock()
	cm._physics_process(0.016)
	assert_true(cm.chunks.has(c2), "이 프레임에 청크를 붙임")
	assert_true(is_instance_valid(ch), "일한 프레임에는 안 지움")
	var c2_node: TerrainChunk = cm.chunks[c2]
	var steps := 0
	while steps < 20 and (c2_node.has_pending_buildings() or c2_node.has_pending_collision() or c2_node.has_pending_bake()):
		cm._physics_process(0.016)  # 나머지 건물 → 지면 충돌 → 길찾기 굽기 시작
		steps += 1
		assert_true(is_instance_valid(ch), "마무리 단계 동안에도 안 지움")
	assert_true(steps >= 2 and steps < 20, "마무리가 여러 프레임에 나뉘어 끝남: %d" % steps)
	cm._physics_process(0.016)
	assert_false(is_instance_valid(ch), "한가한 프레임에 지움")
	p.queue_free()


func test_old_free_mode_frees_at_frame_end() -> void:
	var cm := _cm()
	cm.spread_free = false
	var base := cm.gen.chunk_of(C)
	var ch := cm._instantiate(ChunkBuilder.build_chunk(cm.gen, base.x, base.y))
	cm.unload(base)
	assert_eq(cm.free_pending_count(), 0)
	await get_tree().process_frame
	assert_false(is_instance_valid(ch), "예전 방식은 그 프레임 끝에 지움")
