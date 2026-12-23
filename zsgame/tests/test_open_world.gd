extends TestCase

const SLOT := "unit_test_open_world"
var world: Node3D
var player: Player
var cm: ChunkManager


func before_each() -> void:
	SaveSystem.delete_save(SLOT)
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	await physics_frames(40)


func after_each() -> void:
	SaveSystem.delete_save(SLOT)


func _teleport(pos: Vector3) -> void:
	cm.load_around_now(pos, 1)
	player.global_position = pos
	player.velocity = Vector3.ZERO


func test_starts_on_ground_with_chunks() -> void:
	assert_true(player.is_on_floor(), "시작하자마자 땅 위")
	assert_almost(player.global_position.y, cm.gen.height(0, 0), 0.05)
	assert_gt(cm.chunks.size(), 8, "주변 3x3 청크 이상")
	var start_chunk: TerrainChunk = cm.chunks.get(Vector2i(0, -1))
	assert_true(start_chunk != null and start_chunk.building != null, "시작 지점 앞 집")
	if start_chunk != null and start_chunk.building != null:
		assert_eq(start_chunk.building.get_meta("building_type"), "house")
	assert_lt(world.start_load_ms, 3000.0, "시작 지형 즉시 생성 시간 (%.0fms)" % world.start_load_ms)
	assert_eq(Music.mode, "world", "월드에 들어오면 월드 음악 상황")
	print("    [성능] 시작 3x3 청크 즉시 생성: %.0fms (클라우드 CPU)" % world.start_load_ms)


func test_streaming_follows_player() -> void:
	var far := Vector3(320, 0, 0)
	far.y = cm.gen.height(far.x, far.z) + 0.3
	_teleport(far)
	var t0 := Time.get_ticks_msec()
	var wanted := cm.wanted_chunks(far)
	while Time.get_ticks_msec() - t0 < 20000:
		await get_tree().physics_frame
		var all := true
		for c in wanted:
			all = all and cm.chunks.has(c)
		if all:
			break
	for c in wanted:
		assert_true(cm.chunks.has(c), "새 위치 주변 청크 %s" % [c])
	assert_false(cm.chunks.has(Vector2i(0, 0)), "멀어진 시작 청크는 내림")
	await physics_frames(30)
	assert_true(player.is_on_floor(), "새 위치에서도 땅 위")


func test_load_far_save_builds_ground_immediately() -> void:
	var far := Vector3(-450, 0, -380)
	far.y = cm.gen.height(far.x, far.z) + 0.2
	_teleport(far)
	await physics_frames(30)
	assert_eq(SaveSystem.save_game(SLOT), OK)
	_teleport(Vector3(0, cm.gen.height(0, 0) + 0.2, 0))
	await physics_frames(30)
	# 먼 곳 청크가 내려간 상태에서 불러오기
	var far_chunk := cm.gen.chunk_of(far)
	cm.unload(far_chunk)
	assert_false(cm.chunks.has(far_chunk))
	assert_eq(SaveSystem.load_game(SLOT), OK)
	assert_true(cm.chunks.has(far_chunk), "불러오자마자 발밑 청크가 있음")
	await physics_frames(40)
	assert_true(player.is_on_floor(), "불러온 위치에서 땅 위")
	assert_lt(player.global_position.distance_to(far), 1.0, "저장한 위치")
	assert_eq(world.rescued_count, 0, "떨어져서 구조된 적 없음")


func test_fall_through_rescue() -> void:
	var p := player.global_position
	player.global_position = p + Vector3(0, -8, 0)
	await physics_frames(2)
	assert_gt(player.global_position.y, cm.gen.height(p.x, p.z) - 0.5, "지형 아래로 빠지면 다시 올림")
	assert_eq(world.rescued_count, 1)


func test_hud_shows_biome() -> void:
	await physics_frames(3)
	var hud := world.get_node("HUD")
	var label: Label = hud._debug
	assert_true(label.text.contains("지역 "), "HUD에 지역 표시: %s" % label.text)


func test_autosave_on_timer() -> void:
	SaveSystem.delete_save(SaveSystem.AUTOSAVE_SLOT)
	world.autosave_sec = 0.3
	world._autosave_left = 0.3
	await physics_frames(40)
	assert_true(SaveSystem.has_save(SaveSystem.AUTOSAVE_SLOT), "자동 저장")
	SaveSystem.delete_save(SaveSystem.AUTOSAVE_SLOT)


func test_view_radius_and_shadows_follow_settings() -> void:
	Settings.set_value("view_radius", 2)
	assert_eq(cm.view_radius, 2, "시야 거리 설정")
	Settings.set_value("shadows", false)
	assert_false((world.get_node("Sun") as DirectionalLight3D).shadow_enabled, "그림자 끔")
	Settings.reset_to_defaults()
	assert_eq(cm.view_radius, 3)
	assert_true((world.get_node("Sun") as DirectionalLight3D).shadow_enabled)


func test_pending_load_from_main_menu() -> void:
	player.global_position = Vector3(5, cm.gen.height(5, 5) + 0.1, 5)
	assert_eq(SaveSystem.save_game(SLOT), OK)
	SaveSystem.pending_load_slot = SLOT
	var w2: Node3D = load("res://game/world/open_world.tscn").instantiate()
	w2.get_node("ZombieSpawner").enabled = false
	world.queue_free()
	await get_tree().process_frame
	add_child(w2)
	await physics_frames(10)
	var p2: Player = w2.get_node("Player")
	assert_eq(SaveSystem.pending_load_slot, "", "한 번만 불러옴")
	assert_lt(Vector2(p2.global_position.x - 5, p2.global_position.z - 5).length(), 0.5, "저장 위치에서 시작")
	world = w2
