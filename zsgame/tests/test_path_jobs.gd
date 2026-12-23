## 길찾기 나눠 처리하기(PathJobs·PathFollower) 시험.
extends TestCase

var arena: Node3D
var region: NavigationRegion3D
var body: Node3D
var spawner: ZombieSpawner


func before_each() -> void:
	arena = Node3D.new()
	add_child(arena)
	# x -40~40, z -40~40 평지. x 10~12는 z -40~30만 비어 있는 벽(돌아가야 함)
	var nm := NavigationMesh.new()
	nm.vertices = PackedVector3Array([
		Vector3(-40, 0, -40), Vector3(10, 0, -40), Vector3(10, 0, 30), Vector3(-40, 0, 30),
		Vector3(12, 0, -40), Vector3(40, 0, -40), Vector3(40, 0, 30), Vector3(12, 0, 30),
		Vector3(-40, 0, 40), Vector3(10, 0, 40), Vector3(12, 0, 40), Vector3(40, 0, 40)])
	for p: Array in [[0, 1, 2, 3], [4, 5, 6, 7], [3, 2, 9, 8], [2, 7, 10, 9], [7, 6, 11, 10]]:
		nm.add_polygon(PackedInt32Array(p))
	region = NavigationRegion3D.new()
	region.navigation_mesh = nm
	arena.add_child(region)
	body = Node3D.new()
	arena.add_child(body)
	spawner = ZombieSpawner.new()
	spawner.enabled = false
	arena.add_child(spawner)
	# 지도에 반영되고, 앞 시험에서 지운 지역까지 정리되어 지도 번호가 더 바뀌지 않을 때까지
	var map := body.get_world_3d().navigation_map
	var t0 := Time.get_ticks_msec()
	var last_change := t0
	var iter := -1
	while Time.get_ticks_msec() - t0 < 5000 and (iter <= 0 or Time.get_ticks_msec() - last_change < 150):
		if NavigationServer3D.map_get_iteration_id(map) != iter:
			iter = NavigationServer3D.map_get_iteration_id(map)
			last_change = Time.get_ticks_msec()
		await get_tree().physics_frame
	assert_lt(NavigationServer3D.map_get_closest_point(map, Vector3(30, 0, 0)).distance_to(Vector3(30, 0, 0)), 0.1, "시험 지도 준비")


func after_each() -> void:
	arena.queue_free()
	await physics_frames(2)


func _settle() -> void:
	var t0 := Time.get_ticks_msec()
	while PathJobs.pending() > 0 and Time.get_ticks_msec() - t0 < 5000:
		await get_tree().physics_frame


func test_path_goes_around_wall() -> void:
	var f := PathFollower.new(body)
	f.set_target(Vector3(30, 0, 0))
	assert_false(f.has_path(), "그 자리에서 계산하지 않는다")
	assert_eq(f.next_position(Vector3.ZERO, 0.016), Vector3.ZERO, "길이 오기 전에는 제자리를 돌려준다")
	await _settle()
	assert_true(f.has_path())
	var far_z := -1e9
	for p in f.path:
		far_z = maxf(far_z, p.z)
	assert_gt(far_z, 29.0, "벽 끝(z 30)을 돌아간다: %s" % f.path)
	# 따라가면 도착한다
	var steps := 0
	while not f.finished and steps < 2000:
		var next := f.next_position(body.global_position, 0.016)
		body.global_position = body.global_position.move_toward(next, 0.2)
		steps += 1
	assert_true(f.finished)
	assert_lt(body.global_position.distance_to(Vector3(30, 0, 0)), 1.0)


func test_same_target_is_not_searched_again() -> void:
	var f := PathFollower.new(body)
	f.set_target(Vector3(30, 0, 0))
	await _settle()
	var n := PathJobs.query_count
	for i in 20:
		f.set_target(Vector3(30, 0, 0.5))
		f.next_position(body.global_position, 0.05)
		await get_tree().physics_frame
	assert_eq(PathJobs.query_count, n, "목표가 0.5m 움직였을 뿐이면(거리 30m) 그대로")
	f.set_target(Vector3(30, 0, 6))
	await _settle()
	assert_eq(PathJobs.query_count, n + 1, "멀리 움직이면 다시 찾는다")
	assert_lt(f.path[-1].distance_to(Vector3(30, 0, 6)), 0.5)
	assert_almost(PathFollower.retarget_tolerance(2.0), PathFollower.RETARGET_MIN, 0.001, "가까우면 엄격")
	assert_almost(PathFollower.retarget_tolerance(200.0), PathFollower.RETARGET_MAX, 0.001, "멀어도 상한")


func test_unreachable_target_finishes_and_waits_before_retry() -> void:
	var f := PathFollower.new(body)
	f.set_target(Vector3(0, 12, 0))  # 하늘
	await _settle()
	for i in 5:
		body.global_position = f.next_position(body.global_position, 0.016)
	assert_true(f.finished, "갈 수 있는 끝까지 갔으면 끝")
	var n := PathJobs.query_count
	f.set_target(Vector3(0, 12, 0))
	await _settle()
	assert_true(f.finished)
	assert_eq(PathJobs.query_count, n, "막힌 곳에서 되풀이해 찾지 않는다")
	f.next_position(body.global_position, PathFollower.RETRY_SEC)
	f.set_target(Vector3(0, 12, 0))
	await _settle()
	assert_eq(PathJobs.query_count, n + 1, "시간이 지나면 다시 찾아본다")


func test_batches_are_limited() -> void:
	var fs: Array[PathFollower] = []
	for i in 30:
		var f := PathFollower.new(body)
		f.set_target(Vector3(30, 0, i))
		f.set_target(Vector3(30, 0, i + 20))
		fs.append(f)
	assert_eq(PathJobs.pending(), 30, "같은 좀비는 한 번만 줄 선다")
	var last := PathJobs.query_count
	var most := 0
	var t0 := Time.get_ticks_msec()
	while PathJobs.pending() > 0 and Time.get_ticks_msec() - t0 < 5000:
		await get_tree().physics_frame
		most = maxi(most, PathJobs.query_count - last)
		last = PathJobs.query_count
	assert_true(most > 0 and most <= PathJobs.MAX_PER_BATCH, "한 프레임에 보낸 수 %d" % most)
	for i in 30:
		assert_true(fs[i].has_path())
	assert_lt(fs[3].path[-1].distance_to(Vector3(30, 0, 23)), 0.5, "마지막에 정한 목표로 찾는다")


func test_reset_drops_running_result() -> void:
	var f := PathFollower.new(body)
	f.set_target(Vector3(30, 0, 0))
	while not f.in_flight:
		await get_tree().physics_frame
	f.reset()
	await _settle()
	assert_false(f.has_path(), "풀로 돌아간 좀비에 예전 길이 붙지 않는다")
	var gone := Node3D.new()
	arena.add_child(gone)
	var g := PathFollower.new(gone)
	g.set_target(Vector3(30, 0, 0))
	gone.free()
	await _settle()
	assert_false(g.has_path(), "사라진 몸은 건너뛴다")


func test_new_path_skips_ground_already_covered() -> void:
	body.global_position = Vector3(-30, 0, 0)
	var f := PathFollower.new(body)
	f.set_target(Vector3(5, 0, 0))
	while not f.in_flight:
		await get_tree().physics_frame
	body.global_position = Vector3(-28, 0, 0)  # 계산하는 동안 2m 걸어옴
	await _settle()
	assert_gt(f.next_position(body.global_position, 0.016).x, -28.0, "뒤로 돌아가지 않는다")


func test_waypoint_above_a_ledge_counts_as_reached() -> void:
	# 턱 아래에 서면 길 점이 0.86m 위에 있을 수 있다(계단 앞에서 좀비가 제자리걸음하던 문제)
	var f := PathFollower.new(body)
	f.path = PackedVector3Array([Vector3(0, 0.86, 0), Vector3(0, 1.0, -5)])
	assert_eq(f.next_position(Vector3(0.1, 0, 0), 0.016), Vector3(0, 1.0, -5), "턱 위의 점도 지난 것으로")
	f.path = PackedVector3Array([Vector3(0, 3.0, 0), Vector3(0, 3.0, -5)])
	f.index = 0
	assert_eq(f.next_position(Vector3.ZERO, 0.016), Vector3(0, 3.0, 0), "위층의 점은 지난 것이 아님")


func test_stuck_zombie_searches_again() -> void:
	var f := PathFollower.new(body)
	f.set_target(Vector3(30, 0, 0))
	await _settle()
	var n := PathJobs.query_count
	for i in 3:
		f.next_position(body.global_position, PathFollower.CHECK_SEC)
	await _settle()
	assert_eq(PathJobs.query_count, n, "잠깐 멈춘 것은 그대로")
	for i in 3:
		f.next_position(body.global_position, PathFollower.CHECK_SEC)
	await _settle()
	assert_eq(PathJobs.query_count, n + 1, "1초 넘게 제자리면 다시 찾는다")


func test_noise_spreads_thinking_over_frames() -> void:
	var zs: Array[Zombie] = []
	for i in 40:
		zs.append(spawner.spawn("walker", Vector3(-35 + (i % 8) * 3, 0.05, -20 + (i / 8) * 3), i + 1))
	await physics_frames(5)
	for z in zs:
		z.think_left = 0.15
	EventBus.noise_emitted.emit(Vector3(0, 0, -10), 100.0)
	var heard := 0
	for z in zs:
		if z.state == Zombie.State.INVESTIGATE and z.last_known_pos == Vector3(0, 0, -10):
			heard += 1
	assert_eq(heard, 40, "모두 바로 소리 쪽으로")
	var before: Array[int] = []
	for z in zs:
		before.append(z.think_count)
	var most := 0
	var total := 0
	for i in 12:
		await get_tree().physics_frame
		await get_tree().process_frame
		var n := 0
		for k in zs.size():
			n += zs[k].think_count - before[k]
			before[k] = zs[k].think_count
		most = maxi(most, n)
		total += n
	assert_true(total >= 40, "0.2초 안에 모두 판단: %d" % total)
	assert_lt(most, 25, "한 프레임에 몰리지 않는다: %d" % most)
