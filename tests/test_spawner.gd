extends TestCase

var arena: Node3D
var player: Player
var spawner: ZombieSpawner


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self, [], 140.0)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	await physics_frames(10)


func test_spawns_up_to_max_at_distance() -> void:
	spawner.max_alive = 6
	spawner.spawn_interval = 0.05
	spawner.enabled = true
	await physics_frames(60)
	assert_eq(spawner.active_count(), 6, "최대 수까지 유지")
	for z in spawner.get_active():
		var d := Vector2(z.global_position.x, z.global_position.z).length()
		assert_true(d >= spawner.min_distance * 0.8 and d <= spawner.max_distance * 1.2, "거리 %.1f" % d)
	await physics_frames(30)
	assert_eq(spawner.active_count(), 6, "초과 생성 없음")


func test_pool_reuses_instances() -> void:
	for i in 5:
		spawner.spawn("walker", Vector3(i * 2.0, 0, -30))
	assert_eq(spawner.instantiated_count, 5)
	for z in spawner.get_active():
		z.take_damage(1000.0)
	await physics_frames(int(Zombie.CORPSE_SEC * 60) + 10)
	assert_eq(spawner.active_count(), 0, "시체는 시간이 지나면 정리")
	for i in 5:
		spawner.spawn("runner", Vector3(i * 2.0, 0, -30))
	assert_eq(spawner.instantiated_count, 5, "새로 만들지 않고 재사용")
	assert_eq(spawner.active_count(), 5)
	for z in spawner.get_active():
		assert_eq(z.type_id, "runner")
		assert_almost(z.health, 40.0, 0.01, "재사용 시 체력 초기화")


func test_far_zombies_despawn() -> void:
	spawner.despawn_distance = 40.0
	var z := spawner.spawn("walker", Vector3(0, 0, -60))
	await physics_frames(3)
	assert_false(z.is_active(), "너무 먼 좀비는 비활성화")


func test_think_rate_depends_on_distance() -> void:
	var near := spawner.spawn("walker", Vector3(0, 0, -10))
	var far := spawner.spawn("walker", Vector3(0, 0, -65))
	near._face(near.global_position + Vector3(0, 0, -1))
	far._face(far.global_position + Vector3(0, 0, -1))
	# 좀비마다 간격이 ±15% 다르므로(한 프레임에 몰리지 않게) 같은 값으로 맞춰 거리 차이만 본다
	near._think_offset = 0.5
	far._think_offset = 0.5
	near.think_left = 0.0
	far.think_left = 0.0
	var n0 := near.think_count
	var f0 := far.think_count
	await physics_frames(120)
	assert_gt(near.think_count - n0, (far.think_count - f0) * 2, "가까운 좀비가 더 자주 판단")


func _measure_frames(n: int) -> Dictionary:
	var samples: Array[float] = []
	var t0 := Time.get_ticks_usec()
	for i in n:
		await get_tree().physics_frame
		var t1 := Time.get_ticks_usec()
		samples.append((t1 - t0) / 1000.0)
		t0 = t1
	samples.sort()
	var avg := 0.0
	for s in samples:
		avg += s
	avg /= samples.size()
	return {"avg": avg, "p95": samples[int(samples.size() * 0.95)], "max": samples[-1]}


func test_fifty_zombies_performance() -> void:
	# Phase 2 목표 50마리. --fixed-fps 모드에서는 프레임이 쉬지 않고 돌기 때문에
	# 물리 프레임 사이의 실제 시간 = 그 프레임의 CPU 처리 시간이다(클라우드 CPU 기준, 노트북 아님).
	await physics_frames(5)
	var base: Dictionary = await _measure_frames(120)
	for i in 50:
		var a := TAU * i / 50.0
		var z := spawner.spawn(["walker", "runner", "brute"][i % 3], Vector3(cos(a) * 15.0, 0, sin(a) * 15.0))
		z._face(player.global_position)
	await physics_frames(10)
	var chasing := 0
	for z in spawner.get_active():
		if z.state in [Zombie.State.CHASE, Zombie.State.ATTACK]:
			chasing += 1
	var r: Dictionary = await _measure_frames(240)
	print("    [성능] 프레임 처리 시간(클라우드 CPU): 좀비 0마리 평균 %.2fms / 50마리(추적 %d) 평균 %.2fms, 95%% %.2fms, 최대 %.2fms" % [base["avg"], chasing, r["avg"], r["p95"], r["max"]])
	assert_eq(spawner.active_count(), 50)
	assert_gt(chasing, 40, "대부분 추적 중이어야 의미 있는 측정")
	assert_lt(r["avg"], 8.0, "평균 8ms 미만 (60fps 예산 16.7ms의 절반)")


func test_horde_performance_150() -> void:
	# Phase 6 습격 규모 확인: 150마리가 한꺼번에 추적할 때(클라우드 CPU, 렌더링 제외)
	await physics_frames(5)
	for i in 150:
		var a := TAU * i / 150.0
		var r := 12.0 + (i % 5) * 4.0
		var z := spawner.spawn(["walker", "runner", "brute"][i % 3], Vector3(cos(a) * r, 0, sin(a) * r))
		z._face(player.global_position)
	await physics_frames(10)
	var chasing := 0
	for z in spawner.get_active():
		if z.state in [Zombie.State.CHASE, Zombie.State.ATTACK, Zombie.State.INVESTIGATE]:
			chasing += 1
	var r: Dictionary = await _measure_frames(240)
	print("    [성능] 좀비 150마리(추적·접근 %d) 프레임 처리: 평균 %.2fms, 95%% %.2fms, 최대 %.2fms" % [chasing, r["avg"], r["p95"], r["max"]])
	assert_eq(spawner.active_count(), 150)
