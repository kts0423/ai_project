## Phase 7: 코드 애니메이션(좀비 걷기·공격·맞음·비명·자폭 부풂, 플레이어 시점 흔들림). 뼈대 모델이 있으면 맞음·죽음은 모델 동작으로 확인.
extends TestCase

var arena: Node3D
var player: Player
var spawner: ZombieSpawner


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	await physics_frames(10)


func test_walking_zombie_sways_and_swings_arms() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -12), 1)
	z.hear_noise(Vector3(0, 0, -2), 50.0)
	var ys: Array[float] = []
	var arm_rx: Array[float] = []
	for i in 60:
		await get_tree().physics_frame
		ys.append(z.visual.position.y)
		arm_rx.append(z._arm_l.rotation.x)
	if z.figure.has_model():
		assert_true(z.figure.current_action() in ["walk", "run"], "뼈대 모델은 걷기·뛰기 동작(흔들림은 애니메이션에 들어 있음): %s" % z.figure.current_action())
	else:
		assert_gt(ys.max() - ys.min(), 0.02, "걸으면 몸이 오르내림")
	assert_gt(arm_rx.max() - arm_rx.min(), 0.1, "팔을 휘저음(도형 팔 계산)")


func test_idle_zombie_settles_to_rest_pose() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -12), 2)
	z.face(Vector3(0, 0, -30))
	z._set_state(Zombie.State.IDLE)
	z.idle_left = 99.0
	await physics_frames(30)
	assert_almost(z.visual.position.y, 0.0, 0.001, "서 있으면 흔들림 없음")
	assert_true(z._arm_l.transform.is_equal_approx(z._arm_l_base), "팔 제자리")


func test_attack_lunges_arms_and_hit_leans_back() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -1.3), 3)
	z.face(player.global_position)
	var min_z := 0.0
	var t0 := Time.get_ticks_msec()
	while z.figure.attack_anim <= 0.0 and Time.get_ticks_msec() - t0 < 4000:
		await get_tree().physics_frame
	assert_gt(z.figure.attack_anim, 0.0, "공격하면 팔 뻗기 시작")
	for i in 10:
		await get_tree().physics_frame
		min_z = minf(min_z, z._arm_l.position.z - z._arm_l_base.origin.z)
	assert_lt(min_z, -0.1, "팔이 앞으로 나감")
	z.take_damage(1.0)
	await get_tree().physics_frame
	if z.figure.has_model():
		assert_true(z.figure.current_action().begins_with("attack"), "뼈대 모델: 공격 중 맞아도 공격 동작은 끊기지 않음(%s)" % z.figure.current_action())
	else:
		assert_lt(z.visual.rotation.x, -0.1, "맞으면 뒤로 젖힘")


func test_dead_zombie_falls_and_pose_resets_on_reuse() -> void:
	Ragdoll.enabled = false  # 멀리서 죽을 때의 애니메이션(가까이의 물리 몸은 test_physics)
	var z := spawner.spawn("walker", Vector3(0, 0, -5), 4)
	z.take_damage(9999.0)
	await physics_frames(40)
	if z.figure.has_model():
		assert_eq(z.figure.current_action(), "death", "쓰러지는 동작(뼈대 모델)")
	else:
		assert_almost(z.visual.rotation.x, -PI / 2, 0.05, "쓰러짐")
	z.deactivate()
	var again := spawner.spawn("runner", Vector3(0, 0, -8), 5)
	assert_true(again == z, "풀에서 다시 씀")
	assert_almost(again.visual.rotation.x, 0.0, 0.001, "다시 쓰면 바로 섬")
	assert_true(again._arm_r.transform.is_equal_approx(again._arm_r_base))
	if again.figure.has_model():
		assert_eq(again.figure.current_action(), "idle", "다시 쓰면 서기 동작")
	Ragdoll.enabled = true


func test_far_zombie_not_animated() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -55), 6)
	z.hear_noise(Vector3(0, 0, -50), 50.0)
	await physics_frames(30)
	assert_almost(z.figure.walk_phase, 0.0, 0.0001, "멀면 애니메이션 계산 안 함")
	assert_gt(z.global_position.distance_to(Vector3(0, 0, -55)), 0.3, "이동은 함")


func test_bloater_swells_while_fuse_burns() -> void:
	var b := spawner.spawn("bloater", Vector3(0, 0, -20), 7)
	var base := float(b.cfg["scale"])
	b._light_fuse()
	var scales: Array[float] = []
	for i in 20:
		await get_tree().physics_frame
		scales.append(b.visual.scale.x)
	assert_gt(scales.max() - scales.min(), base * 0.05, "부풀었다 줄었다 함")


func test_screamer_tilts_head_when_screaming() -> void:
	var s := spawner.spawn("screamer", Vector3(0, 0, -10), 8)
	s.face(player.global_position)
	s.think_left = 0.0
	await physics_frames(3)
	assert_eq(s.screams, 1)
	assert_gt(s._head.rotation.x, 0.2, "고개를 젖힘")


func test_player_view_bob() -> void:
	var base_y := player.camera_base.y
	player.move_input = Vector2(0, 1)
	var ys: Array[float] = []
	for i in 90:
		await get_tree().physics_frame
		ys.append(player.camera.position.y)
	assert_gt(ys.max() - ys.min(), 0.02, "걸으면 시점이 오르내림")
	assert_true(ys.max() <= base_y + 0.0001, "기준보다 위로는 안 감")
	player.move_input = Vector2.ZERO
	await physics_frames(60)
	assert_almost(player.camera.position.y, base_y, 0.002, "멈추면 제자리")
	player.sight.view_bob = false
	player.move_input = Vector2(0, 1)
	ys.clear()
	for i in 60:
		await get_tree().physics_frame
		ys.append(player.camera.position.y)
	assert_almost(ys.max() - ys.min(), 0.0, 0.0001, "끄면 흔들림 없음")
