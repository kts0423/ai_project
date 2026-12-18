## 실제 아트 3단계: 좀비를 Kenney Animated Characters(CC0) 뼈대 모델로 표시(피부 텍스처, 서기·달리기 애니메이션, 팔 앞으로).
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


func test_zombie_model_data_valid_and_recorded() -> void:
	assert_true(ModelLibrary.has_zombie_model(), "좀비 모델 설정 있음")
	var errs := ModelLibrary.validate()
	assert_true(errs.is_empty(), ", ".join(errs))
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	assert_true(ledger.contains("assets/models/kenney_characters/"), "캐릭터 모델이 장부에 기록됨")
	assert_true(FileAccess.file_exists("res://assets/models/kenney_characters/License.txt"), "원본 라이선스 파일 동봉")
	var lib := ModelLibrary.zombie_animations()
	assert_true(lib.has_animation("idle") and lib.has_animation("move"), "서기·이동 애니메이션")
	assert_eq(lib.get_animation("move").loop_mode, Animation.LOOP_LINEAR, "이동 애니메이션 반복")


func test_zombie_uses_skinned_model_and_hides_primitives() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -12), 1)
	assert_true(z.has_model(), "뼈대 모델 사용")
	assert_eq(z._meshes.size(), 1)
	var mi: MeshInstance3D = z._meshes[0]
	assert_true(mi.visible and mi.skin != null, "피부(스킨) 메시")
	for n in ["Body", "Head", "ArmL", "ArmR"]:
		assert_false((z.visual.get_node(n) as Node3D).visible, "도형 %s 숨김" % n)
	var h := (mi.global_transform * mi.get_aabb()).size.y
	assert_gt(h, 1.5, "키 %.2fm" % h)
	assert_lt(h, 2.1, "키 %.2fm" % h)
	# 같은 종류·색이면 재질 하나를 공유
	var z2 := spawner.spawn("walker", Vector3(3, 0, -12), 2)
	assert_true(z.current_material() == z2.current_material(), "재질 공유")
	assert_true((z.current_material() as StandardMaterial3D).albedo_texture != null, "피부 텍스처")
	var r := spawner.spawn("runner", Vector3(-3, 0, -12), 3)
	assert_true(r.current_material() != z.current_material(), "종류마다 피부·색이 다름")


func test_walking_plays_move_animation_with_arms_forward() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -12), 4)
	z._face(Vector3(0, 0, -30))
	z._set_state(Zombie.State.IDLE)
	z.idle_left = 99.0
	await physics_frames(10)
	assert_eq(String(z._anim.current_animation), "idle", "서 있으면 서기 애니메이션")
	z.hear_noise(Vector3(0, 0, -2), 50.0)
	var min_fwd := 1.0
	for i in 40:
		await get_tree().physics_frame
		min_fwd = minf(min_fwd, z.arm_direction().z)
	assert_eq(String(z._anim.current_animation), "move", "걸으면 이동 애니메이션")
	assert_gt(z._anim.speed_scale, 0.3)
	assert_gt(min_fwd, 0.85, "팔이 앞으로 뻗음(%.2f)" % min_fwd)


func test_attack_raises_arms_and_scream_tilts_head() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -12), 5)
	z._set_state(Zombie.State.IDLE)
	z.idle_left = 99.0
	await physics_frames(5)
	var rest_y := z.arm_direction().y
	z.attack_anim = 0.6  # 뻗기 한가운데(12m 밖은 2프레임마다 갱신)
	await physics_frames(3)
	assert_gt(z.arm_direction().y, rest_y + 0.2, "공격하면 팔이 올라감(%.2f→%.2f)" % [rest_y, z.arm_direction().y])
	await physics_frames(30)
	var head0 := z.head_forward()
	z.scream_anim = 1.0
	await physics_frames(3)
	var head1 := z.head_forward()
	assert_gt(head1.y, head0.y + 0.3, "비명 때 고개를 젖힘(%.2f→%.2f)" % [head0.y, head1.y])
	await physics_frames(90)
	assert_lt(z.head_forward().y, head0.y + 0.12, "비명이 끝나면 고개 원위치(%.2f)" % z.head_forward().y)


func test_glow_and_reuse_keep_model() -> void:
	var s := spawner.spawn("bloater", Vector3(0, 0, -12), 6)
	s._light_fuse()
	var m := s.current_material() as StandardMaterial3D
	assert_true(m.emission_enabled, "자폭꾼 심지가 타면 빛남")
	assert_true(m.albedo_texture != null, "빛나도 피부 텍스처 유지")
	s.take_damage(9999.0)
	await physics_frames(40)
	assert_almost(s.visual.rotation.x, -PI / 2, 0.05, "쓰러짐")
	s.deactivate()
	var again := spawner.spawn("walker", Vector3(0, 0, -8), 7)
	assert_true(again == s, "풀에서 다시 씀")
	assert_true(again.has_model(), "다시 써도 모델 유지")
	assert_eq(again._meshes.size(), 1)
	assert_false((again.current_material() as StandardMaterial3D).emission_enabled, "걷는 좀비는 빛 없음")
	assert_eq(String(again._anim.current_animation), "idle", "자세 초기화")


func test_far_zombies_update_skeleton_less_often() -> void:
	var near := spawner.spawn("walker", Vector3(0, 0, -6), 8)
	var far := spawner.spawn("walker", Vector3(0, 0, -35), 9)
	near.hear_noise(Vector3(0, 0, -2), 50.0)
	far.hear_noise(Vector3(0, 0, -30), 50.0)
	await physics_frames(5)
	var counts := [0, 0]
	var last := [Quaternion(), Quaternion()]
	for i in 40:
		await get_tree().physics_frame
		for k in 2:
			var z: Zombie = [near, far][k]
			var q := z._skel.get_bone_pose_rotation(z._arms[0]["upper"])
			if not q.is_equal_approx(last[k]):
				counts[k] += 1
			last[k] = q
	assert_gt(counts[0], 34, "가까우면 매 프레임 갱신(%d/40)" % counts[0])
	assert_lt(counts[1], 14, "멀면 드물게 갱신(%d/40)" % counts[1])
	assert_gt(counts[1], 6, "멀어도 계속 움직임(%d/40)" % counts[1])


func test_bloater_and_brute_look_wider() -> void:
	var b := spawner.spawn("bloater", Vector3(0, 0, -12), 10)
	var w := spawner.spawn("walker", Vector3(3, 0, -12), 11)
	assert_gt(b.visual.scale.x, b.visual.scale.y * 1.3, "자폭꾼은 옆으로 뚱뚱함")
	assert_almost(w.visual.scale.x, w.visual.scale.y, 0.001, "걷는 좀비는 보통 몸")
	b._light_fuse()
	await physics_frames(3)
	assert_gt(b.visual.scale.x, b.visual.scale.y * 1.3, "부풀 때도 넓은 몸 유지")
