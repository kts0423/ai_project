## 좀비 모델(assets/models/people)과 함께 쓰는 동작(서기·걷기·뛰기·공격·맞음·죽음).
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


## 머리 뼈 높이(좀비 발 기준, m).
func _head_height(z: Zombie) -> float:
	var p := (z._skel.global_transform * z._skel.get_bone_global_pose(z._head_bone)).origin
	return p.y - z.global_position.y


## 실제 시간으로 기다리며 조건을 확인(--fixed-fps에선 프레임 수가 게임 시간과 다르다).
func _wait_until(cond: Callable, ms: int) -> bool:
	var t0 := Time.get_ticks_msec()
	while not cond.call() and Time.get_ticks_msec() - t0 < ms:
		await get_tree().physics_frame
	return cond.call()


func test_zombie_model_data_valid_and_recorded() -> void:
	var errs := ModelLibrary.validate()
	assert_true(errs.is_empty(), ", ".join(errs))
	for type: String in ZombieDB.types():
		assert_true(ModelLibrary.has_zombie_model(type), "%s 모델 있음" % type)
		for v in ModelLibrary.zombie_models(type).size():
			var m := ModelLibrary.make_zombie_model(type, v)
			for action: String in ["idle", "walk", "run", "attack", "attack_move", "hit", "death"]:
				assert_true((m["player"] as AnimationPlayer).has_animation(str(m["anims"].get(action, ""))), "%s 동작 %s" % [type, action])
			for part: Array in Ragdoll.PARTS:
				assert_gt((m["skeleton"] as Skeleton3D).find_bone(part[0]), -1, "%s 뼈 %s" % [type, part[0]])
			(m["root"] as Node).free()
	assert_gt(ModelLibrary.zombie_models("walker").size(), 3, "워커는 모습이 여럿")
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	assert_true(ledger.contains("assets/models/people/"), "사람·좀비 모델이 장부에 기록됨")
	assert_true(FileAccess.file_exists("res://assets/models/people/License.txt"), "원본 라이선스 파일 동봉")
	var notices := FileAccess.get_file_as_string("res://docs/THIRD_PARTY_NOTICES.md")
	assert_true(notices.contains("Microsoft Rocketbox") and notices.contains("Copyright (c) 2020 Microsoft"), "고지문에 저작권 표시(MIT)")


func test_each_type_uses_its_model_and_hides_primitives() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -12), 1)
	assert_true(z.figure.has_model(), "뼈대 모델 사용")
	assert_true(ModelLibrary.zombie_models("walker").has(z.figure.model_key), "워커 모습 가운데 하나 %s" % z.figure.model_key)
	assert_eq(z._meshes.size(), 1)
	var mi: MeshInstance3D = z._meshes[0]
	assert_true(mi.visible and mi.skin != null, "피부(스킨) 메시")
	assert_eq(mi.mesh.get_surface_count(), 1, "부위 메시를 하나로 합침(그리기 1회)")
	for n in ["Body", "Head", "ArmL", "ArmR"]:
		assert_false((z.visual.get_node(n) as Node3D).visible, "도형 %s 숨김" % n)
	var h := (mi.global_transform * mi.get_aabb()).size.y
	var want := float(z._model_spec["height"])
	assert_almost(h, want, 0.03, "키(설정값 %.2fm) %.2fm" % [want, h])
	var head := _head_height(z)
	assert_gt(head, h * 0.78, "머리 뼈 높이 %.2fm(목 위)" % head)
	assert_lt(head, h * 0.93, "머리 뼈 높이 %.2fm" % head)
	# 같은 모습끼리는 재질 하나를 함께 쓰고, 여럿이 모이면 모습이 섞인다
	var looks := {}
	for i in 12:
		var w := spawner.spawn("walker", Vector3(3 + i, 0, -12), 100 + i)
		if looks.has(w.figure.model_key):
			assert_true(looks[w.figure.model_key] == w.figure.current_material(), "재질 공유")
		looks[w.figure.model_key] = w.figure.current_material()
		assert_true(w.figure.current_material().albedo_texture != null, "모델 그림")
	assert_gt(looks.size(), 2, "워커 12마리의 모습 %d가지" % looks.size())
	var seen := {}
	for type: String in ["runner", "screamer", "brute", "bloater", "tyrant"]:
		var other := spawner.spawn(type, Vector3(-3 - seen.size() * 3, 0, -12), 3)
		seen[other.figure.current_material().albedo_texture] = other._meshes[0].mesh
	assert_eq(seen.size(), 5, "종류마다 다른 그림")


func test_idle_walk_and_run_actions() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -8), 6)
	z.face(Vector3(0, 0, -30))
	z._set_state(Zombie.State.IDLE)
	z.idle_left = 99.0
	await physics_frames(10)
	assert_eq(z.figure.current_action(), "idle", "서 있으면 서기")
	# 소리를 들으면 걸어서 간다
	z.hear_noise(Vector3(0, 0, -2), 50.0)
	await physics_frames(10)
	assert_eq(z.figure.current_action(), "walk", "조사하러 가면 걷기")
	assert_gt(z._anim.speed_scale, 0.9, "걷는 속도에 맞춘 재생 속도(%.2f)" % z._anim.speed_scale)
	assert_true(z._anim.is_playing(), "재생 중")
	# 러너가 쫓아오면 뛴다
	var r := spawner.spawn("runner", Vector3(0, 0, -14), 7)
	r.face(player.global_position)
	var ok: bool = await _wait_until(func() -> bool: return r.figure.current_action() == "run", 3000)
	assert_true(ok, "러너가 쫓으면 뛰기(지금 %s)" % r.figure.current_action())


func test_attack_and_hit_play_once_then_return() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -10), 8)
	z.face(Vector3(0, 0, -30))
	z._set_state(Zombie.State.IDLE)
	z.idle_left = 99.0
	await physics_frames(5)
	# 앞 시험의 좀비가 모두 사라진 뒤 다시 만든 모델도 반복 설정 유지(모델 장면을 다시 읽으면 설정이 풀렸었음)
	var lib := z._anim
	assert_eq(lib.get_animation(z._anim_names["idle"]).loop_mode, Animation.LOOP_LINEAR, "서기 반복")
	assert_eq(lib.get_animation(z._anim_names["walk"]).loop_mode, Animation.LOOP_LINEAR, "걷기 반복")
	assert_eq(lib.get_animation(z._anim_names["attack"]).loop_mode, Animation.LOOP_NONE, "공격은 한 번")
	await physics_frames(90)
	assert_true(z._anim.is_playing() and z.figure.current_action() == "idle", "서기 동작이 한 바퀴 뒤에도 계속 재생")
	z.figure.attack_anim = 1.0
	await physics_frames(2)
	assert_eq(z.figure.current_action(), "attack", "공격 동작")
	var back: bool = await _wait_until(func() -> bool: return z.figure.current_action() == "idle", 3000)
	assert_true(back, "공격이 끝나면 서기로 돌아옴(지금 %s)" % z.figure.current_action())
	z.take_damage(1.0)
	await physics_frames(2)
	assert_eq(z.figure.current_action(), "hit", "맞음 동작")
	back = await _wait_until(func() -> bool: return z.figure.current_action() != "hit", 3000)
	assert_true(back, "맞음이 끝나면 돌아옴")


func test_real_attack_on_player_plays_attack() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -1.3), 9)
	z.face(player.global_position)
	var ok: bool = await _wait_until(func() -> bool: return z.figure.current_action().begins_with("attack"), 4000)
	assert_true(ok, "플레이어 앞에서 공격 동작(지금 %s)" % z.figure.current_action())


func test_scream_tilts_head_and_returns() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -10), 10)
	z._set_state(Zombie.State.IDLE)
	z.idle_left = 99.0
	await physics_frames(8)
	var head0 := z.figure.head_forward()
	z.figure.scream_anim = 1.0
	await physics_frames(5)
	var head1 := z.figure.head_forward()
	assert_gt(head1.y, head0.y + 0.3, "비명 때 고개를 젖힘(%.2f→%.2f)" % [head0.y, head1.y])
	await _wait_until(func() -> bool: return z.figure.scream_anim <= 0.0, 3000)
	await physics_frames(8)
	assert_lt(absf(z.figure.head_forward().y - head0.y), 0.25, "비명이 끝나면 고개 원위치(%.2f)" % z.figure.head_forward().y)


func test_death_falls_and_reuse_resets() -> void:
	Ragdoll.enabled = false  # 멀리서 죽을 때의 애니메이션(가까이의 물리 몸은 test_physics)
	var z := spawner.spawn("bloater", Vector3(0, 0, -12), 11)
	z._light_fuse()
	var m := z.figure.current_material()
	assert_true(m.emission_enabled, "자폭꾼 심지가 타면 빛남")
	assert_true(m.albedo_texture != null, "빛나도 텍스처 유지")
	var w := spawner.spawn("walker", Vector3(4, 0, -12), 12)
	var stand := _head_height(w)
	w.take_damage(9999.0)
	assert_eq(w.figure.current_action(), "death", "죽음 동작")
	await _wait_until(func() -> bool: return not w._anim.is_playing(), 3000)
	await physics_frames(3)
	var lying := _head_height(w)
	assert_lt(lying, stand * 0.5, "쓰러짐(머리 %.2f→%.2fm)" % [stand, lying])
	assert_eq(w.figure.current_action(), "death", "끝 자세로 누워 있음")
	assert_almost(w.visual.rotation.x, 0.0, 0.001, "모델은 몸 전체를 돌리지 않음")
	w.deactivate()
	var again := spawner.spawn("brute", Vector3(0, 0, -8), 13)
	assert_true(again == w, "풀에서 다시 씀")
	assert_true(again.figure.has_model(), "다시 써도 모델 유지")
	assert_eq(again.figure.model_key, "brute", "종류가 바뀌면 모델도 바뀜")
	assert_eq(again._meshes.size(), 1)
	assert_true(again.figure.model_root.get_parent() == again.visual and again.visual.get_child_count() == 5, "예전 모델은 치움(도형 4 + 모델 1)")
	assert_false(again.figure.current_material().emission_enabled, "빛 없음")
	assert_eq(again.figure.current_action(), "idle", "자세 초기화")
	await physics_frames(3)
	assert_gt(_head_height(again), 0.85, "다시 서 있음(%.2fm)" % _head_height(again))
	Ragdoll.enabled = true


func test_far_zombies_update_skeleton_less_often() -> void:
	var near := spawner.spawn("walker", Vector3(0, 0, -6), 14)
	var far := spawner.spawn("walker", Vector3(0, 0, -35), 15)
	near.hear_noise(Vector3(0, 0, -2), 50.0)
	far.hear_noise(Vector3(0, 0, -30), 50.0)
	await physics_frames(5)
	var counts := [0, 0]
	var last := [Quaternion(), Quaternion()]
	for i in 40:
		await get_tree().physics_frame
		for k in 2:
			var z: Zombie = [near, far][k]
			var q := z._skel.get_bone_pose_rotation(z._skel.find_bone("UpperLeg.L"))
			if not q.is_equal_approx(last[k]):
				counts[k] += 1
			last[k] = q
	assert_gt(counts[0], 34, "가까우면 매 프레임 갱신(%d/40)" % counts[0])
	assert_lt(counts[1], 14, "멀면 드물게 갱신(%d/40)" % counts[1])
	assert_gt(counts[1], 6, "멀어도 계속 움직임(%d/40)" % counts[1])


func test_only_nearest_zombies_cast_shadows() -> void:
	spawner.shadow_budget = 4
	var zs: Array[Zombie] = []
	for i in 7:
		var z := spawner.spawn("walker", Vector3(-6 + i * 2, 0, -(4 + i * 2)), 20 + i)
		z._set_state(Zombie.State.IDLE)
		z.idle_left = 99.0
		zs.append(z)
	var far := spawner.spawn("walker", Vector3(0, 0, -40), 30)
	far._set_state(Zombie.State.IDLE)
	far.idle_left = 99.0
	spawner.update_shadows(player.global_position)
	var on := 0
	for i in zs.size():
		on += int(zs[i].figure.has_shadow())
	assert_eq(on, 4, "그림자 예산만큼만 켬")
	for i in 4:
		assert_true(zs[i].figure.has_shadow(), "가까운 %d번째는 그림자" % i)
		assert_eq(zs[i]._meshes[0].cast_shadow, GeometryInstance3D.SHADOW_CASTING_SETTING_ON)
	assert_false(zs[6].figure.has_shadow(), "먼 쪽은 그림자 없음")
	assert_eq(zs[6]._meshes[0].cast_shadow, GeometryInstance3D.SHADOW_CASTING_SETTING_OFF)
	assert_false(far.figure.has_shadow(), "그림자 거리 밖은 없음")
	# 가까운 좀비가 죽어서 사라지면 다음 좀비가 그림자를 받음(스포너가 0.25초마다 갱신)
	zs[0].deactivate()
	await _wait_until(func() -> bool: return zs[4].figure.has_shadow(), 2000)
	assert_true(zs[4].figure.has_shadow(), "자리가 나면 다음으로 가까운 좀비가 그림자")
