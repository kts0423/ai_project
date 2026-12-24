## Phase 6: 습격·떠도는 호드·특수 좀비(비명꾼·자폭꾼).
extends TestCase

var arena: Node3D
var player: Player
var spawner: ZombieSpawner
var director: RaidDirector
var notes: PackedStringArray = []
var kills: Dictionary = {}


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self, [], 140.0)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	director = RaidDirector.new()
	director.enabled = false
	arena.add_child(director)
	EventBus.notification.connect(_on_note)
	EventBus.zombie_killed.connect(_on_killed)
	await physics_frames(10)
	# 길찾기 지도는 비동기로 반영된다. 컴퓨터가 바쁘면 10프레임으로는 모자라 좀비가 생길 자리를 못 찾는다
	var map := player.get_world_3d().navigation_map
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 5000:
		if NavigationServer3D.map_get_iteration_id(map) > 0 and NavigationServer3D.map_get_closest_point(map, Vector3(45, 0, 0)).distance_to(Vector3(45, 0, 0)) < 1.0:
			break
		await get_tree().physics_frame


func after_each() -> void:
	EventBus.notification.disconnect(_on_note)
	EventBus.zombie_killed.disconnect(_on_killed)


func _on_note(t: String) -> void:
	notes.append(t)


func _on_killed(type_id: String, _pos: Vector3) -> void:
	kills[type_id] = int(kills.get(type_id, 0)) + 1


func _notes_with(part: String) -> int:
	var n := 0
	for t in notes:
		if t.contains(part):
			n += 1
	return n


func _hunters() -> Array[Zombie]:
	var out: Array[Zombie] = []
	for z in spawner.get_active():
		if z.hunting:
			out.append(z)
	return out


## 걷는 좀비만 나오게(무작위 특수 좀비 폭발이 결과를 흔들지 않게).
func _walkers_only() -> void:
	director.cfg = director.cfg.duplicate(true)
	director.cfg["raid"]["mix"] = {"walker": 1}


func _wait_until(cond: Callable, ms: int) -> bool:
	var t0 := Time.get_ticks_msec()
	while not cond.call() and Time.get_ticks_msec() - t0 < ms:
		await get_tree().physics_frame
	return cond.call()


# --- 일정 ---

func test_raid_schedule_and_data() -> void:
	assert_true(RaidDirector.validate(director.cfg).is_empty(), ", ".join(RaidDirector.validate(director.cfg)))
	assert_false(director.is_raid_day(1))
	assert_false(director.is_raid_day(2))
	assert_true(director.is_raid_day(5))
	assert_true(director.is_raid_day(10))
	assert_eq(director.raid_index(5), 1)
	assert_eq(director.raid_index(15), 3)
	assert_eq(director.next_raid_day(6), 10)
	var bad := director.cfg.duplicate(true)
	bad["raid"]["mix"]["dragon"] = 5
	assert_eq(RaidDirector.validate(bad).size(), 1, "없는 좀비 종류는 오류")


func test_raid_scaling_by_index() -> void:
	WorldTime.day = 5
	director.start_raid()
	assert_eq(director.waves_total, 2, "1번째: 웨이브 2")
	assert_eq(director.wave_size, 6, "1번째: 6마리")
	director.end_raid("dawn")
	WorldTime.day = 15
	director.start_raid()
	assert_eq(director.waves_total, 4, "3번째: 웨이브 4")
	assert_eq(director.wave_size, 10, "3번째: 10마리")
	director.end_raid("dawn")
	WorldTime.day = 100
	director.start_raid()
	assert_eq(director.waves_total, 6, "상한 6")
	assert_eq(director.wave_size, 30, "상한 30")


func test_warning_then_raid_starts_at_night() -> void:
	director.enabled = true
	_walkers_only()
	WorldTime.day = 2
	WorldTime.set_hour(22.0)
	await physics_frames(5)
	assert_false(director.active, "습격 날이 아니면 시작 안 함")
	WorldTime.day = 5
	WorldTime.set_hour(16.0)
	await physics_frames(3)
	assert_eq(_notes_with("습격이 옵니다"), 0, "예고 전")
	WorldTime.set_hour(17.5)
	await physics_frames(3)
	assert_eq(_notes_with("습격이 옵니다"), 1, "17시 예고")
	assert_true(director.hud_text().contains("오늘 밤 습격"), director.hud_text())
	await physics_frames(3)
	assert_eq(_notes_with("습격이 옵니다"), 1, "예고는 한 번만")
	WorldTime.set_hour(21.1)
	await physics_frames(3)
	assert_true(director.active, "21시 시작")
	assert_true(_hunters().size() <= 3, "한 프레임에 한 마리씩: %d" % _hunters().size())
	await physics_frames(8)
	assert_eq(director.wave_pending, 0, "웨이브 다 나옴")
	assert_eq(director.waves_spawned, 1, "첫 웨이브 바로")
	var hs := _hunters()
	assert_gt(hs.size(), 3, "웨이브 6마리 중 대부분 생성: %d" % hs.size())
	for z in hs:
		var d := Vector2(z.global_position.x - player.global_position.x, z.global_position.z - player.global_position.z).length()
		assert_true(d > 38.0 * 0.8 - 0.5 and d < 52.0 * 1.2 + 0.5, "생성 거리 %.1f" % d)
		assert_eq(z.state, Zombie.State.INVESTIGATE)
	assert_true(director.hud_text().contains("습격 웨이브 1/2"), director.hud_text())


func test_specials_only_from_configured_raid() -> void:
	var mix := {"walker": 50, "bloater": 25, "screamer": 25}
	var specials := 0
	for i in 300:
		var t := director._pick(mix, false)
		if t != "walker":
			specials += 1
	assert_eq(specials, 0, "특수 좀비 잠금이면 안 나옴")
	var got := {}
	for i in 300:
		got[director._pick(mix, true)] = true
	assert_true(got.has("bloater") and got.has("screamer"), "잠금 풀리면 섞임: %s" % str(got.keys()))


func test_hunters_track_hidden_player() -> void:
	# 벽 뒤(안 보임)에 있어도 습격 좀비는 플레이어를 찾아온다. 평범한 좀비는 소리 난 곳에서 멈춘다.
	arena.add_child(TestHelpers.make_box_body(Vector3(10, 3, 0.5), Vector3(0, 1.5, -6)))
	await physics_frames(3)
	var hunter := spawner.spawn("walker", Vector3(0, 0.05, -30), 5)
	hunter.hunting = true
	hunter.last_known_pos = Vector3(20, 0, -20)
	hunter._set_state(Zombie.State.INVESTIGATE)
	var normal := spawner.spawn("walker", Vector3(4, 0.05, -30), 6)
	normal.last_known_pos = Vector3(20, 0, -20)
	normal._set_state(Zombie.State.INVESTIGATE)
	await physics_frames(70)
	assert_false(hunter.can_see(player), "벽에 가려 안 보임")
	assert_lt(hunter.last_known_pos.distance_to(player.global_position), 0.5, "습격 좀비는 플레이어 위치로 목표를 바꿈")
	assert_lt(normal.last_known_pos.distance_to(Vector3(20, 0, -20)), 0.5, "평범한 좀비는 그대로")
	var d0 := hunter.global_position.distance_to(player.global_position)
	await physics_frames(360)
	var d1 := hunter.global_position.distance_to(player.global_position)
	assert_lt(d1, d0 - 6.0, "6초 동안 다가옴(%.1f → %.1f)" % [d0, d1])


func test_raid_ends_when_all_killed() -> void:
	director.enabled = true
	_walkers_only()
	WorldTime.day = 5
	WorldTime.set_hour(21.1)
	await physics_frames(3)
	assert_true(director.active)
	director.wave_left = 0.0
	await physics_frames(3)
	assert_eq(director.waves_spawned, 2, "다음 웨이브")
	for z in _hunters():
		z.take_damage(9999.0)
	await physics_frames(1)
	assert_true(director.active, "아직 나올 좀비가 있으면 끝나지 않음")
	await physics_frames(12)
	assert_eq(director.wave_pending, 0)
	assert_true(director.active, "살아 있는 습격 좀비가 있으면 계속")
	for z in _hunters():
		z.take_damage(9999.0)
	await physics_frames(3)
	assert_false(director.active, "모두 쓰러뜨리면 끝")
	assert_eq(director.last_result, "survived")
	assert_eq(_notes_with("막아냈습니다"), 1)
	await physics_frames(3)
	assert_false(director.active, "같은 날 다시 시작 안 함")


func test_raiders_left_far_behind_are_not_counted_as_beaten() -> void:
	_walkers_only()
	director.enabled = true
	director.start_raid_now()
	await physics_frames(4)
	director.waves_total = director.waves_spawned
	director.wave_pending = 0
	assert_gt(_hunters().size(), 0)
	for z in _hunters():
		z.global_position = player.global_position + Vector3(spawner.despawn_distance + 20.0, 0, 0)
	await physics_frames(4)
	assert_false(director.active)
	assert_eq(director.last_result, "left", "멀리 따돌린 무리는 막아 낸 것이 아님")
	assert_eq(_notes_with("막아냈습니다"), 0)


func test_raid_ends_at_dawn() -> void:
	director.enabled = true
	_walkers_only()
	WorldTime.day = 5
	WorldTime.set_hour(21.1)
	await physics_frames(3)
	assert_gt(_hunters().size(), 0)
	WorldTime.day = 4
	WorldTime.set_hour(6.0)
	await physics_frames(3)
	assert_false(director.active, "날이 밝으면 끝")
	assert_eq(director.last_result, "dawn")
	assert_eq(_hunters().size(), 0, "남은 좀비는 평범한 좀비로")
	assert_gt(spawner.active_count(), 0, "좀비가 사라지지는 않음")


func test_daytime_test_raid_not_ended_by_daylight() -> void:
	director.enabled = true
	_walkers_only()
	WorldTime.day = 1
	WorldTime.set_hour(10.0)
	director.start_raid_now()
	await physics_frames(5)
	assert_true(director.active, "낮에 시작한 시험 습격은 바로 끝나지 않음")
	assert_false(director.night_raid)
	director.start_raid_now()
	assert_eq(director.waves_spawned, 1, "진행 중에 다시 눌러도 새로 시작 안 함")
	director.elapsed = float(director.raid_cfg()["max_duration_sec"]) + 1.0
	await physics_frames(2)
	assert_false(director.active, "제한 시간이 지나면 끝")
	assert_eq(director.last_result, "timeout")


func test_wave_gives_up_when_there_is_no_room() -> void:
	director.enabled = true
	WorldTime.day = 1
	WorldTime.set_hour(10.0)
	spawner.hard_cap = 0
	director.start_raid_now()
	await physics_frames(10)
	assert_gt(director.wave_pending, 0, "잠깐은 다시 해 본다")
	spawner.hard_cap = 120
	await physics_frames(3)
	assert_gt(_hunters().size(), 0, "자리가 나면 이어서 나온다")
	spawner.hard_cap = 0
	await physics_frames(RaidDirector.SPAWN_FAILS_MAX + 5)
	assert_eq(director.wave_pending, 0, "계속 안 되면 포기해 습격이 끝날 수 있게")


func test_raid_save_and_load() -> void:
	_walkers_only()
	WorldTime.day = 10
	director.start_raid()
	director.spawn_wave()
	var n := _hunters().size()
	assert_gt(n, 0)
	var ds := director.save_state()
	var zs := spawner.save_state()
	var d2 := RaidDirector.new()
	d2.enabled = false
	arena.add_child(d2)
	d2.load_state(JSON.parse_string(JSON.stringify(ds)))
	assert_true(d2.active)
	assert_eq(d2.raid_day, 10)
	assert_eq(d2.waves_total, director.waves_total)
	assert_eq(d2.waves_spawned, 1)
	assert_eq(d2.wave_size, director.wave_size)
	ds["wave_pending"] = 4
	d2.load_state(JSON.parse_string(JSON.stringify(ds)))
	assert_eq(d2.wave_pending, 4, "웨이브가 나오는 중에 저장해도 남은 수 유지")
	assert_eq(d2.night_raid, director.night_raid)
	spawner.load_state(JSON.parse_string(JSON.stringify(zs)))
	assert_eq(_hunters().size(), n, "습격 좀비 표시 유지")


func test_screamer_calls_helpers_with_limits() -> void:
	var listener := spawner.spawn("walker", Vector3(30, 0.05, -10), 21)
	listener.face(Vector3(60, 0, -10))
	var s := spawner.spawn("screamer", Vector3(0, 0.05, -10), 22)
	s.hunting = true
	s.face(player.global_position)
	await physics_frames(3)
	var before := spawner.active_count()
	s.think_left = 0.0
	await physics_frames(2)
	assert_eq(s.screams, 1, "플레이어를 보면 비명")
	assert_eq(spawner.active_count(), before + 3, "3마리를 부름")
	assert_eq(listener.state, Zombie.State.INVESTIGATE, "비명 반경 안의 좀비가 들음")
	var helpers := 0
	for z in spawner.get_active():
		if z != s and z != listener:
			helpers += 1
			assert_true(z.hunting, "습격 중인 비명꾼이 부른 좀비는 습격 좀비")
			var d := Vector2(z.global_position.x - s.global_position.x, z.global_position.z - s.global_position.z).length()
			assert_true(d > 14.0 * 0.8 - 0.5 and d < 22.0 * 1.2 + 0.5, "비명꾼 둘레에 생성 %.1f" % d)
	assert_eq(helpers, 3)
	await physics_frames(20)
	assert_eq(s.screams, 1, "재사용 대기 중에는 다시 안 지름")
	s.scream_left = 0.0
	s.think_left = 0.0
	await physics_frames(2)
	assert_eq(s.screams, 2, "대기 끝나면 다시")
	s.scream_left = 0.0
	s.think_left = 0.0
	await physics_frames(2)
	assert_eq(s.screams, 2, "최대 2번")


func test_bloater_explodes_near_player() -> void:
	var near := spawner.spawn("walker", Vector3(2.0, 0.05, -2.5), 31)
	near.face(Vector3(10, 0, -2.5))
	var far := spawner.spawn("walker", Vector3(12, 0.05, -12), 32)
	far.face(Vector3(30, 0, -12))
	var b := spawner.spawn("bloater", Vector3(0, 0.05, -2.2), 33)
	b.face(player.global_position)
	var hp0 := player.stats.health
	var near_hp0 := near.health
	var ok: bool = await _wait_until(func() -> bool: return b.fuse_left >= 0.0 or b.exploded, 3000)
	assert_true(ok, "가까이 오면 심지에 불")
	assert_almost(player.stats.health, hp0, 0.01, "심지 타는 동안은 피해 없음")
	ok = await _wait_until(func() -> bool: return b.exploded, 3000)
	assert_true(ok, "심지가 다 타면 폭발")
	assert_true(b.is_dead(), "폭발하면 죽음")
	var lost := hp0 - player.stats.health
	assert_true(lost >= 40.0 * 0.4 - 0.01 and lost <= 40.0 + 0.01, "플레이어 피해 %.1f" % lost)
	assert_lt(near.health, near_hp0, "가까운 좀비도 피해")
	assert_almost(far.health, float(far.cfg["health"]), 0.01, "먼 좀비는 무사")
	assert_eq(int(kills.get("bloater", 0)), 1, "죽음 1번만")


func test_bloater_shot_from_range_explodes_once() -> void:
	var near := spawner.spawn("walker", Vector3(1.5, 0.05, -20), 41)
	near.face(Vector3(10, 0, -20))
	var b := spawner.spawn("bloater", Vector3(0, 0.05, -20), 42)
	b.face(Vector3(0, 0, -40))
	await physics_frames(3)
	var hp0 := player.stats.health
	b.take_damage(9999.0)
	assert_true(b.exploded, "쓰러질 때 터짐")
	assert_lt(near.health, float(near.cfg["health"]), "곁의 좀비 피해")
	assert_almost(player.stats.health, hp0, 0.01, "멀리 있는 플레이어는 무사")
	b.take_damage(9999.0)
	b.explode()
	await physics_frames(3)
	assert_eq(int(kills.get("bloater", 0)), 1, "두 번 터지거나 두 번 죽지 않음")


func test_bloater_chain_reaction_no_recursion() -> void:
	var a := spawner.spawn("bloater", Vector3(0, 0.05, -20), 51)
	var b := spawner.spawn("bloater", Vector3(1.0, 0.05, -20), 52)
	a.health = 10.0
	b.health = 10.0
	await physics_frames(2)
	a.explode()
	assert_true(b.exploded, "곁의 자폭꾼도 연쇄 폭발")
	assert_true(a.is_dead() and b.is_dead())
	assert_eq(int(kills.get("bloater", 0)), 2)


# --- 떠도는 호드 ---

func test_roaming_horde_once_per_night_not_on_raid_night() -> void:
	var with_horde := -1
	var without := -1
	for d in range(1, 30):
		if director.is_raid_day(d):
			continue
		director.roam_day = 0
		WorldTime.day = d
		WorldTime.set_hour(22.0)
		director._update_roaming(0.0, d)
		assert_eq(director.roam_day, d)
		if director.roam_left > 0.0 and with_horde < 0:
			with_horde = d
			assert_true(director.roam_left >= 30.0 and director.roam_left <= 240.0)
		elif director.roam_left < 0.0 and without < 0:
			without = d
	assert_true(with_horde > 0 and without > 0, "확률로 정해짐(있는 밤 %d, 없는 밤 %d)" % [with_horde, without])
	# 같은 밤은 다시 정하지 않음(같은 결과)
	director.roam_day = 0
	WorldTime.day = with_horde
	director._update_roaming(0.0, with_horde)
	var left := director.roam_left
	director._update_roaming(0.0, with_horde)
	assert_almost(director.roam_left, left, 0.001)
	director.roam_left = 0.05
	director._update_roaming(0.1, with_horde)
	assert_eq(director.roams_spawned, 1, "시간이 되면 무리 생성")
	assert_gt(spawner.active_count(), 3)
	for z in spawner.get_active():
		assert_false(z.hunting, "떠도는 무리는 플레이어 위치를 모름")
		assert_eq(z.state, Zombie.State.INVESTIGATE)
		assert_lt(Vector2(z.last_known_pos.x, z.last_known_pos.z).distance_to(Vector2(player.global_position.x, player.global_position.z)), 12.0 * 1.5, "플레이어 근처를 지나감")
	# 습격의 밤에는 떠도는 무리 없음(습격 날 밤 = 다음 날 새벽 포함)
	director.roam_day = 0
	WorldTime.day = 6
	WorldTime.set_hour(2.0)
	director._update_roaming(0.0, 6)
	assert_eq(director.roam_day, 5)
	director.roam_left = 0.05
	director._update_roaming(0.1, 6)
	assert_eq(director.roams_spawned, 1, "습격의 밤에는 생성 안 함")


func test_roaming_horde_size() -> void:
	var n := director.spawn_roaming_horde()
	assert_true(n >= 4 and n <= 9, "무리 크기 %d" % n)
	assert_eq(_notes_with("무리 지은 좀비"), 1)


# --- 기지 공격 알림 ---

func test_structure_attack_notice_throttled() -> void:
	var bs := BuildingSystem.new()
	arena.add_child(bs)
	await physics_frames(3)
	var ground: Object = arena.get_child(0).get_child(0)
	var ev := bs.placer.evaluate("foundation", {"collider": ground, "position": Vector3(0, 0, -5), "normal": Vector3.UP}, Vector3(0, 0.3, 3), 0.0)
	assert_true(ev["ok"], str(ev.get("reason", "")))
	if not ev["ok"]:
		return
	var f := bs.place("foundation", ev["xform"], ev["depth"])
	f.apply_damage(10.0)
	f.apply_damage(10.0)
	assert_eq(_notes_with("기지가 공격받고"), 1, "12초에 한 번만")
	director._attack_notice_left = 0.0
	f.apply_damage(10.0)
	assert_eq(_notes_with("기지가 공격받고"), 2)


# --- 성능용 재질 공유 ---

func test_zombies_share_material_and_restore_glow() -> void:
	var a := spawner.spawn("walker", Vector3(0, 0.05, -30), 61)
	var b := spawner.spawn("walker", Vector3(3, 0.05, -30), 62)
	var c := spawner.spawn("runner", Vector3(6, 0.05, -30), 63)
	assert_true(a.figure.current_material() == b.figure.current_material(), "같은 종류는 재질 공유")
	assert_false(a.figure.current_material() == c.figure.current_material(), "다른 색은 다른 재질")
	var plain := a.figure.current_material()
	a.take_damage(1.0)
	assert_false(a.figure.current_material() == plain, "맞으면 잠깐 빛남")
	assert_true(b.figure.current_material() == plain, "다른 좀비는 그대로")
	await physics_frames(20)
	assert_true(a.figure.current_material() == plain, "원래 재질로 돌아옴")
	var bl := spawner.spawn("bloater", Vector3(9, 0.05, -30), 64)
	bl._light_fuse()
	var fuse_mat := bl.figure.current_material()
	assert_true(fuse_mat.emission_enabled, "심지 불빛")
	bl.take_damage(1.0)
	await physics_frames(12)
	assert_true(bl.exploded or bl.figure.current_material() == fuse_mat, "맞은 뒤에도 심지 불빛 유지")


func test_waking_up_in_a_raid_is_not_a_death_loop() -> void:
	# 습격 중에 쓰러졌다 일어나면 곁의 무리는 흩어지고, 막아 냈다고 하지 않는다
	director.start_raid()
	director.waves_spawned = director.waves_total
	director.enabled = true
	var near := spawner.spawn("runner", Vector3(6, 0.1, 0))
	near.hunting = true
	player.waking.spawn_position = Vector3(0, 0.2, 0)
	player.stats.take_damage(999.0)
	player.waking.respawn_after_death()
	assert_false(near.is_active(), "곁의 습격 좀비가 흩어짐")
	await physics_frames(5)
	assert_false(director.active, "남은 무리가 없으면 습격이 끝남")
	assert_eq(director.last_result, "left")
	assert_eq(_notes_with("습격을 모두 막아냈습니다"), 0)
	director.enabled = false
	director.start_raid()
	var far := spawner.spawn("runner", Vector3(45, 0.1, 0))
	far.hunting = true
	for k in 2:
		assert_true(director.active and far.is_active(), "한 번 쓰러져서는 남은 습격이 이어짐")
		player.stats.take_damage(999.0)
		player.waking.respawn_after_death()
	assert_false(director.active or far.is_active(), "한 습격에서 두 번 쓰러지면 모두 물러감")
	director.start_raid()
	director.final_raid = true
	var last := spawner.spawn("runner", Vector3(6, 0.1, 0))
	last.hunting = true
	player.stats.take_damage(999.0)
	player.waking.respawn_after_death()
	assert_true(last.is_active(), "마지막 습격은 물러서지 않음")


func test_zombie_goes_on_when_its_prey_is_gone() -> void:
	# 쫓던 사람(함께 사는 생존자·과학자)의 몸이 치워져도 멈추지 않고 다시 고른다
	var z := spawner.spawn("walker", Vector3(8, 0.1, 0))
	var body := Node3D.new()
	arena.add_child(body)
	z.prey = body
	body.free()
	await physics_frames(3)
	assert_true(z.prey == null or is_instance_valid(z.prey), "사라진 것을 붙들고 있지 않음")
