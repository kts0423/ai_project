## v0.48: 무장 과학자 — 알아채기, 엄폐, 끊어 쏘기, 분대, 수색과 복귀, 좀비와 싸움, 시설 배치, 저장.
extends TestCase

const SLOT := "unit_test_scientists"

var arena: Node3D
var player: Player
var spawner: ZombieSpawner
var sys: ScientistSystem
var world: Node3D


func after_each() -> void:
	for n: Node in [arena, world]:
		if is_instance_valid(n):
			n.free()
	arena = null
	world = null
	SaveSystem.delete_save(SLOT)


## 평평한 시험장. walls = [크기, 가운데] 목록.
func _arena(walls: Array = [], player_at := Vector3(0, 0.1, 20)) -> void:
	var bodies: Array = []
	for w: Array in walls:
		bodies.append(TestHelpers.make_box_body(w[0], w[1]))
	var a := TestHelpers.make_nav_arena(self, bodies, 80.0)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	player.global_position = player_at
	sys = ScientistSystem.new()
	arena.add_child(sys)
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 5000:
		await get_tree().physics_frame
		# 앞 시험의 바닥이 맵에 잠깐 남으므로, 새 시험장의 지역이 답할 때까지 기다린다.
		var map := player.get_world_3d().navigation_map
		if NavigationServer3D.map_get_iteration_id(map) > 0 and NavigationServer3D.map_get_closest_point_owner(map, Vector3(5, 0, 5)) == (a["region"] as NavigationRegion3D).get_rid():
			break


## facing = 볼 곳
func _sci(type: String, at: Vector3, facing: Vector3, extra := {}, squad := "t") -> Scientist:
	var to := facing - at
	var p := {"key": "%s#%d" % [squad, sys.made], "pos": at, "yaw": atan2(-to.x, -to.z), "patrol": [], "fixed": false}
	p.merge(extra, true)
	var s := sys.spawn(type, p, sys.squad_of(squad), 77 + sys.made)
	return s


## cond가 참이 될 때까지(최대 sec초, 게임 시간) 기다린다. 걸린 시간, 안 되면 -1.
func _until(cond: Callable, sec: float) -> float:
	for i in int(sec * 60.0):
		if cond.call():
			return i / 60.0
		await get_tree().physics_frame
	return -1.0


func _keep_alive() -> void:
	get_tree().physics_frame.connect(_heal)


func _heal() -> void:
	if is_instance_valid(player):
		player.stats.health = 100.0


func _stop_healing() -> void:
	if get_tree().physics_frame.is_connected(_heal):
		get_tree().physics_frame.disconnect(_heal)


# ---------------------------------------------------------------- 데이터와 모습

func test_data_models_and_posts_are_valid() -> void:
	assert_true(ScientistDB.validate().is_empty(), ", ".join(ScientistDB.validate()))
	for id: String in ScientistDB.types():
		var m := ModelLibrary.make_scientist_model(id)
		assert_false(m.is_empty(), id + " 모델")
		if m.is_empty():
			continue
		for action in ["idle", "walk", "run", "crouch", "hit", "death"]:
			assert_true((m["player"] as AnimationPlayer).has_animation(str((m["anims"] as Dictionary).get(action))), "%s 동작 %s" % [id, action])
		assert_eq((m["weapon"] as Node).name, StringName(ScientistDB.get_type(id)["gun"]["model"]), id + " 총")
		(m["root"] as Node).free()
	var defs: Dictionary = DataFiles.load_dict(FacilityGen.DATA_PATH)
	for id: String in defs:
		if id.begins_with("_"):
			continue
		var guards: Array = defs[id].get("guards", [])
		assert_gt(guards.size(), 3.0, id + "에 과학자가 있음")
		assert_true(ScientistDB.validate_posts(id, guards).is_empty(), ", ".join(ScientistDB.validate_posts(id, guards)))
		for g: Dictionary in guards:  # 서자마자 좀비와 싸우지 않게 좀비 자리와 떨어뜨린다
			for r: Array in defs[id]["residents"]:
				var gy := float(g["at"][2]) if g["at"].size() > 2 else 0.0
				var ry := float(r[3]) if r.size() > 3 else 0.0
				if absf(gy - ry) < 2.0 and not g.get("fixed", false):
					assert_gt(Vector2(g["at"][0], g["at"][1]).distance_to(Vector2(r[1], r[2])), 7.0, "%s %s와 %s" % [id, g, r])
	assert_true(ScientistDB.validate_posts("역", MetroMap.station_def("")["guards"]).is_empty())


# ---------------------------------------------------------------- 알아채기

func test_notices_in_front_after_a_moment_but_not_behind_or_through_walls() -> void:
	await _arena([[Vector3(8, 3, 0.4), Vector3(0, 1.5, -12)]])
	var front := _sci("guard", Vector3(0, 0.1, 0), Vector3(0, 0, 20), {}, "a")
	var back := _sci("guard", Vector3(12, 0.1, 0), Vector3(12, 0, -20), {}, "b")
	var walled := _sci("guard", Vector3(0, 0.1, -20), Vector3(0, 0, 20), {}, "c")
	var t := await _until(func() -> bool: return front.state == Scientist.State.COMBAT, 4.0)
	assert_gt(t, 0.3, "보자마자가 아니라 잠깐 뒤에 알아챔")
	assert_lt(t, 2.5, "앞에 선 플레이어는 알아챔")
	assert_eq(back.sees_player, false, "등 뒤는 못 봄")
	assert_eq(walled.sees_player, false, "벽 너머는 못 봄")


func test_dark_hides_and_flashlight_betrays() -> void:
	await _arena([], Vector3(0, 0.1, 30))
	WorldTime.set_hour(1.0)
	var s := _sci("guard", Vector3(0, 0.1, 0), Vector3(0, 0, 20))
	await physics_frames(20)
	assert_false(s.can_see(player), "30m 밖 어두운 곳은 안 보임")
	player.inventory.add_item("flashlight", 1)
	player.flashlight.switch(true)
	await physics_frames(20)
	assert_true(s.can_see(player), "손전등을 켜면 보임")
	WorldTime.set_hour(12.0)
	player.flashlight.switch(false)
	await physics_frames(20)
	assert_true(s.can_see(player), "낮에는 보임")


func test_noise_brings_two_to_look_then_back() -> void:
	await _arena([], Vector3(35, 0.1, 35))
	var all: Array[Scientist] = []
	for x: float in [-6.0, -3.0, 0.0, 3.0]:
		all.append(_sci("guard", Vector3(x, 0.1, -20), Vector3(x, 0, -30)))
	await physics_frames(5)
	EventBus.noise_emitted.emit(Vector3(-20, 0, -6), 40.0)
	assert_eq(all.filter(func(s: Scientist) -> bool: return s.state == Scientist.State.SUSPECT).size(), 4, "모두 들음")
	assert_eq(sys.squad_of("t").investigators(), 2, "가 보는 사람은 둘")
	var near := await _until(func() -> bool: return all.any(func(s: Scientist) -> bool: return s.global_position.distance_to(Vector3(-20, 0, -6)) < 2.0), 14.0)
	assert_gt(near, 0.0, "소리 난 곳까지 감")
	var home := await _until(func() -> bool: return all.all(func(s: Scientist) -> bool: return s.state == Scientist.State.POST and s.global_position.distance_to(s.post["pos"]) < 1.5), 40.0)
	assert_gt(home, 0.0, "못 찾으면 제자리로")
	EventBus.noise_emitted.emit(all[0].global_position, 60.0)
	assert_eq(all[1].state, Scientist.State.POST, "동료가 낸 소리에는 놀라지 않음")


func test_station_guard_stays_below_when_noise_is_upstairs() -> void:
	await _arena([], Vector3(35, 0.1, 35))
	var up := Vector3(8, 6.0, -20)  # 지하 1층에서 6m 위 = 역 입구
	var below := _sci("guard", Vector3(0, 0.1, -20), Vector3(0, 0, -30), {"below": true})
	var other := _sci("guard", Vector3(3, 0.1, -20), Vector3(3, 0, -30), {}, "u")
	await physics_frames(5)
	EventBus.noise_emitted.emit(up, 75.0)
	assert_eq(below.state, Scientist.State.SUSPECT, "들리기는 함")
	assert_false(below.walks_to_noise, "지상의 소리에는 자리를 뜨지 않음")
	assert_true(other.walks_to_noise, "지상을 지키는 사람은 살피러 감")
	EventBus.noise_emitted.emit(Vector3(8, 0, -20), 40.0)
	assert_true(below.walks_to_noise, "같은 층의 소리에는 살피러 감")
	var st: Dictionary = {"id": "s", "yaw": 0.0, "pad_h": 5.0, "center": Vector2.ZERO, "def": {"guards": [{"type": "guard", "at": [1.0, 1.0, -6.0]}, {"type": "guard", "at": [1.0, 1.0]}]}, "xform": Transform3D()}
	assert_true(ScientistSystem.make_post(st, 0)["below"])
	assert_false(ScientistSystem.make_post(st, 1)["below"])


func test_one_rifle_shot_downs_a_marksman() -> void:
	var t := ScientistDB.get_type("marksman")
	var rifle := float(ItemDB.get_gun("rifle")["damage"])
	assert_true(rifle * (1.0 - float(t["armor"])) >= float(t["health"]), "망루 저격수는 소총 한 발")


# ---------------------------------------------------------------- 엄폐와 사격

func test_cover_map_finds_low_wall_and_corner() -> void:
	await _arena([[Vector3(4, 1.1, 0.5), Vector3(0, 0.55, 0)], [Vector3(4, 3, 0.5), Vector3(15, 1.5, 0)]])
	var cm := sys.cover
	cm.request(Vector3(0, 0.1, 0), 7.0)
	cm.request(Vector3(15, 0.1, 0), 7.0)
	await _until(func() -> bool: return cm.pending() == 0, 10.0)
	var space := player.get_world_3d().direct_space_state
	var rng := RandomNumberGenerator.new()
	var threat := Vector3(0, 1.6, 20)
	var low := cm.find(space, Vector3(0, 0.1, -3), threat, {"radius": 6.0, "keep": [5.0, 30.0]}, rng)
	assert_false(low.is_empty(), "낮은 담 뒤 자리")
	if not low.is_empty():
		assert_true(low["low"], "일어나면 쏠 수 있음")
		assert_lt(low["pos"].z, 0.0, "담 뒤쪽")
		assert_true(AreaHit.is_covered(space, threat, low["pos"] + Vector3.UP * 0.75), "숙이면 가려짐")
		assert_false(AreaHit.is_covered(space, threat, low["peek"] + Vector3.UP * 1.5), "일어서면 보임")
	threat = Vector3(15, 1.6, 20)
	var corner := cm.find(space, Vector3(15, 0.1, -3), threat, {"radius": 6.0, "keep": [5.0, 30.0]}, rng)
	assert_false(corner.is_empty(), "높은 벽 모퉁이 자리")
	if not corner.is_empty():
		assert_false(corner["low"], "옆으로 나가야 함")
		assert_true(AreaHit.is_covered(space, threat, corner["pos"] + Vector3.UP * 1.5), "서 있어도 가려짐")
		assert_false(AreaHit.is_covered(space, threat, corner["peek"] + Vector3.UP * 1.5), "옆으로 나가면 보임")
	assert_true(cm.find(space, Vector3(-25, 0.1, -25), threat, {"radius": 6.0}, rng).is_empty(), "빈 땅에는 없음")


func test_takes_cover_fires_bursts_and_reloads() -> void:
	await _arena([[Vector3(5, 1.1, 0.5), Vector3(-1, 0.55, 2)], [Vector3(5, 1.1, 0.5), Vector3(8, 0.55, 0)]])
	_keep_alive()
	var s := _sci("guard", Vector3(0, 0.1, -3), Vector3(0, 0, 20))
	var seen := {"covered": 0, "hidden": 0, "reload": false, "burst": 0, "longest": 0}
	var last := 0
	for i in 60 * 24:
		await get_tree().physics_frame
		if s.act == Scientist.Act.HIDE and s.crouched and s.act_time > 0.3:
			seen["hidden"] += 1
			if AreaHit.is_covered(player.get_world_3d().direct_space_state, player.get_eye_position(), s.global_position + Vector3.UP * 0.75):
				seen["covered"] += 1
		seen["reload"] = seen["reload"] or s.reload_left > 0.0
		seen["burst"] = seen["burst"] + 1 if s.shots > last else seen["burst"]
		last = s.shots
	_stop_healing()
	assert_gt(seen["hidden"], 120.0, "숨는 시간이 있음 %s" % seen)
	assert_gt(float(seen["covered"]) / maxf(seen["hidden"], 1.0), 0.9, "숨었을 때는 정말 가려짐")
	assert_gt(s.shots, 14.0, "여러 번 끊어 쏨")
	assert_lt(s.shots, 90.0, "쉬지 않고 갈기지는 않음")
	assert_true(seen["reload"], "숨어서 재장전")
	assert_gt(s.hits_on_player, 1.0, "가만히 서 있으면 맞음")
	assert_lt(float(s.hits_on_player) / s.shots, 0.75, "모두 맞지는 않음 %d/%d" % [s.hits_on_player, s.shots])
	print("      한 명 24초: %d발 중 %d발 맞음" % [s.shots, s.hits_on_player])


func test_reaction_and_spread_are_fair() -> void:
	await _arena([], Vector3(0, 0.1, 22))
	_keep_alive()
	var s := _sci("guard", Vector3(0, 0.1, 0), Vector3(0, 0, 20))
	var first := await _until(func() -> bool: return s.shots > 0, 6.0)
	_stop_healing()
	assert_gt(first, 0.9, "보이고 첫 발까지 시간이 있음 %.2f초" % first)
	s.tracked_for = 0.0
	var fresh := s.rifle.spread_deg(player)
	s.tracked_for = 5.0
	var settled := s.rifle.spread_deg(player)
	assert_gt(fresh, settled * 2.0, "막 겨누면 크게 빗나감")
	player.velocity = Vector3(5, 0, 0)
	assert_gt(s.rifle.spread_deg(player), settled * 1.4, "움직이면 잘 안 맞음")


func test_never_shoots_through_a_friend() -> void:
	await _arena()
	var a := _sci("guard", Vector3(0, 0.1, 0), Vector3(0, 0, 20))
	var b := _sci("heavy", Vector3(0, 0.1, 4), Vector3(0, 0, 20))
	await physics_frames(3)
	assert_false(a.rifle.shoot(player.global_position + Vector3.UP, 0.0), "동료 뒤에서는 안 쏨")
	assert_eq(a.shots, 0)
	assert_eq(b.health, b.max_health)
	assert_true(b.rifle.shoot(player.global_position + Vector3.UP, 0.0, player), "앞이 트이면 쏨")
	await physics_frames(8)  # 총알이 닿을 때까지
	assert_lt(player.stats.health, 100.0, "맞으면 다침")


# ---------------------------------------------------------------- 분대

func test_squad_shares_contact_limits_shooters_and_flanks() -> void:
	var walls: Array = []
	for x: float in [-14.0, -5.0, 5.0, 14.0]:
		walls.append([Vector3(4, 1.1, 0.5), Vector3(x, 0.55, 2)])
	for z: float in [12.0, 22.0]:
		for x: float in [-20.0, 20.0]:
			walls.append([Vector3(0.5, 1.1, 4), Vector3(x, 0.55, z)])
	await _arena(walls)
	_keep_alive()
	var all: Array[Scientist] = [_sci("guard", Vector3(0, 0.1, -3), Vector3(0, 0, 20))]
	for x: float in [-8.0, 8.0, 12.0]:
		all.append(_sci("guard" if x < 0 else "sidearm", Vector3(x, 0.1, -8), Vector3(x, 0, -30)))  # 등지고 서 있음
	var t := await _until(func() -> bool: return all.all(func(s: Scientist) -> bool: return s.state == Scientist.State.COMBAT), 6.0)
	assert_gt(t, 0.0, "본 사람이 알려 모두 싸움에 들어감")
	var q := sys.squad_of("t")
	var most := 0
	var flank := 0.0
	var too_close := 0
	for i in 60 * 25:
		await get_tree().physics_frame
		most = maxi(most, q.shooters())
		if q.flanker != null and i % 10 == 0:
			var to := q.flanker.global_position - player.global_position
			flank = maxf(flank, rad_to_deg(Vector3(to.x, 0, to.z).angle_to(q.front_dir(q.flanker))))
		if i % 30 == 0:
			for a in all:
				for b in all:
					if a != b and a.act == Scientist.Act.HIDE and b.act == Scientist.Act.HIDE and a.global_position.distance_to(b.global_position) < 1.0:
						too_close += 1
	_stop_healing()
	assert_gt(most, 0.0, "쏘는 사람이 있음")
	assert_true(most <= 2, "한꺼번에 둘까지만 쏨: %d" % most)
	assert_gt(flank, 45.0, "한 명은 옆으로 돔: %.0f도" % flank)
	assert_eq(too_close, 0, "같은 자리에 겹쳐 숨지 않음")


func test_searches_last_seen_place_then_gives_up() -> void:
	await _arena([[Vector3(6, 3, 0.5), Vector3(0, 1.5, 16)], [Vector3(5, 1.1, 0.5), Vector3(0, 0.55, 2)]], Vector3(8, 0.1, 18))
	_keep_alive()
	var s := _sci("guard", Vector3(4, 0.1, -3), Vector3(6, 0, 18))
	var mate := _sci("guard", Vector3(-4, 0.1, -3), Vector3(-4, 0, 18))
	assert_gt(await _until(func() -> bool: return s.state == Scientist.State.COMBAT, 5.0), 0.0)
	var q := sys.squad_of("t")
	player.global_position = Vector3(35, 0.1, -35)  # 사라진다
	WorldTime.set_hour(1.0)
	var t := await _until(func() -> bool: return s.state == Scientist.State.SEARCH, 20.0)
	assert_gt(t, 2.0, "놓치면 잠시 뒤 수색")
	assert_gt(q.search_points.size(), 2.0, "뒤질 곳을 여럿 정함")
	var near := await _until(func() -> bool: return minf(s.global_position.distance_to(q.last_seen), mate.global_position.distance_to(q.last_seen)) < 3.0, 25.0)
	assert_gt(near, -0.5, "마지막으로 본 자리를 뒤짐")
	var back := await _until(func() -> bool: return s.state == Scientist.State.POST and mate.state == Scientist.State.POST, 60.0)
	_stop_healing()
	assert_gt(back, 0.0, "못 찾으면 제자리로 돌아감")
	assert_gt(q.wary_left, 0.0, "한동안 경계")


func test_marksman_glints_before_shot_and_stays_on_tower() -> void:
	await _arena([[Vector3(4, 5, 4), Vector3(0, 2.5, -10)], [Vector3(4, 1, 0.2), Vector3(0, 5.5, -8.1)]], Vector3(0, 0.1, 30))
	_keep_alive()
	var s := _sci("marksman", Vector3(0, 5.05, -9.2), Vector3(0, 0, 30), {"fixed": true})
	var glint := 0.0
	var before := -1.0
	for i in 60 * 14:
		await get_tree().physics_frame
		glint = glint + 1.0 / 60.0 if s.figure.is_glinting() else glint
		if s.shots > 0:
			before = glint
			break
	assert_gt(before, 1.2, "쏘기 전에 조준경이 번쩍임 %.2f초" % before)
	player.global_position = Vector3(30, 0.1, -20)
	await physics_frames(60 * 6)
	_stop_healing()
	assert_lt(s.global_position.distance_to(Vector3(0, 5.05, -9.2)), 1.0, "망루를 떠나지 않음")


# ---------------------------------------------------------------- 피해·좀비

func test_armor_headshot_death_loot_and_pool_reuse() -> void:
	await _arena([], Vector3(0, 0.1, 6))
	var s := _sci("heavy", Vector3(0, 0.1, 0), Vector3(0, 0, -20))
	await physics_frames(3)
	var body := s.take_damage(40.0)
	var head := s.take_damage(40.0, null, 40.0)
	assert_almost(body, 22.0, 0.1, "방탄복이 몸 피해를 줄임")
	assert_almost(head, 40.0, 0.1, "머리는 못 막음")
	assert_true(s.is_head_hit(s.global_position + Vector3.UP * 1.65) and not s.is_head_hit(s.global_position + Vector3.UP * 0.9), "머리 판정")
	var downs := [0]
	var count := func(_t: String, _p: Vector3) -> void: downs[0] += 1
	EventBus.scientist_killed.connect(count)
	s.take_damage(500.0, player)
	EventBus.scientist_killed.disconnect(count)
	assert_true(s.is_dead())
	assert_eq(downs[0], 1)
	assert_true(s.ragdoll != null, "가까이서는 물리로 쓰러짐")
	assert_false(Scientist.everyone.has(s), "좀비가 더 노리지 않음")
	s.corpse_left = 0.0
	await physics_frames(30)
	assert_false(s.is_active(), "시체는 거둬짐")
	var again := _sci("heavy", Vector3(3, 0.1, 0), Vector3(0, 0, -20))
	assert_eq(again, s, "몸을 다시 씀")
	assert_eq(again.health, again.max_health)
	assert_false(sys.squad_of("t").members.is_empty())


func test_player_gun_blast_and_turret_code_hit_scientists() -> void:
	await _arena([], Vector3(0, 0.1, 8))
	var s := _sci("guard", Vector3(0, 0.1, 0), Vector3(0, 0, -20))
	await physics_frames(3)
	player.inventory.add_item("rifle", 1)
	player.set_equipped("rifle")
	player.arms.set_mag("rifle", 5)
	var at := s.global_position + Vector3.UP * 0.8  # 배(머리 뼈가 1.03m라 총알이 퍼져도 닿지 않게)
	at -= player.get_eye_position()
	player.rotation.y = atan2(-at.x, -at.z)
	player.head.rotation.x = asin(at.normalized().y)
	player.camera.force_update_transform()
	var res := GameCommands.combat.request_shoot(player)
	await physics_frames(8)  # 총알이 닿을 때까지
	assert_eq(res["hits"], 1, "총에 맞음")
	assert_lt(s.health, s.max_health)
	assert_eq(s.state, Scientist.State.COMBAT, "맞으면 싸움")
	var h := s.health
	Blast.explode(player, s.global_position + Vector3(1.5, 0.5, 0), {"radius": 4.0, "zombie_damage": 30.0})
	assert_lt(s.health, h, "폭발에 다침")


func test_cannot_sleep_while_hunted_and_hit_arc_points_at_shooter() -> void:
	await _arena([], Vector3(0, 0.1, 15))
	var s := _sci("guard", Vector3(0, 0.1, 0), Vector3(0, 0, -20))
	WorldTime.set_hour(23.0)
	await physics_frames(5)
	player.stats.fatigue = 90.0
	assert_eq(GameCommands.rest.sleep_blocker(player), "", "평소에는 잘 수 있음")
	s.engage()
	assert_eq(GameCommands.rest.sleep_blocker(player), "scientists", "쫓기는 중에는 못 잠")
	var view := Transform3D(Basis(Vector3.UP, 0.0), Vector3.ZERO)
	assert_almost(HitDirection.angle_to(view, Vector3(0, 0, -5)), 0.0, 0.01, "앞")
	assert_almost(HitDirection.angle_to(view, Vector3(5, 0, 0)), PI / 2, 0.01, "오른쪽")
	var arc := HitDirection.new()
	arena.add_child(arc)
	EventBus.player_shot_from.emit(Vector3(3, 0, 3))
	EventBus.player_shot_from.emit(Vector3(3.5, 0, 3))
	assert_eq(arc.marks.size(), 1, "같은 사람은 하나로")
	assert_eq(arc.size, arc.get_viewport_rect().size, "화면 전체 크기")


func test_zombies_and_scientists_fight_each_other() -> void:
	await _arena([], Vector3(25, 0.1, 25))
	WorldTime.set_hour(12.0)
	var s := _sci("guard", Vector3(0, 0.1, 0), Vector3(0, 0, 20))
	var z := spawner.spawn("walker", Vector3(0, 0.1, 12), 5)
	z.face(Vector3.ZERO)
	var chase := await _until(func() -> bool: return z.prey == s and z.state == Zombie.State.CHASE, 3.0)
	assert_gt(chase, -0.5, "좀비가 과학자를 노림")
	assert_gt(await _until(func() -> bool: return z.is_dead(), 12.0), 0.0, "과학자가 좀비를 쏨")
	assert_eq(s.state, Scientist.State.POST, "플레이어와 상관없는 싸움")
	# 총이 없으면 물린다
	s.mag = 0
	s.gun = s.gun.duplicate()
	s.gun["reload"] = 100.0
	var z2 := spawner.spawn("runner", s.global_position + Vector3(0, 0, 4), 6)
	z2.face(s.global_position)
	assert_gt(await _until(func() -> bool: return s.health < s.max_health, 10.0), 0.0, "좀비가 과학자를 때림")


# ---------------------------------------------------------------- 시설과 저장

func _open_world() -> ChunkManager:
	ScientistSystem.allowed = true
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	world.get_node("ZombieSpawner").max_alive = 0
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	sys = ScientistSystem.find(get_tree())
	return world.get_node("ChunkManager")


func test_every_post_and_patrol_point_is_walkable() -> void:
	var cm := _open_world()
	sys.enabled = false
	var sites: Array = cm.gen.atlas.facilities().duplicate()
	assert_gt(cm.gen.atlas.metro_stations().size(), 0.0)
	sites.append(cm.gen.atlas.metro_stations()[0])
	for f: Dictionary in sites:
		var at := Vector3(f["center"].x, float(f["pad_h"]) + 0.2, f["center"].y)
		player.global_position = at
		cm.load_around_now(at, 2)
		var posts := range((f["def"]["guards"] as Array).size()).map(func(i: int) -> Dictionary: return ScientistSystem.make_post(f, i))
		assert_gt(posts.size(), 2.0, f["id"])
		var left := posts.duplicate()
		var t0 := Time.get_ticks_msec()
		while not left.is_empty() and Time.get_ticks_msec() - t0 < 12000:
			await physics_frames(10)
			player.global_position = at
			left = left.filter(func(p: Dictionary) -> bool: return not _post_ok(p))
		assert_true(left.is_empty(), "%s 설 수 없는 자리: %s" % [f["id"], left])


func _post_ok(p: Dictionary) -> bool:
	if p["fixed"]:
		return AreaHit.is_covered(player.get_world_3d().direct_space_state, p["pos"] + Vector3.UP, p["pos"] + Vector3.DOWN * 0.6)
	for q: Vector3 in [p["pos"]] + p["patrol"]:
		if sys.cover.snap(q) == null:
			return false
	return true


func test_facility_garrison_spawns_and_survives_save() -> void:
	var cm := _open_world()
	var f: Dictionary = cm.gen.atlas.facilities()[0]
	var w := FacilityGen.to_world(f, Vector2(-20, 20))
	var at := Vector3(w.x, float(f["pad_h"]) + 0.1, w.y)
	cm.load_around_now(at, 2)
	player.global_position = at
	_keep_alive()
	var guards: Array = f["def"]["guards"]
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 25000 and sys.active().size() < 8:
		await get_tree().physics_frame
		player.global_position = at
	assert_true(sys.active().size() >= 8, "가까운 자리마다 한 명씩: %d/%d" % [sys.active().size(), guards.size()])
	for s in sys.active():
		assert_lt(absf(s.global_position.y - s.post["pos"].y), 1.5, "바닥에 서 있음 %s" % s.post["key"])
		if s.is_fixed():
			assert_gt(s.global_position.y, float(f["pad_h"]) + 5.0, "저격수는 망루 위")
	var victim: Scientist = sys.active()[0]
	var key: String = victim.post["key"]
	victim.take_damage(9999.0)
	var other: Scientist = sys.active()[0]
	other.take_damage(20.0)
	var hp := other.health
	var other_key: String = other.post["key"]
	sys.squad_of(f["id"]).report(other, at)
	await physics_frames(3)
	assert_eq(SaveSystem.save_game(SLOT), OK)
	assert_eq(SaveSystem.load_game(SLOT), OK)
	await physics_frames(20)
	_stop_healing()
	assert_true(sys.killed.has(key), "쓰러진 자리는 비어 있음")
	assert_true(sys.at_post(key) == null)
	assert_true(sys.at_post(other_key) != null, "살아 있던 사람은 그대로")
	if sys.at_post(other_key) != null:
		assert_almost(sys.at_post(other_key).health, hp, 0.5, "다친 채로")
		assert_true(sys.at_post(other_key).state in [Scientist.State.SEARCH, Scientist.State.COMBAT], "찾던 중이었음")
	WorldTime.day += 3
	var back := await _until(func() -> bool: return sys.at_post(key) != null, 5.0)
	assert_gt(back, -0.5, "사흘 뒤 다시 찬다")
