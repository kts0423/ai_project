extends TestCase


func test_day_wraps_and_counts() -> void:
	WorldTime.set_hour(23.5)
	var d0 := WorldTime.day
	var started: Array = []
	var cb := func(d: int) -> void: started.append(d)
	WorldTime.day_started.connect(cb)
	WorldTime.advance(float(WorldTime.cfg["time"]["day_length_sec"]) / 24.0)  # 1시간
	WorldTime.day_started.disconnect(cb)
	assert_almost(WorldTime.hour, 0.5, 0.001)
	assert_eq(WorldTime.day, d0 + 1)
	assert_eq(started, [d0 + 1])


func test_time_scale_and_physics_tick() -> void:
	WorldTime.set_hour(10.0)
	WorldTime.time_scale = 60.0
	await physics_frames(60)
	WorldTime.time_scale = 0.0
	# 60배속 1초 = 실제 60초 = 게임 1시간(하루 1440초 기준)
	assert_almost(WorldTime.hour, 11.0, 0.02)


func test_night_boundaries() -> void:
	for pair in [[12.0, false], [19.9, false], [20.0, true], [23.0, true], [2.0, true], [5.4, true], [5.5, false]]:
		WorldTime.set_hour(pair[0])
		assert_eq(WorldTime.is_night(), pair[1], "시각 %.1f" % pair[0])
	WorldTime.set_hour(12.0)
	assert_almost(WorldTime.darkness(), 0.0, 0.001)
	WorldTime.set_hour(0.0)
	assert_almost(WorldTime.darkness(), 1.0, 0.001)


func test_temperature_by_time_and_weather() -> void:
	WorldTime.set_hour(12.0)
	var noon := WorldTime.ambient_temperature()
	WorldTime.set_hour(0.0)
	var night := WorldTime.ambient_temperature()
	assert_almost(noon, 19.0, 0.01)
	assert_almost(night, 7.0, 0.01)
	WorldTime.force_weather("storm")
	assert_almost(WorldTime.ambient_temperature(), -1.0, 0.01, "폭풍 -8")
	assert_true(WorldTime.is_wet())


func test_weather_follows_transition_table() -> void:
	WorldTime.reset(99)
	var states := WorldTime.weather_ids()
	var seen := {}
	var prev := WorldTime.weather
	for i in 300:
		WorldTime.advance(WorldTime.weather_left + 0.01)
		var cur := WorldTime.weather
		assert_true(states.has(cur))
		var nxt: Dictionary = WorldTime.weather_cfg(prev).get("next", {})
		assert_true(nxt.has(cur), "%s → %s 는 표에 없는 전환" % [prev, cur])
		seen[cur] = true
		prev = cur
	assert_eq(seen.size(), states.size(), "300번 전환이면 모든 날씨가 한 번 이상 나옴: %s" % [seen.keys()])


func test_weather_deterministic_with_seed() -> void:
	var seq := []
	for run in 2:
		WorldTime.reset(7)
		var s := []
		for i in 20:
			WorldTime.advance(WorldTime.weather_left + 0.01)
			s.append(WorldTime.weather)
		seq.append(s)
	assert_eq(seq[0], seq[1])


func test_body_temp_cold_wet_hypothermia() -> void:
	var s := SurvivalStats.new()
	assert_almost(s.body_temp, 37.0, 0.001)
	# 밤(7°C) 맑음: 목표 36.25 → 추움 아님
	assert_almost(s.target_body_temp(7.0, false, false), 36.25, 0.001)
	# 폭풍 밤(-1°C) + 젖음: 33.55 → 저체온
	assert_almost(s.target_body_temp(-1.0, true, false), 33.55, 0.001)
	for i in 300:
		s.tick(1.0, false, -1.0, true)
	assert_true(s.is_cold())
	assert_true(s.is_hypothermic())
	assert_lt(s.health, 100.0, "저체온이면 체력 감소")


func test_cold_slows_stamina_regen() -> void:
	var a := SurvivalStats.new()
	var b := SurvivalStats.new()
	b.body_temp = 35.0
	for st: SurvivalStats in [a, b]:
		st.spend_stamina(50.0)
		st.tick(1.0, false, 15.0, false)
		st.tick(1.0, false, 15.0, false)
	assert_almost(a.stamina, 65.0, 0.01)
	assert_almost(b.stamina, 59.0, 0.05, "추우면 회복 0.6배")


func test_body_temp_saved() -> void:
	var s := SurvivalStats.new()
	s.body_temp = 34.7
	var t := SurvivalStats.new()
	t.from_dict(JSON.parse_string(JSON.stringify(s.to_dict())))
	assert_almost(t.body_temp, 34.7, 0.0001)


func test_world_time_saved() -> void:
	WorldTime.set_hour(21.25)
	WorldTime.day = 5
	WorldTime.force_weather("fog")
	var d := WorldTime.save_state()
	WorldTime.reset(1)
	WorldTime.load_state(JSON.parse_string(JSON.stringify(d)))
	assert_almost(WorldTime.hour, 21.25, 0.0001)
	assert_eq(WorldTime.day, 5)
	assert_eq(WorldTime.weather, "fog")


func test_zombie_night_and_weather_modifiers() -> void:
	var a := TestHelpers.make_nav_arena(self)
	var sp: ZombieSpawner = a["spawner"]
	await physics_frames(5)
	var z := sp.spawn("runner", Vector3(0, 0, -20), 3)
	WorldTime.set_hour(12.0)
	var day_speed := z.chase_speed()
	var day_sight := z.sight_range()
	WorldTime.set_hour(23.0)
	assert_almost(z.chase_speed(), day_speed * 1.3, 0.001, "러너 밤 속도 1.3배")
	assert_almost(z.sight_range(), day_sight * 0.8, 0.001)
	WorldTime.set_hour(12.0)
	WorldTime.force_weather("fog")
	assert_almost(z.sight_range(), day_sight * 0.55, 0.001, "안개 시야 감소")
	WorldTime.force_weather("rain")
	EventBus.noise_emitted.emit(Vector3(0, 0, -12), 7.0)
	# 거리 8, 반경 7 × 러너 1.3 × 비 0.7 = 6.37 → 못 들음
	assert_false(z.state == Zombie.State.INVESTIGATE, "비 오면 소리가 묻힘")
	WorldTime.force_weather("clear")
	EventBus.noise_emitted.emit(Vector3(0, 0, -12), 7.0)
	assert_eq(z.state, Zombie.State.INVESTIGATE, "맑으면 9.1m까지 들음")


func test_spawner_more_at_night() -> void:
	var sp := ZombieSpawner.new()
	sp.max_alive = 8
	add_child(sp)
	WorldTime.set_hour(12.0)
	assert_eq(sp.current_max(), 8)
	WorldTime.set_hour(1.0)
	assert_eq(sp.current_max(), 12)


func test_player_wet_unless_sheltered() -> void:
	var a := TestHelpers.make_arena(self)
	var player: Player = a["player"]
	await physics_frames(20)
	assert_false(player.senses.is_sheltered())
	a["root"].add_child(TestHelpers.make_box_body(Vector3(4, 0.2, 4), Vector3(0, 3, 0)))
	await physics_frames(2)
	assert_true(player.senses.is_sheltered(), "지붕 아래")
