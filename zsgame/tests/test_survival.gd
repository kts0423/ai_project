extends TestCase


func _stats() -> SurvivalStats:
	return SurvivalStats.new()


func test_config_loaded_and_full_at_start() -> void:
	var s := _stats()
	assert_eq(s.health, 100.0)
	assert_eq(s.hunger, 100.0)
	assert_eq(s.thirst, 100.0)
	assert_eq(s.stamina, 100.0)
	assert_false(s.bleeding)


func test_hunger_thirst_decay() -> void:
	var s := _stats()
	s.tick(100.0, false)
	assert_almost(s.hunger, 100.0 - 0.06 * 100.0, 0.001)
	assert_almost(s.thirst, 100.0 - 0.08 * 100.0, 0.001)


func test_sprint_drains_faster_and_uses_stamina() -> void:
	var a := _stats()
	var b := _stats()
	for i in 60:
		a.tick(1.0 / 60.0, false)
		b.tick(1.0 / 60.0, true)
	assert_lt(b.thirst, a.thirst, "달리면 갈증이 빨리 참")
	assert_almost(b.stamina, 100.0 - float(b.cfg["stamina"]["sprint_cost_per_sec"]), 0.01, "1초 달리기 소모")


func test_stamina_regen_after_delay() -> void:
	var s := _stats()
	s.spend_stamina(50.0)
	s.tick(0.5, false)
	assert_almost(s.stamina, 50.0, 0.001, "1초 지연 동안 회복 없음")
	s.tick(0.5, false)
	s.tick(1.0, false)
	assert_almost(s.stamina, 65.0, 0.001, "지연 후 초당 15 회복")


func test_low_thirst_slows_regen_and_speed() -> void:
	var s := _stats()
	s.thirst = 10.0
	s.spend_stamina(50.0)
	s.tick(1.0, false)
	s.tick(1.0, false)
	assert_almost(s.stamina, 57.5, 0.01, "갈증 낮으면 회복 절반")
	assert_almost(s.speed_multiplier(), 0.9, 0.0001, "갈증 낮으면 이동 속도 감소")


func test_starvation_and_dehydration_damage() -> void:
	var s := _stats()
	s.hunger = 0.0
	s.thirst = 0.0
	s.tick(10.0, false)
	assert_almost(s.health, 100.0 - (0.5 + 0.8) * 10.0, 0.01)


func test_health_regen_only_when_fed() -> void:
	var s := _stats()
	s.health = 50.0
	s.tick(10.0, false)
	assert_almost(s.health, 55.0, 0.01, "배부르면 초당 0.5 회복")
	s.hunger = 29.0
	s.tick(10.0, false)
	assert_almost(s.health, 55.0, 0.01, "배고프다고 알리는 허기 30 아래면 회복 없음")


func test_bleeding_and_bandage() -> void:
	var s := _stats()
	s.take_damage(10.0, true)
	assert_true(s.bleeding)
	s.tick(5.0, false)
	assert_almost(s.health, 85.0, 0.01, "출혈 초당 1")
	assert_true(s.apply_effects(ItemDB.get_use_effects("bandage")))
	assert_false(s.bleeding, "붕대로 지혈")
	assert_almost(s.health, 100.0, 0.01, "붕대 회복 15")


func test_death_once() -> void:
	var s := _stats()
	var deaths := [0]
	s.died.connect(func() -> void: deaths[0] += 1)
	s.take_damage(150.0)
	s.take_damage(10.0)
	s.tick(1.0, false)
	assert_true(s.dead)
	assert_eq(deaths[0], 1)
	assert_false(s.apply_effects({"health": 50}), "죽으면 효과 없음")


func test_spend_stamina_insufficient() -> void:
	var s := _stats()
	s.stamina = 3.0
	assert_false(s.spend_stamina(5.0))
	assert_almost(s.stamina, 3.0, 0.0001)


func test_dict_round_trip() -> void:
	var s := _stats()
	s.take_damage(30.0, true)
	s.hunger = 42.5
	var t := _stats()
	t.from_dict(JSON.parse_string(JSON.stringify(s.to_dict())))
	assert_eq(t.to_dict(), s.to_dict())
