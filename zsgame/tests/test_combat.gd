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


func _zombie_at(dist: float) -> Zombie:
	var z := spawner.spawn("walker", Vector3(0, 0, -dist), 99)
	z.face(z.global_position + Vector3(0, 0, -1))
	return z


func test_fist_hit_in_range() -> void:
	var z := _zombie_at(1.2)
	await physics_frames(3)
	var r := player.try_attack()
	assert_true(r["attacked"])
	assert_true(r["hit"], "맨손 사거리 1.7m 안")
	assert_almost(z.health, 60.0 - PlayerArms.FISTS["damage"], 0.01)
	assert_almost(player.stats.stamina, 100.0 - PlayerArms.FISTS["stamina"], 0.01)


func test_miss_out_of_range() -> void:
	var z := _zombie_at(3.0)
	await physics_frames(3)
	var r := player.try_attack()
	assert_true(r["attacked"])
	assert_false(r["hit"])
	assert_almost(z.health, 60.0, 0.01)


func test_cooldown_blocks_spam() -> void:
	_zombie_at(1.2)
	await physics_frames(3)
	assert_true(player.try_attack()["attacked"])
	assert_false(player.try_attack()["attacked"], "쿨다운 중")
	await physics_frames(35)
	assert_true(player.try_attack()["attacked"], "0.5초 뒤 가능")


func test_weapon_damage_and_range() -> void:
	player.inventory.add_item("pipe", 1)
	GameCommands.items.request_equip(player, "pipe")
	var z := _zombie_at(2.0)
	await physics_frames(3)
	var r := player.try_attack()
	assert_true(r["hit"], "파이프 사거리 2.3m")
	assert_almost(z.health, 30.0, 0.01)


func test_kill_with_weapon_drops_loot_maybe() -> void:
	var dyn: Node3D = load("res://game/world/dynamic_pickups.gd").new()
	arena.add_child(dyn)
	player.inventory.add_item("pipe", 1)
	GameCommands.items.request_equip(player, "pipe")
	var kills := 0
	for i in 10:
		var z := _zombie_at(1.5)
		await physics_frames(2)
		player.attack_cooldown_left = 0.0
		player.stats.stamina = 100.0
		player.try_attack()
		player.attack_cooldown_left = 0.0
		player.try_attack()
		if z.is_dead():
			kills += 1
		z.deactivate()
	assert_eq(kills, 10, "파이프 두 번에 워커 처치")
	assert_gt(dyn.get_child_count(), 0, "10마리 중 전리품이 하나 이상 (확률)")


func test_no_hit_through_wall() -> void:
	arena.add_child(TestHelpers.make_box_body(Vector3(4, 4, 0.2), Vector3(0, 1.5, -0.8)))
	var z := _zombie_at(1.5)
	await physics_frames(3)
	assert_false(player.try_attack()["hit"])
	assert_almost(z.health, 60.0, 0.01)


func test_not_enough_stamina() -> void:
	_zombie_at(1.2)
	await physics_frames(3)
	player.stats.stamina = 2.0
	assert_false(player.try_attack()["attacked"])


func test_attack_makes_noise() -> void:
	var heard: Array = []
	var cb := func(_p: Vector3, r: float) -> void: heard.append(r)
	EventBus.noise_emitted.connect(cb)
	player.try_attack()
	EventBus.noise_emitted.disconnect(cb)
	assert_eq(heard, [PlayerArms.FISTS["noise"]])


func test_zombie_damage_can_cause_bleeding() -> void:
	var z := spawner.spawn("brute", Vector3(0, 0, -1.5), 5)
	z.cfg = z.cfg.duplicate()
	z.cfg["bleed_chance"] = 1.0
	z.face(player.global_position)
	for i in 200:
		await get_tree().physics_frame
		if player.stats.bleeding:
			break
	assert_true(player.stats.bleeding, "출혈 확률 100%면 출혈")
	assert_lt(player.stats.health, 100.0)
