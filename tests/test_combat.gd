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


## 버튼을 누르면 손이 먼저 나가고, 손이 닿는 순간에 맞는다.
func test_blow_lands_when_the_hand_arrives() -> void:
	var z := _zombie_at(1.2)
	z.set_physics_process(false)
	await physics_frames(3)
	var full := z.health
	player.arms.begin_strike()
	assert_true(player.arms.is_striking() and player.view_model.swing.active())
	assert_eq(z.health, full, "아직 안 맞음")
	var waited := 0.0
	while z.health == full and waited < 1.0:
		await physics_frames(1)
		waited += 1.0 / 60.0
	assert_lt(z.health, full, "맞음")
	assert_lt(absf(waited - Swings.strike_time(PlayerArms.FISTS["cooldown"])), 0.06, "닿는 순간 %.2f초" % waited)
	assert_false(player.arms.is_striking())


## 좀비도 손이 닿는 순간에 문다. 그 전에 물러나면 헛친다.
func test_zombie_bite_lands_late_and_can_be_dodged() -> void:
	var z := _zombie_at(1.2)
	await physics_frames(2)
	z._strike(player)
	var full := player.stats.health
	await physics_frames(6)
	assert_almost(player.stats.health, full, 0.5, "아직 안 닿음")
	z._land_strike()
	assert_lt(player.stats.health, full - 1.0, "닿으면 다침")
	full = player.stats.health
	player.global_position = Vector3(0, 0.1, 12)
	z._land_strike()
	assert_almost(player.stats.health, full, 0.5, "물러나면 헛침")
