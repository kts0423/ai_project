extends TestCase

var arena: Node3D
var player: Player
var spawner: ZombieSpawner
var region: NavigationRegion3D


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	region = a["region"]
	await physics_frames(10)


func _spawn(type_id: String, pos: Vector3, face_player := true) -> Zombie:
	var z := spawner.spawn(type_id, pos, 777)
	if face_player:
		z._face(player.global_position)
	else:
		z._face(z.global_position + (z.global_position - player.global_position))
	return z


func test_navmesh_baked() -> void:
	var poly_count := region.navigation_mesh.get_polygon_count()
	assert_gt(poly_count, 0, "길찾기 메시 생성")


func test_sees_player_in_front() -> void:
	var z := _spawn("walker", Vector3(0, 0, -10))
	await physics_frames(5)
	assert_true(z.can_see(player))
	assert_eq(z.state, Zombie.State.CHASE)


func test_does_not_see_behind() -> void:
	var z := _spawn("walker", Vector3(0, 0, -10), false)
	await physics_frames(5)
	assert_false(z.can_see(player), "등 뒤는 못 봄")
	assert_true(z.state in [Zombie.State.IDLE, Zombie.State.WANDER])


func test_does_not_see_through_wall() -> void:
	var wall := TestHelpers.make_box_body(Vector3(6, 3, 0.4), Vector3(0, 1.5, -5))
	arena.add_child(wall)
	var z := _spawn("walker", Vector3(0, 0, -10))
	await physics_frames(5)
	assert_false(z.can_see(player), "벽 뒤는 못 봄")


func test_out_of_sight_range() -> void:
	var z := _spawn("walker", Vector3(0, 0, -25))
	await physics_frames(5)
	assert_false(z.can_see(player), "시야 18m 밖")


func test_hears_noise_and_investigates() -> void:
	var z := _spawn("walker", Vector3(0, 0, -15), false)
	await physics_frames(3)
	EventBus.noise_emitted.emit(Vector3(0, 0, -6), 12.0)
	assert_eq(z.state, Zombie.State.INVESTIGATE)
	var d0 := z.global_position.distance_to(Vector3(0, 0, -6))
	await physics_frames(60)
	assert_lt(z.global_position.distance_to(Vector3(0, 0, -6)), d0 - 1.0, "소리 난 곳으로 이동")


func test_ignores_far_noise() -> void:
	var z := _spawn("walker", Vector3(0, 0, -25), false)
	await physics_frames(3)
	EventBus.noise_emitted.emit(Vector3(0, 0, 0), 5.0)
	assert_true(z.state in [Zombie.State.IDLE, Zombie.State.WANDER], "범위 밖 소리 무시")


func test_chases_and_attacks() -> void:
	var z := _spawn("walker", Vector3(0, 0, -10))
	var hp0 := player.stats.health
	var reached := false
	for i in 400:
		await get_tree().physics_frame
		if z.state == Zombie.State.ATTACK:
			reached = true
		if player.stats.health < hp0:
			break
	assert_true(reached, "추적 후 공격 상태")
	assert_lt(player.stats.health, hp0, "플레이어가 피해를 입음")
	assert_lt(z.global_position.distance_to(player.global_position), 2.2)


func test_chase_path_around_wall() -> void:
	# 벽을 사이에 두고 소리로 유인 → 길찾기로 돌아서 도착
	var wall := TestHelpers.make_box_body(Vector3(8, 3, 0.4), Vector3(0, 1.5, -5))
	region.add_child(wall)
	region.bake_navigation_mesh(false)
	await physics_frames(3)
	var z := _spawn("runner", Vector3(0, 0, -9))
	EventBus.noise_emitted.emit(player.global_position, 20.0)
	var best := 1e9
	for i in 360:
		await get_tree().physics_frame
		best = minf(best, z.global_position.distance_to(player.global_position))
	assert_lt(best, 2.5, "벽을 돌아 플레이어에게 도달 (최단 %.2fm)" % best)


func test_takes_damage_and_dies() -> void:
	var z := _spawn("walker", Vector3(0, 0, -10))
	var killed: Array = []
	var cb := func(t: String, _p: Vector3) -> void: killed.append(t)
	EventBus.zombie_killed.connect(cb)
	z.take_damage(30.0, player)
	assert_almost(z.health, 30.0, 0.01)
	assert_false(z.is_dead())
	z.take_damage(30.0, player)
	assert_true(z.is_dead())
	assert_eq(killed, ["walker"])
	assert_eq(z.collision_layer, 0, "시체는 충돌 없음")
	z.take_damage(30.0, player)
	assert_eq(killed.size(), 1, "두 번 죽지 않음")
	EventBus.zombie_killed.disconnect(cb)


func test_brute_tougher() -> void:
	var w := _spawn("walker", Vector3(5, 0, -10))
	var b := _spawn("brute", Vector3(-5, 0, -10))
	assert_gt(b.health, w.health * 3.0 - 0.1)


func test_stops_chasing_dead_player() -> void:
	var z := _spawn("walker", Vector3(0, 0, -6))
	await physics_frames(10)
	assert_eq(z.state, Zombie.State.CHASE)
	player.stats.take_damage(1000.0)
	await physics_frames(20)
	assert_false(z.state in [Zombie.State.CHASE, Zombie.State.ATTACK], "죽은 플레이어는 추적 안 함")


func test_hit_makes_zombie_chase() -> void:
	var z := _spawn("walker", Vector3(0, 0, -12), false)
	await physics_frames(3)
	z.take_damage(5.0, player)
	assert_eq(z.state, Zombie.State.CHASE, "맞으면 공격자 쪽으로")
