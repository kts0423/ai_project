extends TestCase

var arena: Node3D
var player: Player


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	await physics_frames(40)


func _hspeed() -> float:
	return Vector2(player.velocity.x, player.velocity.z).length()


func test_lands_on_floor() -> void:
	assert_true(player.is_on_floor(), "40프레임 안에 착지")
	assert_almost(player.global_position.y, 0.0, 0.05, "발 위치가 바닥 높이")


func test_walk_forward() -> void:
	var start := player.global_position
	player.move_input = Vector2(0, 1)
	await physics_frames(60)
	var d := player.global_position - start
	assert_lt(d.z, -player.walk_speed * 0.85, "1초 동안 앞(-Z)으로 걸음")
	assert_almost(d.x, 0.0, 0.05, "옆으로 새지 않음")
	assert_almost(_hspeed(), player.walk_speed, 0.1, "걷기 속도 도달")


func test_sprint_faster_than_walk() -> void:
	player.move_input = Vector2(0, 1)
	player.sprint_input = true
	await physics_frames(60)
	assert_almost(_hspeed(), player.sprint_speed, 0.1, "달리기 속도 도달")


func test_sprint_only_forward() -> void:
	player.move_input = Vector2(0, -1)
	player.sprint_input = true
	await physics_frames(60)
	assert_almost(_hspeed(), player.walk_speed, 0.1, "뒤로는 달리기 적용 안 함")


func test_diagonal_not_faster() -> void:
	player.move_input = Vector2(1, 1)
	await physics_frames(60)
	assert_almost(_hspeed(), player.walk_speed, 0.1, "대각선도 걷기 속도")


func test_stops_when_input_released() -> void:
	player.move_input = Vector2(0, 1)
	await physics_frames(30)
	player.move_input = Vector2.ZERO
	await physics_frames(30)
	assert_lt(_hspeed(), 0.05, "입력 떼면 멈춤")


func test_turn_changes_direction() -> void:
	player.rotate_look(PI / 2, 0.0)
	var start := player.global_position
	player.move_input = Vector2(0, 1)
	await physics_frames(60)
	var d := player.global_position - start
	assert_lt(d.x, -player.walk_speed * 0.85, "왼쪽으로 90도 돈 뒤 앞 = -X")
	assert_almost(d.z, 0.0, 0.05)


func test_pitch_clamped() -> void:
	player.rotate_look(0.0, 10.0)
	assert_almost(player.head.rotation.x, deg_to_rad(89.0), 0.001)
	player.rotate_look(0.0, -20.0)
	assert_almost(player.head.rotation.x, deg_to_rad(-89.0), 0.001)
	assert_almost(player.rotation.x, 0.0, 0.0001, "몸통은 기울지 않음")


func test_jump_height_and_landing() -> void:
	var y0 := player.global_position.y
	player.request_jump()
	var max_y := y0
	for i in 90:
		await get_tree().physics_frame
		max_y = maxf(max_y, player.global_position.y)
	var expected := player.jump_velocity * player.jump_velocity / (2.0 * 9.8)
	assert_almost(max_y - y0, expected, 0.1, "점프 높이 ≈ v²/2g")
	assert_true(player.is_on_floor(), "다시 착지")
	assert_almost(player.global_position.y, y0, 0.05)


func test_no_double_jump() -> void:
	player.request_jump()
	await physics_frames(15)
	player.request_jump()
	var max_y := 0.0
	for i in 75:
		await get_tree().physics_frame
		max_y = maxf(max_y, player.global_position.y)
	var single := player.jump_velocity * player.jump_velocity / (2.0 * 9.8)
	assert_lt(max_y, single + 0.1, "공중 점프 불가")


func test_wall_blocks_movement() -> void:
	arena.add_child(TestHelpers.make_box_body(Vector3(10, 3, 0.4), Vector3(0, 1.5, -6)))
	player.move_input = Vector2(0, 1)
	await physics_frames(180)
	var z := player.global_position.z
	assert_gt(z, -5.8 + 0.35 - 0.05 - 0.01, "벽을 통과하지 않음 (z=%.3f)" % z)
	assert_lt(z, -5.0, "벽까지는 도달")


func test_respawn_when_fallen() -> void:
	player.global_position = Vector3(0, -60, 0)
	await physics_frames(2)
	assert_gt(player.global_position.y, -1.0, "월드 밖으로 떨어지면 시작 위치로")


func test_focus_and_pickup() -> void:
	var prompts: Array[String] = []
	var cb := func(p: String) -> void: prompts.append(p)
	EventBus.interaction_focus_changed.connect(cb)
	var pk := TestHelpers.make_pickup(arena, "t1", "wood", 5, Vector3(0, 1.6, -1.5))
	await physics_frames(3)
	assert_eq(player.get_focused(), pk, "앞의 아이템을 바라봄")
	assert_true(prompts.has("[E] 나무 x5 줍기"), "안내 문구: %s" % [prompts])
	assert_true(player.try_interact())
	assert_eq(player.inventory.count_item("wood"), 5)
	assert_eq(pk.quantity, 0)
	assert_false(pk.visible, "다 주우면 숨김")
	assert_eq(pk.collision_layer, 0, "충돌 꺼짐")
	assert_eq(player.get_focused(), null, "포커스 해제")
	assert_eq(prompts[-1], "", "안내 문구 지움")
	await physics_frames(2)
	assert_false(player.try_interact(), "같은 아이템 다시 못 주움")
	assert_eq(player.inventory.count_item("wood"), 5)
	EventBus.interaction_focus_changed.disconnect(cb)


func test_no_focus_through_wall() -> void:
	arena.add_child(TestHelpers.make_box_body(Vector3(4, 4, 0.2), Vector3(0, 1.5, -1.0)))
	TestHelpers.make_pickup(arena, "t2", "stone", 1, Vector3(0, 1.6, -2.0))
	await physics_frames(3)
	assert_eq(player.get_focused(), null, "벽 뒤 아이템은 못 봄")


func test_out_of_reach_not_focused() -> void:
	TestHelpers.make_pickup(arena, "t3", "stone", 1, Vector3(0, 1.6, -4.0))
	await physics_frames(3)
	assert_eq(player.get_focused(), null, "2.5m 넘으면 안 보임")


func test_server_rejects_far_pickup() -> void:
	var pk := TestHelpers.make_pickup(arena, "t4", "stone", 3, Vector3(0, 1.6, -10.0))
	await physics_frames(1)
	assert_eq(GameCommands.gather.request_pickup(player, pk), 0, "거리 검증")
	assert_eq(player.inventory.count_item("stone"), 0)
	assert_eq(pk.quantity, 3)


func test_partial_pickup_when_nearly_full() -> void:
	for i in player.inventory.slot_count - 1:
		player.inventory.add_item("pipe", 1)
	player.inventory.add_item("wood", ItemDB.get_max_stack("wood") - 2)
	var pk := TestHelpers.make_pickup(arena, "t5", "wood", 5, Vector3(0, 1.6, -1.5))
	await physics_frames(1)
	assert_eq(GameCommands.gather.request_pickup(player, pk), 2)
	assert_eq(pk.quantity, 3, "남은 3개는 바닥에")
	assert_true(pk.visible)
	var notes: Array[String] = []
	var cb := func(t: String) -> void: notes.append(t)
	EventBus.notification.connect(cb)
	assert_eq(GameCommands.gather.request_pickup(player, pk), 0)
	assert_true(notes.has("인벤토리가 가득 찼습니다"))
	EventBus.notification.disconnect(cb)
