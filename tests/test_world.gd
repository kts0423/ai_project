extends TestCase

const WORLD := "res://game/world/test_world.tscn"
var world: Node3D
var player: Player
var hud: CanvasLayer


func before_each() -> void:
	world = load(WORLD).instantiate()
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	hud = world.get_node("HUD")
	await physics_frames(60)


func after_each() -> void:
	InputSetup.apply_defaults()
	for a in InputMap.get_actions():
		Input.action_release(a)
	EventBus.ui_blocking_changed.emit(false)


func test_main_scene_is_test_world() -> void:
	assert_eq(ProjectSettings.get_setting("application/run/main_scene"), WORLD)


func test_world_has_player_on_ground() -> void:
	assert_true(player.is_on_floor(), "플레이어가 바닥에 섬")
	assert_almost(player.global_position.y, 0.0, 0.05)


func test_pickups_valid_and_unique() -> void:
	var ids := {}
	var n := 0
	for p in get_tree().get_nodes_in_group("pickups"):
		if not world.is_ancestor_of(p):
			continue
		n += 1
		assert_false(ids.has(p.pickup_id), "중복 id " + p.pickup_id)
		ids[p.pickup_id] = true
		assert_true(ItemDB.has_item(p.item_id), "정의 없는 아이템 " + p.item_id)
		assert_gt(p.quantity, 0)
	assert_eq(n, 9, "배치된 아이템 수")


func test_pickups_rest_on_surfaces() -> void:
	# 각 아이템 바로 아래로 광선을 쏴서 공중에 떠 있지 않은지 확인
	var space := world.get_world_3d().direct_space_state
	for p in get_tree().get_nodes_in_group("pickups"):
		if not world.is_ancestor_of(p):
			continue
		var from: Vector3 = p.global_position
		var q := PhysicsRayQueryParameters3D.create(from, from + Vector3.DOWN * 5.0, 1)
		var hit := space.intersect_ray(q)
		assert_false(hit.is_empty(), "%s 아래에 땅 없음" % p.pickup_id)
		if not hit.is_empty():
			assert_almost(from.y - hit["position"].y, 0.25, 0.08, "%s 높이" % p.pickup_id)


func test_input_actions_defined() -> void:
	for a: String in InputSetup.DEFAULT_KEYS:
		assert_true(InputMap.has_action(a), "액션 없음: " + a)


func test_keyboard_w_moves_player() -> void:
	player.use_device_input = true
	var start := player.global_position
	var ev := InputEventKey.new()
	ev.physical_keycode = KEY_W
	ev.pressed = true
	Input.parse_input_event(ev)
	await physics_frames(30)
	assert_true(Input.is_action_pressed("move_forward"), "W = move_forward")
	ev.pressed = false
	Input.parse_input_event(ev)
	await physics_frames(2)
	var moved := player.global_position.distance_to(start)
	assert_gt(moved, 1.0, "W 키로 이동 (%.2fm)" % moved)


func test_inventory_ui_blocks_movement() -> void:
	player.use_device_input = true
	hud.set_inventory_open(true)
	var start := player.global_position
	Input.action_press("move_forward")
	await physics_frames(30)
	assert_lt(player.global_position.distance_to(start), 0.01, "인벤토리 열면 이동 안 함")
	hud.set_inventory_open(false)
	await physics_frames(30)
	Input.action_release("move_forward")
	assert_gt(player.global_position.distance_to(start), 1.0, "닫으면 다시 이동")


func test_hud_prompt_and_inventory_list() -> void:
	EventBus.interaction_focus_changed.emit("[E] 테스트")
	assert_eq(hud.get_prompt_text(), "[E] 테스트")
	player.inventory.add_item("wood", 12)
	hud.set_inventory_open(true)
	var lines: PackedStringArray = hud.get_inventory_lines()
	assert_eq(lines.size(), player.inventory.slot_count)
	assert_true(lines[0].contains("나무") and lines[0].contains("x12"), "첫 줄: " + lines[0])
	player.inventory.add_item("stone", 3)
	lines = hud.get_inventory_lines()
	assert_true(lines[1].contains("돌") and lines[1].contains("x3"), "열린 채로 갱신: " + lines[1])
	hud.set_inventory_open(false)


func test_walk_to_pickup_and_take_it() -> void:
	# 실제 플레이와 같은 경로: 걸어가서 바라보고 E(interact)
	var target: Pickup = world.get_node("Pickups/p_wood_1")
	var to := target.global_position - player.global_position
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = -0.6
	player.move_input = Vector2(0, 1)
	var got := false
	for i in 240:
		await get_tree().physics_frame
		if player.get_focused() == target:
			player.move_input = Vector2.ZERO
			got = player.try_interact()
			break
	assert_true(got, "걸어가서 아이템을 바라보고 주움")
	assert_eq(player.inventory.count_item("wood"), 12)
