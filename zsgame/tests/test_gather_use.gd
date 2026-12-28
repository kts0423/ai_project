extends TestCase

var arena: Node3D
var player: Player


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	await physics_frames(30)


func _tree_in_front(kind := "tree") -> ResourceNode:
	var n := ResourceNode.new()
	n.node_id = "res_test"
	n.kind = kind
	n.position = Vector3(0, 0, -1.3)
	arena.add_child(n)
	return n


func test_harvest_tree_by_looking_and_hitting() -> void:
	var n := _tree_in_front()
	await physics_frames(3)
	assert_eq(player.get_focused(), n, "나무를 바라봄")
	assert_true(player.try_attack()["attacked"])
	assert_eq(player.inventory.count_item("wood"), 3)
	assert_eq(n.remaining, n.capacity - 3)
	assert_almost(player.stats.stamina, 100.0 - GatherCommands.HARVEST_STAMINA, 0.01)


func test_harvest_noise_emitted() -> void:
	var n := _tree_in_front()
	await physics_frames(2)
	var heard: Array = []
	var cb := func(pos: Vector3, r: float) -> void: heard.append(r)
	EventBus.noise_emitted.connect(cb)
	GameCommands.gather.request_harvest(player, n)
	EventBus.noise_emitted.disconnect(cb)
	assert_true(heard.has(GatherCommands.HARVEST_NOISE), "채집 소리가 좀비를 부름")


func test_axe_doubles_yield() -> void:
	var n := _tree_in_front()
	player.inventory.add_item("stone_axe", 1)
	assert_eq(GameCommands.items.request_equip(player, "stone_axe"), "equipped")
	await physics_frames(2)
	assert_eq(GameCommands.gather.request_harvest(player, n), 6)


func test_deplete_and_respawn() -> void:
	var n := _tree_in_front("scrap")
	n.respawn_seconds = 1.0
	await physics_frames(2)
	for i in 6:
		player.stats.stamina = 100.0
		GameCommands.gather.request_harvest(player, n)
	assert_eq(n.remaining, 0)
	assert_false(n.visible)
	assert_eq(n.collision_layer, 0)
	assert_eq(GameCommands.gather.request_harvest(player, n), 0, "다 캔 뒤엔 0")
	player.global_position = Vector3(28, 0.1, 0)  # 눈앞에서는 다시 생기지 않는다
	await physics_frames(70)
	assert_eq(n.remaining, n.capacity, "1초 뒤 다시 생김")
	assert_true(n.visible)


func test_harvest_out_of_reach_rejected() -> void:
	var n := _tree_in_front()
	n.position = Vector3(0, 0, -8)
	await physics_frames(2)
	assert_eq(GameCommands.gather.request_harvest(player, n), 0)


func test_harvest_needs_stamina() -> void:
	var n := _tree_in_front()
	await physics_frames(2)
	player.stats.stamina = 1.0
	assert_eq(GameCommands.gather.request_harvest(player, n), 0)
	assert_eq(n.remaining, n.capacity)


func test_eat_and_drink_from_slot() -> void:
	player.stats.hunger = 20.0
	player.stats.thirst = 30.0
	player.inventory.add_item("canned_food", 2)
	player.inventory.add_item("water_bottle", 1)
	assert_eq(GameCommands.items.request_use_slot(player, 0), "used")
	assert_almost(player.stats.hunger, 55.0, 0.01)
	assert_almost(player.stats.thirst, 25.0, 0.01, "통조림은 갈증 -5")
	assert_eq(player.inventory.count_item("canned_food"), 1)
	assert_eq(GameCommands.items.request_use_slot(player, 1), "used")
	assert_almost(player.stats.thirst, 65.0, 0.01)
	assert_true(player.inventory.is_slot_empty(1), "다 쓰면 칸 비움")


func test_use_non_consumable_equips() -> void:
	player.inventory.add_item("wood", 5)
	player.inventory.add_item("pipe", 1)
	assert_eq(GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("wood")), "", "나무는 사용 불가")
	var slot := player.inventory.first_slot_of("pipe")
	assert_eq(GameCommands.items.request_use_slot(player, slot), "equipped")
	assert_eq(player.equipped_id, "pipe")
	assert_eq(GameCommands.items.request_use_slot(player, slot), "unequipped")
	assert_eq(player.equipped_id, "")


func test_unequip_when_item_leaves_inventory() -> void:
	player.inventory.add_item("pipe", 1)
	GameCommands.items.request_equip(player, "pipe")
	player.inventory.remove_item("pipe", 1)
	assert_eq(player.equipped_id, "", "인벤토리에서 빠지면 장착 해제")


func test_craft_command() -> void:
	player.inventory.add_item("cloth", 3)
	assert_true(GameCommands.craft.request_craft(player, "bandage"))
	assert_false(GameCommands.craft.request_craft(player, "bandage"), "천 1개 남아 부족")
	assert_eq(player.inventory.count_item("bandage"), 1)
	assert_eq(player.inventory.count_item("cloth"), 1)


func test_sprint_stops_when_stamina_empty() -> void:
	player.move_input = Vector2(0, 1)
	player.sprint_input = true
	await physics_frames(30)
	assert_true(player.is_sprinting)
	player.stats.stamina = 0.5
	await physics_frames(10)
	assert_false(player.is_sprinting, "스태미나 0이면 달리기 중단")
	await physics_frames(30)
	var hs := Vector2(player.velocity.x, player.velocity.z).length()
	assert_almost(hs, player.walk_speed, 0.15, "걷기 속도로")
	assert_false(player.is_sprinting, "최소치(10) 회복 전 재시작 안 함")


func test_jump_costs_stamina() -> void:
	player.request_jump()
	await physics_frames(2)
	assert_almost(player.stats.stamina, 90.0, 0.5)
	await physics_frames(80)
	player.stats.stamina = 5.0
	var y0 := player.global_position.y
	player.request_jump()
	await physics_frames(10)
	assert_almost(player.global_position.y, y0, 0.02, "스태미나 부족하면 점프 안 됨")


func test_dead_player_cannot_act() -> void:
	player.stats.take_damage(1000.0)
	assert_true(player.stats.dead)
	player.move_input = Vector2(0, 1)
	var p0 := player.global_position
	await physics_frames(30)
	assert_lt(player.global_position.distance_to(p0), 0.05, "죽으면 이동 불가")
	assert_false(player.try_attack()["attacked"])
	player.waking.respawn_after_death()
	assert_false(player.stats.dead)
	assert_almost(player.stats.health, float(player.stats.cfg["respawn"]["health"]), 0.01)
