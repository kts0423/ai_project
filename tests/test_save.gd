extends TestCase

const SLOT := "unit_test_slot"
var world: Node3D
var player: Player


func before_each() -> void:
	SaveSystem.delete_save(SLOT)
	world = load("res://game/world/test_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	await physics_frames(40)


func after_each() -> void:
	SaveSystem.delete_save(SLOT)


func _take(pid: String) -> int:
	var pk: Pickup = world.get_node("Pickups/" + pid)
	player.global_position = pk.global_position + Vector3(0, -0.25, 1.2)
	return GameCommands.gather.request_pickup(player, pk)


func test_round_trip_restores_player_and_world() -> void:
	assert_eq(_take("p_wood_1"), 12)
	player.rotate_look(0.7, -0.3)
	await physics_frames(30)
	var saved_pos := player.global_position
	var saved_yaw := player.rotation.y
	var saved_pitch := player.head.rotation.x
	var saved_inv := player.inventory.to_dict()
	assert_eq(SaveSystem.save_game(SLOT), OK)

	# 저장 뒤 상태를 바꾼다
	assert_eq(_take("p_stone_1"), 20)
	player.inventory.add_item("bandage", 2)
	player.global_position = Vector3(20, 5, 20)
	player.rotate_look(1.0, 0.5)

	assert_eq(SaveSystem.load_game(SLOT), OK)
	assert_true(player.global_position.distance_to(saved_pos) < 0.001, "위치 복원")
	assert_almost(player.rotation.y, saved_yaw, 0.0001, "좌우 시점 복원")
	assert_almost(player.head.rotation.x, saved_pitch, 0.0001, "상하 시점 복원")
	assert_eq(player.inventory.to_dict(), saved_inv, "인벤토리 복원")
	assert_eq(player.inventory.count_item("stone"), 0)
	var stone: Pickup = world.get_node("Pickups/p_stone_1")
	assert_eq(stone.quantity, 20, "저장 뒤 주운 돌이 바닥에 되돌아옴")
	assert_true(stone.visible and stone.collision_layer != 0)
	var wood: Pickup = world.get_node("Pickups/p_wood_1")
	assert_eq(wood.quantity, 0, "저장 전 주운 나무는 계속 없음")
	assert_false(wood.visible)


func test_save_file_format() -> void:
	assert_eq(SaveSystem.save_game(SLOT), OK)
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(SaveSystem.get_save_path(SLOT)))
	assert_eq(typeof(data), TYPE_DICTIONARY)
	assert_eq(data["game"], "zsgame")
	assert_eq(int(data["version"]), SaveSystem.SAVE_VERSION)
	assert_true(data["nodes"].has("player") and data["nodes"].has("world"))


func test_second_save_keeps_backup() -> void:
	assert_eq(SaveSystem.save_game(SLOT), OK)
	assert_eq(SaveSystem.save_game(SLOT), OK)
	var path := SaveSystem.get_save_path(SLOT)
	assert_true(FileAccess.file_exists(path + ".bak"), "이전 세이브 백업")
	assert_false(FileAccess.file_exists(path + ".tmp"), "임시 파일 남지 않음")


func test_missing_file() -> void:
	assert_eq(SaveSystem.load_game("no_such_slot_xyz"), ERR_FILE_NOT_FOUND)


func test_corrupt_file_changes_nothing() -> void:
	player.inventory.add_item("wood", 7)
	DirAccess.make_dir_recursive_absolute(SaveSystem.SAVE_DIR)
	var f := FileAccess.open(SaveSystem.get_save_path(SLOT), FileAccess.WRITE)
	f.store_string("{ 깨진 파일")
	f.close()
	assert_eq(SaveSystem.load_game(SLOT), ERR_FILE_CORRUPT)
	assert_eq(player.inventory.count_item("wood"), 7, "실패하면 상태 그대로")


func test_rejects_newer_or_foreign_save() -> void:
	player.inventory.add_item("wood", 3)
	var pos := player.global_position
	var newer := {"game": "zsgame", "version": 99, "nodes": {"player": {"position": [9, 9, 9]}}}
	assert_eq(SaveSystem.apply_save_data(newer), ERR_FILE_UNRECOGNIZED, "새 버전 세이브 거부")
	assert_eq(SaveSystem.apply_save_data({"game": "other", "version": 1, "nodes": {}}), ERR_FILE_UNRECOGNIZED)
	assert_true(player.global_position.distance_to(pos) < 0.001)
	assert_eq(player.inventory.count_item("wood"), 3)


func test_unknown_item_in_save_is_dropped() -> void:
	var data := SaveSystem.build_save_data()
	data["nodes"]["player"]["inventory"]["slots"][0] = {"id": "removed_item", "count": 4}
	data["nodes"]["player"]["inventory"]["slots"][1] = {"id": "wood", "count": 9}
	assert_eq(SaveSystem.apply_save_data(JSON.parse_string(JSON.stringify(data))), OK)
	assert_true(player.inventory.is_slot_empty(0), "모르는 아이템은 버림")
	assert_eq(player.inventory.count_item("wood"), 9)


func test_phase2_state_round_trip() -> void:
	# 생존 수치, 장착, 자원 노드, 좀비, 전리품
	player.stats.health = 61.0
	player.stats.hunger = 33.0
	player.stats.bleeding = true
	player.inventory.add_item("pipe", 1)
	GameCommands.items.request_equip(player, "pipe")
	var tree: ResourceNode = world.get_node("Resources/tree_1")
	tree.take_yield(5)
	var scrap: ResourceNode = world.get_node("Resources/scrap_1")
	scrap.take_yield(scrap.capacity)
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	var z1 := sp.spawn("brute", Vector3(20, 0.05, 20))
	z1.health = 77.0
	sp.spawn("runner", Vector3(-20, 0.05, 20))
	var dyn := world.get_node("DynamicPickups")
	dyn.spawn("cloth", 2, Vector3(3, 0.25, 3))
	await physics_frames(5)
	var z1_pos := z1.global_position
	assert_eq(SaveSystem.save_game(SLOT), OK)

	player.stats.reset()
	GameCommands.items.request_equip(player, "")
	tree.set_remaining(tree.capacity)
	scrap.set_remaining(scrap.capacity)
	sp.despawn_all()
	sp.spawn("walker", Vector3(0, 0.05, 30))
	for c in dyn.get_children():
		c.set_remaining(0)
	dyn.spawn("stone", 9, Vector3(1, 0.25, 1))

	assert_eq(SaveSystem.load_game(SLOT), OK)
	await physics_frames(2)
	assert_almost(player.stats.health, 61.0, 0.5)
	assert_almost(player.stats.hunger, 33.0, 0.5)
	assert_true(player.stats.bleeding)
	assert_eq(player.equipped_id, "pipe")
	assert_eq(tree.remaining, tree.capacity - 5)
	assert_eq(scrap.remaining, 0)
	assert_gt(scrap.respawn_left, 0.0, "재생성 남은 시간도 복원")
	var active := sp.get_active()
	assert_eq(active.size(), 2, "저장 당시 좀비 2마리")
	var types := []
	for z in active:
		types.append(z.type_id)
		if z.type_id == "brute":
			assert_almost(z.health, 77.0, 0.01)
			assert_lt(z.global_position.distance_to(z1_pos), 0.2)
	types.sort()
	assert_eq(types, ["brute", "runner"])
	var items := []
	for c in dyn.get_children():
		if not c.is_queued_for_deletion():
			items.append("%s:%d" % [c.item_id, c.quantity])
	assert_eq(items, ["cloth:2"], "전리품 복원, 저장 뒤 생긴 것은 제거")
