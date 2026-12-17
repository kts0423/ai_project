extends TestCase

const SLOT := "unit_test_slot"
var world: Node3D
var player: Player


func before_each() -> void:
	SaveSystem.delete_save(SLOT)
	world = load("res://game/world/test_world.tscn").instantiate()
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	await physics_frames(40)


func after_each() -> void:
	SaveSystem.delete_save(SLOT)


func _take(pid: String) -> int:
	var pk: Pickup = world.get_node("Pickups/" + pid)
	player.global_position = pk.global_position + Vector3(0, -0.25, 1.2)
	return GameCommands.request_pickup(player, pk)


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
