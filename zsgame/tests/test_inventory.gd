extends TestCase


func _inv(slots := 4) -> Inventory:
	return Inventory.new(slots, ItemDB)


func test_add_stacks_into_same_slot() -> void:
	var inv := _inv()
	assert_eq(inv.add_item("wood", 10), 0)
	assert_eq(inv.add_item("wood", 15), 0)
	assert_eq(inv.get_slot(0), {"id": "wood", "count": 25})
	assert_true(inv.is_slot_empty(1))


func test_overflow_goes_to_new_slot() -> void:
	var inv := _inv()
	assert_eq(inv.add_item("wood", 120), 0)
	assert_eq(inv.get_slot(0)["count"], 100)
	assert_eq(inv.get_slot(1)["count"], 20)
	assert_eq(inv.count_item("wood"), 120)


func test_full_inventory_returns_leftover() -> void:
	var inv := _inv(2)
	assert_eq(inv.add_item("pipe", 1), 0)
	assert_eq(inv.add_item("wood", 110), 10, "칸 2개: 파이프 1칸 + 나무 100 → 10 남음")
	assert_eq(inv.count_item("wood"), 100)
	assert_eq(inv.add_item("stone", 5), 5, "가득 차면 전부 남음")


func test_unknown_item_rejected() -> void:
	var inv := _inv()
	assert_eq(inv.add_item("nope", 3), 3)
	assert_true(inv.is_empty())


func test_zero_or_negative_quantity() -> void:
	var inv := _inv()
	assert_eq(inv.add_item("wood", 0), 0)
	assert_eq(inv.add_item("wood", -5), 0)
	assert_true(inv.is_empty())


func test_remove_all_or_nothing() -> void:
	var inv := _inv()
	inv.add_item("stone", 60)
	assert_false(inv.remove_item("stone", 61), "모자라면 실패")
	assert_eq(inv.count_item("stone"), 60, "실패 시 변화 없음")
	assert_true(inv.remove_item("stone", 55))
	assert_eq(inv.count_item("stone"), 5)
	assert_true(inv.remove_item("stone", 5))
	assert_true(inv.is_empty(), "0개 된 슬롯은 비워짐")


func test_changed_signal() -> void:
	var inv := _inv()
	var hits := [0]
	inv.changed.connect(func() -> void: hits[0] += 1)
	inv.add_item("wood", 1)
	inv.add_item("nope", 1)
	inv.remove_item("wood", 1)
	assert_eq(hits[0], 2, "실제 변경 때만 신호")


func test_move_slot_swap_and_merge() -> void:
	var inv := _inv()
	inv.add_item("wood", 95)
	inv.add_item("stone", 3)
	assert_true(inv.move_slot(0, 1))
	assert_eq(inv.get_slot(0)["id"], "stone")
	assert_eq(inv.get_slot(1)["id"], "wood")
	inv.slots[2] = {"id": "wood", "count": 10}
	assert_true(inv.move_slot(2, 1), "같은 아이템은 합침")
	assert_eq(inv.get_slot(1)["count"], 100)
	assert_eq(inv.get_slot(2)["count"], 5, "넘친 양은 원래 칸에 남음")
	assert_false(inv.move_slot(3, 0), "빈칸 이동은 실패")


func test_dict_round_trip() -> void:
	var inv := _inv(6)
	inv.add_item("wood", 75)
	inv.add_item("bandage", 3)
	inv.add_item("pipe", 1)
	var json := JSON.stringify(inv.to_dict())
	var restored := _inv(6)
	assert_eq(restored.from_dict(JSON.parse_string(json)), 0, "손실 없어야 함")
	assert_eq(restored.to_dict(), inv.to_dict())
	assert_eq(typeof(restored.get_slot(0)["count"]), TYPE_INT, "JSON 실수가 정수로 복원")


func test_from_dict_sanitizes() -> void:
	var inv := _inv(2)
	var data := {"slots": [{"id": "pipe", "count": 5}, {"id": "ghost", "count": 1}, {"id": "wood", "count": 1}]}
	assert_eq(inv.from_dict(data), 3, "한도 초과 1 + 모르는 아이템 1 + 칸 초과 1")
	assert_eq(inv.get_slot(0)["count"], 1)
	assert_true(inv.is_slot_empty(1))
