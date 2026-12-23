extends TestCase


func test_loads_default_items() -> void:
	assert_true(ItemDB.load_errors.is_empty(), "items.json 오류: %s" % ", ".join(ItemDB.load_errors))
	assert_gt(ItemDB.get_all_ids().size(), 0, "아이템이 하나 이상 있어야 함")


func test_every_item_valid() -> void:
	for id in ItemDB.get_all_ids():
		var it := ItemDB.get_item(id)
		assert_true(str(it["name"]).length() > 0, "이름 없음: " + id)
		assert_true(int(it["max_stack"]) >= 1, "max_stack < 1: " + id)


func test_lookup_values() -> void:
	assert_eq(ItemDB.get_max_stack("wood"), 100)
	assert_eq(ItemDB.get_display_name("wood"), "나무")
	assert_eq(ItemDB.get_max_stack("pipe"), 1)


func test_unknown_item() -> void:
	assert_false(ItemDB.has_item("does_not_exist"))
	assert_eq(ItemDB.get_max_stack("does_not_exist"), 0)
	assert_eq(ItemDB.get_item("does_not_exist"), {})


func test_rejects_bad_json() -> void:
	var db: Node = load("res://game/items/item_db.gd").new()
	assert_false(db.load_from_json_text("{ not json"), "깨진 JSON은 실패해야 함")
	assert_false(db.load_from_json_text('{"items":[{"id":"a"},{"id":"a"}]}'), "중복 id는 오류로 보고")
	assert_true(db.has_item("a"), "중복 중 첫 항목은 남음")
	assert_false(db.load_from_json_text('{"items":[{"id":"b","max_stack":0}]}'), "max_stack 0은 오류")
	assert_false(db.has_item("b"))
	db.free()
