extends TestCase


func test_recipes_valid() -> void:
	assert_true(CraftingDB.load_errors.is_empty(), ", ".join(CraftingDB.load_errors))
	assert_gt(CraftingDB.get_recipe_ids().size(), 0)


func test_item_definitions_for_phase2() -> void:
	assert_false(ItemDB.get_use_effects("canned_food").is_empty())
	assert_false(ItemDB.get_weapon("pipe").is_empty())
	assert_eq(int(ItemDB.get_tool("stone_axe")["harvest_multiplier"]), 2)
	assert_true(ZombieDB.validate().is_empty(), ", ".join(ZombieDB.validate()))


func test_craft_consumes_and_produces() -> void:
	var inv := Inventory.new(4, ItemDB)
	inv.add_item("wood", 10)
	inv.add_item("stone", 3)
	assert_true(CraftingDB.craft(inv, "stone_axe"))
	assert_eq(inv.count_item("wood"), 6)
	assert_eq(inv.count_item("stone"), 0)
	assert_eq(inv.count_item("stone_axe"), 1)


func test_craft_missing_inputs_changes_nothing() -> void:
	var inv := Inventory.new(4, ItemDB)
	inv.add_item("wood", 3)
	var before := inv.to_dict()
	assert_false(CraftingDB.craft(inv, "stone_axe"))
	assert_eq(inv.to_dict(), before)


func test_craft_no_space_rolls_back() -> void:
	var inv := Inventory.new(2, ItemDB)
	inv.add_item("wood", 50)
	inv.add_item("pipe", 1)
	inv.add_item("wood", 0)
	# 나무 50(1칸) + 파이프(1칸): 몽둥이 만들면 나무 44가 1칸을 계속 차지 → 넣을 칸 없음
	var before := inv.to_dict()
	assert_false(CraftingDB.craft(inv, "wood_club"))
	assert_eq(inv.to_dict(), before, "실패 시 재료 복구")


func test_craft_frees_slot_then_fits() -> void:
	var inv := Inventory.new(2, ItemDB)
	inv.add_item("cloth", 2)
	inv.add_item("pipe", 1)
	assert_true(CraftingDB.craft(inv, "bandage"), "재료가 빠져 생긴 칸에 결과물")
	assert_eq(inv.count_item("bandage"), 1)


func test_bad_recipe_data_rejected() -> void:
	var db: Node = load("res://game/items/crafting_db.gd").new()
	assert_false(db.load_from_dict({"recipes": [{"id": "x", "inputs": {"ghost": 1}, "outputs": {"wood": 1}}]}))
	assert_eq(db.get_recipe_ids().size(), 0)
	db.free()
