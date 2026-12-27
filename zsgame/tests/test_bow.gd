## v0.39 활과 화살: 당기고 놓기, 나는 길, 박히고 줍기, 좀비에 박힌 화살, 화살 고르기, 저장.
extends TestCase

var made: Array[Node] = []
var player: Player
var drops: Node3D


func before_each() -> void:
	_keep(TestHelpers.make_box_body(Vector3(200, 1, 200), Vector3(0, -0.5, 0)))
	drops = _keep(load("res://game/world/dynamic_pickups.gd").new())
	player = load(TestHelpers.PLAYER_SCENE).instantiate()
	player.use_device_input = false
	_keep(player)
	player.global_position = Vector3(0, 0.05, 0)
	player.inventory.add_item("bow", 1)
	player.inventory.add_item("stone_arrow", 10)
	GameCommands.items.request_equip(player, "bow")
	GameCommands.combat.shoot_rng.seed = 5
	await physics_frames(5)


func after_each() -> void:
	for n in made:
		if is_instance_valid(n):
			n.queue_free()
	made.clear()
	Ragdoll.active.clear()


func _keep(n: Node) -> Node:
	add_child(n)
	made.append(n)
	return n


func _zombie(at: Vector3, type := "walker") -> Zombie:
	var z: Zombie = load("res://game/zombies/zombie.tscn").instantiate()
	_keep(z)
	z.activate(type, at, 7)
	z.set_physics_process(false)
	return z


func _arrows() -> Array:
	return get_children().filter(func(n: Node) -> bool: return n is Arrow and not n.is_queued_for_deletion())


## 버튼을 frames 동안 눌렀다가 뗀다. 날아가기 시작한 화살(없으면 null).
func _draw_and_loose(frames := 60) -> Arrow:
	player.attack_cooldown_left = 0.0
	player.attack_held = true
	await physics_frames(frames)
	player.attack_held = false
	await physics_frames(1)
	var all := _arrows()
	if all.is_empty():
		return null
	(all[-1] as Arrow).spec = (all[-1] as Arrow).spec.duplicate()
	(all[-1] as Arrow).spec["break"] = 0.0
	return all[-1]


func _aim_at(p: Vector3) -> void:
	var to := p - player.get_eye_position()
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length())


func test_data_recipes_and_tech() -> void:
	assert_eq(ItemDB.load_errors, PackedStringArray())
	assert_true(ItemDB.is_handy("bow") and GameCommands.items.can_equip("bow"))
	assert_false(ItemDB.is_handy("stone_arrow") or GameCommands.items.can_equip("stone_arrow"))
	for id in ["bow", "stone_arrow", "iron_arrow"]:
		assert_eq(TechDB.unlocked_by("recipes", id), "archery")
		assert_true(CraftingDB.is_hand_recipe(id), id)
		assert_true(ItemDB.get_icon(id) != null, id + " 아이콘")
		assert_false(ModelLibrary.held_parts(id).is_empty(), id + " 모델")
	var inv := Inventory.new(10, ItemDB)
	inv.add_item("wood", 15)
	inv.add_item("cloth", 5)
	inv.add_item("stone", 2)
	assert_true(CraftingDB.craft(inv, "bow") and CraftingDB.craft(inv, "stone_arrow"))
	assert_eq(inv.count_item("stone_arrow"), 4)
	var db: Node = load("res://game/items/item_db.gd").new()
	db.load_from_json_text('{"items": [{"id": "b", "bow": {"draw": 1, "arrows": ["none"]}}]}')
	assert_true("\n".join(db.load_errors).contains("없는 화살 none") and "\n".join(db.load_errors).contains("min_draw"))
	db.free()


func test_hold_draws_and_release_shoots() -> void:
	player.attack_held = true
	await physics_frames(20)
	assert_true(player.arms.drawing)
	assert_gt(player.arms.bow_draw, 0.3)
	assert_lt(player.arms.bow_draw, 0.6)
	assert_eq(player.inventory.count_item("stone_arrow"), 10, "놓기 전에는 그대로")
	await physics_frames(40)
	assert_almost(player.arms.bow_draw, 1.0, 0.001)
	assert_lt(player.camera.fov, player.sight.base_fov * 0.9, "겨누면 조금 당겨 보인다")
	assert_true(player.view_model.bow != null and player.view_model.bow.arrow.visible)
	player.sprint_input = true
	player.move_input = Vector2(0, 1)
	await physics_frames(2)
	assert_false(player.is_sprinting, "당긴 채로는 못 달림")
	player.move_input = Vector2.ZERO
	var noises: Array = []
	var on_noise := func(_p: Vector3, r: float) -> void: noises.append(r)
	EventBus.noise_emitted.connect(on_noise)
	player.attack_held = false
	await physics_frames(2)
	EventBus.noise_emitted.disconnect(on_noise)
	assert_eq(_arrows().size(), 1)
	assert_false(player.arms.drawing)
	assert_eq(player.inventory.count_item("stone_arrow"), 9)
	assert_lt(noises.max(), 10.0, "총보다 훨씬 조용함")
	assert_eq(player.arms.equipped_durability()[0], ItemDB.get_max_durability("bow") - 1)
	player.attack_held = true
	await physics_frames(5)
	assert_false(player.arms.drawing, "다음 화살을 거는 동안은 못 당김")
	await physics_frames(40)
	assert_true(player.arms.drawing)


func test_short_draw_cancel_and_no_arrows() -> void:
	assert_true(await _draw_and_loose(8) == null, "너무 덜 당기면 내린다")
	assert_eq(player.inventory.count_item("stone_arrow"), 10)
	player.attack_held = true
	await physics_frames(40)
	player.arms.cancel_draw()
	await physics_frames(5)
	assert_false(player.arms.drawing, "누른 채로는 다시 당기지 않음")
	player.attack_held = false
	await physics_frames(2)
	assert_eq(_arrows().size(), 0)
	player.attack_held = true
	await physics_frames(5)
	assert_true(player.arms.drawing, "뗐다 누르면 다시")
	GameCommands.items.request_equip(player, "bow")  # 손에서 내려놓기
	await physics_frames(2)
	assert_false(player.arms.drawing)
	assert_eq(_arrows().size(), 0)
	player.attack_held = false
	GameCommands.items.request_equip(player, "bow")
	player.inventory.remove_item("stone_arrow", 10)
	await physics_frames(2)
	assert_true(await _draw_and_loose() == null)
	assert_eq(player.arms.current_arrow(), "")


func test_holding_costs_stamina_then_lowers() -> void:
	player.attack_held = true
	await physics_frames(60)
	player.stats.stamina = 0.05
	await physics_frames(3)
	assert_false(player.arms.drawing, "힘이 다하면 쏘지 않고 내린다")
	assert_eq(player.inventory.count_item("stone_arrow"), 10)


func test_arrow_drops_with_distance_and_power() -> void:
	player.head.rotation.x = 0.0
	var eye := player.get_eye_position()
	_keep(TestHelpers.make_box_body(Vector3(20, 20, 1), Vector3(0, 5, -18.5)))
	await physics_frames(2)
	await _draw_and_loose()
	await physics_frames(60)
	assert_eq(drops.get_child_count(), 1)
	var full: Vector3 = (drops.get_child(0) as Pickup).global_position
	# 17.7m를 46m/s로 난 동안 떨어지는 거리: 0.5·9.8·(17.65/46)² ≈ 0.72m
	assert_almost(eye.y - full.y, 0.72, 0.08)
	assert_almost(full.x, eye.x, 0.1, "다 당기면 곧게 난다")
	var weak := await _draw_and_loose(30)
	assert_lt(weak.velocity.length(), 38.0, "덜 당기면 느림")
	assert_gt(weak.velocity.length(), 25.0)
	assert_lt(weak.power, 0.8, "피해도 적음")


func test_sticks_in_wall_and_is_picked_up() -> void:
	var wall: StaticBody3D = _keep(TestHelpers.make_box_body(Vector3(6, 6, 1), Vector3(0, 3, -4.5)))
	_aim_at(Vector3(0.4, 1.4, -4.0))
	await _draw_and_loose()
	await physics_frames(20)
	var p := drops.get_child(0) as Pickup
	assert_true(p != null and p.stuck and p.item_id == "stone_arrow")
	assert_almost(p.global_position.z, -4.0 - Arrow.STICK_DEPTH, 0.03, "촉이 파고듦")
	assert_gt((-p.global_basis.z).dot(Vector3(0, 0, -1)), 0.95, "날아온 방향 그대로")
	# 저장하고 불러와도 박힌 자리와 방향
	var data: Dictionary = JSON.parse_string(JSON.stringify(drops.save_state()))
	var was := p.global_transform
	drops.load_state(data)
	await physics_frames(3)
	p = drops.get_child(0)
	assert_true(p.stuck)
	assert_true(p.global_position.distance_to(was.origin) < 0.01 and p.global_basis.z.angle_to(was.basis.z) < 0.01)
	await physics_frames(70)
	assert_true(p.stuck, "벽이 있으면 그대로")
	# 가까이 가면 겨눠서 주울 수 있다
	player.global_position = Vector3(0.4, 0.05, -2.2)
	_aim_at(p.global_position + p.global_basis.z * 0.4)
	await physics_frames(3)
	assert_eq(player.get_focused(), p)
	player.try_interact()
	assert_eq(player.inventory.count_item("stone_arrow"), 10)
	# 벽이 없어지면 떨어진다
	player.global_position = Vector3(0, 0.05, 0)
	_aim_at(Vector3(0, 1.8, -4.0))
	await _draw_and_loose()
	await physics_frames(20)
	p = drops.get_child(drops.get_child_count() - 1)
	assert_true(p.stuck)
	wall.collision_layer = 0
	await physics_frames(200)
	assert_false(p.stuck)
	assert_lt(p.global_position.y, 0.3, "땅으로 떨어짐")


func test_what_arrows_stick_to() -> void:
	var tree := ResourceNode.new()
	tree.kind = "tree"
	var rock := ResourceNode.new()
	rock.kind = "rock"
	assert_true(Arrow.can_stick_to(tree))
	assert_false(Arrow.can_stick_to(rock))
	var car := LootContainer.new()
	assert_false(Arrow.can_stick_to(car))
	var ground := StaticBody3D.new()
	assert_true(Arrow.can_stick_to(ground))
	for n: Node in [tree, rock, car, ground]:
		n.free()


func test_broken_arrow_is_gone() -> void:
	_keep(TestHelpers.make_box_body(Vector3(6, 6, 1), Vector3(0, 3, -4.5)))
	await physics_frames(2)
	await _draw_and_loose()
	var a: Arrow = _arrows()[0]
	a.spec["break"] = 1.0
	await physics_frames(20)
	assert_eq(drops.get_child_count(), 0)
	assert_eq(_arrows().size(), 0)


func test_zombie_hit_lodges_and_drops_on_death() -> void:
	var z := _zombie(Vector3(0, 0.02, -8))
	await physics_frames(3)
	_aim_at(Vector3(0, 1.0, -8))
	await _draw_and_loose()
	await physics_frames(20)
	var body := float(ItemDB.get_arrow("stone_arrow")["damage"])
	assert_almost(z.health, z.max_health - body, 0.5, "몸")
	assert_eq(z.lodged, {"stone_arrow": 1})
	assert_eq(z._arrow_nodes.size(), 1)
	assert_true(z.save_state().get("arrows") == {"stone_arrow": 1})
	z.health = z.max_health
	_aim_at(Vector3(0, z.head_bottom_y() + 0.26, -8))  # 8m에서 약 14cm 떨어진다
	await _draw_and_loose()
	await physics_frames(20)
	assert_true(z.is_dead(), "머리는 돌촉 화살 한 발(%.0f 남음)" % z.health)
	await physics_frames(5)
	assert_eq(z.lodged, {})
	var got := 0
	for p: Pickup in drops.get_children():
		got += p.quantity if p.item_id == "stone_arrow" else 0
	assert_eq(got, 2, "박힌 두 발을 되찾음")
	z.activate("walker", Vector3(5, 0, 5), 3)
	assert_eq(z._arrow_nodes.size(), 0)
	z.load_state({"arrows": {"stone_arrow": 2, "wood": 5}})
	assert_eq(z.lodged, {"stone_arrow": 2}, "저장된 수만, 화살이 아닌 것은 무시")


func test_iron_arrow_pierces_armor() -> void:
	var dealt := {}
	player.inventory.add_item("iron_arrow", 5)
	for id: String in ["stone_arrow", "iron_arrow"]:
		var type := ""
		for t: String in ZombieDB.types():
			if ZombieDB.get_type(t).get("special", {}).has("armor"):
				type = t
		var z := _zombie(Vector3(0, 0.02, -8), type)
		z.rotation.y = PI  # 앞(-Z)이 플레이어 쪽
		await physics_frames(3)
		player.arms.set_arrow(id)
		_aim_at(Vector3(0, 1.0, -8))
		await _draw_and_loose()
		await physics_frames(20)
		dealt[id] = z.max_health - z.health
		z.queue_free()
		await physics_frames(2)
	assert_gt(float(dealt["iron_arrow"]), float(dealt["stone_arrow"]) + 25.0, "철촉은 방어판을 일부 뚫음 %s" % dealt)


func test_switch_arrow_and_save() -> void:
	assert_eq(GameCommands.combat.request_switch_arrow(player), "stone_arrow", "한 종류뿐이면 그대로")
	player.inventory.add_item("iron_arrow", 1)
	assert_eq(player.arms.current_arrow(), "stone_arrow")
	assert_eq(GameCommands.combat.request_switch_arrow(player), "iron_arrow")
	assert_eq(player.arms.current_arrow(), "iron_arrow")
	var data: Dictionary = JSON.parse_string(JSON.stringify(player.save_state()))
	await _draw_and_loose()
	assert_eq(player.inventory.count_item("iron_arrow"), 0)
	assert_eq(player.arms.current_arrow(), "stone_arrow", "떨어지면 남은 것으로")
	player.load_state(data)
	assert_eq(player.arms.current_arrow(), "iron_arrow")
	assert_eq(player.equipped_id, "bow")


func test_bow_shape_and_view() -> void:
	assert_gt(BowView.nock(1.0).z, BowView.nock(0.0).z + 0.25, "시위가 뒤로")
	assert_lt(BowView.limb_point(1.0, 1.0).y, BowView.limb_point(1.0, 0.0).y, "활대 끝이 모임")
	# 시위 길이는 그대로
	for k in [0.0, 0.5, 1.0]:
		assert_almost((BowView.nock(k) - BowView.limb_point(1.0, k)).length(), BowView.limb_point(1.0, 0.0).y, 0.001)
	var vm := player.view_model
	await physics_frames(20)
	await get_tree().process_frame
	assert_true(vm.bow != null and vm.arms["left"].visible and vm.arms["right"].visible)
	player.inventory.remove_item("stone_arrow", 10)
	await get_tree().process_frame
	await get_tree().process_frame
	assert_false(vm.arms["right"].visible, "화살이 없으면 왼손만")
	assert_false(vm.bow.arrow.visible)
	GameCommands.items.request_equip(player, "bow")
	assert_true(vm.bow == null)


func test_hud_label() -> void:
	var hud: Node = _keep(load("res://game/ui/hud.gd").new())
	await physics_frames(2)
	hud.refresh_equip_label()
	assert_true(hud._equip_label.text.contains("돌촉 화살 x10"), hud._equip_label.text)
	player.inventory.add_item("iron_arrow", 2)
	hud.refresh_equip_label()
	assert_true(hud._equip_label.text.contains("바꾸기"), hud._equip_label.text)
