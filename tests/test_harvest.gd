## 채광·벌목(v0.34): 도구 힘, 약점, 휘둘러 캐기, 나무 쓰러짐, 다시 자람, 광맥 배치, 화로, 빠른 칸.
extends TestCase

var arena: Node3D
var player: Player


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	await physics_frames(30)


func _node(kind: String, pos := Vector3(0, 0, -1.4)) -> ResourceNode:
	var n := ResourceNode.new()
	n.node_id = "res_%s" % kind
	n.kind = kind
	n.position = pos
	arena.add_child(n)
	return n


func _hold(id: String) -> void:
	player.inventory.add_item(id, 1)
	player.set_equipped(id)


func _look_at(p: Vector3) -> void:
	var d := p - player.get_eye_position()
	player.rotation.y = atan2(-d.x, -d.z)
	player.head.rotation.x = atan2(d.y, Vector2(d.x, d.z).length())
	player.camera.force_update_transform()


func _swing() -> Dictionary:
	player.attack_cooldown_left = 0.0
	player.stats.stamina = 100.0
	return GameCommands.combat.request_melee(player)


func test_data_is_valid() -> void:
	assert_eq(HarvestDB.validate(), PackedStringArray())
	for k in HarvestDB.kinds():
		assert_gt(ResourceNode.visual_variants(k).size(), 0, k)


func test_tool_power() -> void:
	assert_eq(HarvestDB.amount("tree", ""), 3)
	assert_eq(HarvestDB.amount("tree", "stone_axe"), 6)
	assert_gt(HarvestDB.amount("tree", "iron_axe"), HarvestDB.amount("tree", "fire_axe"))
	assert_gt(HarvestDB.amount("rock", "stone_pickaxe"), HarvestDB.amount("rock", "stone_axe"))
	assert_gt(HarvestDB.amount("iron", "iron_pickaxe"), HarvestDB.amount("iron", "stone_pickaxe"))
	for id in ["", "stone_axe", "iron_axe", "pistol", "wood"]:
		assert_eq(HarvestDB.amount("iron", id), 0, "철은 곡괭이만: '%s'" % id)
	assert_eq(HarvestDB.amount("tree", "pistol"), 3, "도구가 아니면 맨손 힘")


func test_swing_harvests_and_wears_tool() -> void:
	var n := _node("tree")
	_hold("stone_axe")
	_look_at(Vector3(0, 1.4, -1.4))
	await physics_frames(2)
	var stamina := player.stats.stamina
	var slot := player.inventory.first_slot_of("stone_axe")
	var dur := player.inventory.get_durability(slot)
	var r := GameCommands.combat.request_melee(player)
	assert_true(r["attacked"])
	assert_eq(r["harvested"], 6)
	assert_eq(player.inventory.count_item("wood"), 6)
	assert_eq(n.remaining, n.capacity - 6)
	assert_almost(player.stats.stamina, stamina - GatherCommands.HARVEST_STAMINA, 0.01, "휘두르기 값이 아니라 채집 값")
	assert_eq(player.inventory.get_durability(slot), dur - 1)
	assert_eq(GameCommands.combat.request_melee(player)["harvested"], 0, "쿨다운")


func test_e_key_does_not_harvest_what_must_be_struck() -> void:
	for kind: String in HarvestDB.kinds():
		var n := _node(kind)
		_hold("stone_pickaxe")
		_look_at(Vector3(0, 0.4, -1.4))
		await physics_frames(3)
		assert_eq(player.get_focused(), n, kind)
		var struck := HarvestDB.is_strike(kind)
		assert_eq(n.get_interaction_prompt().begins_with("[좌클릭]"), struck, n.get_interaction_prompt())
		assert_eq(n.get_interaction_prompt().begins_with("[E]"), not struck, n.get_interaction_prompt())
		player.try_interact()
		await physics_frames(40)  # 휘두르기가 닿을 만큼
		assert_eq(n.remaining == n.capacity, struck, "%s: E를 누른 뒤 남은 양 %d/%d" % [kind, n.remaining, n.capacity])
		n.free()
		await physics_frames(2)


func test_bare_hands_get_the_first_wood_and_stone() -> void:
	for pair: Array in [["tree", "wood", 5, 1.2], ["rock", "stone", 3, 0.5]]:
		var n := _node(pair[0])
		player.set_equipped("")
		_look_at(Vector3(0, pair[3], -1.4))
		await physics_frames(3)
		assert_true(n.get_interaction_prompt().begins_with("[좌클릭]"), n.get_interaction_prompt())
		var presses := 0
		while player.inventory.count_item(pair[1]) < pair[2] and presses < 12:
			presses += 1
			player.press_attack()
			await physics_frames(40)
		assert_true(player.inventory.count_item(pair[1]) >= pair[2], "맨손 %d번에 %s %d" % [presses, pair[1], player.inventory.count_item(pair[1])])
		n.free()
		await physics_frames(2)


func test_prompt_tells_why_a_swing_will_not_land() -> void:
	var n := _node("tree")
	_look_at(Vector3(0, 1.4, -1.4))
	await physics_frames(3)
	assert_true(n.get_interaction_prompt().begins_with("[좌클릭]"), n.get_interaction_prompt())
	n.position.z = -2.5  # 바라볼 수는 있지만 주먹은 닿지 않는다
	await physics_frames(3)
	assert_eq(player.get_focused(), n)
	assert_true(n.get_interaction_prompt().contains("가까이"), n.get_interaction_prompt())
	assert_eq(_swing()["harvested"], 0, "안내대로 안 닿음")
	n.position.z = -1.4
	_hold("pistol")
	await physics_frames(3)
	assert_true(n.get_interaction_prompt().contains("때려야"), n.get_interaction_prompt())


func test_prompt_mark_splits_keys_and_details() -> void:
	var rows := InteractPrompt.split_rows("[좌클릭] 나무 베기 (남은 양 45)")
	assert_eq(rows, [[{"key": true, "text": "좌클릭"}, {"key": false, "text": "나무 베기"}], [{"key": false, "text": "남은 양 45"}]])
	rows = InteractPrompt.split_rows("철 광맥 (남은 양 24) · 곡괭이가 필요함")
	assert_eq(rows[1], [{"key": false, "text": "곡괭이가 필요함 · 남은 양 24"}])
	rows = InteractPrompt.split_rows("[E] 전등 끄기 · [R] 설정")
	assert_eq(rows[1], [{"key": true, "text": "R"}, {"key": false, "text": "설정"}])
	assert_eq(InteractPrompt.split_rows(""), [])
	var mark := InteractPrompt.new()
	mark.text = "[E] 문 열기"
	assert_true(mark.is_ready())
	mark.text = "철 광맥 (남은 양 24) · 곡괭이가 필요함"
	assert_false(mark.is_ready(), "못 하는 일은 흐리게")
	mark.free()


func test_prompt_follows_amount_and_tool() -> void:
	var n := _node("iron")
	_look_at(Vector3(0, 0.4, -1.4))
	var said: Array = [""]
	var cb := func(t: String) -> void: said[0] = t
	EventBus.interaction_focus_changed.connect(cb)
	await physics_frames(3)
	assert_true(str(said[0]).contains("곡괭이"), said[0])
	_hold("stone_pickaxe")
	await physics_frames(2)
	assert_true(str(said[0]).contains("24"), said[0])
	_swing()
	await physics_frames(2)
	EventBus.interaction_focus_changed.disconnect(cb)
	assert_true(str(said[0]).contains(str(n.remaining)) and n.remaining == 20, said[0])


func test_ore_needs_pickaxe() -> void:
	var n := _node("iron")
	_look_at(Vector3(0, 0.4, -1.4))
	await physics_frames(3)
	assert_true(n.get_interaction_prompt().contains("곡괭이"), n.get_interaction_prompt())
	var before := player.stats.stamina
	assert_eq(GameCommands.gather.request_harvest(player, n), 0)
	assert_eq(player.stats.stamina, before, "못 캐면 스태미나를 안 씀")
	_hold("stone_pickaxe")
	assert_false(n.get_interaction_prompt().contains("곡괭이"))
	assert_eq(GameCommands.gather.request_harvest(player, n), 4)
	assert_eq(player.inventory.count_item("iron_ore"), 4)


func test_weak_spot_combo_gives_more() -> void:
	ResourceNode.weak_rng.seed = 5
	var n := _node("tree")
	_hold("stone_axe")
	_look_at(Vector3(0, 1.4, -1.4))
	await physics_frames(2)
	assert_false(n.weak_active, "치기 전에는 표시 없음")
	_swing()
	assert_true(n.weak_active, "치면 표시가 생김")
	var gains: Array = []
	var weak_hits: Array = []
	var cb := func(_id: String, q: int, w: bool) -> void:
		gains.append(q)
		weak_hits.append(w)
	EventBus.harvested.connect(cb)
	var spots: Array = [n.weak_pos]
	for i in 3:
		_look_at(n.to_global(n.weak_pos))
		await physics_frames(1)
		_swing()
		spots.append(n.weak_pos)
	assert_eq(weak_hits, [true, true, true])
	assert_eq(gains, [8, 9, 11], "연속으로 맞힐수록 더(25%씩)")
	assert_true((spots[0] as Vector3).distance_to(spots[1]) > 0.05, "맞히면 자리가 바뀜")
	# 빗맞히면 덤이 없고 표시는 그대로
	var keep := n.weak_pos
	_look_at(Vector3(0, 2.6, -1.4))
	await physics_frames(1)
	_swing()
	EventBus.harvested.disconnect(cb)
	assert_eq(gains[-1], 6)
	assert_eq(n.weak_pos, keep)
	assert_eq(n.weak_combo, 2)


func test_weak_spot_sits_on_visible_surface() -> void:
	for kind: String in ["tree", "rock", "iron", "sulfur"]:
		for v in 6:
			var n := ResourceNode.new()
			n.node_id = "v%d" % v
			n.kind = kind
			n.position = Vector3(20 + v * 6, 0, 20)
			arena.add_child(n)
			n.refresh_weak(n.position + Vector3(0, 1.6, 2.0), false)
			var r := Vector2(n.weak_pos.x, n.weak_pos.z).length()
			assert_true(r > 0.02 and r < 1.7, "%s %d: 중심에서 %.2f m" % [kind, v, r])
			assert_true(n.weak_normal.is_normalized(), "법선")
			assert_gt(n.weak_normal.dot(Vector3(0, 0.5, 1).normalized()), -0.3, "%s 표시가 플레이어 쪽" % kind)
			n.free()


func test_weak_spot_forgets() -> void:
	var n := _node("tree")
	n.refresh_weak(player.get_eye_position(), false)
	n._weak_left = 0.05
	await physics_frames(6)
	assert_false(n.weak_active)
	assert_false(n.is_physics_processing(), "할 일이 없으면 쉰다")


func test_finish_bonus_and_stage_scale() -> void:
	var n := _node("iron")
	_hold("iron_pickaxe")
	_look_at(Vector3(0, 0.4, -1.4))
	await physics_frames(2)
	assert_eq(n.stage_scale(), 1.0)
	var last := 1.0
	var radius := (n._shape_col.shape as SphereShape3D).radius
	while n.remaining > 0:
		_swing_at_node(n)
		if n.remaining > 0:
			assert_true(n.stage_scale() <= last, "캘수록 작아짐")
			last = n.stage_scale()
	assert_true(last < 0.8, "마지막 단계 크기 %.2f" % last)
	assert_true((n._shape_col.shape as SphereShape3D).radius <= radius)
	assert_eq(player.inventory.count_item("iron_ore"), n.capacity + 2, "덤 포함")
	assert_eq(player.inventory.count_item("stone"), 4)


func _swing_at_node(n: ResourceNode) -> void:
	player.stats.stamina = 100.0
	GameCommands.gather.request_harvest(player, n)


func test_full_inventory_blocks_without_loss() -> void:
	var n := _node("tree")
	player.inventory.reserved = 0
	for i in player.inventory.slot_count:
		player.inventory.slots[i] = {"id": "stone", "count": 100}
	await physics_frames(2)
	assert_eq(GameCommands.gather.request_harvest(player, n), 0)
	assert_eq(n.remaining, n.capacity, "가득 차면 자원이 줄지 않음")


func test_respawn_waits_for_player_and_buildings() -> void:
	var n := _node("tree")
	await physics_frames(2)
	n.take_yield(n.capacity)
	assert_eq(n.remaining, 0)
	n.skip_time(n.respawn_seconds + 1.0)
	assert_eq(n.remaining, 0, "플레이어가 가까우면 기다림")
	assert_gt(n.respawn_left, 0.0)
	player.global_position = Vector3(40, 1, 0)
	n.skip_time(20.0)
	assert_eq(n.remaining, n.capacity, "멀어지면 다시 자람")


func test_falling_tree_crushes_zombie() -> void:
	var n := _node("tree", Vector3(0, 0, -1.4))
	var cut := ResourceNode.cut_meshes("tree", 0)
	assert_gt((cut["top"] as ArrayMesh).get_surface_count(), 1, "윗부분 + 자른 면")
	assert_gt((cut["bottom"] as ArrayMesh).get_surface_count(), 1, "그루터기 + 자른 면")
	var bottom: AABB = cut["bottom"].get_aabb()
	assert_almost(bottom.end.y, ResourceNode.STUMP_HEIGHT, 0.01)
	assert_gt((cut["top"] as ArrayMesh).get_aabb().position.y, -ResourceNode.STUMP_HEIGHT - 0.01, "자른 높이가 0, 처진 잎도 땅 위")
	var dirs: Array = []
	n.felled.connect(func(_r: ResourceNode, d: Vector3) -> void: dirs.append(d))
	player.stats.stamina = 100.0
	n.set_remaining(1)
	await physics_frames(2)
	GameCommands.gather.request_harvest(player, n)
	assert_eq(dirs.size(), 1, "다 베면 쓰러짐 신호")
	assert_gt((dirs[0] as Vector3).dot(Vector3(0, 0, -1)), 0.95, "플레이어 반대쪽")
	var t := FallingTree.spawn(arena, cut["top"], Vector3(0, ResourceNode.STUMP_HEIGHT, -1.4), Basis(), dirs[0])
	var spawner := ZombieSpawner.new()
	spawner.enabled = false
	arena.add_child(spawner)
	var z := spawner.spawn("walker", Vector3(0, 0.1, -5.0), 31)
	z.process_mode = Node.PROCESS_MODE_DISABLED
	var hp := z.health
	var noise: Array = []
	var cb := func(_p: Vector3, r: float) -> void: noise.append(r)
	EventBus.noise_emitted.connect(cb)
	var frames := 0
	while not t.has_landed and frames < 600:
		await physics_frames(1)
		frames += 1
	await physics_frames(2)
	EventBus.noise_emitted.disconnect(cb)
	assert_true(t.has_landed, "땅에 닿음(%d프레임)" % frames)
	assert_true(frames > 60 and frames < 420, "쓰러지는 시간 %.1f초" % (frames / 60.0))
	assert_gt(t.global_transform.basis.y.dot(Vector3(0, 0, -1)), 0.8, "누운 방향")
	assert_true(noise.has(FallingTree.NOISE), "큰 소리")
	assert_true(z.health < hp or z.state == Zombie.State.DEAD, "깔린 좀비가 다침")
	await physics_frames(int((FallingTree.LIE_SEC + FallingTree.SINK_SEC + 0.5) * 60))
	assert_false(is_instance_valid(t), "가라앉아 사라짐")


func test_regrow_while_unloaded_and_asleep() -> void:
	var cm := ChunkManager.new()
	cm.set_physics_process(false)
	cm.states = {"3,3": {"c3_3_tree1": {"remaining": 0, "respawn_left": 100.0}, "c3_3_rock9": {"remaining": 5, "respawn_left": 0.0}}}
	cm._left_at = {"3,3": 0.0}
	cm.clock = 40.0
	assert_eq(cm._catch_up("3,3").size(), 0)
	assert_almost(cm.states["3,3"]["c3_3_tree1"]["respawn_left"], 60.0, 0.01)
	cm.skip_time(70.0)
	assert_eq(cm._catch_up("3,3"), PackedStringArray(["c3_3_tree1"]))
	assert_false(cm.states["3,3"].has("c3_3_tree1"), "다 자라면 상태에서 빠짐")
	assert_true(cm.states["3,3"].has("c3_3_rock9"), "덜 캔 바위는 그대로")
	cm.free()


func test_ore_placement_keeps_old_ids() -> void:
	var gen := TerrainGen.new(DataFiles.load_dict("res://data/world.json")["terrain"])
	var counts := {"iron": 0, "sulfur": 0, "rock": 0}
	var by_biome := {}
	for cx in range(-8, 8):
		for cz in range(-8, 8):
			var objs := ChunkBuilder.place_objects(gen, cx, cz, gen.chunk_ctx(cx, cz))
			var seen_ore := false
			for o: Dictionary in objs:
				var ore: bool = o["kind"] in ["iron", "sulfur"]
				assert_false(seen_ore and o["kind"] in ["tree", "rock", "bush", "scrap"], "광맥은 언제나 뒤에 더해짐(예전 나무·바위 id 유지)")
				seen_ore = seen_ore or ore
				if counts.has(o["kind"]):
					counts[o["kind"]] += 1
				if ore:
					var g := gen.chunk_origin(cx, cz) + (o["pos"] as Vector3)
					var b := gen.biome(g.x, g.z)
					by_biome[b] = int(by_biome.get(b, 0)) + 1
	print("    [정보] 청크 256개: %s, 광맥 바이옴 %s" % [counts, by_biome])
	assert_gt(counts["iron"], 60)
	assert_gt(counts["sulfur"], 30)
	assert_gt(counts["iron"], counts["sulfur"])


func test_furnace_smelts_without_power() -> void:
	var sim := FactorySim.new()
	var m := sim.add_machine(1, "furnace", Vector3.ZERO)
	assert_true(sim.set_recipe(m, "smelt_iron"))
	sim.insert(m, "iron_ore", 4)
	sim.tick(10.0, 0.0, 0.0)
	assert_eq(int(m.outputs.get("metal_plate", 0)), 0, "불이 없으면 안 녹음")
	sim.insert(m, "wood", 3)
	for i in 300:
		sim.tick(0.1, 0.0, 0.0)
	assert_eq(int(m.outputs.get("metal_plate", 0)), 2, "8초 / 0.6배속 = 13.3초에 하나")
	assert_true(MachineDB.recipes_for("furnace").has("smelt_sulfur"))


func test_hotbar_keeps_resources_out() -> void:
	var inv := player.inventory
	inv.add_item("wood", 5)
	inv.add_item("stone_axe", 1)
	inv.add_item("bandage", 2)
	assert_eq(inv.get_slot(6)["id"], "wood", "재료는 배낭 쪽")
	assert_eq(inv.get_slot(0)["id"], "stone_axe")
	assert_eq(inv.get_slot(1)["id"], "bandage")
	inv.add_item("iron_ore", 100 * 17 + 5)
	assert_eq(inv.get_slot(2)["id"], "iron_ore", "배낭이 차면 빠른 칸에도 들어감")


func test_hotbar_keys_and_wheel() -> void:
	var inv := player.inventory
	inv.add_item("stone_axe", 1)
	inv.add_item("canned_food", 1)
	inv.add_item("stone_pickaxe", 1)
	player.use_device_input = true
	player.stats.hunger = 20.0
	_press("hotbar_3")
	assert_eq(player.equipped_id, "stone_pickaxe")
	_press("build_next")
	assert_eq(player.equipped_id, "stone_axe", "통조림은 건너뛰고 한 바퀴")
	_press("build_prev")
	assert_eq(player.equipped_id, "stone_pickaxe")
	_press("hotbar_2")
	assert_gt(player.stats.hunger, 30.0, "먹을 것은 바로 먹음")
	player.use_device_input = false
	assert_true(GameCommands.items.request_move_slot(player, 2, 5))
	assert_eq(inv.get_slot(5)["id"], "stone_pickaxe")


func _press(action: String) -> void:
	var ev := InputEventAction.new()
	ev.action = action
	ev.pressed = true
	player._unhandled_input(ev)


func test_hotbar_and_gain_feed_display() -> void:
	var hb := Hotbar.new()
	add_child(hb)
	player.inventory.add_item("stone_axe", 1)
	player.inventory.add_item("bandage", 3)
	hb.refresh(player.inventory, "stone_axe")
	assert_eq(hb.lines(), PackedStringArray(["*item", "item3", "-", "-", "-", "-"]))
	hb.free()
	var gf := GainFeed.new()
	add_child(gf)
	gf.add("wood", 6, false)
	gf.add("wood", 8, true)
	gf.add("stone", 2, false)
	assert_eq(gf.lines(), PackedStringArray(["+14  나무", "+2  돌"]))
	gf._process(GainFeed.HOLD_SEC + GainFeed.FADE_SEC + 0.1)
	assert_eq(gf.lines().size(), 0)
	gf.free()
