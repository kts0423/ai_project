extends TestCase

const WORLD := "res://game/world/test_world.tscn"
var world: Node3D
var player: Player
var hud: CanvasLayer


func before_each() -> void:
	world = load(WORLD).instantiate()
	world.get_node("ZombieSpawner").enabled = false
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


func test_main_scene_is_menu_leading_to_open_world() -> void:
	# Phase 7부터 첫 장면은 시작 메뉴, 새 게임·이어하기는 오픈월드로 간다
	assert_eq(ProjectSettings.get_setting("application/run/main_scene"), "res://game/ui/main_menu.tscn")
	assert_eq(load("res://game/ui/main_menu.gd").WORLD_SCENE, "res://game/world/open_world.tscn")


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
	var lines: PackedStringArray = hud.bag.get_inventory_lines()
	assert_eq(lines.size(), player.inventory.slot_count)
	var bag := Inventory.HOTBAR_SLOTS  # 재료는 빠른 칸 다음부터
	assert_true(lines[bag].contains("나무") and lines[bag].contains("x12"), "배낭 첫 칸: " + lines[bag])
	player.inventory.add_item("stone", 3)
	lines = hud.bag.get_inventory_lines()
	assert_true(lines[bag + 1].contains("돌") and lines[bag + 1].contains("x3"), "열린 채로 갱신: " + lines[bag + 1])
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


func test_navmesh_and_resources() -> void:
	assert_gt(world.get_node("Navigation").navigation_mesh.get_polygon_count(), 0, "길찾기 메시")
	print("    [정보] 테스트 월드 길찾기 메시 굽기 %.1fms" % world.nav_bake_ms)
	var res := world.get_node("Resources").get_children()
	assert_eq(res.size(), 24)
	var ids := {}
	for r: ResourceNode in res:
		assert_false(ids.has(r.node_id), "중복 " + r.node_id)
		ids[r.node_id] = true
		assert_true(ItemDB.has_item(r.item_id))


func test_spawner_spawns_in_world() -> void:
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	sp.spawn_interval = 0.05
	sp.enabled = true
	await physics_frames(60)
	assert_eq(sp.active_count(), sp.max_alive, "월드에서도 최대 수까지 생성")
	for z in sp.get_active():
		assert_gt(z.global_position.distance_to(player.global_position), sp.min_distance * 0.8 - 0.1)
	sp.enabled = false
	sp.despawn_all()


func test_hud_bars_and_bleeding() -> void:
	player.stats.health = 42.0
	player.stats.bleeding = true
	await get_tree().process_frame
	await get_tree().process_frame
	var bars: Dictionary = hud.vitals._bars
	assert_almost(bars["health"].value, 42.0, 0.6)
	assert_true(hud.vitals._bleed_label.visible)


func test_hud_crafting_and_use() -> void:
	player.inventory.add_item("cloth", 2)
	player.inventory.add_item("canned_food", 1)
	hud.set_crafting_open(true)
	var lines: PackedStringArray = hud.get_crafting_lines()
	assert_eq(lines.size(), CraftingDB.get_recipe_ids().size())
	var idx := 0  # 만들 수 있는 것이 맨 위
	assert_true(lines[idx].begins_with("붕대") and lines[idx].contains("[가능]"), lines[idx])
	hud._on_recipe_activated(idx)
	assert_eq(player.inventory.count_item("bandage"), 1, "제작 창에서 제작")
	hud.set_inventory_open(true)
	assert_false(hud.crafting_open, "창은 하나만")
	player.stats.hunger = 10.0
	var food_slot := -1
	for i in player.inventory.slot_count:
		var s: Variant = player.inventory.get_slot(i)
		if s != null and s["id"] == "canned_food":
			food_slot = i
	hud.bag._on_inventory_activated(food_slot)
	assert_almost(player.stats.hunger, 45.0, 0.5, "인벤토리에서 먹기")
	hud.set_inventory_open(false)


func test_death_screen_and_respawn() -> void:
	player.apply_damage(500.0)
	await get_tree().process_frame
	assert_true(hud.death.is_death_screen_visible())
	player.waking.respawn_after_death()
	await get_tree().process_frame
	assert_false(hud.death.is_death_screen_visible())
	assert_almost(player.stats.health, float(player.stats.cfg["respawn"]["health"]), 0.5)


func test_ramp_leads_to_tower_pipe() -> void:
	# 경사로를 걸어 올라가 탑 위의 쇠파이프를 줍는다(지형 배치 검증)
	player.global_position = Vector3(-9, 0.2, 11.5)
	player.rotation.y = 0.0
	player.head.rotation.x = -0.45
	await physics_frames(10)
	player.move_input = Vector2(0, 1)
	var pipe: Pickup = world.get_node("Pickups/p_pipe_1")
	var max_y := 0.0
	var got := false
	for i in 300:
		await get_tree().physics_frame
		max_y = maxf(max_y, player.global_position.y)
		if player.get_focused() == pipe:
			player.move_input = Vector2.ZERO
			got = player.try_interact()
			break
	assert_gt(max_y, 1.9, "탑 높이(2.1m)까지 올라감 (최고 %.2f)" % max_y)
	assert_true(got, "탑 위 쇠파이프를 주움")
	assert_eq(player.inventory.count_item("pipe"), 1)


func test_lighting_follows_time_and_weather() -> void:
	var ctl := world.get_node("EnvironmentController")
	var sun: DirectionalLight3D = world.get_node("Sun")
	var env: Environment = world.get_node("WorldEnvironment").environment
	WorldTime.set_hour(12.0)
	WorldTime.force_weather("clear")
	ctl.apply_now()
	var noon_energy := sun.light_energy
	var noon_fog := env.fog_density
	WorldTime.set_hour(0.0)
	ctl.apply_now()
	assert_lt(sun.light_energy, noon_energy * 0.3, "밤에는 어두움")
	WorldTime.set_hour(12.0)
	WorldTime.force_weather("fog")
	ctl.apply_now()
	assert_gt(env.fog_density, noon_fog * 3.0, "안개 날씨는 안개가 짙음")
	WorldTime.force_weather("rain")
	ctl.apply_now()
	assert_true(ctl.rain.emitting, "비 효과")
	WorldTime.force_weather("clear")
	ctl.apply_now()
	assert_false(ctl.rain.emitting)


func test_hud_clock() -> void:
	WorldTime.set_hour(13.5)
	await get_tree().process_frame
	await get_tree().process_frame
	assert_true(hud.get_clock_text().contains("13:30"), hud.get_clock_text())
	assert_true(hud.get_clock_text().contains("맑음"))


func test_hud_machine_panel() -> void:
	var bs: BuildingSystem = world.get_node("BuildingSystem")
	var fs: FactorySystem = world.get_node("FactorySystem")
	var at := player.global_position + Vector3(0, 0, -2.6)
	var q := PhysicsRayQueryParameters3D.create(at + Vector3.UP * 5, at + Vector3.DOWN * 5, 1)
	var hit := world.get_world_3d().direct_space_state.intersect_ray(q)
	var ev := bs.placer.evaluate("generator", hit, player.global_position, 0.0)
	assert_true(ev["ok"], "발전기 배치: %s" % ev.get("reason", ""))
	if not ev["ok"]:
		return
	var gen := bs.place("generator", ev["xform"], ev["depth"], "", 0, ev["grounded"])
	await physics_frames(2)
	player.inventory.add_item("wood", 5)
	assert_true(GameCommands.machines.request_open_machine(player, gen))
	assert_true(hud.machine_open, "기계 창 열림")
	assert_true(player.ui_blocking, "창이 열리면 조작 막힘")
	var lines: PackedStringArray = hud.desk.get_machine_lines()
	var idx := -1
	for i in lines.size():
		if lines[i].begins_with("넣기 ▶ 나무"):
			idx = i
	assert_true(idx >= 0, "넣기 동작 표시: %s" % ", ".join(lines))
	hud.desk._on_machine_action(idx)
	assert_eq(int(fs.sim.get_machine(gen.piece_id).inputs.get("wood", 0)), 5, "창에서 넣기")
	assert_eq(player.inventory.count_item("wood"), 0)
	assert_true(hud.desk._mach_info.text.contains("연료"), "상태 문구")
	hud.set_inventory_open(true)
	assert_false(hud.machine_open, "창은 하나만")
	hud.set_inventory_open(false)
	GameCommands.machines.request_open_machine(player, gen)
	bs.destroy(gen)
	await physics_frames(2)
	hud.desk.refresh_machine()
	assert_false(hud.machine_open, "기계가 사라지면 창 닫힘")
