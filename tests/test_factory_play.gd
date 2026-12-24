extends TestCase
## 자동화 장면 테스트: 기계 배치·지지, 컨베이어, 포탑, 기계 조작, 저장.

var arena: Node3D
var ground: StaticBody3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var pickups: Node3D


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	ground = arena.get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	pickups = load("res://game/world/dynamic_pickups.gd").new()
	arena.add_child(pickups)
	player.global_position = Vector3(0, 0.05, 12)
	await physics_frames(20)


func _aim(collider: Object, pos: Vector3) -> Dictionary:
	return {"collider": collider, "position": pos, "normal": Vector3.UP}


func _eval(type: String, aim: Dictionary, viewer := Vector3(0, 0.3, 12)) -> Dictionary:
	return bs.placer.evaluate(type, aim, viewer, 0.0)


func _place(type: String, aim: Dictionary, viewer := Vector3(0, 0.3, 12)) -> StructurePiece:
	var ev := _eval(type, aim, viewer)
	if not ev["ok"]:
		_fail("%s 배치 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])


func _machine(type: String, pos: Vector3) -> StructurePiece:
	return _place(type, _aim(ground, pos))


func _look_at(target: Vector3) -> void:
	var to := target - player.get_eye_position()
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length())


func _wait_until(cond: Callable, ms := 8000) -> bool:
	var t0 := Time.get_ticks_msec()
	while not cond.call() and Time.get_ticks_msec() - t0 < ms:
		await get_tree().physics_frame
	return cond.call()


func test_machine_placement_rules_and_support() -> void:
	var gen := _machine("generator", Vector3(-4, 0, 0))
	assert_true(gen != null and gen.grounded, "땅 위 기계")
	assert_true(fs.sim.machines.has(gen.piece_id), "계산에 등록")
	await physics_frames(2)
	assert_eq(_eval("generator", _aim(ground, Vector3(-4.5, 0, 0.3)))["reason"], "다른 물체와 겹칩니다")
	var f := _place("foundation", _aim(ground, Vector3(4, 0, 0)))
	await physics_frames(2)
	assert_eq(_eval("drill", _aim(f, f.global_position + Vector3(0.3, 0, 0.2)))["reason"], "땅에만 설치할 수 있습니다")
	var sm := _place("smelter", _aim(f, f.global_position + Vector3(0.3, 0, 0.2)))
	assert_true(sm != null and not sm.grounded, "토대 위 기계")
	assert_eq(sm.supporters, [f.piece_id] as Array[int], "토대가 받침")
	assert_eq(_eval("assembler", {"collider": f, "position": f.global_position + Vector3(1.5, -0.5, 0), "normal": Vector3.RIGHT})["reason"], "토대·바닥 위나 평평한 땅에 놓아야 합니다")
	fs.sim.insert(fs.sim.get_machine(sm.piece_id), "scrap_metal", 7)
	# 토대를 부수면 위의 기계도 무너지고 안의 물건은 바닥에 떨어진다
	var fell := bs.destroy(f)
	assert_eq(fell, 1)
	assert_false(fs.sim.machines.has(sm.piece_id), "계산에서도 빠짐")
	await physics_frames(2)
	var dropped := 0
	for p: Pickup in pickups.get_children():
		if p.item_id == "scrap_metal":
			dropped += p.quantity
	assert_eq(dropped, 7, "제련기 안의 고철이 떨어짐")


func test_conveyor_build_mode_flow_and_delivery() -> void:
	var st := _machine("storage", Vector3(-3, 0, 0))
	var gen := _machine("generator", Vector3(3, 0, 0))
	await physics_frames(2)
	player.inventory.add_item("scrap_metal", 10)
	player.global_position = Vector3(0, 0.05, 4)
	player.build.set_active(true)
	assert_true(player.build.select_type("conveyor"))
	assert_eq(player.build.category, 2, "기계 메뉴로 전환")
	# 발전기에서 시작하면 거부
	_look_at(gen.global_position + Vector3(0, 0.6, 0))
	await physics_frames(2)
	var r0 := player.build.place_now()
	assert_false(r0["ok"], "발전기에서는 꺼낼 것이 없음")
	_look_at(st.global_position + Vector3(0, 0.5, 0))
	await physics_frames(2)
	assert_true(player.build.place_now()["ok"])
	assert_true(player.build.link_from == st, "출발 기계 선택")
	_look_at(gen.global_position + Vector3(0, 0.6, 0))
	await physics_frames(3)
	assert_true(player.build.last_eval.get("ok", false), "미리보기 판정: %s" % player.build.last_eval.get("reason", ""))
	assert_true(player.build._ghost.visible, "컨베이어 미리보기 보임")
	var res := player.build.place_now()
	assert_true(res["ok"], "연결: %s" % res.get("reason", ""))
	assert_eq(fs.sim.links.size(), 1)
	var lid: int = res["link_id"]
	var cost := fs.link_cost(lid)
	assert_eq(player.inventory.count_item("scrap_metal"), 10 - int(cost["scrap_metal"]), "컨베이어 비용")
	# 보관함의 나무가 발전기로 간다(돌은 안 감)
	var sm := fs.sim.get_machine(st.piece_id)
	var gm := fs.sim.get_machine(gen.piece_id)
	fs.sim.insert(sm, "wood", 3)
	fs.sim.insert(sm, "stone", 3)
	assert_true(await _wait_until(func() -> bool: return int(gm.inputs.get("wood", 0)) == 3), "나무 3개 도착")
	assert_eq(int(sm.inputs.get("stone", 0)), 3)
	# 바라보고 X: 컨베이어 철거
	player.build.set_active(true)
	assert_true(player.build.select_type("conveyor"))
	var v := fs.link_view(lid)
	_look_at((v.start + v.end) * 0.5)
	await physics_frames(3)
	assert_eq(player.build.target_link, lid, "컨베이어를 철거 대상으로 인식")
	assert_true(GameCommands.machines.request_unlink(player, lid))
	assert_eq(fs.sim.links.size(), 0)
	await physics_frames(2)
	assert_true(fs.link_view(lid) == null, "모양도 사라짐")


func test_conveyor_blocked_or_too_long() -> void:
	var st := _machine("storage", Vector3(-3, 0, 0))
	var gen := _machine("generator", Vector3(3, 0, 0))
	var far := _machine("generator", Vector3(-3, 0, -26))
	var f := _place("foundation", _aim(ground, Vector3(0, 0, 5)))
	await physics_frames(2)
	assert_true(fs.evaluate_link(st, gen)["ok"])
	assert_eq(fs.evaluate_link(st, far)["reason"], "너무 깁니다(최대 24m)")
	var w := _place("wall", _aim(f, f.global_position + Vector3(0, 0.1, -1.3)))
	assert_true(w != null)
	# 벽을 두 기계 사이로 옮겨 막는다
	w.global_position = Vector3(0, 0, 0)
	await physics_frames(2)
	assert_eq(fs.evaluate_link(st, gen)["reason"], "중간이 막혔습니다")
	assert_eq(fs.evaluate_link(gen, st)["reason"], "발전기에서는 꺼낼 것이 없습니다")


func test_turret_shoots_zombie_with_power_and_ammo() -> void:
	var sp := ZombieSpawner.new()
	sp.enabled = false
	arena.add_child(sp)
	var tur := _machine("turret", Vector3(0, 0, 0))
	var gen := _machine("generator", Vector3(2.4, 0, 0))
	await physics_frames(2)
	var tm := fs.sim.get_machine(tur.piece_id)
	var z := sp.spawn("walker", Vector3(0, 0.05, -10), 21)
	await physics_frames(20)
	assert_eq(fs.turrets.shots_fired, 0, "탄약·전력 없으면 안 쏨")
	fs.sim.insert(tm, "ammo", 10)
	await physics_frames(20)
	assert_eq(fs.turrets.shots_fired, 0, "전력 없으면 안 쏨")
	var shot_sfx0 := int(Sfx.play_count.get("turret_shot", 0))
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 2)
	var hp0 := z.health
	assert_true(await _wait_until(func() -> bool: return z.is_dead()), "포탑이 좀비를 쓰러뜨림")
	assert_lt(z.health, hp0)
	var used := 10 - int(tm.inputs.get("ammo", 0))
	assert_eq(used, fs.turrets.shots_fired, "한 발에 탄약 1개")
	assert_eq(int(Sfx.play_count.get("turret_shot", 0)) - shot_sfx0, fs.turrets.shots_fired, "쏠 때마다 총소리")
	var dmg := float(MachineDB.get_def("turret")["damage"])
	assert_eq(used, ceili(float(ZombieDB.get_type("walker")["health"]) / dmg), "워커 체력 / 한 발 피해")


func test_generator_hum_while_running() -> void:
	var gen := _machine("generator", Vector3(0, 0, 6))
	_machine("drill", Vector3(2.6, 0, 6))
	await physics_frames(3)
	assert_true(gen.get_node_or_null("Hum") == null or not gen.get_node("Hum").playing, "연료 없으면 조용함")
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 1)
	var on := await _wait_until(func() -> bool: return gen.get_node_or_null("Hum") != null and gen.get_node("Hum").playing, 4000)
	assert_true(on, "돌아가면 발전기 소리")
	var m := fs.sim.get_machine(gen.piece_id)
	m.inputs.clear()
	m.fuel_left = 0.0
	var off := await _wait_until(func() -> bool: return not gen.get_node("Hum").playing, 4000)
	assert_true(off, "연료가 떨어지면 멈춤 (상태 %s)" % m.status)


func test_turret_targets_bloater_first() -> void:
	var sp := ZombieSpawner.new()
	sp.enabled = false
	arena.add_child(sp)
	var tur := _machine("turret", Vector3(0, 0, 0))
	await physics_frames(2)
	var w := sp.spawn("walker", Vector3(0, 0.05, -7), 23)
	var b := sp.spawn("bloater", Vector3(3, 0.05, -11), 24)
	w.set_physics_process(false)
	b.set_physics_process(false)
	await physics_frames(2)
	assert_eq(fs.turrets._find_target(tur, 20.0), b, "더 먼 자폭꾼을 먼저 노림")
	b.global_position = Vector3(0, 0.05, -19)
	await physics_frames(2)
	assert_eq(fs.turrets._find_target(tur, 20.0), w, "자폭꾼이 2배보다 멀면 가까운 좀비")


func test_turret_needs_line_of_sight() -> void:
	var sp := ZombieSpawner.new()
	sp.enabled = false
	arena.add_child(sp)
	var tur := _machine("turret", Vector3(0, 0, 0))
	var gen := _machine("generator", Vector3(2.4, 0, 0))
	var f := _place("foundation", _aim(ground, Vector3(0, 0, -5)))
	await physics_frames(2)
	_place("wall", _aim(f, f.global_position + Vector3(0, 0.1, 1.3)))
	fs.sim.insert(fs.sim.get_machine(tur.piece_id), "ammo", 10)
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 2)
	var z := sp.spawn("walker", Vector3(0, 0.05, -12), 22)
	z.set_physics_process(false)  # 제자리에 세워 둠
	await physics_frames(60)
	assert_eq(fs.turrets.shots_fired, 0, "벽 너머는 쏘지 않음")


func test_machine_commands_insert_take_recipe_toggle() -> void:
	var asm := _machine("assembler", Vector3(0, 0, 9.5))
	var gen := _machine("generator", Vector3(2.6, 0, 9.5))
	await physics_frames(2)
	player.global_position = Vector3(0, 0.05, 12)
	player.inventory.add_item("metal_plate", 3)
	player.inventory.add_item("stone", 5)
	player.inventory.add_item("wood", 4)
	var am := fs.sim.get_machine(asm.piece_id)
	assert_eq(GameCommands.machines.request_machine_insert(player, asm, "wood"), 0, "제작기는 나무를 안 받음(탄약 제작 중)")
	assert_eq(GameCommands.machines.request_machine_insert(player, asm, "metal_plate"), 3)
	assert_eq(GameCommands.machines.request_machine_insert(player, asm, "stone", 2), 2)
	assert_eq(player.inventory.count_item("stone"), 3)
	assert_eq(GameCommands.machines.request_machine_insert(player, gen, "wood"), 4)
	var info := fs.panel.panel_info(asm.piece_id, player.inventory)
	var labels: PackedStringArray = []
	for a: Dictionary in info["actions"]:
		labels.append(str(a["label"]))
	assert_true(", ".join(labels).contains("넣기 ▶ 돌"), "창에 넣기 동작")
	assert_true(", ".join(labels).contains("제작법 고르기"), "창에 제작법 고르기")
	assert_true(await _wait_until(func() -> bool: return int(am.outputs.get("ammo", 0)) >= 20, 20000), "탄약 20개 제작")
	var made := int(am.outputs.get("ammo", 0))
	assert_eq(GameCommands.machines.request_machine_take(player, asm, "ammo"), made)
	assert_eq(player.inventory.count_item("ammo"), made)
	assert_eq(int(am.outputs.get("ammo", 0)), 0, "꺼낸 만큼 기계에서 빠짐")
	assert_true(GameCommands.machines.request_machine_toggle(player, asm))
	assert_false(am.enabled)
	assert_true(GameCommands.machines.request_machine_recipe(player, asm, "bandage"))
	assert_eq(am.recipe, "bandage")
	# 멀리서는 안 됨
	player.global_position = Vector3(0, 0.05, 25)
	assert_eq(GameCommands.machines.request_machine_take(player, asm, "metal_plate"), 0, "멀면 거부")


func test_demolish_machine_returns_contents_and_refund() -> void:
	var st := _machine("storage", Vector3(0, 0, 9))
	await physics_frames(2)
	player.global_position = Vector3(0, 0.05, 11.5)
	fs.sim.insert(fs.sim.get_machine(st.piece_id), "stone", 30)
	var wood0 := player.inventory.count_item("wood")
	assert_true(GameCommands.build.request_demolish(player, st))
	assert_eq(player.inventory.count_item("stone"), 30, "보관함 내용물 돌려받음")
	assert_eq(player.inventory.count_item("wood") - wood0, 10, "건설비 절반 반환(나무 20 → 10)")
	assert_eq(fs.sim.machines.size(), 0)


func test_factory_save_and_load() -> void:
	var st := _machine("storage", Vector3(-3, 0, 0))
	var gen := _machine("generator", Vector3(3, 0, 0))
	var drill := _machine("drill", Vector3(3, 0, 3))
	await physics_frames(2)
	var st_id := st.piece_id
	var gen_id := gen.piece_id
	var lid := fs.create_link(st, gen)
	fs.sim.insert(fs.sim.get_machine(st_id), "wood", 6)
	await physics_frames(40)
	var before := fs.save_state()
	assert_gt(fs.sim.links[lid].items.size(), 0, "컨베이어 위에 물건이 있는 상태에서 저장")
	var data := {"b": bs.save_state(), "f": JSON.parse_string(JSON.stringify(before))}
	# 바꿔 놓고 불러오기
	bs.destroy(drill)
	fs.sim.get_machine(st_id).inputs.clear()
	bs.load_state(data["b"])
	fs.load_state(data["f"])
	await physics_frames(1)
	assert_eq(fs.sim.machines.size(), 3, "기계 3대 복원")
	assert_eq(fs.sim.links.size(), 1, "컨베이어 복원")
	assert_true(fs.link_view(lid) != null, "컨베이어 모양 복원")
	var g2 := fs.sim.get_machine(gen_id)
	assert_true(g2 != null)
	var total_wood: int = int(fs.sim.get_machine(st_id).inputs.get("wood", 0)) + int(g2.inputs.get("wood", 0)) + fs.sim.links[lid].items.size()
	assert_gt(total_wood + 1, 6, "나무가 사라지지 않음(타는 중 1개 제외 가능)")
	# 저장 데이터에 factory 키가 없을 때(예전 세이브): 건축물 기준으로 새로 등록
	bs.load_state(data["b"])
	assert_eq(fs.sim.machines.size(), 3, "factory 없는 세이브도 기계 등록")
	assert_eq(fs.sim.links.size(), 0)


func test_save_system_loads_factory_after_buildings() -> void:
	arena.move_child(fs, 0)  # 트리 순서가 앞이어도
	var nodes: Array = SaveSystem._persist_nodes_in_load_order()
	var bi := nodes.find(bs)
	var fi := nodes.find(fs)
	assert_true(bi >= 0 and fi >= 0)
	assert_lt(bi, fi, "건축물을 먼저 불러온 뒤 기계")
