extends TestCase
## 자동화 계산 핵심(FactorySim) 단위 테스트: 장면 없이 숫자만 확인한다.

var sim: FactorySim


func before_each() -> void:
	sim = FactorySim.new()


func _run(seconds: float, solar := 1.0, dt := 0.1) -> void:
	var t := 0.0
	while t < seconds - 0.0001:
		sim.tick(dt, solar)
		t += dt


func test_data_loaded_without_errors() -> void:
	assert_true(MachineDB.load_errors.is_empty(), "machines.json 오류: %s" % ", ".join(MachineDB.load_errors))
	for t: String in ["generator", "solar_panel", "power_pole", "drill", "smelter", "assembler", "storage", "turret"]:
		assert_true(MachineDB.has_machine(t), t)
	assert_true(CraftingDB.get_recipe_ids().has("bandage"), "손 제작법 유지")
	assert_false(CraftingDB.get_recipe_ids().has("metal_plate"), "기계 전용 제작법은 손 제작 목록에 없음")
	assert_eq(Array(MachineDB.recipes_for("smelter")), ["metal_plate", "smelt_iron", "smelt_copper", "smelt_sulfur"])
	assert_true(MachineDB.recipes_for("assembler").has("ammo"))
	assert_true(MachineDB.recipes_for("assembler").has("bandage"), "자동 제작기는 손 제작법도 만듦")


func test_drill_needs_power() -> void:
	var d := sim.add_machine(1, "drill", Vector3.ZERO)
	_run(20.0)
	assert_eq(d.outputs.size(), 0, "전력 없으면 채굴 안 함")
	assert_eq(d.status, "no_power")


func test_generator_powers_drill_and_burns_fuel() -> void:
	var g := sim.add_machine(1, "generator", Vector3.ZERO)
	var d := sim.add_machine(2, "drill", Vector3(2.5, 0, 0))
	assert_eq(sim.insert(g, "wood", 3), 3)
	assert_eq(sim.insert(g, "stone", 3), 0, "발전기는 연료만 받음")
	_run(24.05)
	# 채굴기 20W / 발전기 출력 = 부하. 연료는 부하만큼만 탄다
	var out := float(g.def["power_out"])
	var burn := float(g.def["fuel"]["wood"])
	assert_eq(int(d.outputs.get("stone", 0)), 4, "6초마다 돌 1개")
	assert_eq(int(d.outputs.get("scrap_metal", 0)), 1, "4번째마다 고철 덤")
	assert_eq(int(g.inputs.get("wood", 0)), 2, "나무 1개만 꺼내 태움")
	assert_almost(g.fuel_left, burn - 24.1 * 20.0 / out, 0.05, "부하만큼만 연료 소모")
	assert_eq(sim.network_of(g), sim.network_of(d), "가까우면 같은 전력망")


func test_too_far_means_separate_network() -> void:
	var g := sim.add_machine(1, "generator", Vector3.ZERO)
	var d := sim.add_machine(2, "drill", Vector3(10, 0, 0))
	sim.insert(g, "wood", 5)
	_run(10.0)
	assert_eq(d.outputs.size(), 0, "10m 떨어진 기계는 연결 안 됨")
	# 전선주로 잇는다
	sim.add_machine(3, "power_pole", Vector3(5, 0, 0))
	_run(7.0)
	assert_eq(int(d.outputs.get("stone", 0)), 1, "전선주로 연결되면 작동")
	assert_eq(sim.networks.size(), 1)


func test_power_shortage_slows_machines() -> void:
	var s := sim.add_machine(1, "solar_panel", Vector3.ZERO)  # 20W
	var d1 := sim.add_machine(2, "drill", Vector3(2, 0, 0))  # 20W
	var d2 := sim.add_machine(3, "drill", Vector3(-2, 0, 0))  # 20W
	_run(12.05)
	assert_eq(int(d1.outputs.get("stone", 0)), 1, "전력 절반이면 절반 속도(12초에 1개)")
	assert_eq(int(d2.outputs.get("stone", 0)), 1)
	assert_eq(d1.status, "low_power")
	assert_almost(sim.network_of(s).satisfaction, 0.5, 0.001)
	_run(30.0, 0.0)
	assert_eq(int(d1.outputs.get("stone", 0)), 1, "밤에는 태양광 0")
	assert_eq(s.status, "night")


func test_solar_used_before_fuel() -> void:
	sim.add_machine(1, "solar_panel", Vector3.ZERO)
	var g := sim.add_machine(2, "generator", Vector3(2, 0, 0))
	sim.add_machine(3, "drill", Vector3(-2, 0, 0))
	sim.insert(g, "wood", 1)
	_run(10.0)
	assert_eq(int(g.inputs.get("wood", 0)), 1, "햇빛으로 충분하면 연료를 안 씀")
	_run(10.0, 0.0)
	assert_eq(int(g.inputs.get("wood", 0)), 0, "밤에는 발전기가 연료를 씀")


func test_smelter_and_assembler_chain() -> void:
	var g := sim.add_machine(1, "generator", Vector3.ZERO)
	var sm := sim.add_machine(2, "smelter", Vector3(2.5, 0, 0))
	var asm := sim.add_machine(3, "assembler", Vector3(-2.5, 0, 0))
	sim.insert(g, "wood", 10)
	assert_eq(sim.insert(sm, "scrap_metal", 6), 6)
	assert_eq(sim.insert(sm, "wood", 5), 0, "제련기는 제작법 재료만 받음")
	assert_eq(asm.recipe, "ammo", "자동 제작기 기본 제작법은 탄약")
	_run(16.5)
	assert_eq(int(sm.outputs.get("metal_plate", 0)), 2, "8초마다 철판 1개")
	assert_eq(int(sm.inputs.get("scrap_metal", 0)), 0, "세 번째 판을 위해 고철 2개를 넣고 진행 중")
	assert_true(sm.job)
	sim.insert(asm, "metal_plate", sim.take(sm, "metal_plate", 2))
	sim.insert(asm, "stone", 2)
	_run(12.5)
	assert_eq(int(asm.outputs.get("ammo", 0)), 20, "철판1+돌1 → 탄약10, 6초")
	assert_eq(asm.status, "no_input")


func test_recipe_change_returns_in_progress_inputs() -> void:
	var g := sim.add_machine(1, "generator", Vector3.ZERO)
	var asm := sim.add_machine(2, "assembler", Vector3(2.5, 0, 0))
	sim.insert(g, "wood", 2)
	sim.insert(asm, "metal_plate", 1)
	sim.insert(asm, "stone", 1)
	_run(1.0)
	assert_true(asm.job)
	assert_true(sim.set_recipe(asm, "bandage"))
	assert_eq(int(asm.inputs.get("metal_plate", 0)), 1, "진행 중 재료 반환")
	assert_false(sim.set_recipe(asm, "metal_plate"), "제련기 전용 제작법은 불가")
	assert_eq(sim.insert(asm, "cloth", 4), 4)
	_run(5.5)
	assert_eq(int(asm.outputs.get("bandage", 0)), 1, "손 제작법은 5초")


func test_conveyor_moves_items_with_travel_time() -> void:
	var st := sim.add_machine(1, "storage", Vector3.ZERO)
	var g := sim.add_machine(2, "generator", Vector3(6, 0, 0))
	sim.insert(st, "wood", 5)
	sim.insert(st, "stone", 5)
	assert_eq(sim.link_problem(2, 1), "발전기에서는 꺼낼 것이 없습니다")
	assert_eq(sim.link_problem(1, 2), "")
	var lid := sim.add_link(1, 2, 3.0)
	assert_eq(sim.link_problem(1, 2), "이미 연결되어 있습니다")
	_run(1.9)
	assert_eq(int(g.inputs.get("wood", 0)), 0, "3m를 1.5m/s로 2초")
	_run(0.3)
	assert_eq(int(g.inputs.get("wood", 0)), 1, "2초 뒤 도착")
	_run(5.0)
	assert_eq(int(g.inputs.get("wood", 0)), 5, "나무 5개 모두 도착")
	assert_eq(int(st.inputs.get("stone", 0)), 5, "받지 않는 돌은 보내지 않음")
	assert_eq(sim.links[lid].items.size(), 0)


func test_conveyor_spacing_and_backup() -> void:
	var st := sim.add_machine(1, "storage", Vector3.ZERO)
	var tur := sim.add_machine(2, "turret", Vector3(6, 0, 0))
	sim.insert(st, "ammo", 200)
	var lid := sim.add_link(1, 2, 4.0)
	_run(120.0)
	var l: FactorySim.Link = sim.links[lid]
	assert_eq(int(tur.inputs.get("ammo", 0)), 100, "포탑 탄약 칸(100)까지 채움")
	assert_eq(l.items.size(), 9, "막히면 0.5m 간격으로 줄 섬(4m → 9개)")
	for i in range(1, l.items.size()):
		assert_gt(float(l.items[i - 1][1]) - float(l.items[i][1]), 0.499, "간격 유지")
	assert_eq(int(st.inputs.get("ammo", 0)), 91)
	var back := sim.remove_link(lid)
	assert_eq(int(back.get("ammo", 0)), 9, "컨베이어 제거 시 위의 물건 반환")


func test_conveyor_throughput_limit() -> void:
	var st := sim.add_machine(1, "storage", Vector3.ZERO)
	var st2 := sim.add_machine(2, "storage", Vector3(6, 0, 0))
	sim.insert(st, "stone", 100)
	sim.add_link(1, 2, 3.0)
	_run(12.0, 1.0, 1.0 / 60.0)
	# 1.5m/s, 0.5m 간격 → 초당 3개. 첫 도착 2초 → 10초 동안 약 30개
	var n := int(st2.inputs.get("stone", 0))
	assert_gt(n, 27, "초당 약 3개")
	assert_lt(n, 33, "초당 약 3개")


func test_turret_needs_ammo_and_power() -> void:
	var tur := sim.add_machine(1, "turret", Vector3.ZERO)
	sim.tick(0.1)
	assert_eq(tur.status, "no_ammo")
	sim.insert(tur, "ammo", 2)
	sim.tick(0.1)
	assert_eq(tur.status, "no_power")
	var g := sim.add_machine(2, "generator", Vector3(2, 0, 0))
	sim.insert(g, "wood", 1)
	sim.tick(0.1)
	assert_true(sim.turret_ready(tur))
	assert_true(sim.turret_consume(tur))
	assert_true(sim.turret_consume(tur))
	assert_eq(int(tur.inputs.get("ammo", 0)), 0)
	sim.tick(0.1)
	assert_false(sim.turret_consume(tur), "탄약 없으면 못 쏨")
	assert_almost(sim.turret_interval(tur), 0.5, 0.001)


func test_remove_machine_returns_everything() -> void:
	var g := sim.add_machine(1, "generator", Vector3.ZERO)
	var sm := sim.add_machine(2, "smelter", Vector3(2.5, 0, 0))
	var st := sim.add_machine(3, "storage", Vector3(-3, 0, 0))
	sim.insert(g, "wood", 4)
	sim.insert(st, "scrap_metal", 10)
	sim.add_link(3, 2, 3.0)
	_run(3.0)
	var r := sim.remove_machine(2)
	var total := int(r["contents"].get("scrap_metal", 0)) + int(st.inputs.get("scrap_metal", 0))
	assert_eq(total, 10, "제련기·컨베이어 위·진행 중 재료가 사라지지 않음")
	assert_eq(r["links"].size(), 1)
	assert_eq(sim.links.size(), 0)


func test_save_and_restore_state() -> void:
	var g := sim.add_machine(1, "generator", Vector3.ZERO)
	var asm := sim.add_machine(2, "assembler", Vector3(2.5, 0, 0))
	var st := sim.add_machine(3, "storage", Vector3(-3, 0, 0))
	sim.insert(g, "wood", 4)
	sim.insert(st, "stone", 6)
	sim.insert(asm, "metal_plate", 2)
	var lid := sim.add_link(3, 2, 3.0)
	_run(2.5)
	var saved := {}
	for id: int in sim.machines:
		saved[id] = JSON.parse_string(JSON.stringify(FactorySave.machine_state(sim, sim.machines[id])))
	var lsave: Dictionary = JSON.parse_string(JSON.stringify(FactorySave.link_state(sim.links[lid])))
	var sim2 := FactorySim.new()
	for id: int in [1, 2, 3]:
		var m := sim2.add_machine(id, sim.machines[id].type, sim.machines[id].pos)
		FactorySave.apply_machine_state(sim2, m, saved[id])
	var l2: FactorySim.Link = sim2.links.get(sim2.add_link(int(lsave["from"]), int(lsave["to"]), 3.0, int(lsave["id"])))
	FactorySave.apply_link_items(sim2, l2, lsave["items"])
	for id: int in [1, 2, 3]:
		assert_eq(sim2.machines[id].inputs, sim.machines[id].inputs, "입력 %d" % id)
		assert_eq(sim2.machines[id].outputs, sim.machines[id].outputs, "출력 %d" % id)
	assert_eq(sim2.machines[2].job, sim.machines[2].job)
	assert_almost(sim2.machines[1].fuel_left, sim.machines[1].fuel_left, 0.01)
	assert_eq(l2.items.size(), sim.links[lid].items.size())
	# 이어서 돌려도 같은 결과
	for i in 100:
		sim.tick(0.1)
		sim2.tick(0.1)
	assert_eq(sim2.machines[2].outputs, sim.machines[2].outputs, "불러온 뒤 같은 결과")
	# 잘못된 값은 걸러냄
	var m := sim2.add_machine(9, "storage", Vector3.ZERO)
	FactorySave.apply_machine_state(sim2, m, {"inputs": {"no_such_item": 5, "wood": -3, "stone": 2}})
	assert_eq(m.inputs, {"stone": 2})


func test_performance_large_factory() -> void:
	# 기계 300대 + 컨베이어 200개 계산 시간(클라우드 CPU, 렌더링 제외)
	var big := FactorySim.new()
	var id := 1
	for gx in 10:
		for gz in 10:
			var base := Vector3(gx * 9.0, 0, gz * 9.0)
			var g := big.add_machine(id, "generator", base)
			big.insert(g, "wood", 50)
			var st := big.add_machine(id + 1, "storage", base + Vector3(3, 0, 0))
			big.insert(st, "scrap_metal", 300)
			big.add_machine(id + 2, "smelter", base + Vector3(0, 0, 3))
			big.add_link(id + 1, id + 2, 3.0)
			big.add_link(id + 2, id + 1, 3.0)
			id += 3
	big.tick(1.0 / 60.0)
	# 다른 프로그램이 끼어든 때를 빼려고 30번씩 여섯 묶음 중 가장 빠른 묶음의 평균을 본다
	var per := INF
	for batch in 6:
		var t0 := Time.get_ticks_usec()
		for i in 30:
			big.tick(1.0 / 60.0)
		per = minf(per, float(Time.get_ticks_usec() - t0) / 30.0 / 1000.0)
	print("    [성능] 자동화 계산 1회(기계 300, 컨베이어 200): %.3fms" % per)
	assert_lt(per, 4.0, "한 프레임 예산(16ms)의 1/4 이하")
	var t1 := Time.get_ticks_usec()
	PowerGrid.rebuild_networks(big)
	print("    [성능] 전력망 다시 계산(기계 300): %.2fms" % (float(Time.get_ticks_usec() - t1) / 1000.0))
