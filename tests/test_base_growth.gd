## 기지 발전(v0.60): 작업대 단계와 부품, 광맥 채굴기, 큰 보관함, 전기 조리기, 이어지는 목표.
extends TestCase

var arena: Node3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var notes: Array = []


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	player.global_position = Vector3(0, 0.05, 12)
	notes = []
	EventBus.notification.connect(_note)
	await physics_frames(3)


func after_each() -> void:
	EventBus.notification.disconnect(_note)


func _note(t: String) -> void:
	notes.append(t)


func _put(type: String, pos: Vector3) -> StructurePiece:
	return bs.place(type, Transform3D(Basis(), pos), 1.0, "", 0, true)


func _give(cost: Dictionary) -> void:
	for k: String in cost:
		player.inventory.add_item(k, int(cost[k]))


func test_bench_levels_gate_research() -> void:
	player.tech.start_new()
	for t in ["fire", "mining", "weapon_craft", "metalwork"]:
		player.tech.unlock(t)
	var bench := _put("workbench", Vector3(1.5, 0, 11))
	var id := bench.piece_id
	assert_eq(fs.bench_level(player.global_position), 1)
	_give(TechDB.get_tech("electric")["cost"])
	assert_false(GameCommands.craft.request_research(player, "electric"), "1단계로는 전기 설비 연구 불가")
	assert_true(str(notes[-1]).contains("2단계 작업대"), str(notes))
	assert_false(GameCommands.craft.request_upgrade_bench(player), "부품 없음")
	assert_eq(bs.pieces[id].type, "workbench")
	_give(MachineDB.next_stage("workbench")["cost"])
	bench.apply_damage(bench.max_hp() * 0.5)
	assert_true(GameCommands.craft.request_upgrade_bench(player), str(notes))
	assert_eq(player.inventory.count_item("gear"), 0, "부품이 쓰임")
	var grown: StructurePiece = bs.pieces[id]
	assert_eq(grown.type, "workbench_2", "같은 번호로 그 자리에서")
	assert_true(grown.global_position.is_equal_approx(Vector3(1.5, 0, 11)))
	assert_almost(grown.hp / grown.max_hp(), 0.5, 0.01, "남은 내구도 비율 유지")
	assert_eq(fs.sim.machines.size(), 1, "공장 계산에도 하나만")
	assert_eq(fs.bench_level(player.global_position), 2)
	_give(TechDB.get_tech("electric")["cost"])
	assert_true(GameCommands.craft.request_research(player, "electric"), str(notes))
	_give(MachineDB.next_stage("workbench_2")["cost"])
	assert_true(GameCommands.craft.request_upgrade_bench(player), str(notes))
	assert_eq(fs.bench_level(player.global_position), 3)
	assert_false(GameCommands.craft.request_upgrade_bench(player), "끝 단계")
	# 저장·불러오기
	var d := bs.save_state()
	bs.load_state(d)
	assert_eq(bs.pieces[id].type, "workbench_3")


func test_bench_costs_add_up() -> void:
	for t: String in ["workbench", "workbench_2"]:
		var sum := StructureDB.cost(t, "machine")
		var nxt := MachineDB.next_stage(t)
		for k: String in nxt["cost"]:
			sum[k] = int(sum.get(k, 0)) + int(nxt["cost"][k])
		assert_eq(StructureDB.cost(nxt["type"], "machine"), sum, "%s: 헐 때 돌려받는 값 = 들인 값" % nxt["type"])


func test_research_list_shows_bench_row() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(1)
	player.tech.start_new()
	_put("workbench", Vector3(1.5, 0, 11))
	player.tech.unlock("weapon_craft")
	player.tech.unlock("metalwork")
	hud.set_crafting_open(true)
	var rows: PackedStringArray = hud.get_research_lines()
	assert_true(rows[0].contains("작업대 키우기") and rows[0].contains("톱니바퀴 0/4"), rows[0])
	var found := ""
	for r in rows:
		if r.contains("] 전기 설비 "):
			found = r
	assert_true(found.contains("[2단계 작업대 필요]"), found)
	_give(MachineDB.next_stage("workbench")["cost"])
	hud._on_research_activated(0)
	assert_eq(fs.bench_level(player.global_position), 2, "목록에서 바로 키움")
	assert_true(hud.get_research_lines()[0].contains("정밀 작업대"), "다음 단계가 보임")


func test_ore_drill_follows_vein() -> void:
	var node := ResourceNode.new()
	node.kind = "sulfur"
	arena.add_child(node)
	node.global_position = Vector3(5, 0, 0)
	var far := _put("ore_drill", Vector3(20, 0, -20))
	var drill := _put("ore_drill", Vector3(0, 0, 0))
	var gen := _put("generator", Vector3(-2.5, 0, 0))
	fs.sim.get_machine(gen.piece_id).inputs["wood"] = 50
	await physics_frames(3)
	fs.ground.update_cover()
	fs.advance(0.1)
	var m := fs.sim.get_machine(drill.piece_id)
	assert_eq(m.vein, "sulfur_ore", "곁의 광맥")
	assert_eq(fs.sim.get_machine(far.piece_id).status, "no_ore")
	for i in 60:
		fs.advance(0.5)
	assert_eq(m.status, "working")
	assert_eq(m.outputs, {"sulfur_ore": 3}, "10초에 하나")
	node.queue_free()
	await physics_frames(2)
	fs.ground.update_cover()
	assert_eq(m.site, 1.0, "뚫어 둔 자리는 광맥이 사라져도 계속")
	var back := FactorySim.new()
	var m2 := back.add_machine(1, "ore_drill", Vector3.ZERO)
	FactorySave.apply_machine_state(back, m2, FactorySave.machine_state(fs.sim, m))
	assert_eq(m2.vein, "sulfur_ore", "저장됨")
	assert_eq(m2.site, 1.0)


func test_stove_and_big_storage() -> void:
	var stove := _put("stove", Vector3(0, 0, 0))
	var gen := _put("generator", Vector3(-2.5, 0, 0))
	var box := _put("storage_big", Vector3(4, 0, 0))
	fs.sim.get_machine(gen.piece_id).inputs["wood"] = 50
	var m := fs.sim.get_machine(stove.piece_id)
	assert_true(fs.sim.set_recipe(m, "cooked_meat"))
	fs.sim.insert(m, "raw_meat", 2)
	assert_false(fs.sim.accepts(m, "wood"), "연료를 받지 않음")
	for i in 12:
		fs.advance(0.5)
	assert_eq(int(m.outputs.get("cooked_meat", 0)), 1, "모닥불(8초)보다 빠름")
	assert_eq(fs.sim.insert(fs.sim.get_machine(box.piece_id), "wood", 2000), 900)


func test_growth_objectives_track_real_base() -> void:
	player.tech.start_new()
	player.objectives.start_new()
	var obj := player.objectives
	obj.from_dict({"active": true, "step": 15, "id": "stone_base"})
	var walls: Array = []
	for i in 9:
		walls.append(bs.place("foundation", Transform3D(Basis(), Vector3(i * 3.0 - 30, 0.3, -20)), 1.0, "wood"))
	player.tech.unlock("fortify")
	assert_true(obj.display_text().contains("(0/6)"), obj.display_text())
	for i in 5:
		walls[i].set_tier("stone")
		EventBus.structure_upgraded.emit(walls[i])
	assert_true(obj.display_text().contains("(5/6)"), obj.display_text())
	walls[5].set_tier("metal")
	EventBus.structure_upgraded.emit(walls[5])
	assert_eq(obj.current()["id"], "garden", "더 높은 등급도 셈")
	assert_true(notes.has("기지 발전: '내 집' 완료"), str(notes))
	# 이미 작업대를 키웠으면 톱니바퀴 찾기는 건너뜀
	_put("workbench_3", Vector3(6, 0, 0))
	EventBus.structure_built.emit("garden")
	assert_eq(obj.current()["id"], "fish", "낚시는 한 번 알려 줌")
	assert_eq(obj.way_on, "power")
	EventBus.structure_built.emit("solar_panel")
	assert_eq(obj.current()["id"], "drill", "태양광도 전기. 낚시와 차는 지나감")
	var drill := _put("drill", Vector3(12, 0, 0))
	var box := _put("storage", Vector3(16, 0, 0))
	EventBus.structure_built.emit("drill")
	assert_eq(obj.current()["id"], "conveyor")
	fs.create_link(drill, box)
	EventBus.structure_built.emit("conveyor")
	assert_eq(obj.current()["id"], "assembler")


func test_parts_come_from_exploring() -> void:
	var gears := 0
	var boards := 0
	var town_boards := 0
	for i in 400:
		for kind: String in ["toolbox", "car_pickup", "electric_cabinet", "file_cabinet"]:
			for e: Dictionary in LootDB.roll_for_container(kind, i):
				if e["item"] == "gear":
					gears += 1
				elif e["item"] == "circuit":
					boards += 1
					if kind in ["toolbox", "car_pickup"]:
						town_boards += 1
	assert_true(gears > 60, "톱니바퀴 %d" % gears)
	assert_true(boards > 100, "회로 기판 %d" % boards)
	assert_eq(town_boards, 0, "회로 기판은 큰 시설에서만")
	for r: String in CraftingDB._all_order:
		var out: Dictionary = CraftingDB.get_recipe(r)["outputs"]
		assert_false(out.has("gear") or out.has("circuit"), "탐험 부품은 만들 수 없음")


func test_wake_up_at_own_bed() -> void:
	player.waking.spawn_position = Vector3(0, 0.05, 12)
	assert_true(player.waking.wake_point().is_equal_approx(player.waking.spawn_position), "침대가 없으면 시작한 곳")
	var a := _put("bed", Vector3(20, 0, 0))
	var b := _put("bed", Vector3(-20, 0, 0))
	assert_eq(player.waking.home_bed_piece(), b, "정하지 않았으면 가장 나중 침대")
	player.global_position = Vector3(20, 0.05, 2)
	await physics_frames(2)
	GameCommands.rest.request_sleep(player, a)  # 졸리지 않아도 집으로는 정해진다
	assert_true(notes.has("이제 쓰러지면 이 침대에서 일어납니다"), str(notes))
	player.global_position = Vector3(0, 0.05, 12)
	player.stats.take_damage(9999.0)
	assert_true(player.stats.dead)
	player.waking.respawn_after_death()
	await physics_frames(30)
	assert_true(Vector2(player.global_position.x - 20.0, player.global_position.z).length() < 0.6, "내 침대 %s" % player.global_position)
	assert_true(player.global_position.y > 0.3, "침대 위")
	var d := player.save_state()
	player.waking.home_bed = 0
	player.load_state(d)
	assert_eq(player.waking.home_bed_piece(), a, "저장됨")
	bs.destroy(a)
	assert_eq(player.waking.home_bed_piece(), b, "부서지면 남은 침대")
