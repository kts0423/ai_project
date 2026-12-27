## v0.42 물과 나무 자동화: 자동 벌목기(둘레 나무), 양수기(강), 정수기(숯).
extends TestCase

var arena: Node3D
var ground: Node
var player: Player
var bs: BuildingSystem
var fs: FactorySystem


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	player.global_position = Vector3(20, 0.1, 20)
	ground = (a["region"] as Node).get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	await physics_frames(5)


func _put(type: String, pos: Vector3) -> FactorySim.Machine:
	var ev := bs.placer.evaluate(type, {"collider": ground, "position": pos, "normal": Vector3.UP}, pos + Vector3(0, 0.3, 4), 0.0)
	assert_true(ev["ok"], type + ": " + str(ev["reason"]))
	return fs.sim.get_machine(bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"]).piece_id)


func _tree(i: int, pos: Vector3, kind := "tree") -> ResourceNode:
	var n := ResourceNode.new()
	n.node_id = "res_%s_%d" % [kind, i]
	n.kind = kind
	n.position = pos
	arena.add_child(n)
	return n


func test_data() -> void:
	assert_eq(MachineDB.load_errors, PackedStringArray())
	assert_eq(CraftingDB.load_errors, PackedStringArray())
	assert_eq(TechDB.validate(), PackedStringArray())
	for t: String in ["logger", "pump", "purifier"]:
		assert_eq(TechDB.unlocked_by("machines", t), "resource_supply")
	assert_true(ItemDB.get_use_effects("river_water").has("upset"))
	assert_false(ItemDB.get_use_effects("water_bottle").has("upset"), "정수한 물은 안전")
	assert_eq(Array(MachineDB.recipes_for("purifier")), ["purify_rain", "purify_river"])
	assert_eq(CraftingDB.get_display_name("purify_river"), "강물 정수", "같은 것을 만드는 제작법은 이름으로 구분")
	assert_eq(CraftingDB.get_display_name("boiled_water"), "끓인 물")


func test_logger_speed_follows_standing_trees() -> void:
	var m := _put("logger", Vector3.ZERO)
	var g := _put("generator", Vector3(3, 0, 0))
	fs.sim.insert(g, "wood", 50)
	fs.ground.update_cover()
	await physics_frames(3)
	assert_eq(m.status, "no_tree")
	assert_almost(fs.sim.network_of(m).demand, 0.0, 0.01, "나무가 없으면 전기도 안 씀")
	var trees: Array[ResourceNode] = []
	for i in 4:
		trees.append(_tree(i, Vector3(cos(i * 1.5) * 8.0, 0, sin(i * 1.5) * 8.0)))
	_tree(90, Vector3(-16, 0, 0))  # 너무 멂
	_tree(91, Vector3(0, 0, -6), "rock")
	await physics_frames(2)
	fs.ground.update_cover()
	assert_almost(m.site, 0.5, 0.001, "나무 네 그루 = 절반")
	fs.advance(0.1)
	assert_eq(m.status, "working")
	for i in 24:
		fs.advance(1.0)
	assert_eq(int(m.outputs.get("wood", 0)), 2, "12초에 하나")
	assert_true(trees.all(func(t: ResourceNode) -> bool: return t.remaining == t.capacity), "나무는 그대로")
	var lines := "\n".join(fs.panel.panel_info(m.id, null)["lines"])
	assert_true(lines.contains("나무: 4그루") and lines.contains("12.0초"), lines)
	trees[0].set_remaining(0)
	trees[1].set_remaining(0)
	fs.ground.update_cover()
	assert_almost(m.site, 0.25, 0.001, "플레이어가 베어 낸 나무는 세지 않음")
	for i in 10:
		_tree(10 + i, Vector3(-5.0 + i, 0, 9))
	await physics_frames(2)
	fs.ground.update_cover()
	assert_almost(m.site, 1.0, 0.001, "여덟 그루부터 최대")


func test_logger_site_is_saved() -> void:
	var m := _put("logger", Vector3.ZERO)
	_tree(1, Vector3(5, 0, 0))
	_tree(2, Vector3(-5, 0, 0))
	await physics_frames(2)
	fs.ground.update_cover()
	var data: Dictionary = JSON.parse_string(JSON.stringify(fs.save_state()))
	fs.load_state(data)
	assert_almost(fs.sim.get_machine(m.id).site, 0.25, 0.001)


## 벌목기 → 발전기: 스스로 연료를 대고도 나무가 남는다.
func test_logger_feeds_its_own_generator() -> void:
	var sim := FactorySim.new()
	var g := sim.add_machine(1, "generator", Vector3.ZERO)
	var l := sim.add_machine(2, "logger", Vector3(3, 0, 0))
	l.site = 0.5
	sim.insert(g, "wood", 2)
	sim.add_link(2, 1, 1.5)
	for i in 60 * 60 * 5:
		sim.tick(1.0 / 60.0)
	assert_eq(l.status, "working")
	assert_gt(int(g.inputs.get("wood", 0)), 10, "5분 뒤 발전기에 쌓인 나무")


func test_purifier_needs_charcoal_and_makes_clean_water() -> void:
	var sim := FactorySim.new()
	var g := sim.add_machine(1, "generator", Vector3.ZERO)
	sim.insert(g, "wood", 20)
	var p := sim.add_machine(2, "purifier", Vector3(3, 0, 0))
	assert_eq(sim.insert(p, "river_water", 4), 0, "처음에는 빗물 제작법")
	assert_true(sim.set_recipe(p, "purify_river"))
	assert_eq(sim.insert(p, "river_water", 8), 8)
	for i in 20:
		sim.tick(1.0)
	assert_eq(p.status, "no_input", "숯이 없으면 못 함")
	sim.insert(p, "charcoal", 2)
	for i in 34:
		sim.tick(1.0)
	assert_eq(p.outputs, {"water_bottle": 8})
	assert_true(p.inputs.is_empty(), str(p.inputs))


## 진짜 섬: 강가의 양수기만 물을 긷고, 강에서 멀거나 바닷가면 안 된다.
func test_pump_works_only_by_a_river() -> void:
	var cm := ChunkManager.new()
	arena.add_child(cm)
	var isl := cm.gen.island
	var line := isl.rivers.lines[0]
	var at := Vector2.ZERO
	var k := line.pts.size() - 30
	while k > 0 and not (line.h[k] > isl.sea + 0.3 and line.depth[k] > 1.0):
		k -= 1
	at = line.pts[k]
	var side: Vector2 = line.tan[k].orthogonal()
	var bank: Vector2 = at + side * (line.half_w[k] + 2.0)
	var by := func(p: Vector2) -> Vector3: return Vector3(p.x, cm.gen.height(p.x, p.y), p.y)
	assert_true(fs.ground._river_near(by.call(bank), 5.0), "강가")
	assert_false(fs.ground._river_near(by.call(at + side * (line.half_w[k] + 40.0)), 5.0), "강에서 40m")
	var z := 100.0
	while cm.gen.height(0, z) > isl.sea + 0.1:
		z += 0.5
	assert_false(fs.ground._river_near(by.call(Vector2(0, z)), 5.0), "바닷가")
	var sim := FactorySim.new()
	var g := sim.add_machine(1, "generator", Vector3.ZERO)
	sim.insert(g, "wood", 20)
	var p := sim.add_machine(2, "pump", Vector3(3, 0, 0))
	sim.tick(1.0)
	assert_eq(p.status, "no_river")
	p.site = 1.0
	for i in 41:
		sim.tick(1.0)
	assert_eq(int(p.outputs.get("river_water", 0)), 4, "10초에 하나")
