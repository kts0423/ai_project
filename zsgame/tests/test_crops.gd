extends TestCase
## 작물·실내 재배·섞는 요리(v0.85): 씨앗과 거름, 빛, 식물 전등, 물뿌리개, 거름통, 냄비, 음식의 힘, 생존자의 밭일과 요리.

var arena: Node3D
var ground: StaticBody3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	ground = arena.get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	player.global_position = Vector3(0, 0.05, 6)
	WorldTime.force_weather("clear")
	await physics_frames(5)


func _put(type: String, at: Vector3, grounded := true) -> FactorySim.Machine:
	return fs.sim.get_machine(bs.place(type, Transform3D(Basis(), at), 1.0, "", 0, grounded).piece_id)


func _run(sim: FactorySim, sec: int, rain := 0.0) -> void:
	for i in sec:
		sim.tick(1.0, 1.0, rain)


## 물을 알아서 대 주며 sec초.
func _grow(sim: FactorySim, g: FactorySim.Machine, sec: int) -> void:
	for i in sec:
		g.fuel_left = 100.0
		sim.tick(1.0)


func test_data_is_whole() -> void:
	assert_eq(CropDB.validate(), PackedStringArray())
	assert_eq(TechDB.validate(), PackedStringArray())
	assert_eq(SettlerDB.validate(), PackedStringArray())
	assert_eq(CropDB.ids().size(), 5)
	for id: String in CropDB.ids():
		var seed_item := str(CropDB.get_crop(id)["seed"])
		assert_eq(CropDB.of_seed(seed_item), id)
		assert_eq(CropDB.of_item(str(CropDB.get_crop(id)["item"])), id)
		if id != "potato":
			assert_false(TechDB.unlocked_by("recipes", seed_item).is_empty(), "씨앗 받기를 연구로 엶: " + seed_item)
			var found: Array = ["kitchen", "store"].filter(func(t: String) -> bool:
				return LootDB.table_entries(t).any(func(e: Dictionary) -> bool: return str(e["item"]) == seed_item))
			assert_eq(found.size(), 2, "상자에서 나옴: " + seed_item)
	for type: String in ["planter_long", "compost_bin", "sprinkler", "grow_lamp", "pot_tripod", "kitchen_counter"]:
		assert_true(StructureDB.machine_menu.has(type) and StructureDB.home_menu.has(type), type)
		assert_false(TechDB.unlocked_by("machines", type).is_empty(), type)
	for id: String in ["meat_stew", "tomato_soup", "salad", "kimchi"]:
		assert_true((CraftingDB.get_recipe(id)["inputs"] as Dictionary).size() > 1, "재료를 섞음: " + id)
		assert_true(MachineDB.recipes_for("pot_tripod").has(id) and MachineDB.recipes_for("kitchen_counter").has(id), id)
		assert_false(MachineDB.recipes_for("campfire").has(id), id)


func test_every_crop_grows_and_keeps_its_seed() -> void:
	for id: String in CropDB.ids():
		var c := CropDB.get_crop(id)
		var sim := FactorySim.new()
		var g := sim.add_machine(1, "garden", Vector3.ZERO)
		assert_eq(sim.insert(g, str(c["seed"]), 1), 1, id)
		_grow(sim, g, int(c["grow_sec"]) - 2)
		assert_eq(g.outputs, {}, id + " 아직")
		_grow(sim, g, 3)
		assert_eq(g.outputs, {c["item"]: int(c["yield"])}, id)
		assert_eq(g.job, id != "potato", id + ": 씨앗은 흙에 남아 이어서 자람")


func test_planter_two_beds_and_choice() -> void:
	var sim := FactorySim.new()
	var g := sim.add_machine(1, "planter_long", Vector3.ZERO)
	sim.insert(g, "carrot_seeds", 1)
	_run(sim, 1)
	assert_eq([g.crop, g.sown], ["carrot", 1], "하나뿐이면 한 자리만")
	sim.insert(g, "carrot_seeds", 1)
	sim.insert(g, "corn_seeds", 3)
	_grow(sim, g, 541)
	assert_eq(int(g.outputs["carrot"]), 4)
	assert_eq([g.crop, g.sown], ["carrot", 2], "같은 작물을 이어서")
	assert_true(sim.set_recipe(g, "corn"), "다음에 심을 작물")
	assert_false(sim.set_recipe(g, "wood"))
	assert_eq(g.crop, "carrot", "자라는 것은 그대로")
	_grow(sim, g, 541)
	assert_eq(int(g.outputs["carrot"]), 12)
	assert_eq([g.crop, g.sown], ["corn", 2])
	var d: Dictionary = JSON.parse_string(JSON.stringify(FactorySave.machine_state(sim, g)))
	var sim2 := FactorySim.new()
	var g2 := sim2.add_machine(1, "planter_long", Vector3.ZERO)
	FactorySave.apply_machine_state(sim2, g2, d)
	assert_eq([g2.crop, g2.sown, g2.recipe, g2.job, g2.inputs], [g.crop, g.sown, g.recipe, true, g.inputs])


func test_old_save_keeps_its_potatoes() -> void:
	var sim := FactorySim.new()
	var g := sim.add_machine(1, "garden", Vector3.ZERO)
	FactorySave.apply_machine_state(sim, g, {"enabled": true, "inputs": {"potato": 1}, "outputs": {}, "fuel_left": 300.0, "progress": 500.0, "recipe": "", "job": true, "cycles": 0})
	assert_eq([g.crop, g.sown, g.job], ["potato", 1, true])
	_run(sim, 221)
	assert_eq(g.outputs, {"potato": 4})


func test_fertilizer_raises_the_harvest() -> void:
	var sim := FactorySim.new()
	var g := sim.add_machine(1, "planter_long", Vector3.ZERO)
	sim.insert(g, "tomato_seeds", 2)
	sim.insert(g, "fertilizer", 1)
	_grow(sim, g, 100)
	assert_false(g.fed, "두 자리에는 거름 두 개")
	sim.insert(g, "fertilizer", 1)
	_grow(sim, g, 745)
	assert_eq(g.outputs, {"tomato": 18}, "6개 × 2자리 × 1.5")
	assert_eq([g.fed, g.inputs], [false, {}], "거름은 한 번만")


func test_shade_cold_and_lamp_change_the_speed() -> void:
	var sim := FactorySim.new()
	var g := sim.add_machine(1, "garden", Vector3.ZERO)
	var lamp := sim.add_machine(2, "grow_lamp", Vector3.ZERO)
	sim.insert(g, "carrot_seeds", 1)
	g.covered = true
	_grow(sim, g, 100)
	assert_eq([g.status, lamp.status], ["dim", "no_power"], "전기가 없으면 전등도 소용없음")
	assert_almost(g.progress, 25.0, 0.5)
	g.covered = false
	g.chilly = true
	_grow(sim, g, 100)
	assert_eq(g.status, "chilly")
	assert_almost(g.progress, 65.0, 0.5)
	var gen := sim.add_machine(3, "generator", Vector3(2, 0, 0))
	sim.insert(gen, "wood", 20)
	_grow(sim, g, 100)
	assert_eq([g.status, lamp.status], ["growing", "working"])
	assert_almost(g.progress, 215.0, 2.0, "전등 아래는 1.5배")
	g.enabled = false
	_run(sim, 2)
	assert_eq([lamp.status, sim.network_of(lamp).demand], ["idle", 0.0], "자라는 것이 없으면 전기를 안 씀")
	assert_eq(g.lit, 0.0)
	g.enabled = true
	lamp.enabled = false
	_grow(sim, g, 1)
	assert_eq(g.status, "chilly")


func test_sprinkler_waters_dry_gardens() -> void:
	var sim := FactorySim.new()
	var near := sim.add_machine(1, "garden", Vector3(3, 0, 0))
	var far := sim.add_machine(2, "garden", Vector3(9, 0, 0))
	var w := sim.add_machine(3, "sprinkler", Vector3.ZERO)
	var gen := sim.add_machine(4, "generator", Vector3(-2, 0, 0))
	sim.insert(gen, "wood", 30)
	for g: FactorySim.Machine in [near, far]:
		sim.insert(g, "carrot_seeds", 1)
	_run(sim, 5)
	assert_eq([w.status, near.status, far.status], ["no_water", "thirsty", "thirsty"])
	assert_eq(sim.insert(w, "boiled_water", 1), 0, "마실 물은 받지 않음")
	assert_eq(sim.insert(w, "river_water", 5), 5)
	_run(sim, 3)
	assert_eq([w.status, near.status, far.status], ["spraying", "growing", "thirsty"], "5m 안만")
	assert_almost(near.fuel_left, 540.0, 4.0, "물 하나로 1.5배")
	assert_eq(int(w.inputs["river_water"]), 4)
	_run(sim, 20)
	assert_eq([w.status, sim.network_of(w).demand], ["idle", 0.0])
	_run(sim, 600)
	assert_eq(int(w.inputs["river_water"]), 3, "마를 때쯤 한 번 더")
	assert_eq(near.status, "growing", "끊기지 않고 자람")
	near.fuel_left = 0.0
	near.outputs = {}
	gen.enabled = false
	_run(sim, 3)
	assert_eq(w.status, "no_power")


func test_compost_makes_fertilizer() -> void:
	var sim := FactorySim.new()
	var c := sim.add_machine(1, "compost_bin", Vector3.ZERO)
	assert_eq(sim.insert(c, "wood", 5), 0)
	sim.insert(c, "berries", 4)
	_run(sim, 3)
	assert_eq([c.status, c.inputs], ["no_input", {"berries": 4}], "모자라면 그대로 둠")
	sim.insert(c, "cabbage", 1)
	_run(sim, 121)
	assert_eq([c.outputs, c.inputs, c.fuel_left], [{"fertilizer": 1}, {}, 1.0], "남은 몫은 다음 거름으로")
	var sim2 := FactorySim.new()
	var c2 := sim2.add_machine(1, "compost_bin", Vector3.ZERO)
	sim.insert(c, "carrot", 3)
	_run(sim, 10)
	FactorySave.apply_machine_state(sim2, c2, FactorySave.machine_state(sim, c))
	assert_true(c2.job, "삭히던 것 유지")
	_run(sim2, 112)
	assert_eq(int(c2.outputs["fertilizer"]), 2)


func test_pump_waters_the_farm_by_belt() -> void:
	var sim := FactorySim.new()
	sim.add_machine(1, "sprinkler", Vector3.ZERO)
	sim.add_machine(2, "compost_bin", Vector3(3, 0, 0))
	sim.add_machine(3, "planter_long", Vector3(0, 0, 4))
	sim.add_machine(4, "storage", Vector3(8, 0, 0))
	assert_eq(sim.link_problem(4, 1), "", "보관함 → 물뿌리개")
	assert_eq(sim.link_problem(2, 3), "", "거름통 → 재배 상자")
	assert_eq(sim.link_problem(3, 4), "")
	assert_false(sim.link_problem(1, 4).is_empty(), "물뿌리개에서는 꺼내 가지 않음")


func test_stew_over_the_fire_and_on_the_counter() -> void:
	var sim := FactorySim.new()
	var pot := sim.add_machine(1, "pot_tripod", Vector3.ZERO)
	assert_true(sim.set_recipe(pot, "meat_stew"))
	for item: String in ["raw_meat", "potato", "carrot"]:
		sim.insert(pot, item, 2)
	_run(sim, 5)
	assert_eq(pot.status, "no_fuel")
	sim.insert(pot, "wood", 2)
	_run(sim, 42)
	assert_eq(pot.outputs, {"meat_stew": 2})
	assert_true(sim.is_burning(pot))
	var top := sim.add_machine(2, "kitchen_counter", Vector3(6, 0, 0))
	var gen := sim.add_machine(3, "generator", Vector3(8, 0, 0))
	sim.insert(gen, "wood", 5)
	sim.set_recipe(top, "salad")
	assert_eq(sim.insert(top, "wood", 1), 0, "전기로만")
	for item: String in ["tomato", "carrot", "cabbage"]:
		sim.insert(top, item, 1)
	_run(sim, 7)
	assert_eq(top.outputs, {"salad": 2}, "1.5배 빠름")


func test_meals_help_for_a_while() -> void:
	var st := SurvivalStats.new()
	st.hunger = 20.0
	assert_true(st.apply_effects(ItemDB.get_use_effects("meat_stew")))
	assert_eq(st.hunger, 95.0)
	var plain := SurvivalStats.new()
	plain.hunger = 95.0
	for i in 100:
		st.tick(1.0, false)
		plain.tick(1.0, false)
	assert_almost(95.0 - st.hunger, (95.0 - plain.hunger) * 0.5, 0.01, "허기가 절반만 줆")
	st.apply_effects(ItemDB.get_use_effects("tomato_soup"))
	assert_almost(st.target_body_temp(5.0, 0.0, false), plain.target_body_temp(12.0, 0.0, false), 0.001, "추위를 10도 덜 느낌")
	assert_eq(st.target_body_temp(35.0, 0.0, false), plain.target_body_temp(35.0, 0.0, false), "더위는 그대로")
	st.apply_effects(ItemDB.get_use_effects("salad"))
	st.stamina = 10.0
	plain.stamina = 10.0
	st.tick(1.0, false)
	plain.tick(1.0, false)
	assert_almost(st.stamina - 10.0, (plain.stamina - 10.0) * 1.25, 0.01)
	var again := SurvivalStats.new()
	again.from_dict(JSON.parse_string(JSON.stringify(st.to_dict())))
	assert_true(again.meals.has_all(st.meals.keys()), "저장됨")
	for i in 700:
		again.tick(1.0, false)
	assert_eq(again.meals, {}, "시간이 지나면 끝")
	assert_true(ItemFacts.describe("meat_stew").contains("10분 동안 든든함"), ItemFacts.describe("meat_stew"))


func test_lamp_hangs_over_the_planter_indoors() -> void:
	var floor_piece := bs.place("foundation", Transform3D(Basis(), Vector3(0, 0.3, 0)), 1.0, "wood", 0, true)
	await physics_frames(3)
	var top := floor_piece.global_position.y
	var aim := {"collider": floor_piece, "position": Vector3(0, top, 0), "normal": Vector3.UP}
	assert_true(bs.placer.evaluate("planter_long", aim, Vector3(0, 1, 5), 0.0)["ok"], str(bs.placer.evaluate("planter_long", aim, Vector3(0, 1, 5), 0.0)["reason"]))
	assert_false(bs.placer.evaluate("garden", aim, Vector3(0, 1, 5), 0.0)["ok"], "흙밭은 땅에만")
	var box := bs.place("planter_long", Transform3D(Basis(), Vector3(0, top, 0)), 1.0, "", 0, false)
	await physics_frames(3)
	var ev := bs.placer.evaluate("grow_lamp", {"collider": box, "position": Vector3(0.4, top + 0.5, 0.3), "normal": Vector3.UP}, Vector3(0, 1, 5), 0.3)
	assert_true(ev["ok"], str(ev["reason"]))
	assert_eq((ev["xform"] as Transform3D).origin, box.global_position, "텃밭에 맞춰 걸침")
	var lamp := bs.place("grow_lamp", ev["xform"], 1.0, "", 0, false)
	await physics_frames(3)
	assert_false(bs.placer.evaluate("grow_lamp", {"collider": box, "position": box.global_position, "normal": Vector3.UP}, Vector3(0, 1, 5), 0.0)["ok"], "겹쳐 달지 않음")
	var m := fs.sim.get_machine(lamp.piece_id)
	PowerGrid.rebuild_networks(fs.sim)
	assert_eq(m.serves.size(), 1)


func test_looks_follow_the_work() -> void:
	var g := _put("planter_long", Vector3(-4, 0, 0))
	var lamp := _put("grow_lamp", Vector3(-4, 0, 0))
	var w := _put("sprinkler", Vector3(-1, 0, 0))
	var pot := _put("pot_tripod", Vector3(3, 0, 0))
	var gen := _put("generator", Vector3(0, 0, -3))
	fs.sim.insert(gen, "wood", 20)
	fs.sim.insert(g, "corn_seeds", 1)
	fs.sim.insert(w, "rain_water", 3)
	fs.sim.set_recipe(pot, "salad")
	for item: String in ["tomato", "carrot", "cabbage", "wood"]:
		fs.sim.insert(pot, item, 1)
	await physics_frames(40)
	var look := fs.machine_piece(lamp.id).power_look as FarmLook
	assert_true(look.lit and look.glow.visible, "식물 전등이 켜짐: " + lamp.status)
	assert_gt((fs.machine_piece(w.id).power_look as FarmLook).spin, 0.0, "물뿌리개 꼭지가 돎")
	assert_true((fs.machine_piece(pot.id).power_look as FarmLook).soup.visible, "냄비가 끓음")
	assert_true(fs.machine_piece(pot.id).fittings.is_fire_on())
	assert_eq(fs.crops.shown(g.id), {"sprout": 5}, "한 자리만 심으면 절반만")
	assert_true((fs.machine_piece(g.id).power_look as FarmLook).soil.material_override == CropField.wet_soil(), "젖은 흙")
	g.progress = 900.0
	g.outputs = {"corn": 2}
	await physics_frames(40)
	assert_eq(fs.crops.shown(g.id), {"corn_ripe": 5, "corn": 2})
	var drawn := fs.crops.find_children("*", "MultiMeshInstance3D", true, false)
	assert_true(drawn.any(func(n: MultiMeshInstance3D) -> bool: return n.multimesh.instance_count == 5))
	bs.destroy(fs.machine_piece(g.id))
	await physics_frames(40)
	assert_eq(fs.crops.shown(g.id), {})


func test_player_plants_and_picks() -> void:
	var g := _put("garden", Vector3(0, 0, 4))
	var piece := fs.machine_piece(g.id)
	player.inventory.add_item("tomato_seeds", 2)
	player.inventory.add_item("cabbage_seeds", 2)
	assert_eq(GameCommands.machines.request_machine_insert(player, piece, "tomato_seeds"), 2)
	assert_eq(GameCommands.machines.request_machine_insert(player, piece, "cabbage_seeds"), 2)
	var info := fs.panel.panel_info(g.id, player.inventory)
	var picks: Array = info["actions"].filter(func(a: Dictionary) -> bool: return a["kind"] == "recipe")
	assert_eq(picks.map(func(a: Dictionary) -> String: return a["recipe"]), ["cabbage"], "다른 씨앗이 있으면 고를 수 있음")
	assert_true(GameCommands.machines.request_machine_recipe(player, piece, "cabbage"))
	fs.advance(1.0)
	assert_eq(g.crop, "cabbage")
	g.outputs = {"cabbage": 3}
	assert_eq(GameCommands.machines.request_machine_take(player, piece, "cabbage"), 3)
	assert_eq(player.inventory.count_item("cabbage"), 3)
