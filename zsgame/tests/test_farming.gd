extends TestCase
## 기지 자급(v0.23): 빗물 받이·텃밭·감자·끓인 물·배탈, 지붕 확인, 모습, 저장.

var arena: Node3D
var ground: StaticBody3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var notes: Array[String] = []


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	ground = arena.get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	player.global_position = Vector3(0, 0.05, 12)
	notes.clear()
	EventBus.notification.connect(_on_note)
	WorldTime.force_weather("clear")
	await physics_frames(20)


func after_each() -> void:
	if EventBus.notification.is_connected(_on_note):
		EventBus.notification.disconnect(_on_note)
	WorldTime.force_weather("clear")


func _on_note(text: String) -> void:
	notes.append(text)


func _aim(collider: Object, pos: Vector3) -> Dictionary:
	return {"collider": collider, "position": pos, "normal": Vector3.UP}


## 시험 준비용 배치(기술·재료 확인 없이).
func _machine(type: String, pos: Vector3) -> StructurePiece:
	var ev := bs.placer.evaluate(type, _aim(ground, pos), Vector3(0, 0.3, 12), 0.0)
	if not ev["ok"]:
		_fail("%s 배치 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])


## 1초씩 n초 진행(비 세기 rain).
func _run(sim: FactorySim, sec: int, rain := 0.0) -> void:
	for i in sec:
		sim.tick(1.0, 1.0, rain)


func _seed_for(upset: bool, chance: float) -> int:
	var r := RandomNumberGenerator.new()
	for s in range(1, 500):
		r.seed = s
		if (r.randf() < chance) == upset:
			return s
	return 0


func test_data_and_sources() -> void:
	assert_eq(TechDB.validate(), PackedStringArray(), "기술 데이터")
	assert_eq(TechDB.unlocked_by("machines", "rain_collector"), "farming")
	assert_eq(TechDB.unlocked_by("machines", "garden"), "farming")
	assert_eq(TechDB.unlocked_by("recipes", "boiled_water"), "farming")
	assert_eq(TechDB.unlocked_by("recipes", "baked_potato"), "farming")
	assert_true(MachineDB.recipes_for("campfire").has("boiled_water"), "모닥불에서 물 끓이기")
	assert_true(MachineDB.recipes_for("campfire").has("baked_potato"), "모닥불에서 감자 굽기")
	assert_true(StructureDB.machine_menu.has("rain_collector") and StructureDB.machine_menu.has("garden"), "기계 메뉴")
	for id in ["rain_water", "boiled_water", "potato", "baked_potato"]:
		assert_true(ItemDB.has_item(id), id)
		assert_false(ItemDB.get_use_effects(id).is_empty(), id + " 먹거나 마실 수 있음")
	assert_true(ItemDB.get_use_effects("rain_water").has("upset"), "끓이지 않은 빗물은 배탈 확률")
	assert_false(ItemDB.get_use_effects("boiled_water").has("upset"), "끓인 물은 안전")
	for table in ["kitchen", "store"]:
		var found := false
		for e: Dictionary in LootDB.table_entries(table):
			found = found or str(e["item"]) == "potato"
		assert_true(found, "감자가 %s 상자에서 나옴" % table)
	var trades := false
	for o: Dictionary in SurvivorDB.role("trader")["offers"]:
		trades = trades or (o["get"] as Dictionary).has("potato")
	assert_true(trades, "상인에게 감자를 바꿀 수 있음")
	assert_almost(float(WorldTime.weather_cfg("rain").get("rain", 0.0)), 1.0, 0.001)
	assert_gt(float(WorldTime.weather_cfg("storm").get("rain", 0.0)), 1.0, "폭풍은 더 많이")
	for w in ["clear", "cloudy", "fog"]:
		assert_eq(float(WorldTime.weather_cfg(w).get("rain", 0.0)), 0.0, w + "에는 비 없음")


func test_collector_only_in_rain_and_uncovered() -> void:
	var sim := FactorySim.new()
	var m := sim.add_machine(1, "rain_collector", Vector3.ZERO)
	_run(sim, 60, 0.0)
	assert_eq(m.status, "waiting_rain")
	assert_eq(int(m.outputs.get("rain_water", 0)), 0, "비가 안 오면 안 모임")
	_run(sim, 39, 1.0)
	assert_eq(m.status, "collecting")
	assert_eq(int(m.outputs.get("rain_water", 0)), 0, "40초 전에는 아직")
	_run(sim, 1, 1.0)
	assert_eq(int(m.outputs.get("rain_water", 0)), 1, "비 40초에 빗물 1개")
	_run(sim, 25, 1.6)
	assert_eq(int(m.outputs.get("rain_water", 0)), 2, "폭풍은 1.6배 빨리(25초)")
	m.covered = true
	_run(sim, 200, 1.6)
	assert_eq(m.status, "covered")
	assert_eq(int(m.outputs.get("rain_water", 0)), 2, "지붕 아래는 안 모임")
	m.covered = false
	m.enabled = false
	_run(sim, 200, 1.0)
	assert_eq(m.status, "off")
	assert_eq(int(m.outputs.get("rain_water", 0)), 2, "꺼 두면 안 모임")
	m.enabled = true
	_run(sim, 1000, 1.0)
	assert_eq(int(m.outputs.get("rain_water", 0)), 10, "최대 10개")
	assert_eq(m.status, "output_full")
	assert_false(sim.can_receive(m), "빗물 받이에는 넣을 수 없음")
	assert_eq(sim.insert(m, "rain_water", 1), 0)
	assert_eq(sim.take(m, "rain_water", 3), 3)
	_run(sim, 40, 1.0)
	assert_eq(int(m.outputs.get("rain_water", 0)), 8, "꺼낸 뒤 다시 모음")


func test_garden_grows_with_water_and_seed() -> void:
	var sim := FactorySim.new()
	var g := sim.add_machine(1, "garden", Vector3.ZERO)
	_run(sim, 5)
	assert_eq(g.status, "no_seed")
	assert_eq(sim.insert(g, "wood", 3), 0, "나무는 안 받음")
	assert_eq(sim.insert(g, "rain_water", 1), 1)
	_run(sim, 100)
	assert_eq(int(g.inputs.get("rain_water", 0)), 1, "심기 전에는 물을 안 씀")
	assert_eq(sim.insert(g, "potato", 2), 2)
	_run(sim, 1)
	assert_true(g.job, "감자를 심음")
	assert_eq(int(g.inputs.get("potato", 0)), 1, "씨감자 1개 씀")
	assert_eq(int(g.inputs.get("rain_water", 0)), 0, "물 1개를 부음")
	assert_eq(g.status, "growing")
	_run(sim, 400)
	assert_eq(g.status, "thirsty", "물기 6분이 다 마름")
	assert_almost(g.progress, 360.0, 1.01, "물기 있는 동안만 자람")
	_run(sim, 100)
	assert_almost(g.progress, 360.0, 1.01, "물이 없으면 멈춤")
	assert_eq(sim.insert(g, "boiled_water", 1), 1)
	_run(sim, 400)
	assert_eq(int(g.outputs.get("potato", 0)), 4, "12분 자라면 감자 4개")
	assert_true(g.job, "남은 씨감자로 바로 다시 심음")
	assert_eq(int(g.inputs.get("potato", 0)), 0)
	_run(sim, 10)
	assert_eq(g.status, "thirsty")
	g.enabled = false
	var before := g.progress
	_run(sim, 30, 1.0)
	assert_eq(g.status, "off")
	assert_almost(g.progress, before, 0.001, "꺼 두면 안 자람")
	g.enabled = true
	_run(sim, 5, 1.0)
	assert_eq(g.status, "growing", "비를 맞으면 젖어서 자람")
	assert_almost(g.fuel_left, 720.0, 1.01, "비 맞는 동안 물기 가득(이번 1초 자란 만큼 뺀 값)")
	_run(sim, 800, 0.0)
	assert_eq(int(g.outputs.get("potato", 0)), 8, "두 번째 수확")
	g.covered = true
	g.fuel_left = 0.0
	assert_eq(sim.insert(g, "potato", 1), 1)
	_run(sim, 5, 1.0)
	assert_eq(g.status, "thirsty", "지붕 아래 텃밭은 비에 젖지 않음")
	assert_true(g.job, "지붕 아래여도 심기는 됨")
	g.covered = false
	g.outputs["potato"] = 17
	g.job = false
	g.progress = 0.0
	assert_eq(sim.insert(g, "potato", 1), 1)
	_run(sim, 3, 1.0)
	assert_eq(g.status, "output_full", "거둔 감자가 가득(20)이면 더 안 심음")
	assert_eq(int(g.inputs.get("potato", 0)), 1, "심지 않고 남김")


func test_conveyor_collector_to_garden_and_out() -> void:
	var sim := FactorySim.new()
	var c := sim.add_machine(1, "rain_collector", Vector3(0, 0, 0))
	var g := sim.add_machine(2, "garden", Vector3(4, 0, 0))
	var st := sim.add_machine(3, "storage", Vector3(8, 0, 0))
	assert_eq(sim.link_problem(1, 2), "", "빗물 받이 → 텃밭 연결 가능")
	sim.add_link(1, 2, 4.0)
	sim.add_link(2, 3, 4.0)
	sim.insert(g, "potato", 1)
	for i in 120:
		sim.tick(1.0, 1.0, 1.0)
	assert_gt(int(g.inputs.get("rain_water", 0)) + int(c.outputs.get("rain_water", 0)), 0, "빗물이 모였음")
	assert_gt(int(g.inputs.get("rain_water", 0)), 0, "빗물이 컨베이어로 텃밭에 들어감")
	for i in 900:
		sim.tick(1.0, 1.0, 0.0)
	assert_eq(int(st.inputs.get("potato", 0)), 4, "거둔 감자가 보관함으로 나감")


func test_state_roundtrip() -> void:
	var sim := FactorySim.new()
	var g := sim.add_machine(1, "garden", Vector3.ZERO)
	sim.insert(g, "potato", 3)
	sim.insert(g, "rain_water", 2)
	_run(sim, 100)
	var c := sim.add_machine(2, "rain_collector", Vector3(3, 0, 0))
	_run(sim, 50, 1.0)
	var sim2 := FactorySim.new()
	var g2 := sim2.add_machine(1, "garden", Vector3.ZERO)
	var c2 := sim2.add_machine(2, "rain_collector", Vector3(3, 0, 0))
	FactorySave.apply_machine_state(sim2, g2, FactorySave.machine_state(sim, g))
	FactorySave.apply_machine_state(sim2, c2, FactorySave.machine_state(sim, c))
	assert_true(g2.job, "심어 둔 상태 유지(제작법 없는 기계)")
	assert_almost(g2.progress, g.progress, 0.001)
	assert_almost(g2.fuel_left, g.fuel_left, 0.001, "물기 유지")
	assert_eq(g2.inputs, g.inputs)
	assert_eq(c2.outputs, c.outputs)
	assert_almost(c2.progress, c.progress, 0.001)


func test_cover_ray_and_live_weather() -> void:
	var col := _machine("rain_collector", Vector3(-3, 0, 4))
	var gar := _machine("garden", Vector3(3, 0, 4))
	await physics_frames(3)
	var mc := fs.sim.get_machine(col.piece_id)
	var mg := fs.sim.get_machine(gar.piece_id)
	assert_false(mc.covered, "하늘이 열려 있음(자기 몸은 무시)")
	assert_false(mg.covered)
	WorldTime.force_weather("rain")
	await physics_frames(5)
	assert_eq(mc.status, "collecting", "비가 오면 모음")
	assert_almost(fs.rain_now(), 1.0, 0.001)
	var roof := TestHelpers.make_box_body(Vector3(3, 0.2, 3), Vector3(-3, 3.0, 4), 16)
	arena.add_child(roof)
	await physics_frames(2)
	fs.ground.update_cover()
	await physics_frames(2)
	assert_true(mc.covered, "지붕 아래")
	assert_false(mg.covered, "다른 자리 텃밭은 열려 있음")
	assert_eq(mc.status, "covered")
	roof.queue_free()
	await physics_frames(2)
	fs.ground.update_cover()
	assert_false(mc.covered, "지붕을 치우면 다시 비를 받음")
	WorldTime.force_weather("clear")
	await physics_frames(3)
	assert_eq(mc.status, "waiting_rain")


func test_looks_follow_state() -> void:
	var col := _machine("rain_collector", Vector3(-3, 0, 4))
	var gar := _machine("garden", Vector3(3, 0, 4))
	await physics_frames(3)
	assert_true(col.collector_gauge != null, "빗물 받이 눈금")
	assert_eq(fs.crops.shown(gar.piece_id), {}, "심기 전에는 작물 없음")
	assert_false(col.collector_gauge.visible, "빈 통은 눈금 없음")
	var mg := fs.sim.get_machine(gar.piece_id)
	var mc := fs.sim.get_machine(col.piece_id)
	mg.job = true
	mg.crop = "potato"
	mg.sown = 1
	mg.progress = 360.0
	mg.fuel_left = 100.0
	mc.outputs["rain_water"] = 5
	await physics_frames(int(FactorySystem.FARM_LOOK_SEC * 60.0) + 3)
	assert_eq(fs.crops.shown(gar.piece_id), {"potato_grown": 6}, "반쯤 자란 감자 여섯 포기")
	assert_eq((gar.garden_soil.material_override as StandardMaterial3D).albedo_color, PieceFittings.SOIL_WET, "젖은 흙")
	assert_almost(col.collector_gauge.scale.y, 0.5, 0.01, "통 절반")
	assert_true(col.collector_gauge.visible)
	mg.progress = 700.0
	mg.fuel_left = 0.0
	mg.outputs["potato"] = 4
	await physics_frames(int(FactorySystem.FARM_LOOK_SEC * 60.0) + 3)
	assert_eq(fs.crops.shown(gar.piece_id), {"potato_ripe": 6, "potato_tuber": 4}, "다 자란 포기와 거둔 감자")
	assert_eq((gar.garden_soil.material_override as StandardMaterial3D).albedo_color, PieceFittings.SOIL_DRY, "마른 흙")
	assert_eq(FactoryLooks.lamp_color("growing"), FactoryLooks.lamp_color("working"), "자라는 중 = 초록 등")
	assert_eq(FactoryLooks.lamp_color("collecting"), FactoryLooks.lamp_color("working"), "모으는 중 = 초록 등")
	assert_true(FactoryLooks.lamp_color("thirsty") != FactoryLooks.lamp_color("working"), "물 부족은 초록 아님")


func test_rain_water_upset_and_boiled_safe() -> void:
	var chance := float(ItemDB.get_use_effects("rain_water")["upset"]["chance"])
	var st: SurvivalStats = player.stats
	st.hunger = 80.0
	st.thirst = 30.0
	player.inventory.add_item("rain_water", 2)
	player.inventory.add_item("boiled_water", 1)
	st.rng.seed = _seed_for(false, chance)
	assert_eq(GameCommands.items.request_use_slot(player, 0), "used")
	assert_almost(st.thirst, 70.0, 0.01, "배탈 없이 갈증 +40")
	assert_false(notes.has("배탈이 났습니다. 빗물은 모닥불에 끓여 마시세요"))
	st.thirst = 30.0
	st.rng.seed = _seed_for(true, chance)
	assert_eq(GameCommands.items.request_use_slot(player, 0), "used")
	assert_true(st.last_upset)
	assert_almost(st.thirst, 45.0, 0.01, "배탈: 갈증 +40 -25")
	assert_almost(st.hunger, 70.0, 0.01, "배탈: 허기 -10")
	assert_true(notes.has("배탈이 났습니다. 빗물은 모닥불에 끓여 마시세요"), "배탈 알림")
	st.thirst = 30.0
	st.hunger = 80.0
	st.rng.seed = _seed_for(true, chance)
	var slot := -1
	for i in player.inventory.slots.size():
		var s: Variant = player.inventory.get_slot(i)
		if s != null and s["id"] == "boiled_water":
			slot = i
	assert_eq(GameCommands.items.request_use_slot(player, slot), "used")
	assert_false(st.last_upset, "끓인 물은 배탈 없음")
	assert_almost(st.thirst, 70.0, 0.01)
	var s2 := SurvivalStats.new()
	s2.rng.seed = 12345
	var n := 0
	for i in 2000:
		s2.thirst = 10.0
		s2._upset_rest = 0.0
		s2.apply_effects(ItemDB.get_use_effects("rain_water"))
		n += 1 if s2.last_upset else 0
	assert_true(absf(n / 2000.0 - chance) < 0.04, "배탈 비율 %.3f (기대 %.2f)" % [n / 2000.0, chance])


func test_upset_does_not_repeat_right_away() -> void:
	var s := SurvivalStats.new()
	var river: Dictionary = s.cfg["river_water"].duplicate(true)
	river["upset"]["chance"] = 1.0
	s.thirst = 10.0
	s.hunger = 40.0
	for i in 4:
		s.apply_effects(river)
	assert_almost(s.hunger, 30.0, 0.01, "거푸 마셔도 한 번만 탈이 남")
	assert_almost(s.thirst, 90.0, 0.01)
	s.tick(SurvivalStats.UPSET_REST + 1.0, false)
	s.thirst = 10.0
	s.apply_effects(river)
	assert_true(s.last_upset, "쉰 뒤에는 다시 날 수 있음")


func test_campfire_boils_and_bakes() -> void:
	var sim := FactorySim.new()
	var fire := sim.add_machine(1, "campfire", Vector3.ZERO)
	assert_true(sim.set_recipe(fire, "boiled_water"))
	assert_eq(sim.insert(fire, "wood", 2), 2)
	assert_eq(sim.insert(fire, "rain_water", 2), 2)
	for i in 14:
		sim.tick(1.0)
	assert_eq(int(fire.outputs.get("boiled_water", 0)), 2, "빗물 2 → 끓인 물 2(6초씩)")
	assert_true(sim.set_recipe(fire, "baked_potato"))
	assert_eq(sim.insert(fire, "potato", 1), 1)
	for i in 10:
		sim.tick(1.0)
	assert_eq(int(fire.outputs.get("baked_potato", 0)), 1, "감자 → 구운 감자(8초)")


func test_panels_and_tech_lock() -> void:
	var gar := _machine("garden", Vector3(3, 0, 4))
	var col := _machine("rain_collector", Vector3(-3, 0, 4))
	await physics_frames(3)
	player.inventory.add_item("potato", 2)
	player.inventory.add_item("rain_water", 1)
	var info := fs.panel.panel_info(gar.piece_id, player.inventory)
	var text := "\n".join(info["lines"])
	assert_true(text.contains("상태: 씨앗 없음"), text)
	assert_true(text.contains("심을 수 있는 것: 감자, 당근 씨앗"), text)
	assert_true(text.contains("물기 0:00 남음"), text)
	var labels: Array = []
	for a: Dictionary in info["actions"]:
		labels.append(str(a["label"]))
	assert_true(labels.has("넣기 ▶ 감자 (가진 것 2)"), str(labels))
	assert_true(labels.has("넣기 ▶ 빗물 (가진 것 1)"), str(labels))
	fs.sim.insert(fs.sim.get_machine(gar.piece_id), "potato", 1)
	text = "\n".join(fs.panel.panel_info(gar.piece_id, player.inventory)["lines"])
	assert_true(text.contains("감자 1개를 심으면 12:00 뒤 감자 4개"), text)
	var cinfo := fs.panel.panel_info(col.piece_id, player.inventory)
	var ctext := "\n".join(cinfo["lines"])
	assert_true(ctext.contains("상태: 비 기다림"), ctext)
	assert_true(ctext.contains("비가 오는 동안 40초마다 빗물 1개"), ctext)
	for a: Dictionary in cinfo["actions"]:
		assert_false(str(a["label"]).begins_with("넣기"), "빗물 받이에는 넣기 없음")
	# 연구 잠금
	player.tech.start_new()
	player.inventory.add_item("wood", 40)
	player.inventory.add_item("stone", 10)
	player.inventory.add_item("scrap_metal", 5)
	player.inventory.add_item("cloth", 4)
	var r := GameCommands.build.request_place(player, "garden", _aim(ground, Vector3(-2, 0, 9)))
	assert_false(r["ok"], "연구 전에는 텃밭을 못 지음")
	assert_eq(str(r["reason"]), "연구 필요")
	assert_eq(player.tech.lock_reason("machines", "garden"), "농사와 물")
	assert_eq(player.tech.lock_reason("machines", "rain_collector"), "농사와 물")
	player.tech.unlock("fire")
	player.tech.unlock("farming")
	r = GameCommands.build.request_place(player, "garden", _aim(ground, Vector3(-2, 0, 9)))
	assert_true(r["ok"], "연구 뒤 텃밭 짓기: %s" % r["reason"])
	r = GameCommands.build.request_place(player, "rain_collector", _aim(ground, Vector3(2, 0, 9)))
	assert_true(r["ok"], "빗물 받이 짓기: %s" % r["reason"])
