extends TestCase
## 생존 진행 요소: 기술 연구·잠금, 작업대·모닥불, 새 소비 아이템, 첫 목표 안내.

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
	await physics_frames(20)


func after_each() -> void:
	if EventBus.notification.is_connected(_on_note):
		EventBus.notification.disconnect(_on_note)


func _on_note(text: String) -> void:
	notes.append(text)


func _last_note() -> String:
	return notes[-1] if not notes.is_empty() else ""


func _aim(collider: Object, pos: Vector3) -> Dictionary:
	return {"collider": collider, "position": pos, "normal": Vector3.UP}


## 시험 준비용 배치(기술·재료 확인 없이).
func _machine(type: String, pos: Vector3) -> StructurePiece:
	var ev := bs.placer.evaluate(type, _aim(ground, pos), Vector3(0, 0.3, 12), 0.0)
	if not ev["ok"]:
		_fail("%s 배치 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])


func _use(item: String) -> String:
	for i in player.inventory.slots.size():
		var s: Variant = player.inventory.get_slot(i)
		if s != null and s["id"] == item:
			return GameCommands.items.request_use_slot(player, i)
	return ""


func test_tech_and_objective_data_valid() -> void:
	assert_eq(TechDB.validate(), PackedStringArray(), "기술 데이터")
	assert_eq(Objectives.validate(), PackedStringArray(), "목표 데이터")
	assert_eq(TechDB.start_techs(), PackedStringArray(["basics"]))
	assert_eq(TechDB.unlocked_by("machines", "campfire"), "fire")
	assert_eq(TechDB.unlocked_by("tiers", "metal"), "metalwork")
	# 잘못된 데이터는 잡아낸다
	var saved := TechDB.techs.duplicate(true)
	var saved_order := TechDB.order.duplicate()
	TechDB.load_from_dict({"techs": [
		{"id": "a", "unlocks": {"recipes": ["bandage", "no_such_recipe"]}},
		{"id": "b", "requires": ["zzz"], "unlocks": {"recipes": ["bandage"]}},
	]})
	var errs := TechDB.validate()
	TechDB.load_from_dict(DataFiles.load_dict(TechDB.DEFAULT_PATH))
	assert_eq(TechDB.techs.size(), saved.size(), "원래 데이터로 복원")
	assert_eq(TechDB.order, saved_order)
	var text := "\n".join(errs)
	for want in ["no_such_recipe", "zzz", "두 기술이 해금", "어느 기술에도 없는 제작법 wood_club", "어느 기술에도 없는 기계 turret"]:
		assert_true(text.contains(want), "오류 '%s' 보고: %s" % [want, text])


func test_sandbox_default_unlocks_everything() -> void:
	assert_false(player.tech.enabled, "기본은 진행 요소 꺼짐(예전 세이브·시험)")
	for kind: String in TechDB.KINDS:
		for id in TechDB.order:
			for x: String in TechDB.get_tech(id)["unlocks"][kind]:
				assert_true(player.tech.is_unlocked(kind, x), "%s/%s" % [kind, x])
	player.inventory.add_item("scrap_metal", 4)
	assert_true(GameCommands.craft.request_craft(player, "pipe_weapon"), "샌드박스는 바로 제작")


func test_new_game_locks_and_crafting_gate() -> void:
	player.tech.start_new()
	assert_true(player.tech.enabled)
	assert_true(player.tech.has_tech("basics"))
	assert_false(player.tech.has_tech("weapon_craft"))
	player.inventory.add_item("scrap_metal", 10)
	player.inventory.add_item("wood", 10)
	player.inventory.add_item("stone", 10)
	assert_false(GameCommands.craft.request_craft(player, "pipe_weapon"), "잠긴 제작법")
	assert_eq(_last_note(), "연구 필요: 무기 제작")
	assert_eq(player.inventory.count_item("scrap_metal"), 10, "재료 그대로")
	assert_true(GameCommands.craft.request_craft(player, "stone_axe"), "기초 제작법")
	assert_eq(player.tech.lock_reason("machines", "turret"), "자동 방어")
	assert_eq(player.tech.lock_reason("pieces", "wall"), "")
	assert_eq(player.tech.lock_reason("tiers", "wood"), "", "기본 등급은 잠기지 않음")
	player.tech.unlock("weapon_craft")
	assert_true(GameCommands.craft.request_craft(player, "pipe_weapon"), "연구 후 제작")


func test_research_needs_workbench_cost_and_prerequisites() -> void:
	player.tech.start_new()
	player.inventory.add_item("scrap_metal", 30)
	player.inventory.add_item("wood", 30)
	player.inventory.add_item("stone", 30)
	assert_false(GameCommands.craft.request_research(player, "weapon_craft"), "작업대 없음")
	assert_eq(_last_note(), "작업대 근처에서 연구할 수 있습니다")
	var far := _machine("workbench", Vector3(0, 0, 4))
	await physics_frames(2)
	assert_true(far != null)
	assert_false(GameCommands.craft.request_research(player, "weapon_craft"), "작업대가 너무 멂(8m)")
	assert_eq(player.tech.research_block("metalwork"), "먼저 연구: 무기 제작")
	_machine("workbench", Vector3(2.5, 0, 12))
	await physics_frames(2)
	assert_false(GameCommands.craft.request_research(player, "metalwork"), "선행 기술 없음")
	assert_eq(_last_note(), "먼저 연구: 무기 제작")
	assert_eq(player.inventory.count_item("scrap_metal"), 30, "실패하면 재료 그대로")
	var got: Array[String] = []
	var on_tech := func(t: String) -> void: got.append(t)
	EventBus.tech_unlocked.connect(on_tech)
	assert_true(GameCommands.craft.request_research(player, "weapon_craft"), "작업대 옆 연구")
	EventBus.tech_unlocked.disconnect(on_tech)
	assert_eq(got, ["weapon_craft"] as Array[String], "신호")
	assert_true(_last_note().begins_with("연구 완료: 무기 제작"), _last_note())
	assert_eq(player.inventory.count_item("scrap_metal"), 24, "고철 6 사용")
	assert_eq(player.inventory.count_item("wood"), 20, "나무 10 사용")
	assert_false(GameCommands.craft.request_research(player, "weapon_craft"), "두 번 연구 안 됨")
	assert_eq(_last_note(), "이미 연구함")
	assert_true(GameCommands.craft.request_research(player, "metalwork"), "선행 기술 뒤에는 가능")
	assert_eq(player.inventory.count_item("scrap_metal"), 9)
	_machine("workbench_2", Vector3(-2.5, 0, 12))
	# 재료가 모자라면 실패하고 아무것도 쓰지 않는다
	assert_false(GameCommands.craft.request_research(player, "electric"), "철판 없음")
	assert_true(_last_note().begins_with("재료 부족"), _last_note())
	assert_eq(player.inventory.count_item("scrap_metal"), 9)
	assert_false(player.tech.has_tech("electric"))
	assert_false(GameCommands.craft.request_research(player, "nope"))
	assert_eq(_last_note(), "없는 기술")


func test_building_gates() -> void:
	player.tech.start_new()
	player.inventory.add_item("wood", 100)
	player.inventory.add_item("stone", 100)
	player.inventory.add_item("scrap_metal", 100)
	var r := GameCommands.build.request_place(player, "campfire", _aim(ground, Vector3(2, 0, 10)))
	assert_eq(r["reason"], "연구 필요", "모닥불 잠김")
	assert_eq(_last_note(), "연구 필요: 불 피우기")
	r = GameCommands.build.request_place(player, "spikes", _aim(ground, Vector3(2, 0, 10)))
	assert_eq(r["reason"], "연구 필요", "가시 울타리 잠김")
	assert_eq(player.inventory.count_item("wood"), 100, "재료 그대로")
	r = GameCommands.build.request_place(player, "workbench", _aim(ground, Vector3(2, 0, 10)))
	assert_true(r["ok"], "작업대는 처음부터: %s" % r["reason"])
	assert_eq(player.inventory.count_item("wood"), 80, "작업대 비용 나무 20")
	await physics_frames(2)
	# 돌 등급 강화는 방어 시설 연구 뒤
	var f := GameCommands.build.request_place(player, "foundation", _aim(ground, Vector3(-3, 0, 10)))
	assert_true(f["ok"], "토대: %s" % f["reason"])
	var piece: StructurePiece = f["piece"]
	assert_eq(piece.tier, "twig", "처음에는 잔가지")
	assert_true(GameCommands.build.request_upgrade(player, piece), "나무 강화는 처음부터")
	assert_false(GameCommands.build.request_upgrade(player, piece), "돌 강화 잠김")
	assert_eq(_last_note(), "연구 필요: 방어 시설")
	assert_eq(piece.tier, "wood")
	player.tech.unlock("fortify")
	assert_true(GameCommands.build.request_upgrade(player, piece), "연구 뒤 강화")
	assert_eq(piece.tier, "stone")
	assert_false(GameCommands.build.request_upgrade(player, piece), "철 강화 잠김")
	assert_eq(_last_note(), "연구 필요: 금속 가공")
	# 컨베이어 연결은 전기 설비 연구 뒤
	var s1 := _machine("storage", Vector3(-1.5, 0, 14.5))
	var s2 := _machine("storage", Vector3(1.5, 0, 14.5))
	await physics_frames(2)
	var link := GameCommands.machines.request_link(player, s1, s2)
	assert_eq(link["reason"], "연구 필요", "컨베이어 잠김")
	assert_eq(fs.sim.links.size(), 0)
	player.tech.unlock("electric")
	link = GameCommands.machines.request_link(player, s1, s2)
	assert_true(link["ok"], "연구 뒤 연결: %s" % link["reason"])
	# 건축 모드 메뉴와 미리보기도 잠김을 보여 준다
	var bm := player.build
	bm.set_active(true)
	bm.select_type("turret")
	var line := "\n".join(bm.status_lines())
	assert_true(line.contains("자동 포탑(잠김)"), line)
	assert_eq(bm.lock_reason("turret"), "자동 방어")
	bm.set_active(false)


func test_machine_recipes_respect_tech() -> void:
	player.tech.start_new()
	var asm := _machine("assembler", Vector3(2, 0, 10.5))
	await physics_frames(2)
	assert_false(GameCommands.machines.request_machine_recipe(player, asm, "first_aid_kit"), "잠긴 제작법")
	assert_eq(_last_note(), "연구 필요: 응급 처치")
	player.tech.unlock("automation")
	var m := fs.sim.get_machine(asm.piece_id)
	var info: Dictionary = fs.panel.panel_info(asm.piece_id, player.inventory, player.tech)
	assert_true(info["actions"].any(func(a: Dictionary) -> bool: return a.get("sub", "") == "recipes"), "제작법이 많으면 고르기 줄 하나")
	assert_false(info["actions"].any(func(a: Dictionary) -> bool: return a["kind"] == "recipe"), "바로 늘어놓지는 않음")
	var seen := {m.recipe: true}
	for a: Dictionary in fs.panel.recipe_actions(asm.piece_id, player.inventory, player.tech):
		seen[a["recipe"]] = true
		assert_true(player.tech.is_unlocked("recipes", a["recipe"]), "잠긴 %s는 목록에 없음" % a["recipe"])
	assert_true(GameCommands.machines.request_machine_recipe(player, asm, "stone_axe"), "한 번에 고름")
	assert_eq(m.recipe, "stone_axe")
	for want in ["ammo", "pistol_ammo", "shotgun_shell", "bandage", "stone_axe"]:
		assert_true(seen.has(want), "%s 목록에 포함" % want)
	for locked in ["first_aid_kit", "pipe_weapon", "barbed_bat"]:
		assert_false(seen.has(locked), "%s 건너뜀" % locked)


func test_tech_save_load_and_old_save() -> void:
	player.tech.start_new()
	player.tech.unlock("fire")
	player.objectives.start_new()
	player.objectives.step = 3
	var d := player.save_state()
	assert_eq(d["tech"], {"enabled": true, "unlocked": ["basics", "fire"], "blueprints": [], "paints": []})
	player.tech.unlock("fortify")
	player.objectives.step = 0
	player.load_state(d)
	assert_true(player.tech.enabled)
	assert_true(player.tech.has_tech("fire"))
	assert_false(player.tech.has_tech("fortify"), "저장 시점으로")
	assert_eq(player.objectives.step, 3)
	assert_true(player.objectives.active)
	# 이상한 값은 걸러낸다
	d["tech"] = {"enabled": true, "unlocked": ["fire", "no_such_tech"]}
	d["objectives"] = {"active": true, "step": 999}
	player.load_state(d)
	assert_false(player.tech.unlocked.has("no_such_tech"))
	assert_true(player.tech.has_tech("basics"), "시작 기술은 항상")
	assert_eq(player.objectives.step, Objectives.list().size(), "목표 단계 제한")
	# 예전 세이브(정보 없음)는 모두 해금, 안내 없음
	d.erase("tech")
	d.erase("objectives")
	player.load_state(d)
	assert_false(player.tech.enabled)
	assert_true(player.tech.is_unlocked("machines", "turret"))
	assert_false(player.objectives.active)
	assert_eq(player.objectives.display_text(), "")


func test_campfire_burns_cooks_and_warms() -> void:
	var fire := _machine("campfire", Vector3(0, 0, 10))
	await physics_frames(2)
	assert_true(fire != null and fire.is_machine(), "모닥불은 기계")
	assert_true(fire.fire_light != null and fire.fire_particles != null, "불빛·불꽃")
	var m := fs.sim.get_machine(fire.piece_id)
	assert_eq(m.recipe, "berry_jam", "기본 제작법")
	assert_true(fs.sim.accepts(m, "wood"), "연료")
	assert_true(fs.sim.accepts(m, "berries"), "조리 재료")
	assert_false(fs.sim.accepts(m, "stone"), "아무거나 받지 않음")
	assert_false(fs.sim.is_burning(m))
	assert_eq(fs.warmth_at(fire.global_position + Vector3(1, 0, 0)), 0.0, "불 없으면 온기 없음")
	player.inventory.add_item("wood", 2)
	player.inventory.add_item("berries", 5)
	assert_eq(GameCommands.machines.request_machine_insert(player, fire, "berries"), 5)
	await physics_frames(30)
	assert_eq(m.status, "no_fuel", "연료 없으면 조리 안 함")
	assert_false(fire.fittings.is_fire_on())
	assert_eq(GameCommands.machines.request_machine_insert(player, fire, "wood", 1), 1)
	await physics_frames(10)
	assert_true(fs.sim.is_burning(m), "불 붙음")
	assert_true(fire.fittings.is_fire_on(), "불 모양 켜짐")
	assert_gt(fs.warmth_at(fire.global_position + Vector3(1, 0, 0)), 17.0, "가까우면 최대 온기")
	var mid := fs.warmth_at(fire.global_position + Vector3(4, 0, 0))
	assert_true(mid > 0.0 and mid < 18.0, "멀수록 약함 %s" % mid)
	assert_eq(fs.warmth_at(fire.global_position + Vector3(6, 0, 0)), 0.0, "반경 밖")
	assert_eq(fs.warmth_at(fire.global_position + Vector3(1, 5, 0)), 0.0, "높이 차이 큼")
	assert_gt(player.senses.warmth(), 0.0, "플레이어(2m)가 온기 받음")
	await physics_frames(int(8.5 * 60))
	assert_eq(int(m.outputs.get("berry_jam", 0)), 1, "8초 뒤 잼 완성")
	var lines := "\n".join(fs.panel.panel_info(fire.piece_id, player.inventory)["lines"])
	assert_true(lines.contains("온기: 불이 타는 동안 반경 5m"), lines)
	# 나무 1개 = 40초. 다 타면 꺼진다
	await physics_frames(int(33 * 60))
	assert_false(fs.sim.is_burning(m), "연료 다 탐")
	assert_false(fire.fittings.is_fire_on(), "불 꺼짐")
	assert_eq(m.status, "no_fuel")
	assert_eq(player.senses.warmth(), 0.0)


func test_campfire_off_switch_stops_fire() -> void:
	var fire := _machine("campfire", Vector3(0, 0, 10))
	await physics_frames(2)
	var m := fs.sim.get_machine(fire.piece_id)
	fs.sim.insert(m, "wood", 3)
	await physics_frames(5)
	assert_true(fs.sim.is_burning(m))
	assert_true(GameCommands.machines.request_machine_toggle(player, fire))
	await physics_frames(5)
	assert_false(fs.sim.is_burning(m), "끄면 불 꺼짐")
	assert_false(fire.fittings.is_fire_on())
	var left := m.fuel_left
	await physics_frames(60)
	assert_eq(m.fuel_left, left, "꺼진 동안 연료 안 탐")


func test_campfire_warmth_raises_body_temperature() -> void:
	var keep_hour := WorldTime.hour
	var keep_weather := WorldTime.weather
	WorldTime.hour = 2.0  # 추운 밤
	WorldTime.force_weather("clear")
	var ambient := WorldTime.ambient_temperature()
	assert_lt(ambient, 12.0, "밤 기온은 쾌적 범위 아래")
	# 불 없이 균형인 체온에서 시작 → 모닥불 온기로만 오를 수 있다
	var st := player.stats
	st.body_temp = st.target_body_temp(ambient, false, false)
	await physics_frames(120)
	var steady := st.body_temp
	var fire := _machine("campfire", Vector3(0, 0, 10.5))
	await physics_frames(2)
	fs.sim.insert(fs.sim.get_machine(fire.piece_id), "wood", 5)
	await physics_frames(10)
	assert_gt(player.senses.warmth(), 15.0)
	await physics_frames(600)
	assert_gt(st.body_temp, steady + 0.1, "모닥불 곁에서 체온 오름 (기온 %.1f°C)" % ambient)
	WorldTime.hour = keep_hour
	WorldTime.force_weather(keep_weather)


func test_new_consumables() -> void:
	var st := player.stats
	st.health = 30.0
	st.bleeding = true
	player.inventory.add_item("first_aid_kit", 1)
	assert_eq(_use("first_aid_kit"), "used")
	assert_almost(st.health, 75.0, 0.01, "구급상자 +45")
	assert_false(st.bleeding, "출혈 멈춤")
	st.health = 50.0
	player.inventory.add_item("painkillers", 1)
	_use("painkillers")
	assert_almost(st.health, 70.0, 0.01, "진통제 +20")
	st.stamina = 10.0
	st.hunger = 40.0
	player.inventory.add_item("energy_bar", 1)
	_use("energy_bar")
	assert_almost(st.stamina, 50.0, 0.01, "에너지 바 기력 +40")
	assert_almost(st.hunger, 60.0, 0.01, "에너지 바 배고픔 +20")
	st.body_temp = 35.0
	st.hunger = 20.0
	player.inventory.add_item("hot_canned_food", 1)
	_use("hot_canned_food")
	assert_almost(st.body_temp, 36.0, 0.01, "데운 통조림 체온 +1")
	assert_almost(st.hunger, 65.0, 0.01)
	st.body_temp = 37.4
	player.inventory.add_item("hot_canned_food", 1)
	_use("hot_canned_food")
	assert_almost(st.body_temp, 37.5, 0.01, "정상 체온 +0.5까지만")
	player.inventory.add_item("berry_jam", 1)
	st.hunger = 10.0
	_use("berry_jam")
	assert_almost(st.hunger, 38.0, 0.01, "잼 +28")
	# 새 아이템은 얻을 길이 있다(제작 또는 파밍)
	var loot := FileAccess.get_file_as_string("res://data/loot.json")
	for id in ["painkillers", "first_aid_kit", "energy_bar"]:
		assert_true(loot.contains("\"%s\"" % id), "%s 파밍" % id)
	for id in ["first_aid_kit", "berry_jam", "hot_canned_food"]:
		assert_false(CraftingDB.get_recipe(id).is_empty(), "%s 제작법" % id)


func test_objectives_flow_and_hud() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(1)
	assert_eq(hud.get_objective_text(), "", "안내 꺼짐이 기본")
	player.tech.start_new()
	player.objectives.start_new()
	var obj := player.objectives
	assert_eq(obj.step, 0)
	assert_true(hud.get_objective_text().begins_with("첫날 1/10: 나무 5개 모으기 (0/5)"), hud.get_objective_text())
	player.inventory.add_item("wood", 3)
	assert_true(hud.get_objective_text().contains("(3/5)"), "개수 갱신: " + hud.get_objective_text())
	player.inventory.add_item("wood", 30)
	assert_eq(obj.step, 1, "나무 모음")
	assert_eq(notes.has("목표 완료: 나무 5개 모으기"), true)
	player.inventory.add_item("stone", 20)
	assert_eq(obj.step, 2, "돌 모음")
	EventBus.structure_built.emit("wall")
	assert_eq(obj.step, 2, "다른 목표 사건은 무시")
	player.inventory.add_item("cloth", 2)
	GameCommands.craft.request_craft(player, "bandage")
	assert_eq(obj.step, 2, "다른 제작법은 무시")
	assert_true(GameCommands.craft.request_craft(player, "stone_axe"))
	assert_eq(obj.step, 3, "돌도끼 만듦")
	GameCommands.items.request_equip(player, "stone_axe")
	assert_eq(obj.step, 4, "돌도끼 듦")
	assert_true(GameCommands.craft.request_craft(player, "building_plan"))
	assert_eq(obj.step, 5, "설계도 만듦")
	EventBus.container_looted.emit()
	assert_eq(obj.step, 6, "가구 뒤짐")
	EventBus.structure_built.emit("foundation")
	assert_eq(obj.step, 6, "다른 건축물은 무시")
	var r := GameCommands.build.request_place(player, "workbench", _aim(ground, Vector3(2, 0, 11)))
	assert_true(r["ok"], r["reason"])
	assert_eq(obj.step, 7, "작업대 지음")
	player.inventory.add_item("wood", 20)
	player.inventory.add_item("stone", 20)
	assert_true(GameCommands.craft.request_research(player, "fire"), _last_note())
	assert_eq(obj.step, 8, "연구함")
	await physics_frames(2)
	r = GameCommands.build.request_place(player, "campfire", _aim(ground, Vector3(-2, 0, 10)))
	assert_true(r["ok"], r["reason"])
	assert_eq(obj.step, 9, "모닥불 지음")
	EventBus.structure_built.emit("wall")
	assert_eq(obj.step, 10)
	assert_false(obj.is_finished(), "첫날 다음 장이 이어짐")
	assert_true(notes.has("기지 발전: '첫날' 완료"), "%s" % [notes])
	assert_true(hud.get_objective_text().begins_with("내 집 1/6: 문 달기"), hud.get_objective_text())
	obj.from_dict({"active": true, "step": 10, "id": ""})
	assert_eq(obj.current()["id"], "door", "v0.59에서 다 끝낸 저장은 새 목표로 이어짐")
	obj.step = Objectives.list().size()
	EventBus.objective_changed.emit()
	assert_true(obj.is_finished(), "모두 끝")
	assert_eq(hud.get_objective_text(), "목표 완료! 이제 자유롭게 살아남으세요")
	var d := obj.to_dict()
	assert_eq(d, {"active": true, "step": Objectives.list().size(), "id": ""})
	# 하던 목표를 이름으로 이어 간다. 예전 저장(이름 없음)은 '설계도 만들기'가 끼어든 만큼 밀어 준다
	obj.from_dict({"active": true, "step": 2, "id": "research"})
	assert_eq(obj.current()["id"], "research")
	obj.from_dict(d)
	assert_true(obj.is_finished())
	obj.from_dict({"active": true, "step": 5})
	assert_eq(obj.current()["id"], "workbench", "v0.32 저장의 6번째 = 작업대")
	obj.from_dict({"active": true, "step": 3})
	assert_eq(obj.current()["id"], "equip")


func test_loot_emits_looted_event() -> void:
	var lc: LootContainer = load("res://game/world/loot_container.gd").new()
	lc.kind = "kitchen"
	lc.loot_seed = 1
	arena.add_child(lc)
	lc.global_position = player.global_position + Vector3(0, 0.5, -1)
	var hits := [0]
	var cb := func() -> void: hits[0] += 1
	EventBus.container_looted.connect(cb)
	GameCommands.gather.request_loot(player, lc)
	EventBus.container_looted.disconnect(cb)
	assert_eq(hits[0], 1, "뒤지면 신호")


func test_research_panel_in_crafting_window() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(1)
	hud.set_crafting_open(true)
	assert_false(hud._research_list.visible, "샌드박스는 연구 목록 없음")
	assert_true(hud.get_research_lines().is_empty())
	hud.set_crafting_open(false)
	player.tech.start_new()
	hud.set_crafting_open(true)
	assert_false(hud._research_list.visible, "맨손으로 열면 제작부터")
	hud._craft_panel.show_tab(true)
	assert_true(hud._research_list.visible)
	var lines: PackedStringArray = hud.get_research_lines()
	assert_eq(lines.size(), TechDB.order.size() - 1 + BlueprintDB.all().size(), "시작 기술 빼고 모두 + 뜯어보기")
	assert_true(lines[0].begins_with("[작업대 근처에서] 불 피우기"), lines[0])
	var craft := "\n".join(hud.get_crafting_lines())
	assert_true(craft.contains("쇠파이프") and craft.contains("[연구 필요: 무기 제작]"), craft)
	hud.set_crafting_open(false)
	_machine("workbench", Vector3(2, 0, 11))
	await physics_frames(2)
	player.inventory.add_item("wood", 10)
	player.inventory.add_item("stone", 10)
	hud.set_crafting_open(true)
	lines = hud.get_research_lines()
	assert_true(lines[0].contains("작업대 키우기"), lines[0])
	assert_true(lines[1].contains("[연구 가능]"), lines[1])
	var metal := ""
	for l in lines:
		if l.contains(" 금속 가공  ←"):
			metal = l
	assert_true(metal.contains("[먼저 연구: 무기 제작]"), metal)
	player.tech.start_new()
	player.objectives.start_new()
	hud.update_ui_blocking()
	assert_false(hud._objective_box.visible, "창이 열리면 목표 문구 숨김(겹침 방지)")
	hud._on_research_activated(1)
	assert_true(player.tech.has_tech("fire"), "목록에서 연구")
	lines = hud.get_research_lines()
	assert_true(lines[lines.size() - 1 - BlueprintDB.all().size()].begins_with("[완료] 불 피우기"), "끝난 연구는 맨 뒤")
	hud.set_crafting_open(false)
	assert_true(hud._objective_box.visible, "창을 닫으면 다시 보임")


func test_new_game_flag_turns_on_progression() -> void:
	# 월드 생성은 무거우므로, 트리에 넣은 뒤 스크립트를 붙여 _ready 없이 새 게임 함수만 확인
	var world := Node3D.new()
	var p: Player = load(TestHelpers.PLAYER_SCENE).instantiate()
	p.use_device_input = false
	p.name = "Player"
	world.add_child(p)
	add_child(world)
	world.set_script(load("res://game/world/open_world.gd"))
	world.start_new_game()
	assert_true(p.tech.enabled, "기술 진행 켜짐")
	assert_eq(p.tech.unlocked.keys(), ["basics"])
	assert_true(p.objectives.active, "목표 안내")
	world.queue_free()
	await process_frames(1)
	# 메뉴: 새 게임은 표시를 켜고, 이어하기는 끈다
	var src := FileAccess.get_file_as_string("res://game/ui/main_menu.gd")
	assert_true(src.contains("SaveSystem.pending_new_game = true"), "새 게임 표시")
	assert_true(src.contains("SaveSystem.pending_new_game = false"), "이어하기는 끔")


func test_models_for_new_machines() -> void:
	for t in ["workbench", "campfire"]:
		assert_false(ModelLibrary.machine_parts(t).is_empty(), "%s 모델" % t)


func test_build_ghost_shows_locked() -> void:
	player.tech.start_new()
	var bm := player.build
	bm.set_active(true)
	player.head.rotation.x = -0.42  # 약 3.5m 앞 바닥
	bm.select_type("foundation")
	await physics_frames(3)
	assert_true(bm.last_eval.get("ok", false), "기초 부품은 가능: %s" % bm.last_eval.get("reason"))
	bm.select_type("campfire")
	await physics_frames(3)
	assert_false(bm.last_eval.get("ok", true), "잠긴 기계는 빨강")
	assert_eq(bm.last_eval.get("reason"), "연구 필요: 불 피우기")
	var r := bm.place_now()
	assert_false(r["ok"], "놓을 수 없음")
	player.tech.unlock("fire")
	await physics_frames(3)
	assert_true(bm.last_eval.get("ok", false), "연구 뒤 가능: %s" % bm.last_eval.get("reason"))
	bm.set_active(false)


func test_objectives_count_things_done_early() -> void:
	player.tech.start_new()
	player.objectives.start_new()
	var obj := player.objectives
	_machine("workbench", Vector3(2, 0, 10.5))  # 목표보다 먼저 지어 둠
	player.tech.unlock("fire")  # 먼저 연구해 둠
	player.inventory.add_item("stone_axe", 1)  # 주운 돌도끼
	player.inventory.add_item("wood", 5)
	assert_eq(obj.step, 1)
	player.inventory.add_item("stone", 3)
	assert_eq(obj.step, 3, "돌 모으기 뒤 이미 가진 돌도끼로 '만들기'도 인정")
	GameCommands.items.request_equip(player, "stone_axe")
	assert_eq(obj.step, 4)
	player.inventory.add_item("building_plan", 1)
	assert_eq(obj.step, 5, "가진 설계도도 인정")
	EventBus.container_looted.emit()
	assert_eq(obj.step, 8, "이미 지은 작업대·이미 한 연구는 건너뜀")
	assert_true(obj.display_text().contains("모닥불"), obj.display_text())


func test_workbench_interaction_opens_crafting() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	var bench := _machine("workbench", Vector3(1.5, 0, 10.5))
	await process_frames(1)
	assert_eq(bench.get_interaction_prompt(), "[E] 작업대 · 제작·연구")
	bench.interact(player)
	assert_true(hud.crafting_open, "작업대 E = 제작·연구 창")
	assert_false(hud.machine_open, "기계 창은 열지 않음")
	hud.set_crafting_open(false)


# ---------------------------------------------------------------- 곁가지 목표(v0.73): 낚시·차·앞바다

func _at_goal(id: String) -> Objectives:
	player.objectives.from_dict({"active": true, "step": 0, "id": id})
	player.objectives._check_state()
	return player.objectives


func test_side_goals_can_be_passed_by() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(1)
	var obj := _at_goal("fish")
	assert_eq(obj.current()["id"], "fish")
	assert_eq(obj.way_on, "gears", "이 시험장에는 볼거리·생존자가 없어 그다음 목표")
	assert_true(hud.get_objective_text().contains("건너뛰어도 됨. 다음: 톱니바퀴 4개 찾기"), hud.get_objective_text())
	player.inventory.add_item("gear", 4)
	assert_eq(obj.current()["id"], "bench2", "낚시를 안 하고 다음 목표를 이루면 지나감")
	assert_false(notes.has("목표 완료: 물고기 한 마리 낚기"), "안 한 것을 했다고 하지 않음")


func test_side_goal_done_and_saved() -> void:
	player.inventory.add_item("gear", 4)
	var obj := _at_goal("fish")
	assert_eq(obj.current()["id"], "fish", "다음 목표를 미리 이루었어도 새 기능은 한 번 알려 줌")
	assert_eq(obj.way_on, "bench2")
	var d := obj.to_dict()
	player.objectives.from_dict(d)
	assert_eq(obj.way_on, "bench2", "불러와도 그대로")
	player.inventory.add_item("trout", 1)
	assert_true(notes.has("목표 완료: 물고기 한 마리 낚기"), str(notes))
	assert_eq(obj.current()["id"], "bench2")


func test_side_goal_passed_by_building() -> void:
	var obj := _at_goal("sea")
	assert_eq(obj.current()["id"], "circuits", "앞바다가 없는 월드에서는 안 나옴")
	obj = _at_goal("fish")
	obj.way_on = "power"
	EventBus.structure_built.emit("solar_panel")
	assert_eq(obj.current()["id"], "drill", "짓기 목표도 먼저 이루면 지나감")
