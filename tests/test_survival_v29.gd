extends TestCase
## v0.29: 좀비 물림 감염(항생제), 피로·침대 수면(시간 건너뛰기), 무기·도구 내구도(수리 도구·보관함·컨베이어·저장).

var arena: Node3D
var ground: Node
var player: Player
var spawner: ZombieSpawner
var bs: BuildingSystem
var fs: FactorySystem
var notes: Array[String] = []
var _saved_time := {}


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	ground = (a["region"] as Node).get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	var dp: Node3D = load("res://game/world/dynamic_pickups.gd").new()
	arena.add_child(dp)
	_saved_time = {"hour": WorldTime.hour, "day": WorldTime.day}
	WorldTime.force_weather("clear")
	notes.clear()
	EventBus.notification.connect(_on_note)
	await physics_frames(10)


func after_each() -> void:
	if EventBus.notification.is_connected(_on_note):
		EventBus.notification.disconnect(_on_note)
	WorldTime.day = int(_saved_time["day"])
	WorldTime.set_hour(float(_saved_time["hour"]))
	WorldTime.force_weather("clear")


func _on_note(text: String) -> void:
	notes.append(text)


func _noted(part: String) -> bool:
	for n in notes:
		if n.contains(part):
			return true
	return false


func _place(type: String, pos: Vector3) -> StructurePiece:
	var ev := bs.placer.evaluate(type, {"collider": ground, "position": pos, "normal": Vector3.UP}, pos + Vector3(0, 0.3, 4), 0.0)
	if not ev["ok"]:
		_fail("%s 배치 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])


func _arm(id: String) -> int:
	player.inventory.add_item(id, 1)
	GameCommands.items.request_equip(player, id)
	return player.inventory.first_slot_of(id)


func _zombie_at(dist: float, type := "walker") -> Zombie:
	var z := spawner.spawn(type, Vector3(0, 0, -dist), 99)
	z.face(z.global_position + Vector3(0, 0, -1))
	return z


# --- 데이터 ---

func test_data_v29() -> void:
	assert_eq(ItemDB.load_errors, PackedStringArray(), "아이템 데이터 오류 없음")
	assert_eq(TechDB.validate(), PackedStringArray(), "기술 데이터")
	for id: String in ItemDB.get_all_ids():
		var usable := not ItemDB.get_weapon(id).is_empty() or not ItemDB.get_tool(id).is_empty() or ItemDB.is_gun(id) or not ItemDB.get_bow(id).is_empty() or not ItemDB.get_wear(id).is_empty() or FishingDB.is_rod(id)
		assert_eq(ItemDB.has_durability(id), usable, id + ": 무기·도구·총·활·입는 것·낚싯대만 내구도")
		if usable:
			assert_eq(ItemDB.get_max_stack(id), 1, id + " 한 칸에 하나")
	assert_eq(int(ItemDB.get_use_effects("antibiotics").get("cure_infection", 0)), 50)
	assert_gt(float(ItemDB.get_use_effects("first_aid_kit").get("cure_infection", 0)), 0.0, "구급상자도 감염을 조금 낮춤")
	assert_lt(float(ItemDB.get_use_effects("energy_bar").get("fatigue", 0)), 0.0, "에너지 바는 피로를 조금 덜어 줌")
	assert_true(ItemDB.get_use_effects("repair_kit").has("repair"))
	assert_eq(TechDB.unlocked_by("machines", "bed"), "basics", "침대는 처음부터")
	assert_eq(TechDB.unlocked_by("recipes", "repair_kit"), "weapon_craft")
	assert_true(StructureDB.machine_menu.has("bed"))
	assert_true(bool(MachineDB.get_def("bed").get("bed", false)))
	for t: String in ["walker", "runner", "brute", "screamer"]:
		assert_gt(float(ZombieDB.get_type(t).get("infect_chance", 0.0)), 0.0, t + " 물면 감염 확률")
	assert_eq(float(ZombieDB.get_type("bloater").get("infect_chance", 0.0)), 0.0, "자폭꾼은 물지 않음")
	var src := {"antibiotics": false, "repair_kit": false}
	for table: String in ["medicine", "store", "tools", "car"]:
		for e: Dictionary in LootDB.table_entries(table):
			if src.has(str(e["item"])):
				src[str(e["item"])] = true
	assert_eq(src, {"antibiotics": true, "repair_kit": true}, "상자에서 나옴")
	var trades := {"medic": "antibiotics", "mechanic": "repair_kit"}
	for role: String in trades:
		var found := false
		for o: Dictionary in SurvivorDB.role(role)["offers"]:
			found = found or (o["get"] as Dictionary).has(trades[role])
		assert_true(found, "%s에게 %s 교환" % [role, trades[role]])


# --- 감염 ---

func test_infection_progress_and_cure() -> void:
	var s := SurvivalStats.new()
	var ic: Dictionary = s.cfg["infection"]
	assert_false(s.is_infected())
	s.take_damage(5.0, false, true)
	assert_almost(s.infection, float(ic["start"]), 0.001, "처음 물림")
	s.take_damage(5.0, false, true)
	assert_almost(s.infection, float(ic["start"]) + float(ic["rebite_add"]), 0.001, "또 물리면 더 심해짐")
	s.tick(10.0, false)
	assert_almost(s.infection, float(ic["start"]) + float(ic["rebite_add"]) + 10.0 * float(ic["growth_per_sec"]), 0.001, "시간이 지나면 진행")
	assert_false(s.is_fevered())
	var normal := s.target_body_temp(20.0, false, false)
	s.infection = float(ic["fever_at"])
	assert_true(s.is_fevered())
	assert_almost(s.target_body_temp(20.0, false, false), normal + float(ic["fever_temp_c"]), 0.001, "열이 남")
	assert_false(s.can_regen_health(), "열이 나면 체력 회복 멈춤")
	s.body_temp = 39.0
	assert_true(s.is_hot(), "열 → 더움 → 갈증 증가")
	# 단계별 체력 감소
	s.reset()
	s.infection = float(ic["drain_at"]) + 1.0
	s.tick(10.0, false)
	assert_almost(s.health, 100.0 - 10.0 * float(ic["drain_per_sec"]), 0.01, "50 이상: 천천히 체력 감소")
	s.reset()
	s.infection = float(ic["severe_at"]) + 1.0
	assert_almost(s.speed_multiplier(), float(ic["severe_speed_multiplier"]), 0.001, "위독: 느려짐")
	s.tick(10.0, false)
	assert_almost(s.health, 100.0 - 10.0 * float(ic["severe_drain_per_sec"]), 0.01)
	s.reset()
	s.infection = 100.0
	assert_almost(s.infection_drain(), float(ic["terminal_drain_per_sec"]), 0.001)
	for i in 200:
		s.tick(1.0, false)
	assert_true(s.dead, "치료하지 않으면 죽음")
	# 항생제
	s.reset()
	assert_false(s.apply_effects(ItemDB.get_use_effects("antibiotics")), "감염이 없으면 항생제를 쓰지 않음")
	s.infection = 60.0
	assert_true(s.apply_effects(ItemDB.get_use_effects("antibiotics")))
	assert_almost(s.infection, 10.0, 0.001)
	assert_true(s.apply_effects(ItemDB.get_use_effects("antibiotics")))
	assert_eq(s.infection, 0.0, "다 나음")
	assert_false(s.is_infected())
	s.tick(100.0, false)
	assert_eq(s.infection, 0.0, "나으면 더 진행하지 않음")


func test_antibiotics_from_inventory() -> void:
	player.inventory.add_item("antibiotics", 2)
	var slot := player.inventory.first_slot_of("antibiotics")
	assert_eq(GameCommands.items.request_use_slot(player, slot), "", "감염 없으면 안 먹음")
	assert_eq(player.inventory.count_item("antibiotics"), 2)
	player.stats.infect()
	assert_eq(GameCommands.items.request_use_slot(player, slot), "used")
	assert_eq(player.inventory.count_item("antibiotics"), 1)
	assert_false(player.stats.is_infected())


func test_zombie_bite_can_infect() -> void:
	var z := spawner.spawn("brute", Vector3(0, 0, -1.5), 5)
	z.cfg = z.cfg.duplicate()
	z.cfg["infect_chance"] = 1.0
	z.cfg["bleed_chance"] = 0.0
	z.face(player.global_position)
	for i in 200:
		await get_tree().physics_frame
		if player.stats.is_infected():
			break
	assert_true(player.stats.is_infected(), "감염 확률 100%면 감염")
	assert_false(player.stats.bleeding, "출혈과 따로 굴림")
	assert_true(_noted("감염"), "감염 알림")


func test_zombie_bite_no_infect_when_zero() -> void:
	var z := spawner.spawn("brute", Vector3(0, 0, -1.5), 5)
	z.cfg = z.cfg.duplicate()
	z.cfg["infect_chance"] = 0.0
	z.face(player.global_position)
	var hp := player.stats.health
	for i in 200:
		await get_tree().physics_frame
		if player.stats.health < hp:
			break
	assert_lt(player.stats.health, hp, "공격은 받음")
	assert_false(player.stats.is_infected(), "확률 0이면 감염 안 됨")


# --- 피로 ---

func test_fatigue_rates_and_effects() -> void:
	var s := SurvivalStats.new()
	var fc: Dictionary = s.cfg["fatigue"]
	s.tick(100.0, false)
	assert_almost(s.fatigue, 100.0 * float(fc["per_sec"]), 0.001, "깨어 있으면 쌓임")
	var f0 := s.fatigue
	s.tick(10.0, true)
	assert_almost(s.fatigue, f0 + 10.0 * float(fc["per_sec"]) * float(fc["sprint_multiplier"]), 0.001, "달리면 더 빨리")
	# 스태미나 회복
	var regen := float(s.cfg["stamina"]["regen_per_sec"])
	for case: Array in [[0.0, 1.0], [float(fc["tired_at"]), float(fc["tired_stamina_regen_multiplier"])], [float(fc["exhausted_at"]), float(fc["exhausted_stamina_regen_multiplier"])]]:
		s.reset()
		s.fatigue = case[0]
		s.stamina = 0.0
		s.tick(1.0, false)
		assert_almost(s.stamina, regen * float(case[1]), 0.01, "피로 %d: 스태미나 회복 배율" % int(case[0]))
	s.reset()
	s.fatigue = float(fc["exhausted_at"])
	assert_true(s.is_exhausted())
	assert_almost(s.speed_multiplier(), float(fc["exhausted_speed_multiplier"]), 0.001, "기진맥진: 느려짐")
	assert_false(s.can_regen_health(), "기진맥진: 체력 회복 없음")
	s.fatigue = 100.0
	s.tick(10.0, false)
	assert_eq(s.fatigue, 100.0, "최대 100")
	assert_eq(s.health, 100.0, "피로만으로는 죽지 않음")
	assert_true(s.apply_effects(ItemDB.get_use_effects("energy_bar")))
	assert_almost(s.fatigue, 90.0, 0.001, "에너지 바 피로 -10")
	# 저장
	s.infection = 33.0
	var d := s.to_dict()
	var s2 := SurvivalStats.new()
	s2.from_dict(d)
	assert_almost(s2.fatigue, 90.0, 0.001)
	assert_almost(s2.infection, 33.0, 0.001)
	d.erase("fatigue")
	d.erase("infection")
	s2.from_dict(d)
	assert_eq([s2.fatigue, s2.infection], [0.0, 0.0], "예전 저장은 0")


# --- 잠 ---

func test_sleep_on_bed_skips_time() -> void:
	var bed := _place("bed", Vector3(0, 0, -2))
	var garden := _place("garden", Vector3(5, 0, -6))
	await physics_frames(2)
	var gm: FactorySim.Machine = fs.sim.get_machine(garden.piece_id)
	fs.sim.insert(gm, "potato", 1)
	fs.sim.insert(gm, "boiled_water", 2)
	fs.sim.tick(1.0, 1.0, 0.0)
	assert_true(gm.job, "감자를 심음")
	var p0 := gm.progress
	assert_true(bed.get_interaction_prompt().contains("잠자기"))
	WorldTime.day = 2
	WorldTime.set_hour(23.5)
	var st := player.stats
	st.fatigue = 90.0
	st.infection = 10.0
	var h0 := st.hunger
	var t0 := st.thirst
	var fc: Dictionary = st.cfg["fatigue"]
	var r := GameCommands.rest.request_sleep(player, bed)
	assert_true(r["slept"])
	assert_eq(r["reason"], "rested")
	var sec := 90.0 / float(fc["sleep_recover_per_sec"])
	var hours := sec * 24.0 / float(WorldTime.cfg["time"]["day_length_sec"])
	assert_almost(float(r["hours"]), hours, 0.05, "피로 90이 풀릴 때까지")
	assert_eq(st.fatigue, 0.0)
	assert_eq(WorldTime.day, 3, "자정을 넘김")
	assert_almost(WorldTime.hour, fmod(23.5 + hours, 24.0), 0.05)
	assert_almost(st.hunger, h0 - sec * float(st.cfg["hunger"]["decay_per_sec"]) * float(fc["sleep_hunger_multiplier"]), 0.1, "자는 동안 허기는 천천히")
	assert_almost(st.thirst, t0 - sec * float(st.cfg["thirst"]["decay_per_sec"]) * float(fc["sleep_thirst_multiplier"]), 0.1)
	assert_almost(st.infection, 10.0 + sec * float(st.cfg["infection"]["growth_per_sec"]), 0.1, "감염은 자는 동안에도 진행")
	assert_almost(gm.progress, p0 + sec, 2.0, "자는 동안 텃밭도 자람")
	assert_true(_noted("잤습니다"))


func test_sleep_lasts_until_morning() -> void:
	var bed := _place("bed", Vector3(0, 0, -2))
	await physics_frames(2)
	WorldTime.day = 1
	WorldTime.set_hour(21.0)
	player.stats.fatigue = 50.0  # 네 시간이면 다 풀린다
	var r := GameCommands.rest.request_sleep(player, bed)
	assert_eq(r["reason"], "rested")
	assert_false(WorldTime.is_night(), "한밤중에 깨우지 않음")
	assert_almost(WorldTime.hour, float(WorldTime.cfg["time"]["night_end_hour"]), 0.1, "날이 밝자마자 깸")
	assert_eq(WorldTime.day, 2)
	WorldTime.set_hour(2.0)
	player.stats.fatigue = 5.0
	assert_true(GameCommands.rest.request_sleep(player, bed)["slept"], "졸리지 않아도 밤은 넘길 수 있음")
	assert_false(WorldTime.is_night())


func test_sleep_refused() -> void:
	var bed := _place("bed", Vector3(0, 0, -2))
	await physics_frames(2)
	WorldTime.set_hour(12.0)
	var h0 := WorldTime.hour
	player.stats.fatigue = 10.0
	var r := GameCommands.rest.request_sleep(player, bed)
	assert_false(r["slept"])
	assert_eq(r["reason"], "not_tired")
	assert_true(_noted("졸리지"))
	player.stats.fatigue = 70.0
	spawner.spawn("walker", Vector3(8, 0, 0), 3)
	await physics_frames(2)
	r = GameCommands.rest.request_sleep(player, bed)
	assert_eq(r["reason"], "zombies", "좀비가 가까우면 못 잠")
	spawner.despawn_all()
	await physics_frames(2)
	var rd := RaidDirector.new()
	rd.enabled = false
	arena.add_child(rd)
	rd.active = true
	r = GameCommands.rest.request_sleep(player, bed)
	assert_eq(r["reason"], "raid", "습격 중엔 못 잠")
	rd.active = false
	assert_almost(WorldTime.hour, h0, 0.01, "못 자면 시간이 안 감")
	player.global_position = Vector3(0, 0.3, 12)
	await physics_frames(2)
	r = GameCommands.rest.request_sleep(player, bed)
	assert_false(r["slept"], "멀면 못 잠")
	assert_almost(player.stats.fatigue, 70.0, 0.1, "못 자면 피로 그대로")


func test_sleep_wakes_for_raid_and_hurt() -> void:
	var bed := _place("bed", Vector3(0, 0, -2))
	await physics_frames(2)
	var rd := RaidDirector.new()
	rd.enabled = false
	arena.add_child(rd)
	await physics_frames(1)
	rd.enabled = true
	WorldTime.day = rd.next_raid_day(1)
	var start_h := float(rd.raid_cfg().get("start_hour", 21.0))
	WorldTime.set_hour(start_h - 1.0)
	player.stats.fatigue = 100.0
	var r := GameCommands.rest.request_sleep(player, bed)
	rd.enabled = false
	assert_eq(r["reason"], "raid", "습격 시각에 깸")
	assert_almost(float(r["hours"]), 1.0, 0.05)
	assert_gt(player.stats.fatigue, 0.0, "덜 잠")
	assert_true(_noted("습격"))
	# 출혈 중이면 체력이 낮아질 때 깬다
	WorldTime.day = 1
	player.stats.fatigue = 100.0
	player.stats.health = 40.0
	player.stats.bleeding = true
	r = GameCommands.rest.request_sleep(player, bed)
	assert_eq(r["reason"], "hurt")
	assert_false(player.stats.dead, "죽기 전에 깸")
	assert_lt(player.stats.health, float(player.stats.cfg["fatigue"]["wake_health_below"]))


func test_bed_interact_sleeps_and_hud_fades() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	var bed := _place("bed", Vector3(0, 0, -2))
	await physics_frames(2)
	WorldTime.day = 1
	player.stats.fatigue = 50.0
	bed.interact(player)
	assert_eq(player.stats.fatigue, 0.0, "E로 잠")
	assert_true(hud.is_sleep_fade_visible(), "깨면 화면이 어두웠다 밝아짐")
	await process_frames(150)
	assert_false(hud.is_sleep_fade_visible())


# --- 내구도 ---

func test_melee_hit_wears_weapon_and_breaks() -> void:
	var slot := _arm("pipe")
	var mx := ItemDB.get_max_durability("pipe")
	assert_eq(player.inventory.get_durability(slot), mx, "새것")
	assert_true(player.try_attack()["attacked"])
	assert_eq(player.inventory.get_durability(slot), mx, "헛스윙은 안 닳음")
	var z := _zombie_at(2.0, "brute")
	z.cfg = z.cfg.duplicate()
	z.cfg["damage"] = 0.0
	await physics_frames(50)
	assert_true(player.try_attack()["hit"])
	assert_eq(player.inventory.get_durability(slot), mx - 1, "맞히면 1 닳음")
	# 20% 경고
	player.inventory.set_durability(slot, mx / 5 + 1)
	await physics_frames(50)
	assert_true(player.try_attack()["hit"])
	assert_true(_noted("내구도가 얼마 남지"), "20% 아래로 가면 경고")
	# 부서짐: 같은 무기가 하나 더 있으면 그것을 든다
	player.inventory.add_item("pipe", 1, [77])
	player.inventory.set_durability(slot, 1)
	player.stats.stamina = 100.0
	await physics_frames(50)
	assert_true(player.try_attack()["hit"])
	assert_true(_noted("부서졌습니다"))
	assert_eq(player.inventory.count_item("pipe"), 1)
	assert_eq(player.equipped_id, "pipe", "남은 파이프를 듦")
	assert_eq(player.arms.equipped_durability(), [77, mx])
	player.inventory.set_durability(player.inventory.first_slot_of("pipe"), 1)
	player.stats.stamina = 100.0
	await physics_frames(50)
	assert_true(player.try_attack()["hit"])
	assert_eq(player.inventory.count_item("pipe"), 0)
	assert_eq(player.equipped_id, "", "다 부서지면 맨손")


func test_gun_and_tool_wear() -> void:
	var slot := _arm("pistol")
	player.arms.set_mag("pistol", 3)
	assert_true(player.arms.try_shoot()["fired"])
	assert_eq(player.inventory.get_durability(slot), ItemDB.get_max_durability("pistol") - 1, "한 발에 1")
	player.attack_cooldown_left = 0.0
	player.arms.set_mag("pistol", 0)
	player.arms.try_shoot()
	assert_eq(player.inventory.get_durability(slot), ItemDB.get_max_durability("pistol") - 1, "헛방은 안 닳음")
	var axe := _arm("fire_axe")
	var n := ResourceNode.new()
	n.node_id = "res_v29"
	n.kind = "tree"
	n.position = Vector3(0, 0, -1.3)
	arena.add_child(n)
	await physics_frames(3)
	assert_gt(GameCommands.gather.request_harvest(player, n), 0)
	assert_eq(player.inventory.get_durability(axe), ItemDB.get_max_durability("fire_axe") - 1, "도구로 캐면 1 닳음")
	GameCommands.items.request_equip(player, "")
	player.stats.stamina = 100.0
	assert_gt(GameCommands.gather.request_harvest(player, n), 0)
	assert_eq(player.inventory.get_durability(axe), ItemDB.get_max_durability("fire_axe") - 1, "맨손 채집은 도구와 무관")


func test_repair_kit() -> void:
	player.inventory.add_item("repair_kit", 2)
	var kit := player.inventory.first_slot_of("repair_kit")
	assert_eq(GameCommands.items.request_use_slot(player, kit), "", "든 무기가 없으면 안 씀")
	var slot := _arm("pipe")
	assert_eq(GameCommands.items.request_use_slot(player, kit), "", "멀쩡하면 안 씀")
	assert_eq(player.inventory.count_item("repair_kit"), 2)
	var mx := ItemDB.get_max_durability("pipe")
	player.inventory.set_durability(slot, 20)
	assert_eq(GameCommands.items.request_use_slot(player, kit), "used")
	assert_eq(player.inventory.get_durability(slot), 20 + ceili(mx * 0.5), "최대치의 절반 회복")
	assert_eq(player.inventory.count_item("repair_kit"), 1)
	assert_eq(GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("repair_kit")), "used")
	assert_eq(player.inventory.get_durability(slot), mx, "최대치를 넘지 않음")
	assert_true(CraftingDB.get_recipe("repair_kit").get("outputs", {}).has("repair_kit"))


func test_durability_saved_in_inventory() -> void:
	var inv := Inventory.new(6, ItemDB)
	inv.add_item("knife", 1, [33])
	inv.add_item("wood", 5)
	inv.add_item("pipe", 1)
	var d := inv.to_dict()
	var inv2 := Inventory.new(6, ItemDB)
	assert_eq(inv2.from_dict(d), 0)
	assert_eq(inv2.get_durability(0), 33, "닳은 칼 그대로")
	assert_eq(inv2.get_durability(1), -1, "나무는 내구도 없음")
	assert_eq(inv2.get_durability(2), ItemDB.get_max_durability("pipe"))
	d["slots"][0].erase("dur")
	inv2.from_dict(d)
	assert_eq(inv2.get_durability(0), ItemDB.get_max_durability("knife"), "예전 저장은 새것")
	assert_true(inv2.move_slot(0, 5))
	assert_eq(inv2.get_durability(5), ItemDB.get_max_durability("knife"), "칸을 옮겨도 유지")
	inv2.set_durability(5, 9)
	assert_eq(inv2.peek_wear("knife", 1), [9])
	assert_true(inv2.remove_item("knife", 1))
	assert_eq(inv2.last_removed_wear, [9])


func test_storage_keeps_wear() -> void:
	var box := _place("storage", Vector3(0, 0, -2))
	await physics_frames(2)
	player.inventory.add_item("pipe", 1, [40])
	player.inventory.add_item("pipe", 1)
	assert_eq(GameCommands.machines.request_machine_insert(player, box, "pipe"), 2)
	assert_eq(player.inventory.count_item("pipe"), 0)
	assert_eq(GameCommands.machines.request_machine_take(player, box, "pipe", 1), 1)
	assert_eq(player.inventory.get_durability(player.inventory.first_slot_of("pipe")), 40, "닳은 것은 닳은 채로 나옴")
	# 저장·불러오기
	var m := fs.sim.get_machine(box.piece_id)
	var st := FactorySave.machine_state(fs.sim, m)
	var m2 := FactorySim.new().add_machine(9, "storage", Vector3.ZERO)
	FactorySave.apply_machine_state(fs.sim, m2, st)
	assert_eq(m2.wear.get("pipe", []), [ItemDB.get_max_durability("pipe")], "보관함 저장에 내구도 포함")
	# 철거하면 내구도째 돌려받음
	assert_eq(GameCommands.machines.request_machine_insert(player, box, "pipe"), 1)
	assert_true(GameCommands.build.request_demolish(player, box))
	var durs: Array = []
	for i in player.inventory.slot_count:
		if player.inventory.get_slot(i) != null and player.inventory.get_slot(i)["id"] == "pipe":
			durs.append(player.inventory.get_durability(i))
	durs.sort()
	assert_eq(durs, [40, ItemDB.get_max_durability("pipe")])


func test_conveyor_and_pickup_keep_wear() -> void:
	var sim := FactorySim.new()
	var a := sim.add_machine(1, "storage", Vector3.ZERO)
	var b := sim.add_machine(2, "storage", Vector3(4, 0, 0))
	sim.insert(a, "knife", 1, [12])
	var lid := sim.add_link(1, 2, 2.0)
	sim.tick(0.1, 1.0)
	assert_eq(sim.links[lid].items.size(), 1, "벨트에 올라감")
	var ls := FactorySave.link_state(sim.links[lid])
	var l2 := FactorySim.Link.new()
	l2.length = 2.0
	FactorySave.apply_link_items(sim, l2, ls["items"])
	assert_eq(l2.items[0].size(), 3, "벨트 저장에 내구도 포함")
	for i in 40:
		sim.tick(0.1, 1.0)
	assert_eq(int(b.inputs.get("knife", 0)), 1)
	assert_eq(b.wear.get("knife", []), [12], "컨베이어로 옮겨도 닳은 정도 유지")
	assert_eq(sim.take(b, "knife", 1), 1)
	assert_eq(sim.last_taken_wear, [12])
	# 바닥에 떨어진 물건
	var dp := get_tree().get_first_node_in_group("dynamic_pickups_root")
	var p: Pickup = dp.spawn("knife", 1, Vector3(0, 0.3, -1.2), "", 21)
	var sv: Dictionary = dp.save_state()
	assert_eq(int(sv["pickups"][0].get("dur", -1)), 21, "바닥 물건 저장에 내구도 포함")
	await physics_frames(2)
	assert_eq(GameCommands.gather.request_pickup(player, p), 1)
	assert_eq(player.inventory.get_durability(player.inventory.first_slot_of("knife")), 21)


func test_hud_shows_conditions_and_durability() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	var slot := _arm("pipe")
	player.inventory.set_durability(slot, ItemDB.get_max_durability("pipe") / 2)
	await process_frames(2)
	assert_true(hud._equip_label.text.contains("내구도 50%"), hud._equip_label.text)
	hud.set_inventory_open(true)
	assert_true(hud.bag.get_inventory_lines()[slot].contains("내구도 90/180"), hud.bag.get_inventory_lines()[slot])
	hud.set_inventory_open(false)
	assert_eq(hud.vitals.get_condition_text(), "", "아무 일 없으면 안 보임")
	player.stats.infection = 30.0
	player.stats.fatigue = 90.0
	await process_frames(2)
	var t: String = hud.vitals.get_condition_text()
	assert_true(t.contains("감염 30%") and t.contains("발열"), t)
	assert_true(t.contains("기진맥진"), t)
	assert_almost(hud.vitals._bars["rest"].value, 10.0, 0.5, "휴식 막대 = 100 - 피로")
