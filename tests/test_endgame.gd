## 최종 목표(v0.22): 무전기 부품 → 연구 → 무전기 → 전기 → 구조 요청 → 마지막 습격·버티기 → 엔딩.
extends TestCase

var arena: Node3D
var ground: StaticBody3D
var player: Player
var spawner: ZombieSpawner
var bs: BuildingSystem
var fs: FactorySystem
var director: RaidDirector
var eg: Endgame
var notes: PackedStringArray = []
var rescues: Array = []


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self, [], 120.0)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	ground = (a["region"] as Node).get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	director = RaidDirector.new()
	director.enabled = false
	arena.add_child(director)
	eg = Endgame.new()
	eg.autosave_on_rescue = false
	arena.add_child(eg)
	notes.clear()
	rescues.clear()
	EventBus.notification.connect(_on_note)
	EventBus.rescue_arrived.connect(_on_rescue)
	WorldTime.day = 1
	WorldTime.set_hour(12.0)
	player.global_position = Vector3(0, 0.1, 6)
	await physics_frames(10)


func after_each() -> void:
	EventBus.notification.disconnect(_on_note)
	EventBus.rescue_arrived.disconnect(_on_rescue)
	get_tree().paused = false


func _on_note(t: String) -> void:
	notes.append(t)


func _on_rescue(stats: Dictionary) -> void:
	rescues.append(stats)


func _aim(pos: Vector3) -> Dictionary:
	return {"collider": ground, "position": pos, "normal": Vector3.UP}


func _machine(type: String, pos: Vector3) -> StructurePiece:
	var ev := bs.placer.evaluate(type, _aim(pos), Vector3(0, 0.3, 6), 0.0)
	if not ev["ok"]:
		_fail("%s 배치 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])


## 무전기 + 바로 옆 발전기(연료 넣음) → 전기가 충분한 무전기
func _powered_radio() -> StructurePiece:
	var radio := _machine("radio", Vector3(0, 0, 2))
	var gen := _machine("generator", Vector3(2.4, 0, 2))
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 20)
	await physics_frames(3)
	return radio


func _status(p: StructurePiece) -> String:
	return fs.sim.get_machine(p.piece_id).status


func test_data_valid_and_parts_can_be_found() -> void:
	assert_eq(Endgame.validate(eg.cfg), PackedStringArray(), "데이터 이어짐")
	assert_true((TechDB.get_tech("radio").get("requires", []) as Array).has("electric"), "전기 설비 다음 기술")
	var c := StructureDB.cost("radio", StructureDB.first_tier("radio"))
	assert_eq(int(c.get("radio_parts", 0)), eg.parts_needed(), "무전기 비용에 부품")
	# 공구함·차량을 많이 뒤지면 부품이 가끔 나옴(너무 흔하지도 않게)
	for kind: String in ["toolbox", "car_pickup"]:
		var found := 0
		for s in 400:
			for e: Dictionary in LootDB.roll_for_container(kind, s + 1):
				if e["item"] == "radio_parts":
					found += 1
		assert_gt(found, 400 * 0.04, "%s에서 부품이 나옴 (%d/400)" % [kind, found])
		assert_lt(found, 400 * 0.35, "%s 부품이 너무 흔하지 않음 (%d/400)" % [kind, found])
	var trade := false
	for o: Dictionary in SurvivorDB.role("mechanic").get("offers", []):
		if (o["get"] as Dictionary).has("radio_parts"):
			trade = true
			assert_eq(int(o.get("stock", 0)), 1, "정비공은 하루 1개만")
	assert_true(trade, "정비공 교환으로도 얻음")


## 보관함에 넣어 둔 부품도 모은 것으로 친다. 지을 때는 꺼내라고 알려 준다.
func test_parts_kept_in_a_chest_count() -> void:
	player.tech.start_new()
	var box := bs.place("storage", Transform3D(Basis(), Vector3(4, 0, 4)), 1.0, "", 0, true)
	await physics_frames(2)
	player.inventory.add_item("radio_parts", 1)
	fs.sim.insert(fs.sim.get_machine(box.piece_id), "radio_parts", 1)
	assert_eq(eg.stage(), Endgame.STAGE_PARTS)
	assert_true(eg.hud_text().contains("(2/3)"), eg.hud_text())
	fs.sim.insert(fs.sim.get_machine(box.piece_id), "radio_parts", 1)
	assert_eq(eg.stage(), Endgame.STAGE_RESEARCH)
	player.tech.unlocked["radio"] = true
	assert_eq(eg.stage(), Endgame.STAGE_BUILD)
	assert_true(eg.hud_text().contains("꺼내") and eg.hud_text().contains("(1/3)"), eg.hud_text())
	player.inventory.add_item("radio_parts", 2)
	assert_false(eg.hud_text().contains("꺼내"), eg.hud_text())


## 안내 글이 가리키는 곳(배전함·서류함·연구시설 금고)은 마을 공구함보다 부품이 훨씬 잘 나오고, 거점 자판기에서는 고철로 살 수 있다.
func test_parts_are_where_the_hint_points() -> void:
	var mean := {}
	for kind: String in ["toolbox", "electric_cabinet", "file_cabinet", "lab_vault"]:
		var n := 0
		for s in 600:
			for e: Dictionary in LootDB.roll_for_container(kind, s + 1):
				n += int(e["qty"]) if e["item"] == "radio_parts" else 0
		mean[kind] = n / 600.0
	for kind: String in ["electric_cabinet", "file_cabinet", "lab_vault"]:
		assert_gt(mean[kind], mean["toolbox"] * 3.0, "%s %s" % [kind, mean])
	var offers: Array = ShopDB.get_shop("resources")["offers"].filter(func(o: Dictionary) -> bool: return (o["get"] as Dictionary).has("radio_parts"))
	assert_eq(offers.size(), 1, "자원 자판기에서 팖")
	assert_true((offers[0]["give"] as Dictionary).keys() == ["scrap_metal"], "고철로")


func test_stages_follow_progress_and_hud_text() -> void:
	player.tech.start_new()
	assert_eq(eg.stage(), Endgame.STAGE_PARTS)
	assert_true(eg.hud_text().begins_with("최종 목표: 무전기 부품 모으기 (0/3)"), eg.hud_text())
	player.inventory.add_item("radio_parts", 2)
	assert_true(eg.hud_text().contains("(2/3)"), eg.hud_text())
	player.inventory.add_item("radio_parts", 1)
	assert_eq(eg.stage(), Endgame.STAGE_RESEARCH, "부품을 모으면 연구")
	# 무전기는 '무전 통신'을 연구해야 지을 수 있음
	player.inventory.add_item("metal_plate", 30)
	player.inventory.add_item("scrap_metal", 30)
	var r := GameCommands.build.request_place(player, "radio", _aim(Vector3(0, 0, 2)))
	assert_false(r["ok"], "연구 전에는 못 지음")
	_machine("workbench_3", Vector3(-2.5, 0, 6))
	await physics_frames(2)
	for t: String in ["weapon_craft", "metalwork", "electric"]:
		player.tech.unlock(t)
	assert_true(GameCommands.craft.request_research(player, "radio"), "무전 통신 연구 %s" % [notes])
	assert_eq(eg.stage(), Endgame.STAGE_BUILD)
	r = GameCommands.build.request_place(player, "radio", _aim(Vector3(0, 0, 2)))
	assert_true(r["ok"], r["reason"])
	assert_eq(player.inventory.count_item("radio_parts"), 0, "부품 3개를 씀")
	await physics_frames(2)
	assert_eq(eg.stage(), Endgame.STAGE_POWER, "지은 뒤 전기 연결")
	assert_true(eg.hud_text().contains("36W"), "필요 전력(40W × 0.9) 안내: " + eg.hud_text())
	var gen := _machine("generator", Vector3(2.4, 0, 2))
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 5)
	await physics_frames(3)
	assert_eq(eg.stage(), Endgame.STAGE_CALL, "전기가 들어오면 요청 단계")
	assert_true(eg.hud_text().contains("구조 요청"), eg.hud_text())


func test_radio_status_and_panel() -> void:
	var radio := _machine("radio", Vector3(0, 0, 2))
	await physics_frames(2)
	assert_eq(_status(radio), "no_power")
	var info := fs.panel.panel_info(radio.piece_id, player.inventory, player.tech)
	assert_true("\n".join(info["lines"]).contains("36W 이상이 필요"), "\n".join(info["lines"]))
	for a: Dictionary in info["actions"]:
		assert_false(a["kind"] == "call_rescue", "전기 없으면 요청 동작 없음")
	var m := fs.sim.get_machine(radio.piece_id)
	m.power = 0.5
	fs.sim._run_machine(m, 0.1, 1.0)
	assert_eq(m.status, "low_power", "전력 부족(0.9 미만)")
	m.power = 0.95
	fs.sim._run_machine(m, 0.1, 1.0)
	assert_eq(m.status, "listening")
	m.enabled = false
	fs.sim._run_machine(m, 0.1, 1.0)
	assert_eq(m.status, "off")
	m.enabled = true
	var gen := _machine("generator", Vector3(2.4, 0, 2))
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 5)
	await physics_frames(3)
	assert_eq(_status(radio), "listening", "발전기 옆이면 수신 대기")
	assert_eq(FactoryLooks.lamp_color("listening"), FactoryLooks.lamp_color("working"), "초록 등")
	info = fs.panel.panel_info(radio.piece_id, player.inventory, player.tech)
	var call := false
	for a: Dictionary in info["actions"]:
		if a["kind"] == "call_rescue":
			call = true
	assert_true(call, "전기가 있으면 '구조 요청 보내기'")


func test_call_needs_power_then_starts_final_raid() -> void:
	var radio := _machine("radio", Vector3(0, 0, 2))
	await physics_frames(2)
	var r := GameCommands.machines.request_call_rescue(player, radio)
	assert_false(r["ok"], "전기 없으면 요청 안 됨")
	assert_false(eg.called)
	assert_false(director.active)
	var gen := _machine("generator", Vector3(2.4, 0, 2))
	fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 20)
	await physics_frames(3)
	player.global_position = Vector3(0, 0.1, 60)
	await physics_frames(2)
	assert_false(GameCommands.machines.request_call_rescue(player, radio)["ok"], "멀리서는 안 됨")
	player.global_position = Vector3(0, 0.1, 4.5)
	await physics_frames(2)
	director.enabled = true  # 실제 월드처럼 웨이브를 내보냄(4일째 낮: 정규 습격 날 아님)
	WorldTime.day = 4
	r = GameCommands.machines.request_call_rescue(player, radio)
	assert_true(r["ok"], r["reason"])
	assert_true(eg.called)
	assert_almost(eg.left, eg.wait_sec(), 0.001)
	var fr: Dictionary = eg.cfg["final_raid"]
	assert_true(director.active, "마지막 습격 시작")
	assert_false(director.night_raid, "날이 밝아도 끝나지 않음")
	assert_eq(director.waves_total, int(fr["waves"]))
	assert_eq(director.wave_size, int(fr["size_base"]) + 3 * int(fr["size_per_day"]), "날마다 커짐")
	assert_false(GameCommands.machines.request_call_rescue(player, radio)["ok"], "두 번 요청 안 됨")
	assert_eq(eg.stage(), Endgame.STAGE_WAIT)
	await physics_frames(3)
	assert_gt(director.waves_spawned, 0, "첫 웨이브")
	for z in spawner.get_active():
		assert_true(z.hunting, "몰려오는 좀비는 플레이어를 찾아옴")


func test_final_raid_joins_running_raid() -> void:
	director.start_raid_now()
	var w0 := director.waves_total
	director.start_final_raid(6, 12)
	assert_eq(director.waves_total, w0 + 6, "진행 중인 습격에 웨이브 추가")
	assert_eq(director.wave_size, maxi(12, director.wave_size))


func test_countdown_pauses_without_power_and_rescue_ends() -> void:
	var radio := await _powered_radio()
	assert_true(GameCommands.machines.request_call_rescue(player, radio)["ok"])
	for z in spawner.get_active():
		z.take_damage(9999.0)
	eg.left = 70.0
	await physics_frames(60)
	assert_almost(eg.left, 69.0, 0.05, "켜져 있으면 1초에 1초씩")
	assert_true(eg.is_transmitting())
	# 무전기를 끄면 멈춤
	fs.sim.get_machine(radio.piece_id).enabled = false
	await physics_frames(3)
	var held := eg.left
	await physics_frames(60)
	assert_almost(eg.left, held, 0.001, "전기가 끊기면 멈춤")
	assert_true(eg.hud_text().contains("신호가 멈췄습니다"), eg.hud_text())
	fs.sim.get_machine(radio.piece_id).enabled = true
	await physics_frames(3)
	# 죽어 있는 동안도 멈춤
	player.stats.dead = true
	held = eg.left
	await physics_frames(30)
	assert_almost(eg.left, held, 0.001, "죽어 있으면 멈춤")
	player.stats.dead = false
	# 신호탄: flare_sec 안으로 들어오면 무전기 옆에 생김
	eg.left = float(eg.cfg["flare_sec"]) + 0.1
	await physics_frames(12)
	assert_true(eg._flare != null and is_instance_valid(eg._flare), "신호탄 생김")
	if eg._flare != null:
		assert_lt((eg._flare as Node3D).global_position.distance_to(radio.global_position), 3.0, "무전기 옆")
	# 습격 좀비가 남아 있어도 시간이 다 되면 구조
	var z := spawner.spawn("walker", Vector3(30, 0.05, 30), 7)
	z.hunting = true
	EventBus.zombie_killed.emit("walker", Vector3.ZERO)
	eg.left = 0.2
	await physics_frames(20)
	assert_true(eg.rescued, "구조됨")
	assert_eq(eg.stage(), Endgame.STAGE_DONE)
	assert_eq(rescues.size(), 1, "엔딩 신호 한 번")
	if not rescues.is_empty():
		assert_eq(int(rescues[0]["day"]), WorldTime.day)
		assert_gt(int(rescues[0]["kills"]), 0, "쓰러진 좀비 수")
	assert_false(director.active, "마지막 습격 끝")
	assert_false(z.is_active() and z.hunting, "쫓던 무리는 흩어짐")
	assert_false(z.is_active(), "엔딩 뒤 무리 한가운데서 이어 하지 않게 치움")
	assert_true(eg._flare == null, "신호탄 치움")
	assert_eq(eg.hud_text(), "", "끝나면 최종 목표 줄 없음")
	await physics_frames(20)
	eg.rescue()
	assert_eq(rescues.size(), 1, "다시 안 나옴")


func test_stats_count_kills_raids_and_builds() -> void:
	var k0 := eg.kills
	EventBus.zombie_killed.emit("walker", Vector3.ZERO)
	EventBus.zombie_killed.emit("runner", Vector3.ZERO)
	assert_eq(eg.kills, k0 + 2)
	var b0 := eg.built
	player.inventory.add_item("wood", 40)
	var r := GameCommands.build.request_place(player, "storage", _aim(Vector3(-3, 0, 4)))
	assert_true(r["ok"], r["reason"])
	assert_eq(eg.built, b0 + 1, "플레이어가 지은 건축물")
	director.start_raid_now()
	for z in spawner.get_active():
		z.take_damage(9999.0)
	director.end_raid("survived")
	assert_eq(eg.raids_survived, 1, "막아낸 습격")
	director.start_raid_now()
	director.end_raid("timeout")
	assert_eq(eg.raids_survived, 1, "물러간 습격은 세지 않음")


func test_ending_screen_pauses_and_continues() -> void:
	var es := EndingScreen.new()
	arena.add_child(es)
	await process_frames(1)
	EventBus.rescue_arrived.emit({"day": 12, "kills": 345, "raids": 4, "built": 88})
	assert_true(es.is_open)
	assert_true(get_tree().paused, "엔딩 화면에서는 멈춤")
	var t := es.get_text()
	for part: String in ["구조되었습니다!", "12일째", "345", "막아낸 습격: 4", "지은 건축물: 88"]:
		assert_true(t.contains(part), "%s 표시: %s" % [part, t])
	var ev := InputEventAction.new()
	for a: String in ["release_mouse", "ui_accept"]:
		ev = InputEventAction.new()
		ev.action = a
		ev.pressed = true
		Input.parse_input_event(ev)
		await process_frames(2)
		assert_true(es.is_open, "싸우던 손이 누른 %s에 바로 닫히지 않음" % a)
	es._hold = 0.05
	ev = InputEventAction.new()
	ev.action = "ui_accept"
	ev.pressed = true
	Input.parse_input_event(ev)
	await process_frames(8)
	assert_true(es.is_open and es._hold > 0.0, "계속 누르고 있으면 손을 멈출 때까지 기다림")
	es._set_hold(0.0)
	assert_eq(get_viewport().gui_get_focus_owner(), es._continue, "잠깐 뒤에는 단추를 누를 수 있음")
	ev = InputEventAction.new()
	ev.action = "release_mouse"
	ev.pressed = true
	Input.parse_input_event(ev)
	await process_frames(2)
	assert_false(es.is_open, "Esc = 계속")
	assert_false(get_tree().paused, "다시 움직임")
	var pm := get_tree().get_first_node_in_group("pause_menu") as PauseMenu
	assert_true(pm == null or not pm.is_open, "일시정지 메뉴가 겹쳐 열리지 않음")
	es.open({"day": 1, "kills": 0, "raids": 0, "built": 0})
	es.close()
	assert_false(get_tree().paused)


func test_hud_final_goal_line() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(1)
	EventBus.objective_changed.emit()
	assert_eq(hud.get_objective_text(), "", "첫 목표 안내가 꺼진 저장은 최종 목표도 안 보임")
	player.objectives.active = true
	player.objectives.step = Objectives.list().size()
	EventBus.objective_changed.emit()
	assert_true(hud.get_objective_text().begins_with("최종 목표: 무전기 부품 모으기"), hud.get_objective_text())
	player.objectives.active = false
	var radio := await _powered_radio()
	assert_true(GameCommands.machines.request_call_rescue(player, radio)["ok"])
	await physics_frames(5)
	# 긴 알림(구조 요청)은 왼쪽 위 칸 안에서 줄바꿈 → 가운데 위 목표 줄과 겹치지 않음
	var box: Control = hud._notify_box
	assert_true(box.get_child_count() > 0, "구조 요청 알림이 화면에 뜸")
	assert_true(box.get_children().any(func(l: Label) -> bool: return l.get_line_count() > 1), "긴 알림은 줄바꿈")
	for l in box.get_children():
		assert_true((l as Label).get_global_rect().end.x <= 16.0 + hud.NOTIFY_WIDTH + 0.5, "알림 오른쪽 끝 %s" % (l as Label).get_global_rect())
	var first: String = hud.get_objective_text()
	assert_true(first.begins_with("최종 목표: 구조대 도착까지 버티기 6:00"), "요청 뒤엔 남은 시간: " + first)
	await physics_frames(130)
	assert_true(hud.get_objective_text().begins_with("최종 목표: 구조대 도착까지 버티기 5:5"), "남은 시간이 줄어듦: " + hud.get_objective_text())
	player.objectives.active = true
	eg.rescue()
	assert_eq(hud.get_objective_text(), "구조 완료! 이제 자유롭게 살아남으세요")


func test_rescue_autosaves() -> void:
	const SLOT := "unit_test_rescue"
	SaveSystem.delete_save(SLOT)
	eg.autosave_on_rescue = true
	eg.rescue_save_slot = SLOT
	var fresh := Endgame.new()
	assert_eq(fresh.rescue_save_slot, SaveSystem.AUTOSAVE_SLOT, "기본은 자동 저장 슬롯")
	assert_true(fresh.autosave_on_rescue, "기본은 구조되면 저장")
	fresh.free()
	var radio := await _powered_radio()
	assert_true(GameCommands.machines.request_call_rescue(player, radio)["ok"])
	eg.kills = 7
	eg.rescue()
	assert_true(SaveSystem.has_save(SLOT), "구조되면 저장")
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(SaveSystem.get_save_path(SLOT)))
	var st: Dictionary = data["nodes"]["endgame"]
	assert_true(bool(st["rescued"]), "저장에 구조 완료가 들어감")
	assert_eq(int(st["kills"]), 7)
	assert_true("자동 저장했습니다" in notes, "자동 저장 알림")
	SaveSystem.delete_save(SLOT)


func test_the_world_goes_on_after_the_ending() -> void:
	# 엔딩을 본 저장을 불러와도 엔딩이 다시 나오지 않고, 요청은 닫혀 있고, 다음 습격은 그대로 온다
	var radio := await _powered_radio()
	assert_true(GameCommands.machines.request_call_rescue(player, radio)["ok"])
	WorldTime.day = 4
	eg.rescue()
	assert_eq(rescues.size(), 1)
	var data: Dictionary = JSON.parse_string(JSON.stringify(SaveSystem.build_save_data()))
	eg.reset_state()
	assert_eq(eg.stage() == Endgame.STAGE_DONE, false)
	assert_eq(SaveSystem.apply_save_data(data), OK)
	await physics_frames(20)
	assert_eq(eg.stage(), Endgame.STAGE_DONE, "구조된 상태가 이어짐")
	assert_eq(eg.rescued_day, 4)
	assert_eq(rescues.size(), 1, "불러와도 엔딩이 다시 안 나옴")
	assert_false(director.active, "끝난 습격이 되살아나지 않음")
	assert_false(get_tree().paused)
	director.enabled = true
	WorldTime.day = director.next_raid_day(5)
	WorldTime.hour = 21.5
	await physics_frames(3)
	assert_true(director.active, "엔딩 뒤에도 습격은 계속 옴")
	assert_false(director.final_raid)
	assert_eq(eg.stage(), Endgame.STAGE_DONE)


func test_save_load_and_old_save() -> void:
	var radio := await _powered_radio()
	assert_true(GameCommands.machines.request_call_rescue(player, radio)["ok"])
	eg.left = 123.0
	eg.kills = 9
	var d := eg.save_state()
	var eg2 := Endgame.new()
	eg2.autosave_on_rescue = false
	eg2.load_state(d)
	assert_true(eg2.called)
	assert_almost(eg2.left, 123.0, 0.001, "남은 시간 저장")
	assert_eq(eg2.kills, 9)
	eg2.load_state({"called": true, "left": 99999.0})
	assert_almost(eg2.left, eg2.wait_sec(), 0.001, "이상한 값은 최대 대기로")
	eg2.free()
	# 이 항목이 없는 예전 저장은 처음 상태로
	var data := SaveSystem.build_save_data()
	(data["nodes"] as Dictionary).erase(Endgame.PERSIST_KEY)
	assert_eq(SaveSystem.apply_save_data(data), OK)
	assert_false(eg.called, "예전 저장 = 요청 안 함")
	assert_false(eg.rescued)
	assert_eq(eg.kills, 0)


func test_falling_again_and_again_loses_the_signal() -> void:
	# 마지막 습격에서 밀리면 되풀이해 쓰러지기만 하지 않고, 신호를 잃은 뒤 다시 요청할 수 있다
	var radio := await _powered_radio()
	assert_true(GameCommands.machines.request_call_rescue(player, radio)["ok"])
	var z := spawner.spawn("walker", Vector3(30, 0.05, 30), 7)
	z.hunting = true
	eg.left = eg.wait_sec() * 0.6
	for k in Endgame.LOSE_AFTER:
		assert_true(eg.called and director.active, "%d번 쓰러져도 아직 이어짐" % k)
		player.stats.take_damage(9999.0)
		player.waking.respawn_after_death()
	assert_false(eg.called or director.active, "신호를 잃고 무리가 흩어짐")
	assert_false(z.is_active(), "남은 무리도 물러감")
	assert_eq(eg.stage(), Endgame.STAGE_CALL, "무전기가 멀쩡하면 바로 다시 요청할 수 있음")
	assert_true(GameCommands.machines.request_call_rescue(player, radio)["ok"], "다시 요청")
	assert_almost(eg.left, eg.wait_sec() * 0.8, 0.5, "버틴 시간의 절반은 인정")
	# 무전기가 부서졌으면 다시 지을 부품을 건진다
	bs.destroy(radio)
	await physics_frames(2)
	assert_true(eg.hud_text().contains("부서졌습니다"), eg.hud_text())
	for k in Endgame.LOSE_AFTER:
		player.stats.take_damage(9999.0)
		player.waking.respawn_after_death()
	assert_eq(player.inventory.count_item("radio_parts"), eg.parts_needed())
