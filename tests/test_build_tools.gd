extends TestCase
## 건축 도구(v0.33): 설계도·망치 들기, 우클릭 원형 메뉴(누르고 떼기·짧게 누르기), 망치 메뉴로 강화·회전·철거, 예전 저장.

var arena: Node3D
var ground: StaticBody3D
var player: Player
var bs: BuildingSystem
var bm: BuildMode
var notes: Array[String] = []
var _note_cb := func(t: String) -> void: notes.append(t)


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	ground = arena.get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	bm = player.build
	notes.clear()
	EventBus.notification.connect(_note_cb)
	player.global_position = Vector3(0, 0.05, 0)
	player.use_device_input = true
	await physics_frames(10)


func after_each() -> void:
	EventBus.notification.disconnect(_note_cb)
	EventBus.ui_blocking_changed.emit(false)
	for a: String in ["build_menu", "attack"]:
		Input.action_release(a)


## 버튼 하나를 실제 입력처럼 보낸다(게임패드 이벤트는 마우스가 안 잡힌 시험 환경에서도 받아들인다).
func _pad(axis_or_button: Variant, pressed: bool) -> void:
	var ev: InputEvent
	if axis_or_button is String:  # 트리거
		var m := InputEventJoypadMotion.new()
		m.axis = JOY_AXIS_TRIGGER_LEFT if axis_or_button == "LT" else JOY_AXIS_TRIGGER_RIGHT
		m.axis_value = 1.0 if pressed else 0.0
		ev = m
	else:
		var b := InputEventJoypadButton.new()
		b.button_index = axis_or_button
		b.pressed = pressed
		ev = b
	Input.parse_input_event(ev)
	await process_frames(2)


func _key(code: int) -> void:
	for down: bool in [true, false]:
		var ev := InputEventKey.new()
		ev.physical_keycode = code
		ev.pressed = down
		Input.parse_input_event(ev)
		await process_frames(1)


func _mouse_move(rel: Vector2) -> void:
	var ev := InputEventMouseMotion.new()
	ev.relative = rel
	ev.screen_relative = rel
	Input.parse_input_event(ev)
	await process_frames(2)


func _give_tools() -> void:
	player.inventory.add_item("building_plan", 1)
	player.inventory.add_item("hammer", 1)


func _wait_sec(t: float) -> void:
	var t0 := bm._menu_time
	while bm._menu_time - t0 < t:
		await get_tree().process_frame


func test_radial_geometry() -> void:
	var m := bm.menu
	var list: Array[Dictionary] = []
	for i in 8:
		list.append({"id": str(i), "name": "항목 %d" % i, "enabled": i != 5})
	m.open("시험", list, "3")
	assert_true(m.is_open())
	assert_eq(m.index_at(Vector2(0, -200)), 0, "위가 첫 항목")
	assert_eq(m.index_at(Vector2(200, 0)), 2, "오른쪽 = 시계 방향으로 넷째 중 하나")
	assert_eq(m.index_at(Vector2(0, 200)), 4)
	assert_eq(m.index_at(Vector2(-200, 0)), 6)
	assert_eq(m.index_at(Vector2(5, 5)), -1, "가운데는 고르지 않음")
	assert_eq(m.shown_item()["id"], "3", "안 가리키면 지금 것 설명")
	for i in 8:
		m.point_at(i)
		assert_eq(m.hovered, i)
	var got: Array[String] = []
	m.picked.connect(func(id: String) -> void: got.append(id))
	m.point_at(5)
	assert_false(m.choose(), "잠긴 항목은 못 고름")
	assert_true(m.is_open(), "열린 채로")
	m.point_at(6)
	assert_true(m.choose())
	assert_eq(got, ["6"] as Array[String])
	assert_false(m.is_open())


func test_tool_keys_and_missing_tool() -> void:
	await _key(KEY_B)
	assert_false(bm.active, "설계도가 없으면 안 켜짐")
	assert_true(notes[-1].contains("건축 설계도") and notes[-1].contains("나무 5"), "만드는 법: " + notes[-1])
	_give_tools()
	player.inventory.add_item("knife", 1)
	GameCommands.items.request_equip(player, "knife")
	await _key(KEY_B)
	assert_eq(player.equipped_id, "building_plan")
	assert_eq(bm.mode, BuildMode.Mode.PLAN)
	await _key(KEY_H)
	assert_eq(player.equipped_id, "hammer")
	assert_eq(bm.mode, BuildMode.Mode.HAMMER)
	await _key(KEY_H)
	assert_eq(player.equipped_id, "knife", "넣으면 전에 들던 칼로")
	assert_false(bm.active)
	# 인벤토리에서 골라 들어도 같다
	assert_eq(GameCommands.items.request_equip(player, "building_plan"), "equipped")
	assert_true(bm.active)
	player.inventory.remove_item("building_plan", 1)
	assert_false(bm.active, "설계도가 없어지면 꺼짐")


func test_hold_and_release_picks_a_block() -> void:
	_give_tools()
	GameCommands.items.request_equip(player, "building_plan")
	var yaw := player.rotation.y
	await _pad("LT", true)
	assert_true(bm.menu_open(), "누르면 열림")
	assert_eq(bm.menu.items.size(), 27)
	# 마우스를 움직이면 시점 대신 메뉴를 가리킨다
	var want := StructureDB.menu.find("stairs_u")
	var a := want * TAU / bm.menu.items.size() - PI * 0.5
	await _mouse_move(Vector2.from_angle(a) * 160.0)
	assert_eq(bm.menu.hovered, want, "움직인 방향의 항목")
	assert_almost(player.rotation.y, yaw, 0.0001, "시점은 그대로")
	assert_true(bm.menu.center_text().contains("ㄷ자 계단") and bm.menu.center_text().contains("나무 0/4"), bm.menu.center_text())
	await _wait_sec(0.25)
	await _pad("LT", false)
	assert_false(bm.menu_open(), "떼면 고르고 닫힘")
	assert_eq(bm.selected_type(), "stairs_u")


func test_quick_tap_keeps_menu_and_click_picks() -> void:
	_give_tools()
	GameCommands.items.request_equip(player, "building_plan")
	await _pad("LT", true)
	await _pad("LT", false)
	assert_true(bm.menu_open(), "짧게 누르면 열린 채")
	bm.menu.point_at(StructureDB.menu.find("roof"))
	await _pad("RT", true)
	await _pad("RT", false)
	assert_false(bm.menu_open(), "공격 버튼으로 선택")
	assert_eq(bm.selected_type(), "roof")
	assert_eq(bs.pieces.size(), 0, "고르는 클릭으로 부품이 놓이지 않음")
	# 기계 목록으로 바꾸고, 잠긴 것은 못 고른다
	player.tech.start_new()
	await _pad("LT", true)
	await _pad("LT", false)
	await _key(KEY_T)
	assert_eq(bm.menu.items.size(), StructureDB.home_menu.size(), "살림 목록")
	await _key(KEY_T)
	assert_eq(bm.menu.items.size(), StructureDB.menus()[2].size(), "기계 목록")
	bm.menu.point_at(StructureDB.menus()[2].find("turret"))
	assert_true(bm.menu.center_text().contains("연구 필요: 자동 방어"), bm.menu.center_text())
	await _pad("RT", true)
	await _pad("RT", false)
	assert_true(bm.menu_open(), "잠긴 항목은 고를 수 없음")
	await _key(KEY_T)
	assert_eq(bm.menu.items.size(), StructureDB.outer_menu.size(), "외곽 목록")
	await _key(KEY_T)
	await _key(KEY_T)
	bm.menu.point_at(StructureDB.home_menu.find("workbench"))
	assert_true(bm.menu.choose())
	assert_eq(bm.selected_type(), "workbench")
	# Esc로 닫으면 일시정지 메뉴로 새지 않는다
	await _pad("LT", true)
	await _pad("LT", false)
	assert_true(bm.menu_open())
	await _key(KEY_ESCAPE)
	assert_false(bm.menu_open(), "Esc로 닫힘")
	assert_eq(bm.selected_type(), "workbench", "고른 것 그대로")
	await _pad("LT", true)
	EventBus.ui_blocking_changed.emit(true)
	assert_false(bm.menu_open(), "다른 창이 열리면 닫힘")


func test_plan_places_twig_and_hammer_upgrades() -> void:
	_give_tools()
	player.inventory.add_item("wood", 40)
	player.inventory.add_item("stone", 60)
	GameCommands.items.request_equip(player, "building_plan")
	bm.select_type("foundation")
	player.head.rotation.x = -0.42
	await physics_frames(3)
	await _pad("RT", true)
	await _pad("RT", false)
	assert_eq(bs.pieces.size(), 1, "좌클릭으로 놓임: %s" % bm.last_eval)
	var f: StructurePiece = bs.pieces[1]
	assert_eq(f.tier, "twig")
	assert_eq(player.inventory.count_item("wood"), 35)
	# 망치로 바라보고 우클릭: 나무를 건너뛰고 돌로
	GameCommands.items.request_equip(player, "hammer")
	await physics_frames(3)
	assert_eq(bm.target_piece, f, "바라보는 부품")
	assert_true(bm._ghost.visible, "대상 덧칠")
	await _pad("LT", true)
	assert_true(bm.menu_open())
	var ids := bm.menu.items.map(func(it: Dictionary) -> String: return it["id"])
	assert_eq(ids, ["tier:wood", "tier:stone", "tier:metal", "tier:steel", "repair", "demolish"], "토대는 회전 없음")
	assert_false(bm.menu.items[4]["enabled"], "멀쩡하면 수리 못 고름")
	bm.menu.point_at(1)
	await _wait_sec(0.25)
	await _pad("LT", false)
	assert_eq(f.tier, "stone", "잔가지 → 돌")
	assert_eq(player.inventory.count_item("stone"), 30)
	# 망치질로 수리
	f.apply_damage(f.max_hp() * 0.5)
	var hp := f.hp
	bm._hammer_wait = 0.0
	await _pad("RT", true)
	await _pad("RT", false)
	assert_gt(f.hp, hp, "좌클릭 수리")
	# 메뉴로 철거
	assert_true(bm.open_menu())
	bm.menu.point_at(bm.menu.find("demolish"))
	assert_true(bm.menu.choose())
	assert_eq(bs.pieces.size(), 0)
	assert_false(bm.open_menu(), "바라보는 것이 없으면 안 열림")


func test_hammer_menu_for_walls_doors_machines() -> void:
	_give_tools()
	GameCommands.items.request_equip(player, "hammer")
	bs.place("foundation", Transform3D(Basis(), Vector3(0, 0.1, -3)), 0.6)
	var w := bs.place("wall", Transform3D(Basis(), Vector3(0, 0.1, -1.5)))
	await physics_frames(3)
	assert_eq(bm.target_piece, w)
	var yaw := w.global_rotation.y
	bm.open_menu()
	bm.menu.point_at(bm.menu.find("rotate"))
	assert_true(bm.menu.choose())
	assert_almost(absf(wrapf(w.global_rotation.y - yaw, -PI, PI)), PI, 0.01, "벽 돌리기")
	assert_true("\n".join(bm.status_lines()).contains("안정도 95%"), "\n".join(bm.status_lines()))
	var tiers := func(p: StructurePiece) -> Array:
		return bm._hammer_items(p).map(func(it: Dictionary) -> String: return it["id"])
	var d := bs.place("double_door", Transform3D(Basis(), Vector3(8, 0.1, 0)))
	assert_eq(tiers.call(d), ["tier:metal", "tier:steel", "repair", "demolish"])
	var bench := bs.place("workbench", Transform3D(Basis(), Vector3(12, 0, 0)), 1.0, "", 0, true)
	assert_eq(tiers.call(bench), ["repair", "demolish"], "기계는 강화 없음")


func test_icons_exist_for_every_entry() -> void:
	var tool: GDScript = load("res://tools/gen_build_icons.gd")
	var names: PackedStringArray = tool.names()
	assert_eq(names.size(), StructureDB.menu.size() + StructureDB.machine_menu.size() + StructureDB.outer_menu.size() + 2 + 4 + 3)
	for n in names:
		assert_true(BuildMode.icon(n) != null, "아이콘 없음: " + n)
	for f in DirAccess.get_files_at("res://assets/icons/pieces"):
		if f.ends_with(".png"):
			assert_true(names.has(f.get_basename()), "쓰지 않는 아이콘 " + f)
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	assert_true(ledger.contains("assets/icons/pieces/*.png") and ledger.contains("tools/gen_build_icons.tscn"), "장부 기록")


func test_old_save_gets_tools_new_save_does_not() -> void:
	var d := player.save_state()
	player.load_state(d)
	assert_eq(player.inventory.count_item("building_plan"), 0, "새 저장은 그대로")
	d.erase("build_tools")
	player.load_state(d)
	assert_eq(player.inventory.count_item("building_plan"), 1, "예전 저장에는 도구를 넣어 줌")
	assert_eq(player.inventory.count_item("hammer"), 1)
	player.load_state(d)
	assert_eq(player.inventory.count_item("hammer"), 1)
