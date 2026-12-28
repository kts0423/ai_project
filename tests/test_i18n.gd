extends TestCase
## 영어 번역(v0.13): 화면에 나오는 한국어 문구가 모두 locale/en.po에 있고, 영어로 바꾸면 화면에 한글이 남지 않는지.
## 문구 찾는 규칙은 tools/i18n/extract.py와 같다(개발자용 경고·검사 함수·자체 점검 문구는 뺌).

const PO := "res://locale/en.po"
const SKIP_FUNCS := ["validate", "_validate", "load_from_file", "load_from_dict", "josa"]
## 영어 화면에서도 일부러 한국어로 두는 글자(언어 고르기 항목)
const ALLOWED_HANGUL := ["한국어", "(언어)"]

var arena: Node3D
var player: Player
var ground: StaticBody3D
var bs: BuildingSystem
var fs: FactorySystem
var notes: Array[String] = []
var _hangul := RegEx.create_from_string("[\\x{AC00}-\\x{D7A3}]")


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
	await physics_frames(10)


func after_each() -> void:
	if EventBus.notification.is_connected(_on_note):
		EventBus.notification.disconnect(_on_note)
	Settings.set_value("language", "auto")
	EventBus.ui_blocking_changed.emit(false)


func _on_note(text: String) -> void:
	notes.append(text)


func _has_hangul(s: String) -> bool:
	for ok: String in ALLOWED_HANGUL:
		s = s.replace(ok, "")
	return _hangul.search(s) != null


func _gd_files(dir: String, out: PackedStringArray) -> void:
	for f in DirAccess.get_files_at(dir):
		if f.ends_with(".gd"):
			out.append(dir.path_join(f))
	for d in DirAccess.get_directories_at(dir):
		if d == "perf":  # 성능 측정 도구는 놀이 화면에 나오지 않는다
			continue
		_gd_files(dir.path_join(d), out)


## 코드에 있는 한국어 문구 -> "파일:줄" (extract.py의 code_msgids와 같은 규칙)
func _code_msgids() -> Dictionary:
	var out := {}
	var re_func := RegEx.create_from_string("^\\s*(static\\s+)?func\\s+(\\w+)")
	var re_dev := RegEx.create_from_string("push_warning|push_error|printerr|\\bprint\\(|load_errors\\.append|assert\\(")
	var re_str := RegEx.create_from_string("\"((?:[^\"\\\\]|\\\\.)*)\"")
	var files: PackedStringArray = []
	_gd_files("res://game", files)
	files.sort()
	for f in files:
		var fn := ""
		var lines := FileAccess.get_file_as_string(f).split("\n")
		for i in lines.size():
			var line: String = lines[i]
			var m := re_func.search(line)
			if m != null:
				fn = m.get_string(2)
			if line.strip_edges().begins_with("#") or re_dev.search(line) != null or SKIP_FUNCS.has(fn) or fn.begins_with("_selfcheck"):
				continue
			for lm in re_str.search_all(line):
				var before := line.substr(0, lm.get_start())
				if before.contains("#") and before.count("\"") % 2 == 0 and before.rfind("#") > before.rfind("\""):
					continue
				var t := lm.get_string(1)
				if _hangul.search(t) != null and not out.has(t.c_unescape()):
					out[t.c_unescape()] = "%s:%d" % [f, i + 1]
	return out


func _data_walk(x: Variant, file: String, out: Dictionary) -> void:
	if x is Dictionary:
		for k: String in x:
			if not k.begins_with("_"):
				_data_walk(x[k], file, out)
	elif x is Array:
		for v: Variant in x:
			_data_walk(v, file, out)
	elif x is String and _hangul.search(x) != null and not out.has(x):
		out[x] = file


func _all_msgids() -> Dictionary:
	var out := _code_msgids()
	for f in DirAccess.get_files_at("res://data"):
		if f.ends_with(".json"):
			_data_walk(JSON.parse_string(FileAccess.get_file_as_string("res://data/" + f)), "res://data/" + f, out)
	return out


func _po() -> Translation:
	return load(PO) as Translation


func _specs(s: String) -> PackedStringArray:
	var out: PackedStringArray = []
	for m in RegEx.create_from_string("%(?:%|[-+ 0#]*\\d*(?:\\.\\d+)?[sdfxXc])").search_all(s):
		out.append(m.get_string())
	return out


func _tokens(s: String) -> PackedStringArray:
	var out: PackedStringArray = []
	for m in RegEx.create_from_string("\\{\\w+\\}").search_all(s):
		out.append(m.get_string())
	out.sort()
	return out


## 보이는 글자 모으기(라벨·버튼·선택 상자·목록 항목).
func _texts(n: Node, out: PackedStringArray) -> void:
	if n is CanvasItem and not (n as CanvasItem).visible:
		return
	if n is Label:
		out.append((n as Label).text)
	elif n is Button:
		out.append((n as Button).text)
	if n is ItemList:
		for i in (n as ItemList).item_count:
			out.append((n as ItemList).get_item_text(i))
	if n is OptionButton:
		for i in (n as OptionButton).item_count:
			out.append((n as OptionButton).get_item_text(i))
	for c in n.get_children():
		_texts(c, out)


func _hangul_lines(texts: PackedStringArray) -> PackedStringArray:
	var bad: PackedStringArray = []
	for t in texts:
		if _has_hangul(t):
			bad.append(t)
	return bad


func _aim(collider: Object, pos: Vector3) -> Dictionary:
	return {"collider": collider, "position": pos, "normal": Vector3.UP}


func _machine(type: String, pos: Vector3) -> StructurePiece:
	var ev := bs.placer.evaluate(type, _aim(ground, pos), Vector3(0, 0.3, 12), 0.0)
	if not ev["ok"]:
		_fail("%s 배치 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])


func test_translation_registered_and_fallback_is_korean() -> void:
	var list: PackedStringArray = ProjectSettings.get_setting("internationalization/locale/translations", PackedStringArray())
	assert_true(list.has(PO), "프로젝트 설정에 en.po 등록: %s" % [list])
	assert_eq(ProjectSettings.get_setting("internationalization/locale/fallback"), "ko", "번역이 없는 언어는 한국어 원문")
	assert_eq(TranslationServer.get_locale(), "ko", "시험 중 기본은 한국어")
	assert_eq(L.t("설정"), "설정")
	Settings.set_value("language", "en")
	assert_eq(TranslationServer.get_locale(), "en")
	assert_eq(L.t("설정"), "Settings")
	assert_eq(L.t("%s x%d 획득") % ["Wood", 3], "Got Wood x3")
	assert_eq(L.t(""), "", "빈 문구는 그대로")
	assert_eq(L.t("목록에 없는 문구"), "목록에 없는 문구", "번역이 없으면 원문")


func test_every_visible_korean_text_has_english() -> void:
	var tr := _po()
	assert_true(tr != null, "en.po 읽기")
	if tr == null:
		return
	var ids := _all_msgids()
	assert_gt(ids.size(), 300, "찾은 문구 수 %d" % ids.size())
	var missing: PackedStringArray = []
	for k: String in ids:
		if String(tr.get_message(k)).is_empty():
			missing.append("%s %s" % [ids[k], k.c_escape()])
	assert_true(missing.is_empty(), "번역 없는 문구 %d개(python3 tools/i18n/extract.py --update 후 채우기):\n%s" % [missing.size(), "\n".join(missing.slice(0, 15))])
	var unused: PackedStringArray = []
	for k in tr.get_message_list():
		if not ids.has(String(k)):
			unused.append(String(k).c_escape())
	assert_true(unused.is_empty(), "더 이상 안 쓰는 번역 %d개: %s" % [unused.size(), ", ".join(unused.slice(0, 10))])


func test_placeholders_match_and_english_has_no_hangul() -> void:
	var tr := _po()
	var bad: PackedStringArray = []
	for k in tr.get_message_list():
		var src := String(k)
		var en := String(tr.get_message(k))
		if _specs(src) != _specs(en):
			bad.append("서식 %s → %s" % [src.c_escape(), en.c_escape()])
		if _tokens(src) != _tokens(en):
			bad.append("키 자리 %s → %s" % [src.c_escape(), en.c_escape()])
		if _has_hangul(en):
			bad.append("한글 남음 %s" % en.c_escape())
	assert_true(bad.is_empty(), "\n".join(bad))


func test_language_setting_saved_and_resolved() -> void:
	assert_eq(Settings.DEFAULTS["language"], "auto", "처음 실행은 시스템 언어를 따름")
	assert_eq(Settings.resolve_locale("auto", "ko"), "ko", "한국어 PC")
	assert_eq(Settings.resolve_locale("auto", "en"), "en")
	assert_eq(Settings.resolve_locale("auto", "ja"), "en", "번역 없는 언어 PC는 영어")
	assert_eq(Settings.resolve_locale("ko", "en"), "ko", "직접 고르면 그 언어")
	assert_eq(Settings.resolve_locale("en", "ko"), "en")
	Settings.set_value("language", "fr")
	assert_eq(Settings.get_value("language"), "auto", "모르는 값은 자동")
	var hits := [0]
	var cb := func() -> void: hits[0] += 1
	Settings.language_changed.connect(cb)
	Settings.set_value("language", "en")
	Settings.set_value("mouse_sensitivity", 1.5)
	Settings.set_value("language", "ko")
	Settings.language_changed.disconnect(cb)
	assert_eq(hits[0], 2, "언어가 실제로 바뀔 때만 신호")
	var keep := Settings.path
	Settings.path = "user://test_settings_lang.cfg"
	Settings.set_value("language", "en")
	assert_eq(Settings.save_file(), OK)
	Settings.reset_to_defaults()
	assert_eq(TranslationServer.get_locale(), "ko", "기본값 = 자동(시험 중 한국어)")
	assert_eq(Settings.load_file(), OK)
	Settings.apply()
	assert_eq(Settings.get_value("language"), "en", "저장한 언어 불러오기")
	assert_eq(TranslationServer.get_locale(), "en")
	DirAccess.remove_absolute(ProjectSettings.globalize_path(Settings.path))
	Settings.path = keep
	Settings.set_value("mouse_sensitivity", 1.0)


func test_data_names_in_english() -> void:
	Settings.set_value("language", "en")
	var bad: PackedStringArray = []
	var names: PackedStringArray = []
	for id in ItemDB.get_all_ids():
		names.append(ItemDB.get_display_name(id))
	for t: String in StructureDB.pieces:
		names.append(StructureDB.piece_name(t))
	for t: String in StructureDB.tiers:
		names.append(StructureDB.tier_name(t))
	for t: String in MachineDB.machines:
		names.append(MachineDB.machine_name(t))
	for id in TechDB.order:
		names.append(TechDB.tech_name(id))
	var keep_weather := WorldTime.weather
	for w in WorldTime.weather_ids():
		WorldTime.weather = w
		names.append(WorldTime.weather_name())
	WorldTime.weather = keep_weather
	var gen := TerrainGen.new(DataFiles.load_dict("res://data/world.json")["terrain"])
	for b: String in gen.cfg["biomes"]:
		names.append(gen.biome_name(b))
	for kind in ["cabinet", "fridge", "wardrobe", "medcabinet", "toolbox", "crate"]:
		var lc := LootContainer.new()
		lc.kind = kind
		names.append(lc.display_name())
		lc.free()
	for n in names:
		if n.is_empty() or _has_hangul(n):
			bad.append(n)
	assert_gt(names.size(), 60, "이름 %d개" % names.size())
	assert_true(bad.is_empty(), "영어로 안 바뀐 이름: %s" % [bad])
	assert_eq(ItemDB.get_display_name("pistol"), "Pistol")
	assert_eq(MachineDB.machine_name("campfire"), "Campfire")


func test_english_game_screens_have_no_hangul() -> void:
	Settings.set_value("language", "en")
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(2)
	player.tech.start_new()
	player.objectives.start_new()
	hud.refresh_objective()
	var texts: PackedStringArray = []
	_texts(hud, texts)
	assert_true(hud.get_help_text().begins_with("WASD move"), hud.get_help_text())
	assert_true(hud.get_objective_text().begins_with("First day 1/10: Gather 5 wood"), hud.get_objective_text())
	assert_true(hud.get_objective_text().contains("left-click"), hud.get_objective_text())
	assert_true(InputSetup.fill_keys(L.t("찬장·옷장·약장을 바라보고 {interact}")).contains("press E"), "키 자리표시 채움")
	# 인벤토리·제작·연구
	player.inventory.add_item("wood", 12)
	player.inventory.add_item("pistol", 1)
	player.inventory.add_item("pistol_ammo", 10)
	GameCommands.items.request_equip(player, "pistol")
	hud.set_inventory_open(true)
	_texts(hud, texts)
	hud.set_inventory_open(false)
	hud.set_crafting_open(true)
	_texts(hud, texts)
	assert_true(hud.get_research_lines()[0].contains("] Fire  ← "), hud.get_research_lines()[0])
	hud.set_crafting_open(false)
	# 기계 창(모닥불·발전기·보관함)
	for spec: Array in [["campfire", Vector3(-3, 0, 9)], ["generator", Vector3(3, 0, 9)], ["storage", Vector3(0, 0, 7)]]:
		var piece := _machine(spec[0], spec[1])
		await physics_frames(2)
		hud.desk.open_machine(piece)
		_texts(hud, texts)
		hud.desk.close_machine()
	# 건축 모드 안내(건축·기계 메뉴)
	player.build.set_active(true)
	texts.append_array(player.build.status_lines())
	player.build.category = 1
	texts.append_array(player.build.status_lines())
	player.build.open_menu()
	_texts(player.build.menu, texts)
	for c in 2:
		player.build.set_category(c)
		player.build.open_menu()
		for i in player.build.menu.items.size():
			player.build.menu.point_at(i)
			texts.append(player.build.menu.center_text())
	player.build.set_active(false)
	# 알림: 재료 부족·작업대 없음·먼 곳·사용·장착
	GameCommands.craft.request_craft(player, "first_aid_kit")
	GameCommands.craft.request_craft(player, "bandage")
	GameCommands.craft.request_research(player, "fire")
	GameCommands.build.request_place(player, "foundation", _aim(ground, Vector3(0, 0, -25)))
	player.inventory.add_item("bandage", 1)
	for i in player.inventory.slot_count:
		var slot: Variant = player.inventory.get_slot(i)
		if slot != null and slot["id"] == "bandage":
			player.stats.bleeding = true
			GameCommands.items.request_use_slot(player, i)
			break
	GameCommands.items.request_equip(player, "")
	texts.append_array(notes)
	assert_gt(notes.size(), 3, "알림 %s" % [notes])
	# 상호작용 안내
	var lc := LootContainer.new()
	lc.kind = "cabinet"
	arena.add_child(lc)
	texts.append(lc.get_interaction_prompt())
	# 영어 상태에서 새로 만든 설정·시작 메뉴
	var panel := SettingsPanel.new()
	arena.add_child(panel)
	var menu: Control = load("res://game/ui/main_menu.gd").new()
	arena.add_child(menu)
	await process_frames(1)
	_texts(panel, texts)
	panel.show_keys()
	_texts(panel, texts)
	_texts(menu, texts)
	assert_true(texts.has("Language (언어)") and texts.has("Auto (system language)") and texts.has("New game"), "설정·메뉴 영어")
	var bad := _hangul_lines(texts)
	assert_true(bad.is_empty(), "영어 화면에 남은 한글 %d줄:\n%s" % [bad.size(), "\n".join(bad.slice(0, 15))])
	assert_gt(texts.size(), 40, "확인한 글자 %d줄" % texts.size())
	panel.queue_free()
	menu.queue_free()


func test_menus_switch_language_live() -> void:
	# 한국어로 만든 화면이 설정에서 언어를 바꾸면 바로 바뀌고, 다시 한국어로 돌아오는지
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	var pause := PauseMenu.new()
	arena.add_child(pause)
	var menu: Control = load("res://game/ui/main_menu.gd").new()
	arena.add_child(menu)
	await process_frames(2)
	pause.open()
	assert_true(hud.get_help_text().begins_with("WASD 이동"))
	var settings := pause.settings
	settings.visible = true
	var lang := settings.control_for("language") as OptionButton
	assert_true(lang != null, "설정에 언어 선택")
	assert_eq(lang.get_item_text(lang.selected), "자동 (시스템 언어)")
	var en_index := -1
	for i in lang.item_count:
		if str(lang.get_item_metadata(i)) == "en":
			en_index = i
	lang.select(en_index)
	lang.item_selected.emit(en_index)
	assert_eq(Settings.get_value("language"), "en", "선택 상자로 언어 바꿈")
	await process_frames(2)  # 시계·체온·F3 정보는 매 프레임 다시 씀
	var texts: PackedStringArray = []
	_texts(pause, texts)
	settings.show_keys()
	_texts(settings, texts)
	settings.show_main()
	_texts(menu, texts)
	hud.set_crafting_open(true)
	_texts(hud, texts)
	hud.set_crafting_open(false)
	_texts(hud, texts)
	var bad := _hangul_lines(texts)
	assert_true(bad.is_empty(), "바꾼 뒤 남은 한글 %d줄:\n%s" % [bad.size(), "\n".join(bad.slice(0, 15))])
	assert_true(texts.has("Resume") and texts.has("Key bindings") and texts.has("New game") and hud.vitals._bleed_label.text == "Bleeding (needs a bandage)", "영어로 바뀜")
	assert_eq(lang.get_item_text(lang.selected), "English")
	pause.close()
	settings.visible = false
	Settings.set_value("language", "ko")
	await process_frames(2)
	texts.clear()
	_texts(menu, texts)
	_texts(hud, texts)
	assert_true(texts.has("새 게임") and hud.vitals._bleed_label.text == "출혈 중 (붕대 필요)", "한국어로 되돌아옴")
	assert_true(hud.get_help_text().begins_with("WASD 이동"), hud.get_help_text())
	pause.queue_free()
	menu.queue_free()


func test_josa_follows_the_last_letter() -> void:
	assert_eq(L.josa("돌 사각 토대(으)로 강화"), "돌 사각 토대로 강화")
	assert_eq(L.josa("돌 벽(으)로 강화"), "돌 벽으로 강화")
	assert_eq(L.josa("창틀(으)로 강화"), "창틀로 강화", "ㄹ 받침")
	assert_eq(L.josa("건축 망치이(가) 없습니다"), "건축 망치가 없습니다")
	assert_eq(L.josa("생존자 한솔을(를) 만났습니다"), "생존자 한솔을 만났습니다")
	assert_eq(L.josa("Bat이(가) 부서졌습니다"), "Bat이(가) 부서졌습니다", "한글이 아니면 그대로")
