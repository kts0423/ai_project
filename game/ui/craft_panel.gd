## 제작·연구 창. 왼쪽은 제작 목록(갈래·별표·찾기로 거르기) 또는 기술 나무, 오른쪽은 고른 것의 설명·재료(가진 수/필요 수)·개수·만들기 단추.
## 무엇을 할지는 신호로 알리고 실제 제작·연구는 HUD가 GameCommands로 한다.
class_name CraftPanel
extends PanelContainer

signal craft_requested(recipe: String, times: int)
signal research_requested(id: String)
## 제작 ↔ 연구: 기술 나무는 창이 더 넓다
signal tab_changed

## 연구 목록에서 뜯어보기 줄의 값 앞에 붙는 표시
const ANALYZE := "analyze:"
const GROW_BENCH := "bench"
const STARRED := "*"  # 갈래 자리에 쓰는 "별표만"
const MAX_TIMES := 99
const INITIALS := "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
const READY := Color(0.95, 0.95, 0.9)
const LACK := Color(0.62, 0.62, 0.62)
const LOCKED := Color(0.62, 0.52, 0.42)

var recipes := ItemList.new()
var research := TechTree.new()
var search := LineEdit.new()
var times := 1  # 한 번에 만들 개수
var filter := ""
var chips: Dictionary = {}  # 갈래("" = 전체) -> Button
var recipe_lines: PackedStringArray = []  # 줄마다의 전체 글(이름·재료·상태): 도움말과 시험에 쓴다
var research_lines: PackedStringArray = []
var research_ids: PackedStringArray = []  # research_lines와 같은 순서
var _player: Player
var _bench: StructurePiece
## 목록의 순서: 창을 열 때와 연구를 마쳤을 때만 정한다(열어 둔 동안 줄이 움직이면 잘못 누르기 쉽다)
var _craft_order: PackedStringArray = []
var _research_order: PackedStringArray = []
var _tab_craft: Button
var _tab_research: Button
var _hint := Label.new()
var _chip_row := HBoxContainer.new()
var _icon := TextureRect.new()
var _name := Label.new()
var _state := Label.new()
var _about := Label.new()
var _needs := VBoxContainer.new()
var _go: Button
var _stale := false  # 안 보이는 동안 기술 나무를 새로 쓰지 않음
var _amount := HBoxContainer.new()  # 개수 고르기 줄
var _times := Label.new()
var _star: Button
var _shown := ""  # 오른쪽에 보이는 재료 묶음(같으면 다시 만들지 않는다)


func _init() -> void:
	name = "CraftingPanel"
	visible = false
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 10)
	add_child(vb)
	var head := HBoxContainer.new()
	vb.add_child(head)
	_tab_craft = _tab(head, "제작", false)
	_tab_research = _tab(head, "연구", true)
	_hint.name = "CraftingHint"
	_hint.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_hint.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	_hint.add_theme_font_size_override("font_size", 14)
	_hint.add_theme_color_override("font_color", UiTheme.SOFT)
	head.add_child(_hint)
	_chip_row.add_theme_constant_override("separation", 5)
	vb.add_child(_chip_row)
	for g: String in [""] + ItemGroups.IDS:
		var b := UiTheme.button("전체" if g.is_empty() else str(ItemGroups.NAMES[g]), _on_chip.bind(g), "", Vector2(0, 30))
		b.toggle_mode = true
		b.add_theme_font_size_override("font_size", 15)
		_chip_row.add_child(b)
		chips[g] = b
	var star := UiTheme.button("★", _on_chip.bind(STARRED), "", Vector2(0, 30))
	star.toggle_mode = true
	_chip_row.add_child(star)
	chips[STARRED] = star
	search.clear_button_enabled = true
	search.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	search.custom_minimum_size = Vector2(150, 30)
	search.add_theme_font_size_override("font_size", 15)
	search.text_changed.connect(func(_t: String) -> void: _refilter())
	search.text_submitted.connect(func(_t: String) -> void: focus_list())
	_chip_row.add_child(search)
	var both := HBoxContainer.new()
	both.size_flags_vertical = Control.SIZE_EXPAND_FILL
	both.add_theme_constant_override("separation", 16)
	vb.add_child(both)
	recipes.name = "Recipes"
	recipes.custom_minimum_size.x = 430
	recipes.size_flags_vertical = Control.SIZE_EXPAND_FILL
	recipes.allow_search = false  # 글자 키는 창 여닫기에 쓴다
	recipes.fixed_icon_size = Vector2i(28, 28)
	recipes.allow_rmb_select = true
	recipes.item_selected.connect(func(_i: int) -> void:
		times = 1
		show_detail())
	recipes.item_activated.connect(func(_i: int) -> void: _on_go())
	recipes.item_clicked.connect(func(_i: int, _at: Vector2, button: int) -> void:
		if button == MOUSE_BUTTON_RIGHT:
			toggle_star())
	recipes.gui_input.connect(_on_list_input)
	both.add_child(recipes)
	research.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	research.size_flags_stretch_ratio = 3.2
	research.size_flags_vertical = Control.SIZE_EXPAND_FILL
	research.picked_changed.connect(show_detail)
	research.activated.connect(func(id: String) -> void: research_requested.emit(id))
	both.add_child(research)
	_build_detail(both)


func _tab(parent: Control, msgid: String, to_research: bool) -> Button:
	var b := UiTheme.button(msgid, func() -> void:
		show_tab(to_research)
		focus_list(), "TabButton")
	b.toggle_mode = true
	b.add_theme_font_size_override("font_size", 19)
	parent.add_child(b)
	return b


func _build_detail(parent: Control) -> void:
	var vb := VBoxContainer.new()
	vb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	vb.custom_minimum_size.x = 280
	vb.add_theme_constant_override("separation", 8)
	parent.add_child(vb)
	var top := HBoxContainer.new()
	top.add_theme_constant_override("separation", 12)
	vb.add_child(top)
	_icon.custom_minimum_size = Vector2(64, 64)
	_icon.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_icon.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	top.add_child(_icon)
	var names := VBoxContainer.new()
	names.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	names.alignment = BoxContainer.ALIGNMENT_CENTER
	top.add_child(names)
	_star = UiTheme.button("☆", toggle_star, "", Vector2(38, 38))
	_star.size_flags_vertical = Control.SIZE_SHRINK_BEGIN
	_star.focus_mode = Control.FOCUS_NONE
	top.add_child(_star)
	_name.add_theme_font_size_override("font_size", 21)
	names.add_child(_name)
	names.add_child(_state)
	for l: Label in [_name, _state, _about]:
		l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_state.add_theme_font_size_override("font_size", 15)
	_about.add_theme_color_override("font_color", UiTheme.SOFT)
	vb.add_child(_about)
	_needs.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_needs.add_theme_constant_override("separation", 5)
	vb.add_child(_needs)
	_amount.add_theme_constant_override("separation", 6)
	vb.add_child(_amount)
	var word := UiTheme.title("개수", 16)
	word.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_amount.add_child(word)
	_amount.add_child(UiTheme.button("−", func() -> void: set_times(times - 1), "", Vector2(38, 34)))
	_times.custom_minimum_size.x = 44
	_times.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_times.add_theme_font_size_override("font_size", 19)
	_amount.add_child(_times)
	_amount.add_child(UiTheme.button("+", func() -> void: set_times(times + 1), "", Vector2(38, 34)))
	_amount.add_child(UiTheme.button("최대", func() -> void: set_times(MAX_TIMES), "", Vector2(0, 34)))
	_go = UiTheme.button("만들기", _on_go, "PrimaryButton", Vector2(0, 42))
	vb.add_child(_go)


func open(p: Player, bench: StructurePiece, at_research: bool) -> void:
	_player = p
	filter = ""
	search.text = ""
	times = 1
	visible = true
	sort_rows(bench)
	recipes.get_v_scroll_bar().value = 0.0
	research.scroll_vertical = 0
	research.scroll_horizontal = 0
	research.picked = ""
	show_tab(at_research and p != null and p.tech.enabled)
	focus_list()


func show_tab(to_research: bool) -> void:
	_tab_craft.set_pressed_no_signal(not to_research)
	_tab_research.set_pressed_no_signal(to_research)
	recipes.visible = not to_research
	research.visible = to_research
	if _player != null:
		refresh(_bench)
	_chip_row.visible = not to_research
	if to_research and research.picked.is_empty():
		research.select_first()
	elif not to_research and recipes.get_selected_items().is_empty() and recipes.item_count > 0:
		recipes.select(0)
	show_detail()
	tab_changed.emit()


func on_research() -> bool:
	return research.visible


func focus_list() -> void:
	if not is_visible_in_tree():
		return
	if on_research():
		research.focus_picked()
	else:
		recipes.grab_focus()


func set_hint(text: String) -> void:
	_hint.text = text


## 목록에서 왼쪽·오른쪽: 개수, 재장전 키(패드 Y): 별표, Ctrl+F: 찾기.
func _on_list_input(event: InputEvent) -> void:
	if event.is_action_pressed("ui_left", true) or event.is_action_pressed("ui_right", true):
		set_times(times + (1 if event.is_action("ui_right") else -1))
	elif event.is_action_pressed("reload"):
		toggle_star()
	elif event is InputEventKey and event.is_pressed() and (event as InputEventKey).keycode == KEY_F and (event as InputEventKey).is_command_or_control_pressed():
		search.grab_focus()
	else:
		return
	recipes.accept_event()


## 게임패드 LB·RB: 제작 ↔ 연구.
func _input(event: InputEvent) -> void:
	if is_visible_in_tree() and event is InputEventJoypadButton and _tab_research.visible and (event.is_action_pressed("build_prev") or event.is_action_pressed("build_next")):
		show_tab(not on_research())
		focus_list()
		get_viewport().set_input_as_handled()


func _on_chip(group: String) -> void:
	filter = group
	_refilter()


## 거르는 조건이 바뀌었다: 목록을 새로 쓰고, 고른 것이 빠졌으면 맨 위를 고른다.
func _refilter() -> void:
	refresh(_bench)
	if recipes.get_selected_items().is_empty() and recipes.item_count > 0:
		recipes.select(0)
		times = 1
	recipes.get_v_scroll_bar().value = 0.0
	show_detail()


func _picked() -> String:
	if on_research():
		return research.picked
	var sel := recipes.get_selected_items()
	return str(recipes.get_item_metadata(sel[0])) if not sel.is_empty() else ""


func _on_go() -> void:
	var id := _picked()
	if id.is_empty():
		return
	if on_research():
		research_requested.emit(id)
	else:
		craft_requested.emit(id, times)


## 지금 재료로 만들 수 있는 횟수(없어도 1: 드는 재료를 보여 주려고).
func max_times(id: String) -> int:
	var n := MAX_TIMES
	var need: Dictionary = CraftingDB.get_recipe(id)["inputs"]
	for item: String in need:
		n = mini(n, _player.inventory.count_item(item) / maxi(1, int(need[item])))
	return maxi(1, n)


func set_times(n: int) -> void:
	times = n
	show_detail()


func toggle_star() -> void:
	var id := _picked()
	if id.is_empty() or on_research():
		return
	Settings.set_favorite(id, not Settings.favorites.has(id))
	if filter == STARRED:
		_refilter()
	else:
		refresh(_bench)


## 찾는 말이 이름이나 재료 이름에 있는가. 띄어쓰기와 대소문자는 보지 않고, 첫소리만 써도 된다(ㅂㄷ → 붕대).
static func matches(recipe: String, text: String) -> bool:
	var want := _plain(text)
	if want.is_empty():
		return true
	var by_initials := true
	for ch in want:
		by_initials = by_initials and INITIALS.contains(ch)
	var names: Array = [CraftingDB.get_display_name(recipe)]
	for item: String in CraftingDB.get_recipe(recipe)["inputs"]:
		names.append(ItemDB.get_display_name(item))
	for n: String in names:
		if (initials(_plain(n)) if by_initials else _plain(n)).contains(want):
			return true
	return false


static func _plain(text: String) -> String:
	return text.to_lower().replace(" ", "")


static func initials(text: String) -> String:
	var out := ""
	for ch in text:
		var c := ch.unicode_at(0) - 0xAC00
		out += INITIALS[c / 588] if c >= 0 and c < 11172 else ch
	return out


# ---------------------------------------------------------------- 목록

## 별표를 단 것 → 지금 만들 수 있는 것 → 재료가 모자란 것 → 연구가 필요한 것. 연구는 할 수 있는 것부터, 끝난 것은 맨 뒤.
func sort_rows(bench: StructurePiece) -> void:
	_bench = bench
	if _player == null:
		return
	var ranked: Array = []
	for id in CraftingDB.get_recipe_ids():
		var locked := not _player.tech.lock_reason("recipes", id).is_empty()
		ranked.append([-1 if Settings.favorites.has(id) else (2 if locked else (0 if CraftingDB.has_inputs(_player.inventory, id) else 1)), ranked.size(), id])
	_craft_order = _ids_by_rank(ranked)
	ranked = []
	for id in TechDB.order:
		if not TechDB.get_tech(id)["start"]:
			ranked.append([_research_state(id)[0], ranked.size(), id])
	_research_order = _ids_by_rank(ranked)


static func _ids_by_rank(ranked: Array) -> PackedStringArray:
	ranked.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1]))
	var out: PackedStringArray = []
	for r: Array in ranked:
		out.append(r[2])
	return out


func _level() -> int:
	return MachineDB.bench_level(_bench.type) if is_instance_valid(_bench) else 0


func _has_all(cost: Dictionary) -> bool:
	for item: String in cost:
		if _player.inventory.count_item(item) < int(cost[item]):
			return false
	return true


## 연구 하나의 [순서(0 = 바로 할 수 있음 ~ 4 = 끝남), 꼬리표].
func _research_state(id: String) -> Array:
	var level := _level()
	if _player.tech.unlocked.has(id):
		return [4, L.t("[완료]")]
	var block := _player.tech.research_block(id)
	if not block.is_empty():
		return [3, "[%s]" % block]
	if level > 0 and level < TechDB.bench_of(id) or level == 0 and TechDB.bench_of(id) > 1:
		return [2, L.t("[%d단계 작업대 필요]") % TechDB.bench_of(id)]
	var has_all := _has_all(TechDB.get_tech(id)["cost"])
	if level == 0:
		return [0 if has_all else 1, L.t("[작업대 근처에서]")]
	return [0, L.t("[연구 가능]")] if has_all else [1, L.t("[재료 부족]")]


## 목록과 오른쪽 설명을 새로 쓴다(고른 줄과 보던 곳은 그대로).
func refresh(bench: StructurePiece) -> void:
	_bench = bench
	if _player == null:
		return
	(chips[STARRED] as Button).tooltip_text = L.t("별표를 단 것만")
	search.placeholder_text = L.t("이름·재료로 찾기")
	for g: String in chips:
		(chips[g] as Button).set_pressed_no_signal(g == filter)
	# 물건이 바뀔 때마다 불리므로 보이는 쪽만 새로 쓴다(다른 쪽은 열 때)
	_stale = true
	if on_research():
		fill_research()
	else:
		_refill(recipes, _fill_recipes)
	_tab_research.visible = _player.tech.enabled
	show_detail()


func _refill(list: ItemList, fill: Callable) -> void:
	var sel := list.get_selected_items()
	var keep := str(list.get_item_metadata(sel[0])) if not sel.is_empty() else ""
	var scroll := list.get_v_scroll_bar().value
	list.clear()
	fill.call()
	for i in list.item_count:
		if not keep.is_empty() and str(list.get_item_metadata(i)) == keep:
			list.select(i)
	list.get_v_scroll_bar().set_deferred("value", scroll)


func _add(list: ItemList, lines: PackedStringArray, id: String, short: String, full: String, icon: Texture2D, color: Color) -> void:
	var i := list.add_item(short, icon)
	list.set_item_metadata(i, id)
	list.set_item_tooltip(i, full)
	list.set_item_custom_fg_color(i, color)
	lines.append(full)


func _fill_recipes() -> void:
	recipe_lines.clear()
	for id in _craft_order:
		var starred := Settings.favorites.has(id)
		if not (filter.is_empty() or (starred if filter == STARRED else ItemGroups.of(_output(id)) == filter)) or not matches(id, search.text):
			continue
		var locked := not _player.tech.lock_reason("recipes", id).is_empty()
		var ok := not locked and CraftingDB.has_inputs(_player.inventory, id)
		var tag := "[%s]" % _player.tech.lock_text("recipes", id) if locked else (L.t("[가능]") if ok else L.t("[재료 부족]"))
		var title := CraftingDB.get_display_name(id)
		_add(recipes, recipe_lines, id, ("★ " if starred else "") + title + ("   " + tag if locked else ""), "%s  ←  %s   %s" % [title, BuildMode.have_text(_player, CraftingDB.get_recipe(id)["inputs"]), tag],
			ItemDB.get_icon(_output(id)), READY if ok else (LOCKED if locked else LACK))


## 기술 나무와 그 내용을 글로 쓴 목록(할 수 있는 것부터): 새 게임(진행 요소 켜짐)에서만 찬다.
func fill_research() -> void:
	_stale = false
	research_lines.clear()
	research_ids.clear()
	research.begin()
	if _player.tech.enabled:
		_put_research()
	research.done()


func _put_research() -> void:
	var near := _level() > 0
	var nxt := MachineDB.next_stage(_bench.type) if near else {}
	if not nxt.is_empty():  # 곁의 작업대를 다음 단계로
		var ok := _has_all(nxt["cost"])
		var title := L.t("▲ 작업대 키우기: %s → %s") % [_bench.display_name(), MachineDB.machine_name(nxt["type"])]
		_row(GROW_BENCH, title, "", "%s  ←  %s   %s" % [title, BuildMode.have_text(_player, nxt["cost"]), L.t("[가능]") if ok else L.t("[재료 부족]")], TechTree.READY if ok else TechTree.SHORT)
	for id in _research_order:
		var t := TechDB.get_tech(id)
		var st := _research_state(id)
		var done: bool = st[0] == 4
		var look := TechTree.DONE if done else (TechTree.BLOCKED if st[0] == 3 else (TechTree.READY if st[0] == 0 and near else TechTree.SHORT))
		var bench := TechDB.bench_of(id)
		_row(id, L.t(t["name"]), "▲%d" % bench if bench > 1 and not done else "",
			"%s %s  ←  %s — %s" % [st[1], L.t(t["name"]), StructureDB.cost_text(t["cost"]) if done else BuildMode.have_text(_player, t["cost"]), L.t(t["desc"])], look)
	# 설계도로 배우는 것: 같은 물건이 있으면 뜯어보고 배울 수 있다
	for recipe: String in BlueprintDB.all():
		var tag := _analyze_tag(recipe)
		var look := TechTree.DONE if not _player.tech.can_learn(recipe) else (TechTree.READY if near and _has_all(_analyze_cost(recipe)) else TechTree.SHORT)
		_row(ANALYZE + recipe, CraftingDB.get_display_name(recipe), "", "%s  ←  %s   %s" % [L.t("뜯어보기 — %s 제작법") % CraftingDB.get_display_name(recipe), StructureDB.cost_text(BlueprintDB.analyze_cost(recipe)), tag], look)


func _row(id: String, title: String, tag: String, full: String, look: int) -> void:
	research.put(id, title, tag, full, look)
	research_lines.append(full)
	research_ids.append(id)


## 뜯어보기에 드는 것: 같은 물건 하나와 고철.
func _analyze_cost(recipe: String) -> Dictionary:
	var c: Dictionary = BlueprintDB.analyze_cost(recipe).duplicate()
	c[BlueprintDB.sample_of(recipe)] = 1
	return c


func _analyze_tag(recipe: String) -> String:
	if not _player.tech.can_learn(recipe):
		return L.t("[완료]")
	if _level() == 0:
		return L.t("[작업대 근처에서]")
	return L.t("[뜯어보기 가능]") if _has_all(_analyze_cost(recipe)) else L.t("[재료 부족]")


static func _output(recipe: String) -> String:
	var outs: Dictionary = CraftingDB.get_recipe(recipe).get("outputs", {})
	return str(outs.keys()[0]) if not outs.is_empty() else ""


# ---------------------------------------------------------------- 오른쪽 설명

func show_detail() -> void:
	var id := _picked()
	_star.visible = not on_research() and not id.is_empty()
	_amount.visible = _star.visible
	if id.is_empty() or _player == null:
		_fill_detail(null, "", "", "", {}, false)
		return
	if not on_research():
		var out := _output(id)
		var need := _player.tech.lock_text("recipes", id)
		var held := L.t("가진 수 %d") % _player.inventory.count_item(out)
		times = clampi(times, 1, max_times(id))
		_times.text = str(times)
		_amount.visible = need.is_empty()
		_star.text = "★" if Settings.favorites.has(id) else "☆"
		_star.tooltip_text = L.t("별표 떼기") if Settings.favorites.has(id) else L.t("별표 달기: 목록 맨 위에 모읍니다")
		var inputs := {}
		for item: String in CraftingDB.get_recipe(id)["inputs"]:
			inputs[item] = int(CraftingDB.get_recipe(id)["inputs"][item]) * times
		_fill_detail(ItemDB.get_icon(out), CraftingDB.get_display_name(id), need if not need.is_empty() else held, ItemFacts.describe(out),
			inputs, need.is_empty() and CraftingDB.has_inputs(_player.inventory, id), not need.is_empty())
		L.set_text(_go, "만들기")
		if times > 1:
			_go.text += " ×%d" % times
	elif id == GROW_BENCH:
		var nxt := MachineDB.next_stage(_bench.type) if is_instance_valid(_bench) else {}
		if not nxt.is_empty():
			_fill_detail(null, MachineDB.machine_name(nxt["type"]), L.t("작업대를 다음 단계로 키웁니다"), L.t("더 높은 단계의 연구를 할 수 있습니다."), nxt["cost"], _has_all(nxt["cost"]))
			L.set_text(_go, "작업대 키우기")
	elif id.begins_with(ANALYZE):
		var recipe := id.trim_prefix(ANALYZE)
		_fill_detail(ItemDB.get_icon(BlueprintDB.sample_of(recipe)), CraftingDB.get_display_name(recipe), _bare(_analyze_tag(recipe)), L.t("같은 물건을 하나 뜯어 만드는 법을 배웁니다. 설계도를 구해 읽어도 됩니다."),
			_analyze_cost(recipe), _player.tech.can_learn(recipe) and _level() > 0 and _has_all(_analyze_cost(recipe)))
		L.set_text(_go, "뜯어보기")
	else:
		var t := TechDB.get_tech(id)
		var st := _research_state(id)
		_fill_detail(null, L.t(t["name"]), _bare(st[1]), L.t(t["desc"]), t["cost"], st[0] == 0 and _level() > 0, st[0] >= 2)
		L.set_text(_go, "연구하기")


static func _bare(tag: String) -> String:
	return tag.trim_prefix("[").trim_suffix("]")


func _fill_detail(icon: Texture2D, title: String, state: String, about: String, cost: Dictionary, ok: bool, blocked := false) -> void:
	_icon.texture = icon
	_icon.visible = icon != null
	_name.text = title
	_state.text = state
	_state.add_theme_color_override("font_color", UiTheme.ACCENT if blocked else UiTheme.SOFT)
	_about.text = about
	_about.visible = not about.is_empty()
	_go.visible = not title.is_empty()
	_go.disabled = not ok
	var key := title
	for item: String in cost:
		key += "|%s %d/%d" % [item, _player.inventory.count_item(item), int(cost[item])]
	if key == _shown:
		return
	_shown = key
	for n in _needs.get_children():
		_needs.remove_child(n)
		n.queue_free()
	if cost.is_empty():
		return
	var head := UiTheme.title("필요한 재료", 15)
	head.add_theme_color_override("font_color", UiTheme.ACCENT)
	_needs.add_child(head)
	for item: String in cost:
		var row := HBoxContainer.new()
		row.add_theme_constant_override("separation", 10)
		var pic := TextureRect.new()
		pic.texture = ItemDB.get_icon(item)
		pic.custom_minimum_size = Vector2(30, 30)
		pic.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
		pic.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
		row.add_child(pic)
		var l := Label.new()
		l.text = ItemDB.get_display_name(item)
		l.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		row.add_child(l)
		var have := _player.inventory.count_item(item)
		var n := Label.new()
		n.text = "%d / %d" % [have, int(cost[item])]
		n.add_theme_color_override("font_color", UiTheme.GOOD if have >= int(cost[item]) else UiTheme.BAD)
		row.add_child(n)
		_needs.add_child(row)
