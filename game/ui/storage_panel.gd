## 보관함 창: 왼쪽은 보관함(또는 둘레 보관함 모두), 오른쪽은 가방. 갈래로 걸러 보고, 나눠 넣기와 정리를 한다.
## 무엇을 옮길지는 신호로 알리고 실제로 옮기는 일은 HUD가 GameCommands로 한다.
class_name StoragePanel
extends PanelContainer

## kind: take, put(item, half), put_all, put_away, unload(차 짐칸), tidy, sort_bag, group(item = 갈래)
signal requested(kind: String, item: String, half: bool)
## Shift+클릭: 몇 개를 옮길지 묻는다(kind = take, put)
signal amount_asked(kind: String, item: String)

const CELL := 62
const COLUMNS := 6
const HOT := Color(0.91, 0.69, 0.29, 0.16)

var filter := ""  # 보는 갈래("" = 전체)
var editing := false  # 갈래 단추가 맡을 갈래를 정하는 중
var carried := false  # 차 짐칸을 연 것(갈래·정리 단추 대신 짐 내리기)
var pack := false  # 동료의 짐을 연 것
var around := false  # 둘레 보관함을 모아 보는 중
var store_list := ItemList.new()
var bag_list := ItemList.new()
var chips: Dictionary = {}  # 갈래("" = 전체) -> Button
var buttons: Dictionary = {}  # kind -> Button
var _title := Label.new()
var _used := Label.new()
var _bar := ProgressBar.new()
var _keeps := Label.new()
var _store_name := Label.new()
var _bag_name := Label.new()
var _detail := Label.new()
var _hint := Label.new()
var _edit := Button.new()
var _machine: FactorySim.Machine
var _stores: Array[FactorySim.Machine] = []
var _inv: Inventory
var _tex: Callable  # 아이템 id -> 칸 그림


func _init() -> void:
	name = "StoragePanel"
	visible = false
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 6)
	add_child(vb)
	var head := HBoxContainer.new()
	head.add_theme_constant_override("separation", 10)
	vb.add_child(head)
	_title.add_theme_font_size_override("font_size", 20)
	_title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	head.add_child(_title)
	_bar.custom_minimum_size = Vector2(150, 10)
	_bar.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	_bar.show_percentage = false
	head.add_child(_bar)
	_used.add_theme_font_size_override("font_size", 17)
	head.add_child(_used)
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 5)
	vb.add_child(row)
	for g: String in [""] + ItemGroups.IDS:
		var b := Button.new()
		b.toggle_mode = true
		b.add_theme_font_size_override("font_size", 15)
		b.pressed.connect(_on_chip.bind(g))
		row.add_child(b)
		chips[g] = b
	var gap := Control.new()
	gap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.add_child(gap)
	_edit.toggle_mode = true
	_edit.add_theme_font_size_override("font_size", 15)
	_edit.toggled.connect(func(on: bool) -> void:
		editing = on
		filter = ""
		refresh())
	row.add_child(_edit)
	_keeps.add_theme_font_size_override("font_size", 15)
	_keeps.add_theme_color_override("font_color", Color(1.0, 0.92, 0.6))
	vb.add_child(_keeps)
	var both := HBoxContainer.new()
	both.size_flags_vertical = Control.SIZE_EXPAND_FILL
	both.add_theme_constant_override("separation", 14)
	vb.add_child(both)
	_side(both, _store_name, store_list, "take")
	_side(both, _bag_name, bag_list, "put")
	_detail.add_theme_font_size_override("font_size", 16)
	_detail.custom_minimum_size.y = 24
	_detail.clip_text = true
	vb.add_child(_detail)
	var acts := HBoxContainer.new()
	acts.add_theme_constant_override("separation", 6)
	vb.add_child(acts)
	for kind: String in ["put_all", "unload", "put_away", "tidy", "around", "sort_bag"]:
		var b := Button.new()
		b.add_theme_font_size_override("font_size", 16)
		b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		acts.add_child(b)
		buttons[kind] = b
		if kind == "around":
			b.toggle_mode = true
			b.toggled.connect(func(on: bool) -> void:
				around = on
				refresh())
		else:
			b.pressed.connect(func() -> void: requested.emit(kind, "", false))
	_hint.add_theme_font_size_override("font_size", 14)
	_hint.modulate = Color(1, 1, 1, 0.7)
	vb.add_child(_hint)


func _side(parent: Node, label: Label, list: ItemList, kind: String) -> void:
	var vb := VBoxContainer.new()
	vb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	parent.add_child(vb)
	label.add_theme_font_size_override("font_size", 16)
	vb.add_child(label)
	list.size_flags_vertical = Control.SIZE_EXPAND_FILL
	list.max_columns = COLUMNS
	list.same_column_width = true
	list.fixed_column_width = CELL
	list.icon_mode = ItemList.ICON_MODE_TOP
	list.fixed_icon_size = Vector2i(CELL - 8, CELL - 8)
	list.max_text_lines = 1
	list.allow_search = false
	list.allow_rmb_select = true
	list.add_theme_font_size_override("font_size", 13)
	list.item_activated.connect(func(i: int) -> void: _move(list, kind, i, false))
	list.item_clicked.connect(func(i: int, _at: Vector2, button: int) -> void:
		if button == MOUSE_BUTTON_RIGHT:
			_move(list, kind, i, true)
		elif button == MOUSE_BUTTON_LEFT and Input.is_key_pressed(KEY_SHIFT):
			amount_asked.emit(kind, str(list.get_item_metadata(i))))
	list.item_selected.connect(func(_i: int) -> void:
		(bag_list if list == store_list else store_list).deselect_all()
		_show_detail())
	vb.add_child(list)


func _move(list: ItemList, kind: String, index: int, half: bool) -> void:
	var item := str(list.get_item_metadata(index))
	if not item.is_empty():
		requested.emit(kind, item, half)


func _on_chip(group: String) -> void:
	if editing and not group.is_empty():
		requested.emit("group", group, false)
	else:
		filter = group
	refresh()


func open(tex: Callable, trunk := false, p_pack := false) -> void:
	carried = trunk
	pack = p_pack
	for kind: String in ["put_away", "tidy", "around"]:
		buttons[kind].visible = not trunk
	buttons["unload"].visible = trunk and not pack
	_edit.visible = not trunk
	_keeps.visible = not trunk
	_tex = tex
	filter = ""
	editing = false
	around = false
	_edit.set_pressed_no_signal(false)
	buttons["around"].set_pressed_no_signal(false)
	store_list.clear()
	bag_list.clear()
	visible = true


## 내용을 새로 쓴다. m = 연 보관함, stores = 둘레 보관함들(m 포함).
func show_store(title: String, m: FactorySim.Machine, stores: Array[FactorySim.Machine], inv: Inventory) -> void:
	_title.text = title
	_machine = m
	_stores = stores
	_inv = inv
	refresh()


func refresh() -> void:
	if _machine == null or _inv == null:
		return
	var cap := int(_machine.def["capacity"])
	var held := FactorySim._total(_machine.inputs)
	if around:
		cap = 0
		held = 0
		for s in _stores:
			cap += int(s.def["capacity"])
			held += FactorySim._total(s.inputs)
	_bar.max_value = maxi(1, cap)
	_bar.value = held
	_used.text = "%d/%d" % [held, cap]
	for g: String in chips:
		var b: Button = chips[g]
		b.text = L.t("전체") if g.is_empty() else ItemGroups.group_name(g)
		b.disabled = editing and g.is_empty()
		b.set_pressed_no_signal(_machine.keeps.has(g) if editing else g == filter)
	_edit.text = L.t("다 정함") if editing else L.t("맡을 갈래 정하기")
	if editing:
		_keeps.text = L.t("이 보관함에 모을 갈래를 위에서 켜고 끄세요")
	else:
		_keeps.text = L.t("맡은 갈래: %s") % (L.t("정하지 않음(이미 든 물건만 더 모음)") if _machine.keeps.is_empty() else ", ".join(ItemGroups.IDS.filter(func(g: String) -> bool: return _machine.keeps.has(g)).map(ItemGroups.group_name)))
	_store_name.text = L.t("둘레 보관함 %d곳 모두") % _stores.size() if around else (L.t("동료의 짐") if pack else (L.t("짐칸") if carried else L.t("보관함")))
	_bag_name.text = L.t("가방")
	buttons["put_all"].text = L.t("쓸 만한 것 넣기") if pack else L.t("모두 넣기")
	buttons["unload"].text = L.t("둘레 보관함에 짐 내리기")
	buttons["put_away"].text = L.t("나눠 넣기")
	buttons["tidy"].text = L.t("보관함끼리 정리")
	buttons["around"].text = L.t("모아 보기")
	buttons["sort_bag"].text = L.t("가방 정리")
	buttons["put_all"].tooltip_text = L.t("무기, 가진 총의 탄약, 붕대, 음식을 빠른 칸만 남기고 넣기") if pack else L.t("빠른 칸 물건만 남기고 이 보관함에 넣기")
	buttons["unload"].tooltip_text = L.t("차 둘레 %dm 안 보관함의 제자리로 한 번에 옮기기") % int(StorageNet.RADIUS)
	buttons["put_away"].tooltip_text = L.t("가방의 물건을 둘레 보관함 %d곳의 제자리로") % _stores.size()
	buttons["tidy"].tooltip_text = L.t("흩어진 물건을 갈래를 맡은 보관함이나 가장 많이 든 곳으로 모으기")
	buttons["around"].tooltip_text = L.t("둘레 %dm 안 보관함의 물건을 한꺼번에 보고 꺼내기") % int(StorageNet.RADIUS)
	_hint.text = L.t("더블클릭/Enter: 모두 옮기기 · 우클릭: 절반 · Shift+클릭: 개수 고르기 · %s/Esc: 닫기") % InputSetup.first_key("interact")
	_fill_store()
	_fill_bag()
	_show_detail()


## 지금 왼쪽 목록에 보이는 이 물건의 수.
func held_count(item: String) -> int:
	return int((StorageNet.totals(_stores) if around else _machine.inputs).get(item, 0))


func _fill_store() -> void:
	var keep := _begin(store_list)
	var held := StorageNet.totals(_stores) if around else _machine.inputs
	for item: String in ItemGroups.sorted(held.keys()):
		if filter.is_empty() or ItemGroups.of(item) == filter:
			_cell(store_list, item, "x%d" % int(held[item]))
	_finish(store_list, keep)


func _fill_bag() -> void:
	var keep := _begin(bag_list)
	for i in _inv.slot_count:
		var s: Variant = _inv.get_slot(i)
		if s == null or not (filter.is_empty() or ItemGroups.of(s["id"]) == filter):
			continue
		var dur := _inv.get_durability(i)
		_cell(bag_list, s["id"], "x%d" % int(s["count"]) if dur < 0 else "%d%%" % roundi(100.0 * dur / maxi(1, ItemDB.get_max_durability(s["id"]))))
		if i < Inventory.HOTBAR_SLOTS:
			bag_list.set_item_custom_bg_color(bag_list.item_count - 1, HOT)
	_finish(bag_list, keep)


## 목록을 비우고 [고른 칸, 스크롤]을 돌려준다.
func _begin(list: ItemList) -> Array:
	var sel := list.get_selected_items()
	var out := [sel[0] if not sel.is_empty() else -1, list.get_v_scroll_bar().value]
	list.clear()
	return out


func _finish(list: ItemList, keep: Array) -> void:
	if keep[0] >= 0 and list.item_count > 0:
		list.select(mini(keep[0], list.item_count - 1))
	list.get_v_scroll_bar().set_deferred("value", keep[1])


func _cell(list: ItemList, item: String, text: String) -> void:
	var i := list.add_item(text, _tex.call(item))
	list.set_item_metadata(i, item)
	list.set_item_tooltip(i, ItemDB.get_display_name(item))


## 고른 물건의 이름과 어디에 얼마나 있는지.
func _show_detail() -> void:
	var item := ""
	for l: ItemList in [store_list, bag_list]:
		var sel := l.get_selected_items()
		if not sel.is_empty():
			item = str(l.get_item_metadata(sel[0]))
	if item.is_empty():
		_detail.text = ""
		return
	var total := 0
	var places := 0
	for s in _stores:
		var n := int(s.inputs.get(item, 0))
		total += n
		places += int(n > 0)
	_detail.text = "%s · %s · %s" % [ItemDB.get_display_name(item), L.t("가방 %d") % _inv.count_item(item), L.t("둘레 보관함 %d곳에 %d") % [places, total]]
