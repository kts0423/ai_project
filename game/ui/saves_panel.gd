## 저장 관리 창(시작 메뉴·일시정지 메뉴에서 같이 씀): 저장마다 며칠째·플레이 시간·섬·저장 시각을 보이고, 불러오거나 지운다.
## 게임 중이면 새 칸에 저장하거나 있던 칸에 덮어쓸 수도 있다.
class_name SavesPanel
extends PanelContainer

signal load_requested(slot: String)
signal closed

const MAX_MANUAL := 20

var can_save := false
var rows: Dictionary = {}  # 슬롯 -> 불러오기 단추
var _list := VBoxContainer.new()
var _empty := UiTheme.title("아직 저장한 게임이 없습니다", 16)
var _new: Button
var _back: Button
var _dialogs: Control  # 되물어 보는 창을 붙일 곳(화면 전체)


func _init(in_game := false) -> void:
	name = "SavesPanel"
	can_save = in_game
	visible = false
	custom_minimum_size = Vector2(760, 0)
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 12)
	add_child(vb)
	vb.add_child(UiTheme.title("저장·불러오기" if in_game else "불러오기"))
	var scroll := ScrollContainer.new()
	scroll.custom_minimum_size.y = 400
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	scroll.follow_focus = true
	vb.add_child(scroll)
	_list.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_list.add_theme_constant_override("separation", 6)
	scroll.add_child(_list)
	_list.add_child(_empty)
	var foot := HBoxContainer.new()
	foot.add_theme_constant_override("separation", 10)
	vb.add_child(foot)
	_new = UiTheme.button("새 칸에 저장", _save_new, "PrimaryButton")
	_new.visible = in_game
	foot.add_child(_new)
	_back = UiTheme.button("뒤로", close)
	foot.add_child(_back)


func open(dialogs: Control) -> void:
	_dialogs = dialogs
	visible = true
	refresh()
	if not rows.is_empty():
		(rows.values()[0] as Button).grab_focus()
	else:
		_back.grab_focus()


func close() -> void:
	visible = false
	closed.emit()


func refresh() -> void:
	for n in _list.get_children():
		if n != _empty:
			_list.remove_child(n)
			n.queue_free()
	rows.clear()
	var slots := SaveSystem.slots()
	_empty.visible = slots.is_empty()
	for s in slots:
		_list.add_child(_row(s))
	_new.disabled = Array(slots).filter(func(s: String) -> bool: return s.begins_with(SaveSystem.MANUAL)).size() >= MAX_MANUAL


func _row(slot: String) -> Control:
	var i := SaveSystem.info(slot)
	var ok: bool = i.get("ok", false)
	var card := PanelContainer.new()
	card.add_theme_stylebox_override("panel", UiTheme.box(UiTheme.CELL, 3, Vector2(14, 8)))
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 8)
	card.add_child(hb)
	var text := VBoxContainer.new()
	text.add_theme_constant_override("separation", 0)
	text.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	hb.add_child(text)
	var top := Label.new()
	top.text = SaveSystem.slot_name(slot) + ("  ·  " + UiTheme.local_time(int(i["at"])) if ok else "")
	top.add_theme_font_size_override("font_size", 17)
	text.add_child(top)
	var sub := Label.new()
	sub.text = SaveSystem.describe(slot)
	sub.add_theme_font_size_override("font_size", 15)
	sub.add_theme_color_override("font_color", UiTheme.SOFT if ok else UiTheme.BAD)
	text.add_child(sub)
	if can_save and slot.begins_with(SaveSystem.MANUAL):
		hb.add_child(_small("덮어쓰기", func() -> void:
			ConfirmBox.ask(_dialogs, "이 칸에 덮어쓸까요?", "%s\n%s" % [top.text, sub.text], [["덮어쓰기", func() -> void: _save(slot)]])))
	var load_button := _small("불러오기", func() -> void: _ask_load(slot, top.text, sub.text))
	load_button.disabled = not ok
	hb.add_child(load_button)
	rows[slot] = load_button
	hb.add_child(_small("지우기", func() -> void:
		ConfirmBox.ask(_dialogs, "이 저장을 지울까요?", L.t("%s\n%s\n지운 저장은 되돌릴 수 없습니다.") % [top.text, sub.text], [["지우기", func() -> void:
			SaveSystem.delete_save(slot)
			refresh()
			_back.grab_focus()]])))
	return card


func _small(msgid: String, cb: Callable) -> Button:
	var b := UiTheme.button(msgid, cb)
	b.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	return b


func _ask_load(slot: String, top: String, sub: String) -> void:
	if not can_save:
		load_requested.emit(slot)
		return
	ConfirmBox.ask(_dialogs, "이 저장을 불러올까요?", L.t("%s\n%s\n저장하지 않은 지금 진행은 사라집니다.") % [top, sub], [["불러오기", func() -> void: load_requested.emit(slot)]])


func _save_new() -> void:
	_save(SaveSystem.free_slot(SaveSystem.MANUAL))


func _save(slot: String) -> void:
	SaveSystem.save_game(slot)
	refresh()
	if rows.has(slot):
		(rows[slot] as Button).grab_focus()
