## 되물어 보는 창: 화면을 어둡게 덮고 단추 몇 개를 보인다. Esc·B는 취소. 첫 단추가 아니라 취소에 커서를 둔다(잘못 누름 방지).
class_name ConfirmBox
extends ColorRect

var _cancel: Button
var _back: Control


## choices = [[글, 하는 일, 모양 이름(선택)] …]. 그만두는 단추(cancel)는 저절로 붙는다.
static func ask(parent: Control, heading: String, body: String, choices: Array, cancel := "취소") -> ConfirmBox:
	var c := ConfirmBox.new()
	c._build(heading, body, choices)
	c._back = parent.get_viewport().gui_get_focus_owner() if parent.is_inside_tree() else null
	parent.add_child(c)
	L.set_text(c._cancel, cancel)
	c._cancel.grab_focus()
	return c


## 어두운 덮개와 제목이 있는 판. 내용을 넣을 상자를 돌려준다.
func _frame(heading: String, wide: float) -> VBoxContainer:
	name = "ConfirmBox"
	color = Color(0, 0, 0, 0.6)
	process_mode = Node.PROCESS_MODE_ALWAYS
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	z_index = 50
	var center := FitBox.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(center)
	var panel := PanelContainer.new()
	center.add_child(panel)
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 14)
	vb.custom_minimum_size.x = wide
	panel.add_child(vb)
	vb.add_child(UiTheme.title(heading, 21))
	return vb


func _build(heading: String, body: String, choices: Array) -> void:
	var vb := _frame(heading, 460)
	var text := Label.new()
	text.text = body
	text.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	text.custom_minimum_size.x = 460
	text.add_theme_color_override("font_color", UiTheme.SOFT)
	vb.add_child(text)
	var row := HBoxContainer.new()
	row.alignment = BoxContainer.ALIGNMENT_END
	row.add_theme_constant_override("separation", 10)
	vb.add_child(row)
	for ch: Array in choices:
		row.add_child(UiTheme.button(ch[0], func() -> void:
			_close()
			(ch[1] as Callable).call(), ch[2] if ch.size() > 2 else ""))
	_cancel = UiTheme.button("취소", _close)
	row.add_child(_cancel)


func _close() -> void:
	if is_queued_for_deletion():
		return
	queue_free()
	if is_instance_valid(_back) and _back.is_visible_in_tree():
		_back.grab_focus()


func _input(event: InputEvent) -> void:
	if event.is_action_pressed("ui_cancel") or event.is_action_pressed("release_mouse"):
		_close()
		get_viewport().set_input_as_handled()
