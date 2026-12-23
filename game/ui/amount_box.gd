## 몇 개인지 고르는 창: 막대·±·숫자 키로 고르고 단추를 누르면 그 수로 일을 한다. Enter는 첫 단추, Esc·B는 취소.
class_name AmountBox
extends ColorRect

var amount := 1
var top := 1
var slider := HSlider.new()
var _count := Label.new()
var _acts: Array[Callable] = []
var _typed := ""
var _back: Control


## choices = [[글, 하는 일(고른 수를 받음), 모양 이름(선택)] …]. most = 고를 수 있는 가장 큰 수.
static func ask(parent: Control, heading: String, icon: Texture2D, most: int, start: int, choices: Array) -> AmountBox:
	var b := AmountBox.new()
	b.top = maxi(1, most)
	b._build(heading, icon, choices)
	b._back = parent.get_viewport().gui_get_focus_owner() if parent.is_inside_tree() else null
	parent.add_child(b)
	b.set_amount(start)
	b.slider.grab_focus()
	return b


func _build(heading: String, icon: Texture2D, choices: Array) -> void:
	name = "AmountBox"
	color = Color(0, 0, 0, 0.45)
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	z_index = 50
	var fit := FitBox.new()
	fit.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(fit)
	var panel := PanelContainer.new()
	fit.add_child(panel)
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 14)
	vb.custom_minimum_size.x = 400
	panel.add_child(vb)
	var head := HBoxContainer.new()
	head.add_theme_constant_override("separation", 12)
	vb.add_child(head)
	var pic := TextureRect.new()
	pic.texture = icon
	pic.custom_minimum_size = Vector2(44, 44)
	pic.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	pic.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	head.add_child(pic)
	var title := Label.new()
	title.text = heading
	title.add_theme_font_size_override("font_size", 19)
	title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	title.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	head.add_child(title)
	_count.add_theme_font_size_override("font_size", 21)
	head.add_child(_count)
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 8)
	vb.add_child(row)
	row.add_child(UiTheme.button("−", func() -> void: set_amount(amount - 1), "", Vector2(38, 34)))
	slider.min_value = 1
	slider.max_value = top
	slider.step = 1
	slider.editable = top > 1
	slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	slider.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	slider.value_changed.connect(func(v: float) -> void: set_amount(int(v)))
	row.add_child(slider)
	row.add_child(UiTheme.button("+", func() -> void: set_amount(amount + 1), "", Vector2(38, 34)))
	row.add_child(UiTheme.button("절반", func() -> void: set_amount(ceili(top * 0.5)), "", Vector2(0, 34)))
	var foot := HBoxContainer.new()
	foot.alignment = BoxContainer.ALIGNMENT_END
	foot.add_theme_constant_override("separation", 10)
	vb.add_child(foot)
	for ch: Array in choices:
		_acts.append(ch[1])
		foot.add_child(UiTheme.button(ch[0], _finish.bind(_acts.size() - 1), ch[2] if ch.size() > 2 else ""))
	foot.add_child(UiTheme.button("취소", close))


func set_amount(n: int) -> void:
	amount = clampi(n, 1, top)
	slider.set_value_no_signal(amount)
	_count.text = "%d / %d" % [amount, top]


func _finish(index: int) -> void:
	if is_queued_for_deletion():
		return
	close()
	_acts[index].call(amount)


func close() -> void:
	if is_queued_for_deletion():
		return
	queue_free()
	if is_instance_valid(_back) and _back.is_visible_in_tree():
		_back.grab_focus()


## 떠 있는 동안 다른 창을 여닫는 키가 먹지 않게 글자 키를 모두 받는다.
func _input(event: InputEvent) -> void:
	if event.is_action_pressed("ui_cancel") or event.is_action_pressed("release_mouse") or event.is_action_pressed("toggle_inventory"):
		close()
		get_viewport().set_input_as_handled()
		return
	if event.is_action_pressed("ui_accept") and get_viewport().gui_get_focus_owner() == slider:
		_finish(0)
		get_viewport().set_input_as_handled()
		return
	var key := event as InputEventKey
	if key == null or not key.pressed:
		return
	var digit := key.keycode - KEY_0 if key.keycode >= KEY_0 and key.keycode <= KEY_9 else (key.keycode - KEY_KP_0 if key.keycode >= KEY_KP_0 and key.keycode <= KEY_KP_9 else -1)
	if digit >= 0:
		_typed = str(digit) if int(_typed + str(digit)) > top else _typed + str(digit)
		set_amount(int(_typed))
	elif key.keycode == KEY_BACKSPACE:
		_typed = _typed.left(-1)
		set_amount(int(_typed))
	for a: String in ["ui_left", "ui_right", "ui_up", "ui_down", "ui_accept", "ui_focus_next", "ui_focus_prev"]:
		if event.is_action(a):
			return
	get_viewport().set_input_as_handled()
