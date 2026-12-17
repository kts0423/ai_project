## 설정 화면(시작 메뉴·일시정지 메뉴에서 같이 씀). 값을 바꾸면 바로 반영하고, 닫을 때 파일에 저장한다.
class_name SettingsPanel
extends PanelContainer

signal closed

var _controls: Dictionary = {}


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	custom_minimum_size = Vector2(520, 0)
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.08, 0.09, 0.1, 0.95)
	sb.set_content_margin_all(18)
	sb.set_corner_radius_all(6)
	add_theme_stylebox_override("panel", sb)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 10)
	add_child(box)
	var title := Label.new()
	title.text = "설정"
	title.add_theme_font_size_override("font_size", 26)
	box.add_child(title)
	_slider(box, "master_volume", "전체 음량", 0.0, 1.0, 0.05)
	_slider(box, "sfx_volume", "효과음", 0.0, 1.0, 0.05)
	_slider(box, "ambient_volume", "환경음(바람·비)", 0.0, 1.0, 0.05)
	_slider(box, "ui_volume", "알림·UI 소리", 0.0, 1.0, 0.05)
	_slider(box, "mouse_sensitivity", "마우스 감도", Settings.SENSITIVITY_RANGE.x, Settings.SENSITIVITY_RANGE.y, 0.05)
	_check(box, "view_bob", "걸을 때 시점 흔들림")
	_check(box, "fullscreen", "전체 화면")
	_check(box, "shadows", "그림자 (끄면 더 빠름)")
	_option(box, "view_radius", "시야 거리", [[2, "가까이 (빠름)"], [3, "보통"], [4, "멀리 (느림)"]])
	_option(box, "max_fps", "FPS 제한", [[0, "제한 없음"], [30, "30"], [60, "60"]])
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 12)
	box.add_child(row)
	var reset := Button.new()
	reset.text = "기본값"
	reset.pressed.connect(_on_reset)
	row.add_child(reset)
	var close := Button.new()
	close.name = "Close"
	close.text = "닫기"
	close.pressed.connect(close_panel)
	row.add_child(close)
	refresh()


func _row(parent: Control, label: String) -> HBoxContainer:
	var row := HBoxContainer.new()
	var l := Label.new()
	l.text = label
	l.custom_minimum_size = Vector2(220, 0)
	row.add_child(l)
	parent.add_child(row)
	return row


func _slider(parent: Control, key: String, label: String, lo: float, hi: float, step: float) -> void:
	var row := _row(parent, label)
	var s := HSlider.new()
	s.min_value = lo
	s.max_value = hi
	s.step = step
	s.custom_minimum_size = Vector2(240, 24)
	s.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	s.value_changed.connect(func(v: float) -> void: Settings.set_value(key, v))
	row.add_child(s)
	_controls[key] = s


func _check(parent: Control, key: String, label: String) -> void:
	var row := _row(parent, label)
	var c := CheckBox.new()
	c.toggled.connect(func(on: bool) -> void: Settings.set_value(key, on))
	row.add_child(c)
	_controls[key] = c


func _option(parent: Control, key: String, label: String, choices: Array) -> void:
	var row := _row(parent, label)
	var o := OptionButton.new()
	for c: Array in choices:
		o.add_item(str(c[1]))
		o.set_item_metadata(o.item_count - 1, c[0])
	o.item_selected.connect(func(i: int) -> void: Settings.set_value(key, o.get_item_metadata(i)))
	row.add_child(o)
	_controls[key] = o


## 지금 설정값을 화면에 다시 표시(신호를 내지 않고).
func refresh() -> void:
	for key: String in _controls:
		var c: Control = _controls[key]
		var v: Variant = Settings.get_value(key)
		if c is HSlider:
			(c as HSlider).set_value_no_signal(float(v))
		elif c is CheckBox:
			(c as CheckBox).set_pressed_no_signal(bool(v))
		elif c is OptionButton:
			var o := c as OptionButton
			for i in o.item_count:
				if int(o.get_item_metadata(i)) == int(v):
					o.select(i)


func control_for(key: String) -> Control:
	return _controls.get(key)


func _on_reset() -> void:
	Settings.reset_to_defaults()
	refresh()


func close_panel() -> void:
	Settings.save_file()
	visible = false
	closed.emit()
