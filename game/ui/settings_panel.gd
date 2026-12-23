## 설정 화면(시작 메뉴·일시정지 메뉴에서 같이 씀). 값을 바꾸면 바로 반영하고, 닫을 때 파일에 저장한다.
## "키 설정" 쪽에서는 키보드 키를 다시 지정한다(버튼을 누르고 새 키 입력, Esc 취소).
class_name SettingsPanel
extends PanelContainer

signal closed

var _controls: Dictionary = {}
var _shown: Dictionary = {}  # 설정 키 -> [Label, 형식]: 막대 옆 숫자
var _main_page: VBoxContainer
var _keys_page: VBoxContainer
var _key_buttons: Dictionary = {}  # 액션 -> Button
var _key_warning: Label
## 선택 상자 항목의 원문(언어를 바꾸면 다시 번역): 설정 키 -> [원문...]
var _option_msgids: Dictionary = {}
## 새 키를 기다리는 액션("" = 아님)
var waiting_action := ""


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	custom_minimum_size = Vector2(1040, 0)
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.08, 0.09, 0.1, 0.95)
	sb.set_content_margin_all(18)
	sb.set_corner_radius_all(6)
	add_theme_stylebox_override("panel", sb)
	Settings.language_changed.connect(_on_language_changed)
	# 품질 단계는 다른 값에서 계산되므로 값이 바뀔 때마다 다시 표시(그림자를 끄면 "사용자 지정"으로 등)
	Settings.changed.connect(_on_settings_changed)
	var pages := VBoxContainer.new()
	add_child(pages)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 10)
	pages.add_child(box)
	_main_page = box
	var title := Label.new()
	L.set_text(title, "설정")
	title.add_theme_font_size_override("font_size", 26)
	box.add_child(title)
	# 두 단: 왼쪽 = 언어·소리·조작, 오른쪽 = 화면(한 단이면 720p 화면에 다 안 들어감)
	var cols := HBoxContainer.new()
	cols.add_theme_constant_override("separation", 28)
	box.add_child(cols)
	var page := box
	box = _column(cols)
	# 언어 이름은 그 언어로 쓴다(한국어/English). 줄 이름은 어느 언어에서도 찾을 수 있게 두 언어를 같이 쓴다.
	_option(box, "language", "언어 (Language)", [["auto", "자동 (시스템 언어)"], ["ko", "한국어"], ["en", "English"]])
	_slider(box, "master_volume", "전체 음량", 0.0, 1.0, 0.05)
	_slider(box, "sfx_volume", "효과음", 0.0, 1.0, 0.05)
	_slider(box, "ambient_volume", "환경음(바람·물·새소리)", 0.0, 1.0, 0.05)
	_slider(box, "music_volume", "음악", 0.0, 1.0, 0.05)
	_slider(box, "ui_volume", "알림·UI 소리", 0.0, 1.0, 0.05)
	_slider(box, "mouse_sensitivity", "마우스 감도", Settings.SENSITIVITY_RANGE.x, Settings.SENSITIVITY_RANGE.y, 0.05)
	_slider(box, "stick_sensitivity", "게임패드 시점 감도", Settings.SENSITIVITY_RANGE.x, Settings.SENSITIVITY_RANGE.y, 0.05)
	_check(box, "view_bob", "걸을 때 시점 흔들림")
	box = _column(cols)
	_slider(box, "fov", "시야각 (FOV)", Settings.FOV_RANGE.x, Settings.FOV_RANGE.y, 1.0, "%d°")
	_check(box, "fullscreen", "전체 화면")
	_check(box, "vignette", "화면 가장자리 어둡게(비네트)")
	_option(box, "quality", "그래픽 품질", [["low", "낮음 (빠름)"], ["medium", "보통"], ["high", "높음"], ["custom", "사용자 지정"]])
	_option(box, "render_scale", "3D 해상도", [[1.0, "100% (선명)"], [0.85, "85%"], [0.75, "75% (빠름)"], [0.6, "60% (가장 빠름)"]])
	_check(box, "fsr", "FSR로 선명하게 (Forward+에서만)")
	_check(box, "shadows", "그림자 (끄면 더 빠름)")
	_option(box, "view_radius", "시야 거리", [[2, "가까이 (빠름)"], [3, "보통"], [4, "멀리 (느림)"]])
	_option(box, "grass", "풀", [[0, "끄기 (가장 빠름)"], [1, "적게"], [2, "보통"], [3, "많이"]])
	_option(box, "effects", "화면 효과", [[0, "끄기 (가장 빠름)"], [1, "기본"], [2, "높음"]])
	_option(box, "max_fps", "FPS 제한", [[0, "제한 없음"], [30, "30"], [60, "60"]])
	box = page
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 12)
	box.add_child(row)
	var keys := Button.new()
	keys.name = "Keys"
	L.set_text(keys, "키 설정")
	keys.pressed.connect(show_keys)
	row.add_child(keys)
	var reset := Button.new()
	L.set_text(reset, "기본값")
	reset.pressed.connect(_on_reset)
	row.add_child(reset)
	var close := Button.new()
	close.name = "Close"
	L.set_text(close, "닫기")
	close.pressed.connect(close_panel)
	row.add_child(close)
	_build_keys_page(pages)
	refresh()


func _column(parent: Control) -> VBoxContainer:
	var c := VBoxContainer.new()
	c.add_theme_constant_override("separation", 6)
	c.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	parent.add_child(c)
	return c


func _build_keys_page(parent: Control) -> void:
	_keys_page = VBoxContainer.new()
	_keys_page.add_theme_constant_override("separation", 8)
	_keys_page.visible = false
	parent.add_child(_keys_page)
	var title := Label.new()
	L.set_text(title, "키 설정")
	title.add_theme_font_size_override("font_size", 26)
	_keys_page.add_child(title)
	var hint := Label.new()
	L.set_text(hint, "바꿀 항목을 누른 뒤 새 키를 누르세요 (Esc 취소). 공격은 왼쪽 클릭 고정.\n게임패드 배치는 README의 [게임패드]를 보세요.")
	hint.add_theme_font_size_override("font_size", 14)
	_keys_page.add_child(hint)
	var scroll := ScrollContainer.new()
	scroll.custom_minimum_size = Vector2(0, 380)
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_keys_page.add_child(scroll)
	var grid := GridContainer.new()
	grid.columns = 2
	grid.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.add_child(grid)
	for r: Array in InputSetup.REBINDABLE:
		var action: String = r[0]
		var l := Label.new()
		L.set_text(l, str(r[1]))
		l.custom_minimum_size = Vector2(260, 0)
		grid.add_child(l)
		var b := Button.new()
		b.custom_minimum_size = Vector2(200, 0)
		b.pressed.connect(func() -> void: start_wait(action))
		grid.add_child(b)
		_key_buttons[action] = b
	_key_warning = Label.new()
	_key_warning.add_theme_color_override("font_color", Color(1.0, 0.6, 0.3))
	_key_warning.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_key_warning.custom_minimum_size = Vector2(480, 0)  # 줄바꿈 글상자는 폭을 정해야 높이가 잡힘
	_keys_page.add_child(_key_warning)
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 12)
	_keys_page.add_child(row)
	var reset := Button.new()
	L.set_text(reset, "키 기본값")
	reset.pressed.connect(func() -> void:
		Settings.reset_keys()
		refresh_keys())
	row.add_child(reset)
	var back := Button.new()
	back.name = "Back"
	L.set_text(back, "뒤로")
	back.pressed.connect(show_main)
	row.add_child(back)


func show_keys() -> void:
	_main_page.visible = false
	_keys_page.visible = true
	refresh_keys()
	(_key_buttons[InputSetup.REBINDABLE[0][0]] as Button).grab_focus()


func show_main() -> void:
	waiting_action = ""
	_keys_page.visible = false
	_main_page.visible = true
	var kb := _main_page.find_child("Keys", true, false) as Button
	if kb != null and kb.is_inside_tree():
		kb.grab_focus()
	refresh_keys()


func is_keys_page() -> bool:
	return _keys_page.visible


func start_wait(action: String) -> void:
	waiting_action = action
	refresh_keys()


## 새 키 받기(다른 입력 처리보다 먼저).
func _input(event: InputEvent) -> void:
	if waiting_action.is_empty() or not visible:
		return
	if event is InputEventKey and event.pressed and not event.echo:
		var code := (event as InputEventKey).physical_keycode
		if code != KEY_ESCAPE:
			Settings.set_key(waiting_action, code)
		waiting_action = ""
		refresh_keys()
		get_viewport().set_input_as_handled()


## 키 버튼 글자와 겹침 경고를 다시 쓴다.
func refresh_keys() -> void:
	var warn: PackedStringArray = []
	for action: String in _key_buttons:
		var b: Button = _key_buttons[action]
		b.text = L.t("새 키를 누르세요…") if action == waiting_action else InputSetup.key_text(action)
		for ev in InputMap.action_get_events(action):
			if ev is InputEventKey:
				for other in InputSetup.conflicts(action, (ev as InputEventKey).physical_keycode):
					var pair := "%s ↔ %s" % [InputSetup.action_label(action), other]
					var rev := "%s ↔ %s" % [other, InputSetup.action_label(action)]
					if not warn.has(rev):
						warn.append(pair)
	_key_warning.text = (L.t("같은 키를 쓰는 항목: ") + ", ".join(warn)) if not warn.is_empty() else ""


func key_button(action: String) -> Button:
	return _key_buttons.get(action)


func key_warning_text() -> String:
	return _key_warning.text


func _row(parent: Control, label: String) -> HBoxContainer:
	var row := HBoxContainer.new()
	var l := Label.new()
	L.set_text(l, label)
	l.custom_minimum_size = Vector2(220, 0)
	row.add_child(l)
	parent.add_child(row)
	return row


## shown = 막대 옆에 지금 값을 보이는 형식(예: "%d°"). 비우면 막대만.
func _slider(parent: Control, key: String, label: String, lo: float, hi: float, step: float, shown := "") -> void:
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
	if not shown.is_empty():
		var l := Label.new()
		l.custom_minimum_size = Vector2(44, 0)
		l.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
		row.add_child(l)
		_shown[key] = [l, shown]


func _check(parent: Control, key: String, label: String) -> void:
	var row := _row(parent, label)
	var c := CheckBox.new()
	c.toggled.connect(func(on: bool) -> void: Settings.set_value(key, on))
	row.add_child(c)
	_controls[key] = c


func _option(parent: Control, key: String, label: String, choices: Array) -> void:
	var row := _row(parent, label)
	var o := OptionButton.new()
	var msgids: Array = []
	for c: Array in choices:
		o.add_item(L.t(str(c[1])))
		o.set_item_metadata(o.item_count - 1, c[0])
		msgids.append(str(c[1]))
	_option_msgids[key] = msgids
	o.item_selected.connect(func(i: int) -> void: Settings.set_value(key, o.get_item_metadata(i)))
	row.add_child(o)
	_controls[key] = o


func _on_settings_changed() -> void:
	if is_inside_tree():
		refresh()


## 지금 설정값을 화면에 다시 표시(신호를 내지 않고).
func refresh() -> void:
	for key: String in _controls:
		var c: Control = _controls[key]
		var v: Variant = Settings.get_value(key)
		if c is HSlider:
			(c as HSlider).set_value_no_signal(float(v))
			if _shown.has(key):
				(_shown[key][0] as Label).text = str(_shown[key][1]) % float(v)
		elif c is CheckBox:
			(c as CheckBox).set_pressed_no_signal(bool(v))
		elif c is OptionButton:
			var o := c as OptionButton
			for i in o.item_count:
				var m: Variant = o.get_item_metadata(i)
				var same := false
				match typeof(m):
					TYPE_STRING:
						same = str(m) == str(v)
					TYPE_FLOAT:
						same = is_equal_approx(float(m), float(v))
					_:
						same = int(m) == int(v)
				if same:
					o.select(i)


## 언어가 바뀌면 이 화면 글자를 새 언어로 다시 쓴다.
func _on_language_changed() -> void:
	L.retranslate(self)
	for key: String in _option_msgids:
		var o := _controls[key] as OptionButton
		var msgids: Array = _option_msgids[key]
		for i in msgids.size():
			o.set_item_text(i, L.t(str(msgids[i])))
	refresh_keys()


func control_for(key: String) -> Control:
	return _controls.get(key)


func _on_reset() -> void:
	Settings.reset_to_defaults()
	refresh()


func close_panel() -> void:
	if _keys_page.visible:
		show_main()  # 키 설정 쪽에서 닫기(Esc·B)는 한 단계만 뒤로
		return
	Settings.save_file()
	visible = false
	closed.emit()
