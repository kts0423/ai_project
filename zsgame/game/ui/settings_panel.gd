## 설정 화면(시작 메뉴·일시정지 메뉴에서 같이 씀). 값을 바꾸면 바로 반영하고, 닫을 때 파일에 저장한다.
## 위의 갈래(일반·소리·화면·조작·키 설정)로 나눠 본다. "키 설정"에서는 키를 다시 지정한다(버튼을 누르고 새 키 입력, Esc 취소).
class_name SettingsPanel
extends PanelContainer

signal closed

const TABS := ["일반", "소리", "화면", "조작", "키 설정"]
const KEYS := 4
const PAGE_H := 540.0
const LABEL_W := 230.0
const CONTROL_W := 210.0

var tab := 0
var _tabs: Array[Button] = []
var _pages: Array[VBoxContainer] = []
var _controls: Dictionary = {}
var _tab_keys: Dictionary = {}  # 갈래 -> 그 쪽의 설정 키들("이 쪽 기본값")
var _shown: Dictionary = {}  # 설정 키 -> [Label, 형식, 곱할 수]: 막대 옆 숫자
var _pad_labels: Dictionary = {}  # 액션 -> Label
var _key_buttons: Dictionary = {}  # 액션 -> Button
var _key_warning: Label
## 선택 상자 항목의 원문(언어를 바꾸면 다시 번역): 설정 키 -> [원문...]
var _option_msgids: Dictionary = {}
## 새 키를 기다리는 액션("" = 아님)
var waiting_action := ""


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	custom_minimum_size = Vector2(980, 0)
	Settings.language_changed.connect(_on_language_changed)
	# 품질 단계는 다른 값에서 계산되므로 값이 바뀔 때마다 다시 표시(그림자를 끄면 "사용자 지정"으로 등)
	Settings.changed.connect(_on_settings_changed)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 12)
	add_child(box)
	var head := HBoxContainer.new()
	head.add_theme_constant_override("separation", 4)
	box.add_child(head)
	var title := UiTheme.title("설정")
	title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	head.add_child(title)
	for i in TABS.size():
		var b := UiTheme.button(TABS[i], show_tab.bind(i), "TabButton")
		b.toggle_mode = true
		head.add_child(b)
		_tabs.append(b)
	var body := Control.new()
	body.custom_minimum_size.y = PAGE_H
	box.add_child(body)
	for i in TABS.size():
		var page := VBoxContainer.new()
		page.add_theme_constant_override("separation", 7)
		page.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
		body.add_child(page)
		_pages.append(page)
	_build_general(_pages[0])
	_build_sound(_pages[1])
	_build_screen(_pages[2])
	_build_controls(_pages[3])
	_build_keys_page(_pages[KEYS])
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 10)
	box.add_child(row)
	var close := UiTheme.button("닫기", close_panel, "PrimaryButton", Vector2(110, 38))
	close.name = "Close"
	row.add_child(close)
	row.add_child(UiTheme.button("이 쪽 기본값", _on_reset))
	show_tab(0)
	refresh()


func _build_general(p: VBoxContainer) -> void:
	# 언어 이름은 그 언어로 쓴다(한국어/English). 줄 이름은 어느 언어에서도 찾을 수 있게 두 언어를 같이 쓴다.
	_option(p, "language", "언어 (Language)", [["auto", "자동 (시스템 언어)"], ["ko", "한국어"], ["en", "English"]])
	_option(p, "ui_scale", "글자와 화면 크기", [[0.9, "작게 (90%)"], [1.0, "보통 (100%)"], [1.15, "크게 (115%)"], [1.3, "더 크게 (130%)"]], "글자, 메뉴, 체력 막대 같은 화면 표시를 함께 키웁니다.")
	_slider(p, "fov", "시야각 (FOV)", Settings.FOV_RANGE.x, Settings.FOV_RANGE.y, 1.0, "%d°")
	_check(p, "view_bob", "걸을 때 시점 흔들림", "멀미가 나면 끄세요. 착지·충격 때의 흔들림도 함께 꺼집니다.")
	_check(p, "vignette", "화면 가장자리 어둡게(비네트)")


func _build_sound(p: VBoxContainer) -> void:
	for r: Array in [["master_volume", "전체 음량"], ["sfx_volume", "효과음"], ["ambient_volume", "환경음(바람·물·새소리)"], ["music_volume", "음악"], ["ui_volume", "알림·UI 소리"]]:
		_slider(p, r[0], r[1], 0.0, 1.0, 0.05, "%d%%", 100.0)
	_check(p, "captions", "소리 자막", "좀비 신음이나 총소리처럼 중요한 소리를 글로 보이고, 들려온 쪽을 화살표로 알립니다.")


func _build_screen(p: VBoxContainer) -> void:
	_option(p, "window_mode", "창 모양", [["window", "창 모드"], ["borderless", "테두리 없는 창"], ["fullscreen", "전체 화면"]], "테두리 없는 창은 모니터를 채우면서 다른 창으로 바로 넘어갈 수 있습니다.")
	_option(p, "window_size", "창 크기", [], "창 모드일 때의 크기입니다. 창 모서리를 끌어도 됩니다.")
	_check(p, "vsync", "수직 동기화", "화면이 찢어져 보이지 않게 모니터에 맞춰 그립니다.")
	_option(p, "max_fps", "FPS 제한", [[0, "제한 없음"], [30, "30"], [60, "60"], [120, "120"], [144, "144"]])
	_slider(p, "brightness", "밝기", Settings.BRIGHTNESS_RANGE.x, Settings.BRIGHTNESS_RANGE.y, 0.05, "%d%%", 100.0, "게임 안 풍경의 밝기입니다. 밤이 너무 어두우면 올리세요.")
	_option(p, "quality", "그래픽 품질", [["low", "낮음 (빠름)"], ["medium", "보통"], ["high", "높음"], ["custom", "사용자 지정"]], "아래 다섯 가지를 한꺼번에 바꿉니다.")
	_option(p, "render_scale", "3D 해상도", [[1.0, "100% (선명)"], [0.85, "85%"], [0.75, "75% (빠름)"], [0.6, "60% (가장 빠름)"]], "느리면 가장 먼저 낮춰 보세요. 글자와 메뉴는 그대로 선명합니다.")
	_check(p, "shadows", "그림자")
	_option(p, "view_radius", "시야 거리", [[2, "가까이 (빠름)"], [3, "보통"], [4, "멀리 (느림)"]])
	_option(p, "grass", "풀", [[0, "끄기 (가장 빠름)"], [1, "적게"], [2, "보통"], [3, "많이"]])
	_option(p, "effects", "화면 효과", [[0, "끄기 (가장 빠름)"], [1, "기본"], [2, "높음"]], "빛 번짐, 구석 그늘, 가장자리 다듬기, 겉면의 울퉁불퉁한 빛.")
	_check(p, "fsr", "FSR로 선명하게", "3D 해상도를 낮췄을 때 흐릿함을 줄입니다.")


func _build_controls(p: VBoxContainer) -> void:
	_slider(p, "mouse_sensitivity", "마우스 감도", Settings.SENSITIVITY_RANGE.x, Settings.SENSITIVITY_RANGE.y, 0.05, "%.2f")
	_slider(p, "stick_sensitivity", "게임패드 시점 감도", Settings.SENSITIVITY_RANGE.x, Settings.SENSITIVITY_RANGE.y, 0.05, "%.2f")
	_check(p, "invert_y", "위아래 시점 뒤집기")
	_check(p, "invert_fly", "헬기 앞뒤 기울기 뒤집기", "끄면 마우스를 앞으로 밀 때 기수가 내려가 앞으로 나아갑니다.")
	_check(p, "crouch_toggle", "웅크리기: 한 번 눌러 켜고 끄기", "끄면 키를 누르고 있는 동안만 웅크립니다.")


func _build_keys_page(p: VBoxContainer) -> void:
	var hint := UiTheme.title("바꿀 항목을 누른 뒤 새 키나 마우스 휠·옆 단추를 누르세요 (Esc 취소). 공격과 겨누기는 마우스 왼쪽·오른쪽으로 고정입니다.", 15)
	hint.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	hint.add_theme_color_override("font_color", UiTheme.SOFT)
	p.add_child(hint)
	var scroll := ScrollContainer.new()
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	scroll.follow_focus = true
	p.add_child(scroll)
	var grid := GridContainer.new()
	grid.columns = 3
	grid.add_theme_constant_override("h_separation", 14)
	grid.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.add_child(grid)
	for head: String in ["동작", "키보드·마우스", "게임패드"]:
		var h := UiTheme.title(head, 15)
		h.add_theme_color_override("font_color", UiTheme.ACCENT)
		grid.add_child(h)
	for r: Array in InputSetup.REBINDABLE:
		var action: String = r[0]
		var l := UiTheme.title(str(r[1]), 16)
		l.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		grid.add_child(l)
		var b := Button.new()
		b.custom_minimum_size = Vector2(230, 34)
		b.pressed.connect(func() -> void: start_wait(action))
		grid.add_child(b)
		_key_buttons[action] = b
		var pad := Label.new()
		pad.custom_minimum_size.x = 150
		pad.add_theme_color_override("font_color", UiTheme.SOFT)
		grid.add_child(pad)
		_pad_labels[action] = pad
	_key_warning = Label.new()
	_key_warning.add_theme_color_override("font_color", UiTheme.BAD)
	_key_warning.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_key_warning.custom_minimum_size = Vector2(480, 0)  # 줄바꿈 글상자는 폭을 정해야 높이가 잡힘
	p.add_child(_key_warning)


func open() -> void:
	visible = true
	refresh()
	show_tab(0)
	_tabs[0].grab_focus()


func show_tab(index: int) -> void:
	waiting_action = ""
	tab = index
	for i in _pages.size():
		_pages[i].visible = i == index
		_tabs[i].set_pressed_no_signal(i == index)
	refresh_keys()


func show_keys() -> void:
	show_tab(KEYS)
	(_key_buttons[InputSetup.REBINDABLE[0][0]] as Button).grab_focus()


func show_main() -> void:
	show_tab(0)


func is_keys_page() -> bool:
	return tab == KEYS


func start_wait(action: String) -> void:
	waiting_action = action
	refresh_keys()


## 새 키 받기(다른 입력 처리보다 먼저).
func _input(event: InputEvent) -> void:
	if waiting_action.is_empty() or not visible:
		return
	var code := InputSetup.code_of(event)
	if code != 0 and event.is_pressed() and not event.is_echo():
		if InputSetup.is_code(code):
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
		(_pad_labels[action] as Label).text = InputSetup.pad_text(action)
		var clash := false
		for code in InputSetup.codes(action):
			for other in InputSetup.conflicts(action, code):
				clash = true
				var pair := "%s ↔ %s" % [InputSetup.action_label(action), other]
				var rev := "%s ↔ %s" % [other, InputSetup.action_label(action)]
				if not warn.has(rev):
					warn.append(pair)
		if clash:
			b.add_theme_color_override("font_color", UiTheme.BAD)
		else:
			b.remove_theme_color_override("font_color")
	_key_warning.text = (L.t("같은 키를 쓰는 항목: ") + ", ".join(warn)) if not warn.is_empty() else ""


func key_button(action: String) -> Button:
	return _key_buttons.get(action)


func key_warning_text() -> String:
	return _key_warning.text


func _row(parent: Control, key: String, label: String) -> HBoxContainer:
	var index := _pages.find(parent)
	_tab_keys[index] = _tab_keys.get(index, []) + [key]
	var row := HBoxContainer.new()
	row.custom_minimum_size.y = 34
	row.add_theme_constant_override("separation", 14)
	var l := UiTheme.title(label, 16)
	l.custom_minimum_size = Vector2(LABEL_W, 0)
	l.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	row.add_child(l)
	parent.add_child(row)
	return row


## 막대 옆에 지금 값을 shown 형식으로 보인다(times를 곱한 수).
func _slider(parent: Control, key: String, label: String, lo: float, hi: float, step: float, shown: String, times := 1.0, note := "") -> void:
	var row := _row(parent, key, label)
	var s := HSlider.new()
	s.min_value = lo
	s.max_value = hi
	s.step = step
	s.custom_minimum_size = Vector2(CONTROL_W, 24)
	s.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	s.value_changed.connect(func(v: float) -> void: Settings.set_value(key, v))
	row.add_child(s)
	_controls[key] = s
	var l := Label.new()
	l.custom_minimum_size = Vector2(52, 0)
	row.add_child(l)
	_shown[key] = [l, shown, times]
	_add_note(row, note)


func _check(parent: Control, key: String, label: String, note := "") -> void:
	var row := _row(parent, key, label)
	var c := CheckBox.new()
	c.toggled.connect(func(on: bool) -> void: Settings.set_value(key, on))
	row.add_child(c)
	_controls[key] = c
	_add_note(row, note)


func _option(parent: Control, key: String, label: String, choices: Array, note := "") -> void:
	var row := _row(parent, key, label)
	var o := OptionButton.new()
	o.custom_minimum_size.x = 210
	var msgids: Array = []
	for c: Array in choices:
		o.add_item(L.t(str(c[1])))
		o.set_item_metadata(o.item_count - 1, c[0])
		msgids.append(str(c[1]))
	if not choices.is_empty():
		_option_msgids[key] = msgids
	o.item_selected.connect(func(i: int) -> void: Settings.set_value(key, o.get_item_metadata(i)))
	row.add_child(o)
	_controls[key] = o
	_add_note(row, note)


## 줄 오른쪽의 짧은 설명.
func _add_note(row: HBoxContainer, note: String) -> void:
	if note.is_empty():
		return
	var n := UiTheme.title(note, 14)
	n.add_theme_color_override("font_color", UiTheme.SOFT)
	n.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	n.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	n.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	row.add_child(n)


func _on_settings_changed() -> void:
	if is_inside_tree():
		refresh()


## 창 크기 목록: 지금 모니터에 들어가는 것만. 화면을 채우는 모양에서는 모니터 크기로 고정이라 고르지 못한다.
func _fill_sizes() -> void:
	var o := _controls["window_size"] as OptionButton
	var sizes := Settings.window_sizes()
	var free := str(Settings.get_value("window_mode")) == "window"
	o.disabled = not free
	if range(o.item_count).map(func(i: int) -> Variant: return o.get_item_metadata(i)) == Array(sizes):
		return
	o.clear()
	for s in sizes:
		o.add_item("%d × %d" % [s.x, s.y])
		o.set_item_metadata(o.item_count - 1, s)


## 지금 설정값을 화면에 다시 표시(신호를 내지 않고).
func refresh() -> void:
	_fill_sizes()
	for key: String in _controls:
		var c: Control = _controls[key]
		var v: Variant = Settings.get_value(key)
		if c is HSlider:
			(c as HSlider).set_value_no_signal(float(v))
			if _shown.has(key):
				(_shown[key][0] as Label).text = str(_shown[key][1]) % (float(v) * float(_shown[key][2]))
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
					TYPE_VECTOR2I:
						same = m == v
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


## 지금 보는 쪽만 기본값으로.
func _on_reset() -> void:
	if tab == KEYS:
		Settings.reset_keys()
		refresh_keys()
	else:
		Settings.reset_some(_tab_keys[tab])
		refresh()


func close_panel() -> void:
	waiting_action = ""
	Settings.save_file()
	visible = false
	closed.emit()
