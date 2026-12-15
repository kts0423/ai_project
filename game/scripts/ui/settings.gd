extends RefCounted
## 설정 항목(효과음·음악 음량, 진동, 그래픽 품질)을 상자에 채워 넣습니다. 메뉴와 일시정지 화면이 같이 씁니다.

const UK := preload("res://scripts/ui/ui_kit.gd")
const BROWN := Color("6b4f3f")
const QUALITY_NAMES := ["낮음", "보통", "높음"]


static func build(box: VBoxContainer, on_change: Callable = Callable()) -> void:
	_slider_row(box, "효과음", GameData.sfx_volume, func(v):
		GameData.sfx_volume = v
		Sound.apply_volume()
		Sound.play("coin"))
	_slider_row(box, "배경음악", GameData.music_volume, func(v):
		GameData.music_volume = v
		Sound.apply_volume())
	var vib := CheckButton.new()
	vib.text = "진동 (휴대폰)"
	vib.button_pressed = GameData.vibration
	vib.add_theme_font_size_override("font_size", 28)
	vib.focus_mode = Control.FOCUS_NONE
	vib.toggled.connect(func(on):
		GameData.vibration = on
		GameData.vibrate(60)
		GameData.save_game())
	box.add_child(vib)
	_toggle(box, "화면 흔들림", GameData.screen_shake, func(on): GameData.screen_shake = on)
	_toggle(box, "피해 숫자 표시", GameData.damage_numbers, func(on): GameData.damage_numbers = on)
	_toggle(box, "왼손 모드 (대시 버튼 왼쪽)", GameData.left_hand, func(on):
		GameData.left_hand = on
		if on_change.is_valid():
			on_change.call())
	_toggle(box, "배터리 절약 (30fps)", GameData.battery_saver, func(on):
		GameData.battery_saver = on
		GameData.apply_fps())
	var ql := Label.new()
	ql.text = "그래픽 품질 (낮음: 화면 효과 끔, 보통: 입자 줄임)"
	ql.add_theme_font_size_override("font_size", 22)
	ql.add_theme_color_override("font_color", Color("8a6f60"))
	box.add_child(ql)
	var qrow := HBoxContainer.new()
	qrow.alignment = BoxContainer.ALIGNMENT_CENTER
	qrow.add_theme_constant_override("separation", 10)
	box.add_child(qrow)
	var btns: Array[Button] = []
	for i in 3:
		var b := Button.new()
		b.text = QUALITY_NAMES[i]
		b.custom_minimum_size = Vector2(150, 70)
		b.focus_mode = Control.FOCUS_NONE
		btns.append(b)
		qrow.add_child(b)
	var paint := func():
		for i in 3:
			UK.style_button(btns[i], Color("ffd34d") if GameData.gfx_quality == i else Color("fff3d6"))
	paint.call()
	for i in 3:
		btns[i].pressed.connect(func():
			GameData.gfx_quality = i
			GameData.save_game()
			paint.call()
			if on_change.is_valid():
				on_change.call())


static func _toggle(box: VBoxContainer, text: String, value: bool, cb: Callable) -> void:
	var t := CheckButton.new()
	t.text = text
	t.button_pressed = value
	t.add_theme_font_size_override("font_size", 28)
	t.focus_mode = Control.FOCUS_NONE
	t.toggled.connect(func(on):
		cb.call(on)
		GameData.save_game())
	box.add_child(t)


static func _slider_row(box: VBoxContainer, text: String, value: float, cb: Callable) -> void:
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 14)
	box.add_child(hb)
	var l := Label.new()
	l.text = text
	l.custom_minimum_size = Vector2(150, 0)
	l.add_theme_font_size_override("font_size", 28)
	hb.add_child(l)
	var s := HSlider.new()
	s.min_value = 0.0
	s.max_value = 1.0
	s.step = 0.05
	s.value = value
	s.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	s.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	s.custom_minimum_size = Vector2(300, 44)
	s.focus_mode = Control.FOCUS_NONE
	var track := StyleBoxFlat.new()
	track.bg_color = Color("ece3d6")
	track.set_corner_radius_all(10)
	track.content_margin_top = 8
	track.content_margin_bottom = 8
	var fill := StyleBoxFlat.new()
	fill.bg_color = Color("ff8fab")
	fill.set_corner_radius_all(10)
	fill.content_margin_top = 8
	fill.content_margin_bottom = 8
	s.add_theme_stylebox_override("slider", track)
	s.add_theme_stylebox_override("grabber_area", fill)
	s.add_theme_stylebox_override("grabber_area_highlight", fill)
	hb.add_child(s)
	var pct := Label.new()
	pct.custom_minimum_size = Vector2(80, 0)
	pct.text = "%d%%" % int(round(value * 100))
	pct.add_theme_font_size_override("font_size", 24)
	hb.add_child(pct)
	s.value_changed.connect(func(v):
		pct.text = "%d%%" % int(round(v * 100))
		cb.call(v))
	s.drag_ended.connect(func(_c): GameData.save_game())
