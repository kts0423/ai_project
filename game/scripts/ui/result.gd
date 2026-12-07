extends Control
## 한 판 결과 화면. 획득 코인이 촤라락 올라가는 연출로 보상감을 줍니다.

signal retry_pressed
signal menu_pressed

var stats: Dictionary = {}
var coin_label: Label


func _ready() -> void:
	theme = GameData.ui_theme
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	var bg := ColorRect.new()
	bg.color = Color("fff3d6") if stats.get("victory", false) else Color("e6e1f0")
	bg.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	add_child(bg)
	var center := CenterContainer.new()
	center.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	add_child(center)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 18)
	center.add_child(box)

	var title := Label.new()
	var endless: bool = stats.get("mode", "normal") == "endless"
	title.text = "모험 성공!" if stats.get("victory", false) else ("무한 모드 종료" if endless else "말랑이가 지쳤어요")
	title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	title.add_theme_font_size_override("font_size", 72)
	title.add_theme_color_override("font_color", Color("ffb627") if stats.get("victory", false) else Color("8e9aaf"))
	title.add_theme_color_override("font_outline_color", Color("6b4f3f"))
	title.add_theme_constant_override("outline_size", 16)
	box.add_child(title)

	var rec: Dictionary = stats.get("records", {})
	if endless:
		_stat_line(box, "생존 시간", GameData.format_time(stats.get("time", 0.0)), rec.get("endless_time", false))
		_stat_line(box, "처치한 보스", "%d마리" % stats.get("bosses", 0), rec.get("endless_bosses", false))
	else:
		_stat_line(box, "생존 시간", GameData.format_time(stats.get("time", 0.0)), rec.get("time", false))
	_stat_line(box, "도달 레벨", "Lv.%d" % stats.get("level", 1), rec.get("level", false))
	_stat_line(box, "처치 수", str(stats.get("kills", 0)), rec.get("kills", false))

	var bonus_text := "주운 코인 %d" % stats.get("coins_raw", 0)
	if stats.get("victory", false):
		bonus_text += " + 클리어 보너스 50"
	elif endless and int(stats.get("bonus", 0)) > 0:
		bonus_text += " + 보스 보너스 %d" % stats.get("bonus", 0)
	var bonus := Label.new()
	bonus.text = bonus_text
	bonus.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	bonus.add_theme_font_size_override("font_size", 24)
	bonus.add_theme_color_override("font_color", Color("9a8070"))
	box.add_child(bonus)

	coin_label = Label.new()
	coin_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	coin_label.add_theme_font_size_override("font_size", 52)
	coin_label.add_theme_color_override("font_color", Color("c98a12"))
	coin_label.text = "+0 코인"
	box.add_child(coin_label)

	var retry := Button.new()
	retry.text = "다시 도전 (Enter)"
	retry.custom_minimum_size = Vector2(460, 96)
	retry.pressed.connect(func(): retry_pressed.emit())
	box.add_child(retry)
	var menu := Button.new()
	menu.text = "메인으로 (Esc)"
	menu.custom_minimum_size = Vector2(460, 96)
	menu.pressed.connect(func(): menu_pressed.emit())
	box.add_child(menu)

	var tw := create_tween()
	tw.tween_interval(0.3)
	tw.tween_method(_set_coins, 0.0, float(stats.get("coins", 0)), 1.0).set_ease(Tween.EASE_OUT).set_trans(Tween.TRANS_CUBIC)


func _set_coins(v) -> void:
	coin_label.text = "+%d 코인" % int(v)


func _stat_line(box: VBoxContainer, label: String, value: String, is_record: bool) -> void:
	var l := Label.new()
	l.text = "%s   %s%s" % [label, value, "   신기록!" if is_record else ""]
	l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	l.add_theme_font_size_override("font_size", 34)
	if is_record:
		l.add_theme_color_override("font_color", Color("ff6b81"))
	box.add_child(l)


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_ENTER or event.keycode == KEY_KP_ENTER:
			get_viewport().set_input_as_handled()
			retry_pressed.emit()
		elif event.keycode == KEY_ESCAPE:
			get_viewport().set_input_as_handled()
			menu_pressed.emit()
