extends Control
## 메인 메뉴 + 영구 강화 상점

signal start_pressed
signal endless_pressed


var coin_label: Label
var record_label: Label
var shop_box: VBoxContainer


class Mascot extends Control:
	const S := preload("res://scripts/util/shapes.gd")
	var t := 0.0

	func _process(delta: float) -> void:
		t += delta
		queue_redraw()

	func _draw() -> void:
		var c := size / 2.0 + Vector2(0, 10)
		var look := Vector2(sin(t * 0.8), 0.2) * 0.8
		S.draw_mallang(self, c, 70.0, t, look, false, 0.0, false)


func _ready() -> void:
	theme = GameData.ui_theme
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	var bg := ColorRect.new()
	bg.color = Color("cfeec0")
	bg.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	add_child(bg)

	var scroll := ScrollContainer.new()
	scroll.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	add_child(scroll)
	var margin := MarginContainer.new()
	margin.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	for side in ["left", "right"]:
		margin.add_theme_constant_override("margin_" + side, 36)
	margin.add_theme_constant_override("margin_top", 40)
	margin.add_theme_constant_override("margin_bottom", 40)
	scroll.add_child(margin)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 16)
	margin.add_child(box)

	var title := Label.new()
	title.text = "말랑 대모험"
	title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	title.add_theme_font_size_override("font_size", 84)
	title.add_theme_color_override("font_color", Color("ff8fab"))
	title.add_theme_color_override("font_outline_color", Color("6b4f3f"))
	title.add_theme_constant_override("outline_size", 18)
	box.add_child(title)

	var mascot := Mascot.new()
	mascot.custom_minimum_size = Vector2(0, 200)
	box.add_child(mascot)

	coin_label = Label.new()
	coin_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	coin_label.add_theme_font_size_override("font_size", 36)
	coin_label.add_theme_color_override("font_color", Color("c98a12"))
	box.add_child(coin_label)

	var start := Button.new()
	start.text = "모험 시작!"
	start.custom_minimum_size = Vector2(460, 110)
	start.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	start.add_theme_font_size_override("font_size", 46)
	start.pressed.connect(func(): start_pressed.emit())
	box.add_child(start)

	var endless := Button.new()
	endless.text = "무한 모드"
	endless.custom_minimum_size = Vector2(460, 90)
	endless.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	endless.add_theme_font_size_override("font_size", 38)
	var esb := StyleBoxFlat.new()
	esb.bg_color = Color("f3e3ff")
	esb.border_color = Color("8a5fbf")
	esb.set_border_width_all(4)
	esb.set_corner_radius_all(22)
	esb.anti_aliasing = true
	endless.add_theme_stylebox_override("normal", esb)
	var esb_h := esb.duplicate()
	esb_h.bg_color = Color("e8d0ff")
	endless.add_theme_stylebox_override("hover", esb_h)
	endless.add_theme_stylebox_override("pressed", esb_h)
	endless.add_theme_color_override("font_color", Color("6a3f9c"))
	endless.add_theme_color_override("font_hover_color", Color("6a3f9c"))
	endless.pressed.connect(func(): endless_pressed.emit())
	box.add_child(endless)

	var hint := Label.new()
	hint.text = "Enter: 모험 시작 · E: 무한 모드"
	hint.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	hint.add_theme_font_size_override("font_size", 22)
	hint.add_theme_color_override("font_color", Color("7f9a72"))
	box.add_child(hint)

	var shop_title := Label.new()
	shop_title.text = "영구 강화"
	shop_title.add_theme_font_size_override("font_size", 40)
	box.add_child(shop_title)
	shop_box = VBoxContainer.new()
	shop_box.add_theme_constant_override("separation", 12)
	box.add_child(shop_box)

	record_label = Label.new()
	record_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	record_label.add_theme_font_size_override("font_size", 24)
	record_label.add_theme_color_override("font_color", Color("7a5f50"))
	box.add_child(record_label)
	_refresh()


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_ENTER or event.keycode == KEY_KP_ENTER:
			get_viewport().set_input_as_handled()
			start_pressed.emit()
		elif event.keycode == KEY_E:
			get_viewport().set_input_as_handled()
			endless_pressed.emit()


func _refresh() -> void:
	coin_label.text = "보유 코인 %d" % GameData.coins
	record_label.text = "최고 기록  생존 %s · Lv.%d · 처치 %d\n무한 모드  생존 %s · 보스 %d마리\n플레이 %d판 · 클리어 %d회" % [
		GameData.format_time(GameData.best_time), GameData.best_level, GameData.best_kills,
		GameData.format_time(GameData.best_endless_time), GameData.best_endless_bosses,
		GameData.total_runs, GameData.clears]
	for c in shop_box.get_children():
		c.queue_free()
	for id in GameData.META_ORDER:
		shop_box.add_child(_shop_row(id))


func _shop_row(id: String) -> Control:
	var d: Dictionary = GameData.META_UPGRADES[id]
	var lv := GameData.get_level(id)
	var panel := PanelContainer.new()
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 12)
	panel.add_child(hb)
	var vb := VBoxContainer.new()
	vb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	hb.add_child(vb)
	var name_l := Label.new()
	name_l.text = "%s  Lv.%d/%d" % [d["name"], lv, d["max"]]
	name_l.add_theme_font_size_override("font_size", 30)
	vb.add_child(name_l)
	var desc := Label.new()
	desc.text = d["desc"]
	desc.add_theme_font_size_override("font_size", 22)
	desc.add_theme_color_override("font_color", Color("9a8070"))
	vb.add_child(desc)
	var btn := Button.new()
	btn.custom_minimum_size = Vector2(170, 76)
	btn.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	btn.add_theme_font_size_override("font_size", 26)
	if GameData.is_maxed(id):
		btn.text = "최대"
		btn.disabled = true
	else:
		btn.text = "%d 코인" % GameData.get_cost(id)
		btn.disabled = not GameData.can_buy(id)
	btn.pressed.connect(_on_buy.bind(id))
	hb.add_child(btn)
	return panel


func _on_buy(id: String) -> void:
	if GameData.buy(id):
		_refresh()
		var tw := create_tween()
		coin_label.pivot_offset = coin_label.size / 2.0
		coin_label.scale = Vector2(1.3, 1.3)
		tw.tween_property(coin_label, "scale", Vector2.ONE, 0.2).set_trans(Tween.TRANS_BACK)
