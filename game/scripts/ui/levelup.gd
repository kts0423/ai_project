extends CanvasLayer
## 레벨업 / 보물상자 강화 선택 화면. 게임이 멈춘 동안에도 동작합니다.

signal chosen(choice: Dictionary)

const UK := preload("res://scripts/ui/ui_kit.gd")
signal reroll_requested

var current_title := ""
var choices: Array = []
var root: Control
var title_label: Label
var cards_box: VBoxContainer
var reroll_btn: Button
var lock_t := 0.0
var evo_styles: Array[StyleBoxFlat] = []
var anim_t := 0.0


func _ready() -> void:
	layer = 10
	process_mode = Node.PROCESS_MODE_ALWAYS
	visible = false
	root = ColorRect.new()
	root.color = Color(0.2, 0.15, 0.12, 0.6)
	root.theme = GameData.ui_theme
	root.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	add_child(root)
	var rays := ColorRect.new()
	rays.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	rays.mouse_filter = Control.MOUSE_FILTER_IGNORE
	rays.material = UK.material(UK.SUNBURST, {"ray_col": Color(1.0, 0.9, 0.55, 0.32), "center": Vector2(0.5, 0.2), "spin": 0.2})
	root.add_child(rays)
	var center := CenterContainer.new()
	center.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	root.add_child(center)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 20)
	center.add_child(box)
	title_label = Label.new()
	title_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	title_label.add_theme_font_size_override("font_size", 64)
	title_label.add_theme_color_override("font_color", Color("ffd36e"))
	title_label.add_theme_color_override("font_outline_color", Color("6b4f3f"))
	title_label.add_theme_constant_override("outline_size", 16)
	title_label.pivot_offset = Vector2(310, 40)
	box.add_child(title_label)
	var sub := Label.new()
	sub.text = "강화를 하나 골라요  (1·2·3 키 / 클릭)"
	sub.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	sub.add_theme_font_size_override("font_size", 24)
	sub.add_theme_color_override("font_color", Color.WHITE)
	box.add_child(sub)
	cards_box = VBoxContainer.new()
	cards_box.add_theme_constant_override("separation", 16)
	box.add_child(cards_box)
	reroll_btn = Button.new()
	reroll_btn.custom_minimum_size = Vector2(320, 72)
	reroll_btn.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	reroll_btn.focus_mode = Control.FOCUS_NONE
	reroll_btn.pressed.connect(_on_reroll)
	box.add_child(reroll_btn)


func open(title: String, chs: Array, rerolls: int) -> void:
	current_title = title
	choices = chs
	title_label.text = title
	for c in cards_box.get_children():
		c.queue_free()
	evo_styles.clear()
	for i in chs.size():
		var card := _make_card(chs[i], i)
		cards_box.add_child(card)
		card.modulate.a = 0.0
		card.scale = Vector2(0.85, 0.85)
		var tw := create_tween()
		tw.tween_interval(0.06 * i)
		tw.tween_property(card, "modulate:a", 1.0, 0.15)
		tw.parallel().tween_property(card, "scale", Vector2.ONE, 0.22).set_trans(Tween.TRANS_BACK).set_ease(Tween.EASE_OUT)
	reroll_btn.text = "다시 뽑기 (%d회 남음)" % rerolls
	reroll_btn.disabled = rerolls <= 0
	visible = true
	lock_t = 0.35  # 실수로 연타해서 고르는 것을 막습니다.
	title_label.scale = Vector2(1.3, 1.3)
	var tt := create_tween()
	tt.tween_property(title_label, "scale", Vector2.ONE, 0.3).set_trans(Tween.TRANS_BACK).set_ease(Tween.EASE_OUT)


func close() -> void:
	visible = false


func _process(delta: float) -> void:
	lock_t = max(0.0, lock_t - delta)
	anim_t += delta
	# 조합 진화 카드: 무지개빛으로 흐르는 테두리
	for i in evo_styles.size():
		var sb := evo_styles[i]
		sb.border_color = Color.from_hsv(fmod(anim_t * 0.6 + i * 0.05, 1.0), 0.6, 1.0)
		sb.shadow_color = Color(sb.border_color, 0.6)


func _input(event: InputEvent) -> void:
	if not visible:
		return
	if event is InputEventKey and event.pressed and not event.echo:
		var idx := -1
		match event.keycode:
			KEY_1, KEY_KP_1:
				idx = 0
			KEY_2, KEY_KP_2:
				idx = 1
			KEY_3, KEY_KP_3:
				idx = 2
			KEY_R:
				get_viewport().set_input_as_handled()
				if not reroll_btn.disabled:
					_on_reroll()
				return
		if idx >= 0 and idx < choices.size():
			get_viewport().set_input_as_handled()
			_pick(idx)


func _pick(i: int) -> void:
	if lock_t > 0.0 or not visible:
		return
	chosen.emit(choices[i])


func _on_reroll() -> void:
	if lock_t > 0.0:
		return
	reroll_requested.emit()


func _ignore_mouse(n: Node) -> void:
	for c in n.get_children():
		if c is Control:
			c.mouse_filter = Control.MOUSE_FILTER_IGNORE
		_ignore_mouse(c)


func _make_card(ch: Dictionary, i: int) -> Button:
	var rar: Dictionary = ch["rarity"]
	var btn := Button.new()
	btn.custom_minimum_size = Vector2(620, 150)
	btn.focus_mode = Control.FOCUS_NONE
	btn.pivot_offset = Vector2(310, 75)
	var is_evo: bool = ch["type"] == "evolve"
	var bw := 8 if is_evo else (7 if rar["id"] == "legend" else 5)
	if is_evo:
		btn.custom_minimum_size = Vector2(620, 170)
	for state in ["normal", "hover", "pressed"]:
		var sb := StyleBoxFlat.new()
		sb.bg_color = Color("fffaf2") if state == "normal" else (Color("fff0d0") if state == "hover" else Color("ffe2a8"))
		if is_evo:
			sb.bg_color = sb.bg_color.lerp(Color("ffe6f7"), 0.6)
			sb.shadow_size = 14
			evo_styles.append(sb)
		sb.border_color = rar["color"] if ch["type"] == "passive" else Color("6b4f3f")
		sb.set_border_width_all(bw)
		sb.set_corner_radius_all(26)
		sb.anti_aliasing = true
		sb.shadow_color = sb.shadow_color if is_evo else Color(0.15, 0.1, 0.05, 0.3)
		sb.shadow_size = sb.shadow_size if is_evo else 10
		sb.shadow_offset = Vector2(0, 6)
		sb.border_width_bottom = bw + 5
		btn.add_theme_stylebox_override(state, sb)
	# 카드 위로 반짝 지나가는 빛 (전설·진화 카드는 더 밝게)
	btn.material = UK.shine(0.12 * i, 0.65 if (is_evo or rar["id"] == "legend") else 0.35, 0.45)
	btn.pressed.connect(_pick.bind(i))

	var margin := MarginContainer.new()
	margin.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	for side in ["left", "right", "top", "bottom"]:
		margin.add_theme_constant_override("margin_" + side, 18)
	btn.add_child(margin)
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 18)
	margin.add_child(hb)

	var icon := Panel.new()
	icon.custom_minimum_size = Vector2(84, 84)
	icon.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	var isb := StyleBoxFlat.new()
	isb.bg_color = ch["color"]
	isb.set_corner_radius_all(42)
	isb.border_color = Color("6b4f3f")
	isb.set_border_width_all(4)
	isb.anti_aliasing = true
	icon.add_theme_stylebox_override("panel", isb)
	hb.add_child(icon)
	var key_l := Label.new()
	key_l.text = str(i + 1)
	key_l.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	key_l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	key_l.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	key_l.add_theme_font_size_override("font_size", 40)
	key_l.add_theme_color_override("font_color", Color.WHITE)
	key_l.add_theme_color_override("font_outline_color", Color("6b4f3f"))
	key_l.add_theme_constant_override("outline_size", 8)
	icon.add_child(key_l)

	var vb := VBoxContainer.new()
	vb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	vb.alignment = BoxContainer.ALIGNMENT_CENTER
	hb.add_child(vb)
	var top := HBoxContainer.new()
	vb.add_child(top)
	var name_l := Label.new()
	name_l.text = ch["name"]
	name_l.add_theme_font_size_override("font_size", 34)
	top.add_child(name_l)
	var tag := Label.new()
	if is_evo:
		tag.text = " [조합 진화!]"
		tag.add_theme_color_override("font_color", Color("ff6fd8"))
	elif ch["type"] == "weapon":
		tag.text = " [스킬]"
		tag.add_theme_color_override("font_color", Color("e0912f"))
	elif ch["type"] == "passive":
		tag.text = " [%s]" % rar["name"]
		tag.add_theme_color_override("font_color", rar["color"])
	tag.add_theme_font_size_override("font_size", 26)
	top.add_child(tag)
	var sp := Control.new()
	sp.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	top.add_child(sp)
	var lv_l := Label.new()
	lv_l.text = ch["level_text"]
	lv_l.add_theme_font_size_override("font_size", 24)
	lv_l.add_theme_color_override("font_color", Color("9a8070"))
	top.add_child(lv_l)
	var desc := Label.new()
	desc.text = ch["desc"]
	desc.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	desc.add_theme_font_size_override("font_size", 24)
	desc.add_theme_color_override("font_color", Color("7a5f50"))
	vb.add_child(desc)
	_ignore_mouse(btn)
	return btn
