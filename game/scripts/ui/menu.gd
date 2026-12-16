extends Control
## 메인 메뉴: 스테이지 선택(별 3개), 출석·일일 미션·순찰 보상, 영구 강화 상점
## 키보드: ←/→ 스테이지, Enter 모험, E 무한 모드, C 오늘의 도전, 1 출석, 2 미션, 3 순찰 보상 받기, Esc 창 닫기

signal start_pressed
signal endless_pressed
signal daily_pressed

const UK := preload("res://scripts/ui/ui_kit.gd")
const UD := preload("res://scripts/ui/ui_draw.gd")
const Pet := preload("res://scripts/run/pet.gd")
const Ground := preload("res://scripts/run/ground.gd")
const Enemy := preload("res://scripts/run/enemy.gd")
const EnemyArt := preload("res://scripts/run/enemy_art.gd")
const SI := preload("res://scripts/ui/skill_icons.gd")
const U := preload("res://scripts/run/upgrades.gd")
const BROWN := Color("6b4f3f")
const MW := preload("res://scripts/ui/menu_widgets.gd")
const Settings := preload("res://scripts/ui/settings.gd")

var coin_label: Label
var star_label: Label
var acc_label: Label
var pet_sub: Label
var acc_bar: ProgressBar
var record_label: Label
var shop_box: VBoxContainer
var sky: ColorRect
var stage_num_label: Label
var stage_name_label: Label
var stage_info_label: Label
var hard_btn: Button
var stage_stars: MW.StarsRow
var boss_badge: MW.BossBadge
var daily_btn: Button
var prev_btn: Button
var next_btn: Button
var attend_badge
var mission_badge
var idle_badge
var idle_sub: Label
var ach_badge
var popup: Control
var toast_label: Label
var confetti
var title: Label
var mascot: MW.Mascot


func _ready() -> void:
	theme = GameData.ui_theme
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	sky = ColorRect.new()
	sky.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	sky.material = UK.material(UK.SKY)
	sky.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(sky)

	var scroll := ScrollContainer.new()
	scroll.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	add_child(scroll)
	var margin := MarginContainer.new()
	margin.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	for side in ["left", "right"]:
		margin.add_theme_constant_override("margin_" + side, 30)
	var safe := GameData.safe_margins(get_viewport())
	margin.add_theme_constant_override("margin_top", 24 + int(safe["top"]))
	margin.add_theme_constant_override("margin_bottom", 40 + int(safe["bottom"]))
	scroll.add_child(margin)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 16)
	margin.add_child(box)

	box.add_child(_top_bar())

	title = UK.outlined_label("말랑 대모험", 92, Color("ff8fab"), BROWN, 20)
	title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	title.material = UK.shine(0.0, 0.65, 0.3)
	title.add_theme_color_override("font_shadow_color", Color(0.35, 0.2, 0.15, 0.35))
	title.add_theme_constant_override("shadow_offset_y", 8)
	title.add_theme_constant_override("shadow_offset_x", 0)
	box.add_child(title)

	mascot = MW.Mascot.new()
	mascot.custom_minimum_size = Vector2(0, 230)
	mascot.mouse_filter = Control.MOUSE_FILTER_STOP
	mascot.gui_input.connect(func(e):
		if e is InputEventMouseButton and e.pressed:
			mascot.hop = 1.0)
	box.add_child(mascot)
	box.add_child(_char_row())

	box.add_child(_stage_panel())

	var start := Button.new()
	start.text = "모험 시작!"
	start.custom_minimum_size = Vector2(520, 124)
	start.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	start.add_theme_font_size_override("font_size", 52)
	UK.style_button(start, Color("ff8fab"), BROWN, Color.WHITE, 34)
	start.add_theme_color_override("font_outline_color", Color("c2506f"))
	start.add_theme_constant_override("outline_size", 10)
	start.material = UK.shine(0.2, 0.55, 0.3)
	start.pressed.connect(func(): start_pressed.emit())
	box.add_child(start)
	_breathe(start)

	var mode_row := HBoxContainer.new()
	mode_row.alignment = BoxContainer.ALIGNMENT_CENTER
	mode_row.add_theme_constant_override("separation", 14)
	box.add_child(mode_row)
	var endless := Button.new()
	endless.text = "무한 모드 (E)"
	endless.custom_minimum_size = Vector2(300, 94)
	endless.add_theme_font_size_override("font_size", 32)
	UK.style_button(endless, Color("c9a2ff"), Color("5b3d8a"), Color.WHITE, 30)
	endless.add_theme_color_override("font_outline_color", Color("7a52b8"))
	endless.add_theme_constant_override("outline_size", 8)
	endless.material = UK.shine(0.5, 0.45, 0.3)
	endless.pressed.connect(func(): endless_pressed.emit())
	mode_row.add_child(endless)
	# 오늘의 도전: 날짜마다 규칙 1개, 하루 첫 성공에 보상
	daily_btn = Button.new()
	var dm: Dictionary = GameData.DAILY_MODS[GameData.daily_mod()]
	daily_btn.text = "오늘의 도전 (C)\n%s%s" % [dm["name"], " ✓" if GameData.daily_cleared() else " · +%d" % GameData.DAILY_REWARD]
	daily_btn.tooltip_text = "%s · 스테이지 %d" % [dm["desc"], GameData.daily_stage()]
	daily_btn.custom_minimum_size = Vector2(300, 94)
	daily_btn.add_theme_font_size_override("font_size", 24)
	UK.style_button(daily_btn, Color("7ad3ff"), Color("2f6f99"), Color.WHITE, 30)
	daily_btn.add_theme_color_override("font_outline_color", Color("3d8bbf"))
	daily_btn.add_theme_constant_override("outline_size", 6)
	daily_btn.pressed.connect(_open_daily)
	mode_row.add_child(daily_btn)
	if not GameData.endless_unlocked():
		endless.disabled = true
		endless.text = "무한 모드\n(스테이지 1 클리어)"
		endless.add_theme_font_size_override("font_size", 24)
		endless.material = null
		daily_btn.disabled = true
		daily_btn.text = "오늘의 도전\n(스테이지 1 클리어)"

	var meta_on := GameData.meta_unlocked()
	if not meta_on:
		var lock := Label.new()
		lock.text = "첫 모험을 마치면 출석 · 미션 · 순찰 보상 · 영구 강화가 열려요!"
		lock.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		lock.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		lock.add_theme_font_size_override("font_size", 26)
		lock.add_theme_color_override("font_color", BROWN)
		lock.custom_minimum_size = Vector2(560, 0)
		var lp := PanelContainer.new()
		lp.add_theme_stylebox_override("panel", UK.glass(0.7))
		lp.add_child(lock)
		box.add_child(lp)
	var quick := _quick_row()
	quick.visible = meta_on
	box.add_child(quick)

	var hint := Label.new()
	hint.text = "Enter 모험 · E 무한 · C 도전 · ←/→ 스테이지 · H 어려움\n1 출석 · 2 미션 · 3 순찰 · 4 설정 · 5 업적 · 6 도감 · 7 펫 · 8 기록 · 9 랭킹"
	hint.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	hint.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	hint.custom_minimum_size.x = 560
	hint.add_theme_font_size_override("font_size", 20)
	hint.add_theme_color_override("font_color", Color(BROWN, 0.6))
	box.add_child(hint)

	var shop_title := UK.outlined_label("영구 강화", 42, Color.WHITE, BROWN, 12)
	shop_title.visible = meta_on
	box.add_child(shop_title)
	shop_box = VBoxContainer.new()
	shop_box.add_theme_constant_override("separation", 12)
	shop_box.visible = meta_on
	box.add_child(shop_box)

	record_label = Label.new()
	record_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	record_label.add_theme_font_size_override("font_size", 24)
	record_label.add_theme_color_override("font_color", Color("7a5f50"))
	var rp := PanelContainer.new()
	rp.add_theme_stylebox_override("panel", UK.glass(0.6))
	var rvb := VBoxContainer.new()
	rvb.add_theme_constant_override("separation", 6)
	rp.add_child(rvb)
	rvb.add_child(record_label)
	var rec_row := HBoxContainer.new()
	rec_row.alignment = BoxContainer.ALIGNMENT_CENTER
	rec_row.add_theme_constant_override("separation", 12)
	rvb.add_child(rec_row)
	var hist_btn := Button.new()
	hist_btn.text = "최근 10판 기록 (8)"
	hist_btn.custom_minimum_size = Vector2(290, 56)
	hist_btn.focus_mode = Control.FOCUS_NONE
	hist_btn.add_theme_font_size_override("font_size", 20)
	hist_btn.pressed.connect(_open_history)
	rec_row.add_child(hist_btn)
	var rank_btn := Button.new()
	rank_btn.text = "무한 모드 랭킹 (9)"
	rank_btn.custom_minimum_size = Vector2(290, 56)
	rank_btn.focus_mode = Control.FOCUS_NONE
	rank_btn.add_theme_font_size_override("font_size", 20)
	UK.style_button(rank_btn, Color("c9a2ff"), Color("5b3d8a"), Color.WHITE, 22)
	rank_btn.pressed.connect(_open_ranking)
	rec_row.add_child(rank_btn)
	box.add_child(rp)

	confetti = UK.Confetti.new()
	confetti.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	add_child(confetti)
	toast_label = UK.outlined_label("", 48, Color("ffd34d"), BROWN, 14)
	toast_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	toast_label.set_anchors_and_offsets_preset(Control.PRESET_CENTER_TOP)
	toast_label.anchor_left = 0.0
	toast_label.anchor_right = 1.0
	toast_label.offset_top = 420
	toast_label.modulate.a = 0.0
	toast_label.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(toast_label)

	_refresh()
	if GameData.recovered_from_backup:
		GameData.recovered_from_backup = false
		show_toast.call_deferred("저장 파일이 손상되어 백업에서 복구했어요")
	_apply_stage(false)
	_title_bob()
	Sound.music("menu")


func _top_bar() -> Control:
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 12)
	var cp := PanelContainer.new()
	cp.add_theme_stylebox_override("panel", UK.glass(0.85, 40))
	var ch := HBoxContainer.new()
	ch.add_theme_constant_override("separation", 8)
	cp.add_child(ch)
	ch.add_child(UK.Icon.new("coin", 44.0))
	coin_label = UK.outlined_label("0", 34, Color("c98a12"), Color.WHITE, 6)
	coin_label.custom_minimum_size = Vector2(96, 0)
	ch.add_child(coin_label)
	hb.add_child(cp)
	var sp := Control.new()
	sp.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	hb.add_child(sp)
	# 계정 레벨 배지: 숫자 + 다음 레벨까지 막대
	var lp := PanelContainer.new()
	lp.add_theme_stylebox_override("panel", UK.glass(0.85, 30))
	var lv := VBoxContainer.new()
	lv.add_theme_constant_override("separation", 2)
	lp.add_child(lv)
	acc_label = UK.outlined_label("Lv.1", 26, Color("3f8ac9"), Color.WHITE, 6)
	acc_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	lv.add_child(acc_label)
	acc_bar = ProgressBar.new()
	acc_bar.show_percentage = false
	acc_bar.custom_minimum_size = Vector2(96, 10)
	lv.add_child(acc_bar)
	hb.add_child(lp)
	var gear := Button.new()
	gear.text = "설정"
	gear.custom_minimum_size = Vector2(110, 70)
	gear.focus_mode = Control.FOCUS_NONE
	gear.add_theme_font_size_override("font_size", 26)
	UK.style_button(gear, Color("fff3d6"), BROWN, BROWN, 24)
	gear.pressed.connect(_open_settings)
	hb.add_child(gear)
	var sp2 := PanelContainer.new()
	sp2.add_theme_stylebox_override("panel", UK.glass(0.85, 40))
	var sh := HBoxContainer.new()
	sh.add_theme_constant_override("separation", 8)
	sp2.add_child(sh)
	sh.add_child(UK.Icon.new("star", 44.0))
	star_label = UK.outlined_label("0", 34, Color("e0912f"), Color.WHITE, 6)
	sh.add_child(star_label)
	hb.add_child(sp2)
	return hb


var char_idx := 0
var char_name_label: Label
var char_desc_label: Label
var char_buy_btn: Button


func _char_row() -> Control:
	char_idx = GameData.CHAR_ORDER.find(GameData.selected_char)
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 10)
	hb.alignment = BoxContainer.ALIGNMENT_CENTER
	var l := _arrow_btn("◀")
	l.custom_minimum_size = Vector2(64, 70)
	l.pressed.connect(_change_char.bind(-1))
	hb.add_child(l)
	var vb := VBoxContainer.new()
	vb.custom_minimum_size = Vector2(440, 0)
	vb.add_theme_constant_override("separation", 0)
	hb.add_child(vb)
	char_name_label = UK.outlined_label("", 34, BROWN, Color.WHITE, 8)
	char_name_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	vb.add_child(char_name_label)
	char_desc_label = Label.new()
	char_desc_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	char_desc_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	char_desc_label.add_theme_font_size_override("font_size", 20)
	char_desc_label.add_theme_color_override("font_color", Color("7a5f50"))
	vb.add_child(char_desc_label)
	char_buy_btn = Button.new()
	char_buy_btn.custom_minimum_size = Vector2(260, 60)
	char_buy_btn.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	char_buy_btn.focus_mode = Control.FOCUS_NONE
	char_buy_btn.add_theme_font_size_override("font_size", 24)
	UK.style_button(char_buy_btn, Color("9be39f"), Color("3f7a45"), Color.WHITE, 20)
	char_buy_btn.pressed.connect(_buy_char)
	vb.add_child(char_buy_btn)
	var r := _arrow_btn("▶")
	r.custom_minimum_size = Vector2(64, 70)
	r.pressed.connect(_change_char.bind(1))
	hb.add_child(r)
	_apply_char()
	return hb


func _change_char(d: int) -> void:
	char_idx = posmod(char_idx + d, GameData.CHAR_ORDER.size())
	_apply_char()
	mascot.hop = 1.0


func _apply_char() -> void:
	var id: String = GameData.CHAR_ORDER[char_idx]
	var c: Dictionary = GameData.CHARACTERS[id]
	var owned := GameData.char_owned(id)
	if owned and GameData.selected_char != id:
		GameData.selected_char = id
		GameData.save_game()
	mascot.skin = c["skin"]
	mascot.locked = not owned
	char_name_label.text = c["name"] + ("" if owned else " (잠김)")
	char_desc_label.text = String(c["desc"]).replace(" · 시작 스킬", "\n시작 스킬")  # 한글은 글자 단위로 줄이 바뀌어 스킬 이름이 잘리지 않게
	char_buy_btn.visible = not owned
	if not owned:
		if int(c["cost"]) > 0:
			char_buy_btn.text = "%d 코인으로 열기" % c["cost"]
			char_buy_btn.disabled = GameData.coins < int(c["cost"])
		else:
			char_buy_btn.text = "별 %d개 모으면 열림 (%d/%d)" % [c["stars"], GameData.total_stars(), c["stars"]]
			char_buy_btn.disabled = true


func _buy_char() -> void:
	var id: String = GameData.CHAR_ORDER[char_idx]
	if GameData.buy_char(id):
		Sound.play("reward")
		confetti.burst(mascot.global_position + mascot.size / 2.0, 50, 900.0)
		_refresh()
		_apply_char()


func _stage_panel() -> Control:
	var panel := PanelContainer.new()
	panel.add_theme_stylebox_override("panel", UK.glass(0.82, 34))
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 10)
	panel.add_child(hb)
	prev_btn = _arrow_btn("◀")
	prev_btn.pressed.connect(_change_stage.bind(-1))
	hb.add_child(prev_btn)
	var vb := VBoxContainer.new()
	vb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	vb.add_theme_constant_override("separation", 2)
	hb.add_child(vb)
	stage_num_label = UK.outlined_label("", 26, Color("ff6fa0"), Color.WHITE, 6)
	stage_num_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	vb.add_child(stage_num_label)
	stage_name_label = UK.outlined_label("", 44, BROWN, Color.WHITE, 8)
	stage_name_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	stage_name_label.clip_text = true
	vb.add_child(stage_name_label)
	stage_stars = MW.StarsRow.new()
	stage_stars.custom_minimum_size = Vector2(0, 58)
	vb.add_child(stage_stars)
	boss_badge = MW.BossBadge.new()
	boss_badge.set_anchors_and_offsets_preset(Control.PRESET_CENTER_RIGHT)
	boss_badge.offset_left = -62
	boss_badge.offset_right = -4
	boss_badge.offset_top = -29
	boss_badge.offset_bottom = 29
	stage_stars.add_child(boss_badge)
	stage_info_label = Label.new()
	stage_info_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	stage_info_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	stage_info_label.custom_minimum_size = Vector2(380, 0)
	stage_info_label.add_theme_font_size_override("font_size", 21)
	stage_info_label.add_theme_color_override("font_color", Color("8a6f60"))
	vb.add_child(stage_info_label)
	hard_btn = Button.new()
	hard_btn.custom_minimum_size = Vector2(300, 58)
	hard_btn.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	hard_btn.focus_mode = Control.FOCUS_NONE
	hard_btn.add_theme_font_size_override("font_size", 22)
	hard_btn.pressed.connect(_toggle_hard)
	vb.add_child(hard_btn)
	next_btn = _arrow_btn("▶")
	next_btn.pressed.connect(_change_stage.bind(1))
	hb.add_child(next_btn)
	return panel


func _arrow_btn(t: String) -> Button:
	var b := Button.new()
	b.text = t
	b.custom_minimum_size = Vector2(76, 96)
	b.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	b.focus_mode = Control.FOCUS_NONE
	b.add_theme_font_size_override("font_size", 32)
	UK.style_button(b, Color("fff3d6"), BROWN, BROWN, 22)
	return b


func _quick_row() -> Control:
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 14)
	hb.alignment = BoxContainer.ALIGNMENT_CENTER
	var a := _tile("calendar", "출석", Color("ffe0e6"), _open_attend)
	attend_badge = a[1]
	hb.add_child(a[0])
	var m := _tile("flag", "미션", Color("dff1ff"), _open_missions)
	mission_badge = m[1]
	hb.add_child(m[0])
	var i := _tile("bag", "순찰 보상", Color("efe4ff"), _claim_idle)
	idle_badge = i[1]
	idle_sub = i[2]
	hb.add_child(i[0])
	var hb2 := HBoxContainer.new()
	hb2.add_theme_constant_override("separation", 14)
	hb2.alignment = BoxContainer.ALIGNMENT_CENTER
	var ac := _tile("star", "업적", Color("fff1c4"), _open_achievements)
	ac[0].custom_minimum_size = Vector2(200, 130)
	ach_badge = ac[1]
	hb2.add_child(ac[0])
	var co := _tile("gift", "도감", Color("e2f7dc"), _open_collection)
	co[0].custom_minimum_size = Vector2(200, 130)
	co[2].text = "%d/%d" % [GameData.kills_by_kind.size(), Enemy.TYPES.size()]
	hb2.add_child(co[0])
	var pt := _tile("paw", "펫", Color("ffe6f0"), _open_pets)
	pt[0].custom_minimum_size = Vector2(200, 130)
	pet_sub = pt[2]
	hb2.add_child(pt[0])
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 14)
	vb.add_child(hb)
	vb.add_child(hb2)
	return vb


func _tile(icon: String, text: String, col: Color, cb: Callable) -> Array:
	var b := Button.new()
	b.custom_minimum_size = Vector2(200, 150)
	b.focus_mode = Control.FOCUS_NONE
	UK.style_button(b, col, BROWN, BROWN, 26)
	b.pressed.connect(cb)
	var vb := VBoxContainer.new()
	vb.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	vb.offset_bottom = -8
	vb.alignment = BoxContainer.ALIGNMENT_CENTER
	vb.add_theme_constant_override("separation", 0)
	vb.mouse_filter = Control.MOUSE_FILTER_IGNORE
	b.add_child(vb)
	var ic := UK.Icon.new(icon, 62.0, true)
	ic.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	vb.add_child(ic)
	var l := Label.new()
	l.text = text
	l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	l.add_theme_font_size_override("font_size", 28)
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	vb.add_child(l)
	var sub := Label.new()
	sub.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	sub.add_theme_font_size_override("font_size", 18)
	sub.add_theme_color_override("font_color", Color("8a6f60"))
	sub.mouse_filter = Control.MOUSE_FILTER_IGNORE
	vb.add_child(sub)
	var badge = UK.Badge.new()
	badge.position = Vector2(200 - 30, -6)
	b.add_child(badge)
	return [b, badge, sub]


func _breathe(c: Control) -> void:
	c.pivot_offset = c.custom_minimum_size / 2.0
	var tw := create_tween().set_loops()
	tw.tween_property(c, "scale", Vector2(1.04, 1.04), 0.7).set_trans(Tween.TRANS_SINE)
	tw.tween_property(c, "scale", Vector2.ONE, 0.7).set_trans(Tween.TRANS_SINE)


func _title_bob() -> void:
	var tw := create_tween().set_loops()
	tw.tween_property(title, "rotation", 0.025, 1.2).set_trans(Tween.TRANS_SINE)
	tw.tween_property(title, "rotation", -0.025, 1.2).set_trans(Tween.TRANS_SINE)
	title.resized.connect(func(): title.pivot_offset = title.size / 2.0)


func _process(_delta: float) -> void:
	# 순찰 보상은 시간이 지나며 쌓이므로 계속 갱신
	if idle_sub:
		var p := GameData.idle_pending()
		idle_sub.text = "%d 코인" % p
		idle_badge.count = 1 if p >= 10 else 0
		idle_badge.queue_redraw()


func _unhandled_input(event: InputEvent) -> void:
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	if popup != null:
		if popup.has_meta("daily") and (event.keycode == KEY_ENTER or event.keycode == KEY_KP_ENTER):
			get_viewport().set_input_as_handled()
			daily_pressed.emit()
			return
		if event.keycode == KEY_ESCAPE or event.keycode == KEY_ENTER or event.keycode == KEY_KP_ENTER:
			get_viewport().set_input_as_handled()
			_close_popup()
		elif event.keycode == KEY_SPACE:
			get_viewport().set_input_as_handled()
			_claim_all_in_popup()
		return
	var handled := true
	match event.keycode:
		KEY_ENTER, KEY_KP_ENTER:
			start_pressed.emit()
		KEY_E:
			if GameData.endless_unlocked():
				endless_pressed.emit()
		KEY_C:
			if GameData.endless_unlocked():
				_open_daily()
		KEY_H:
			_toggle_hard()
		KEY_LEFT, KEY_A:
			_change_stage(-1)
		KEY_RIGHT, KEY_D:
			_change_stage(1)
		KEY_1:
			if GameData.meta_unlocked():
				_open_attend()
		KEY_2:
			if GameData.meta_unlocked():
				_open_missions()
		KEY_3:
			if GameData.meta_unlocked():
				_claim_idle()
		KEY_4:
			_open_settings()
		KEY_5:
			if GameData.meta_unlocked():
				_open_achievements()
		KEY_6:
			if GameData.meta_unlocked():
				_open_collection()
		KEY_7:
			if GameData.meta_unlocked():
				_open_pets()
		KEY_8:
			_open_history()
		KEY_9:
			_open_ranking()
		_:
			handled = false
	if handled:
		get_viewport().set_input_as_handled()


func _toggle_hard() -> void:
	if not GameData.hard_unlocked(GameData.selected_stage):
		return
	GameData.hard_mode = not GameData.hard_mode
	GameData.save_game()
	_apply_stage(false)
	show_toast("어려움 모드: 적 체력 ×1.8, 공격 ×1.4, 클리어 보상 ×2" if GameData.hard_mode else "보통 모드로 돌아왔어요")


func _change_stage(d: int) -> void:
	var n := clampi(GameData.selected_stage + d, 1, GameData.max_stage)
	if n == GameData.selected_stage:
		return
	GameData.selected_stage = n
	GameData.save_game()
	_apply_stage(true)
	mascot.hop = 1.0


func _apply_stage(animate: bool) -> void:
	var s := GameData.selected_stage
	var b := GameData.biome_for_stage(s)
	var bd: Dictionary = Ground.BIOMES[b]
	stage_num_label.text = "STAGE %d / %d  ·  %s" % [s, GameData.STAGE_COUNT, bd["name"]]
	stage_name_label.text = GameData.STAGE_NAMES[s - 1]
	stage_stars.stars = GameData.get_stars(s)
	stage_stars.queue_redraw()
	var bk := GameData.stage_boss(s)
	boss_badge.set_kind(bk, GameData.kills_by_kind.has(bk))
	var next_hint := "" if GameData.max_stage > s or s == GameData.STAGE_COUNT else " · 깨면 다음 열림"
	var hard := GameData.hard_active(s)
	var hm := GameData.HARD_HP if hard else 1.0
	var dm := GameData.HARD_DMG if hard else 1.0
	var bm := GameData.HARD_BONUS if hard else 1.0
	# 한글은 글자 단위로 줄이 바뀌므로 의미 단위로 직접 줄을 나눕니다.
	stage_info_label.text = "보스: %s · 클리어 +%d코인\n적 체력 ×%.1f · 공격 ×%.2f%s\n별: %s" % [
		Enemy.TYPES[GameData.stage_boss(s)]["name"], int(GameData.stage_clear_bonus(s) * bm),
		GameData.stage_hp_scale(s) * hm, GameData.stage_dmg_scale(s) * dm, next_hint,
		" / ".join(GameData.STAR_DESC_SHORT)]
	hard_btn.visible = GameData.hard_unlocked(s)
	var cleared := "  ✓" if GameData.hard_clears.has(str(s)) else ""
	hard_btn.text = ("어려움 모드 켜짐%s (H)" if hard else "어려움 모드 꺼짐%s (H)") % cleared
	if hard:
		UK.style_button(hard_btn, Color("ff7a8a"), Color("a33a4a"), Color.WHITE, 20)
	else:
		UK.style_button(hard_btn, Color("fff3d6"), BROWN, BROWN, 20)
	prev_btn.disabled = s <= 1
	next_btn.disabled = s >= GameData.max_stage
	var sky_cols: Array = bd["sky"]
	var mat: ShaderMaterial = sky.material
	var glow := Color(1, 1, 0.9, 0.45) if b != 3 else Color(0.8, 0.85, 1.0, 0.3)
	if animate:
		var tw := create_tween().set_parallel(true)
		tw.tween_method(func(c): mat.set_shader_parameter("top_col", c), mat.get_shader_parameter("top_col"), sky_cols[0], 0.4)
		tw.tween_method(func(c): mat.set_shader_parameter("bottom_col", c), mat.get_shader_parameter("bottom_col"), sky_cols[1], 0.4)
		stage_name_label.pivot_offset = stage_name_label.size / 2.0
		stage_name_label.scale = Vector2(1.2, 1.2)
		tw.tween_property(stage_name_label, "scale", Vector2.ONE, 0.25).set_trans(Tween.TRANS_BACK)
	else:
		mat.set_shader_parameter("top_col", sky_cols[0])
		mat.set_shader_parameter("bottom_col", sky_cols[1])
	mat.set_shader_parameter("glow_col", glow)


func _refresh() -> void:
	GameData.ensure_daily()
	coin_label.text = str(GameData.coins)
	star_label.text = "%d/%d" % [GameData.total_stars(), GameData.STAGE_COUNT * 3]
	acc_label.text = "Lv.%d" % GameData.account_level
	if pet_sub:
		pet_sub.text = Pet.PETS[GameData.selected_pet]["name"] if GameData.selected_pet != "" else "없음"
	acc_bar.max_value = GameData.account_need(GameData.account_level)
	acc_bar.value = GameData.account_xp
	record_label.text = "최고 기록  생존 %s · Lv.%d · 처치 %d\n무한 모드  생존 %s · 보스 %d마리\n플레이 %d판 · 클리어 %d회" % [
		GameData.format_time(GameData.best_time), GameData.best_level, GameData.best_kills,
		GameData.format_time(GameData.best_endless_time), GameData.best_endless_bosses,
		GameData.total_runs, GameData.clears]
	attend_badge.count = 1 if GameData.can_attend() else 0
	attend_badge.queue_redraw()
	mission_badge.count = GameData.claimable_missions()
	mission_badge.queue_redraw()
	ach_badge.count = GameData.claimable_achievements()
	ach_badge.queue_redraw()
	for c in shop_box.get_children():
		c.queue_free()
	for id in GameData.META_ORDER:
		shop_box.add_child(_shop_row(id))


func _shop_row(id: String) -> Control:
	var d: Dictionary = GameData.META_UPGRADES[id]
	var lv := GameData.get_level(id)
	var panel := PanelContainer.new()
	panel.add_theme_stylebox_override("panel", UK.glass(0.82, 26))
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
	var pips := MW.LevelPips.new()
	pips.level = lv
	pips.max_level = d["max"]
	pips.custom_minimum_size = Vector2(0, 16)
	vb.add_child(pips)
	var desc := Label.new()
	desc.text = d["desc"]
	if GameData.is_maxed(id):
		desc.text += "\n지금 %s (최대)" % GameData.meta_effect(id, lv)
	else:
		desc.text += "\n지금 %s → 다음 %s" % [GameData.meta_effect(id, lv), GameData.meta_effect(id, lv + 1)]
	desc.add_theme_font_size_override("font_size", 22)
	desc.add_theme_color_override("font_color", Color("9a8070"))
	vb.add_child(desc)
	var btn := Button.new()
	btn.custom_minimum_size = Vector2(170, 80)
	btn.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	btn.add_theme_font_size_override("font_size", 26)
	btn.focus_mode = Control.FOCUS_NONE
	UK.style_button(btn, Color("9be39f"), Color("3f7a45"), Color.WHITE, 22)
	btn.add_theme_color_override("font_outline_color", Color("3f7a45"))
	btn.add_theme_constant_override("outline_size", 6)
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
		_pulse_coin()


func _pulse_coin() -> void:
	var tw := create_tween()
	coin_label.pivot_offset = coin_label.size / 2.0
	coin_label.scale = Vector2(1.35, 1.35)
	tw.tween_property(coin_label, "scale", Vector2.ONE, 0.25).set_trans(Tween.TRANS_BACK)


## 뒤로가기: 열린 창이 있으면 닫고 true
func handle_back() -> bool:
	if popup != null:
		_close_popup()
		return true
	return false


func show_toast(text: String) -> void:
	_toast(text)


func _toast(text: String) -> void:
	toast_label.text = text
	toast_label.modulate.a = 1.0
	toast_label.offset_top = 420
	var tw := create_tween().set_parallel(true)
	tw.tween_property(toast_label, "offset_top", 340.0, 0.9).set_ease(Tween.EASE_OUT).set_trans(Tween.TRANS_CUBIC)
	tw.tween_property(toast_label, "modulate:a", 0.0, 0.5).set_delay(0.7)


func _reward(amount: int) -> void:
	if amount <= 0:
		return
	_toast("+%d 코인!" % amount)
	Sound.play("reward")
	confetti.burst(Vector2(size.x / 2.0, 560), 40, 900.0)
	_refresh()
	_pulse_coin()


func _claim_idle() -> void:
	var r := GameData.claim_idle()
	if r > 0:
		_reward(r)
	else:
		_toast("아직 순찰 중이에요 (1분당 %.2f코인)" % GameData.idle_rate())


# ---------------------------------------------------------------- 팝업 (출석 / 미션)

func _make_popup(title_text: String) -> VBoxContainer:
	_close_popup()
	popup = ColorRect.new()
	(popup as ColorRect).color = Color(0.15, 0.1, 0.1, 0.55)
	popup.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	add_child(popup)
	move_child(popup, get_child_count() - 3)
	var center := CenterContainer.new()
	center.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	popup.add_child(center)
	var panel := PanelContainer.new()
	panel.add_theme_stylebox_override("panel", UK.chunky(Color("fffaf2"), BROWN, 34, 10))
	panel.custom_minimum_size = Vector2(640, 0)
	center.add_child(panel)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 14)
	panel.add_child(box)
	var t := UK.outlined_label(title_text, 52, Color("ff8fab"), BROWN, 14)
	t.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	box.add_child(t)
	panel.pivot_offset = Vector2(320, 300)
	panel.scale = Vector2(0.8, 0.8)
	panel.modulate.a = 0.0
	var tw := create_tween().set_parallel(true)
	tw.tween_property(panel, "scale", Vector2.ONE, 0.25).set_trans(Tween.TRANS_BACK).set_ease(Tween.EASE_OUT)
	tw.tween_property(panel, "modulate:a", 1.0, 0.15)
	return box


## 최근 판 기록 창
func _open_history() -> void:
	_popup_kind = "history"
	var box := _make_popup("최근 기록")
	var l := Label.new()
	if GameData.run_history.is_empty():
		l.text = "아직 기록이 없어요. 한 판 해 볼까요?"
	else:
		var lines: Array[String] = []
		for e in GameData.run_history:
			var m: String = e.get("mode", "normal")
			var where := "무한 모드" if m == "endless" else ("도전 · %d" % int(e.get("stage", 0)) if m == "daily" else "스테이지 %d" % int(e.get("stage", 0)))
			var res := ("보스 %d" % int(e.get("bosses", 0))) if m == "endless" else ("성공" if e.get("win", false) else "실패")
			lines.append("%s  %s  %s  %s · Lv.%d · 처치 %d" % [str(e.get("date", "")).substr(5), where, res,
				GameData.format_time(float(e.get("time", 0))), int(e.get("level", 0)), int(e.get("kills", 0))])
		l.text = "\n".join(lines)
	l.add_theme_font_size_override("font_size", 22)
	l.add_theme_color_override("font_color", BROWN)
	l.add_theme_constant_override("line_spacing", 8)
	box.add_child(l)
	_close_btn(box)


# ---------------------------------------------------------------- 무한 모드 온라인 랭킹

var _rank_list: VBoxContainer
var _rank_status: Label
var _rank_me: VBoxContainer
var _rank_delete_armed := false


func _open_ranking() -> void:
	_popup_kind = "ranking"
	_rank_delete_armed = false
	var box := _make_popup("무한 모드 랭킹")
	_rank_me = VBoxContainer.new()
	_rank_me.add_theme_constant_override("separation", 10)
	box.add_child(_rank_me)
	_rank_status = Label.new()
	_rank_status.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_rank_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_rank_status.custom_minimum_size = Vector2(580, 0)
	_rank_status.add_theme_font_size_override("font_size", 22)
	_rank_status.add_theme_color_override("font_color", Color("9a8070"))
	box.add_child(_rank_status)
	var scroll := ScrollContainer.new()
	scroll.custom_minimum_size = Vector2(600, 520)
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	var sp := PanelContainer.new()
	sp.add_theme_stylebox_override("panel", UK.glass(0.55, 20, Color(BROWN, 0.25)))
	sp.add_child(scroll)
	box.add_child(sp)
	_rank_list = VBoxContainer.new()
	_rank_list.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_rank_list.add_theme_constant_override("separation", 4)
	scroll.add_child(_rank_list)
	_close_btn(box)
	if not Online.is_configured():
		_rank_status.text = Online.error_text({"error": "not_configured"})
		sp.visible = false
		return
	_build_rank_me()
	_load_ranking()


## 위쪽 영역: 참여 전이면 닉네임 입력, 참여 후면 내 정보와 관리 버튼
func _build_rank_me(info: String = "") -> void:
	if not is_instance_valid(_rank_me):
		return
	for c in _rank_me.get_children():
		c.queue_free()
	if not Online.is_joined():
		var l := Label.new()
		l.text = "닉네임만 정하면 게스트로 참여할 수 있어요.\n이메일·이름 같은 개인정보는 받지 않아요."
		l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		l.custom_minimum_size = Vector2(580, 0)
		l.add_theme_font_size_override("font_size", 22)
		l.add_theme_color_override("font_color", BROWN)
		_rank_me.add_child(l)
		_nick_form("게스트로 참여", func(n: String): return await Online.join(n, _local_endless_best()))
	else:
		var me := Label.new()
		me.text = "내 닉네임: %s" % Online.nickname
		me.name = "MeLabel"
		me.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		me.add_theme_font_size_override("font_size", 26)
		me.add_theme_color_override("font_color", BROWN)
		_rank_me.add_child(me)
		var row := HBoxContainer.new()
		row.alignment = BoxContainer.ALIGNMENT_CENTER
		row.add_theme_constant_override("separation", 12)
		_rank_me.add_child(row)
		var rename := _small_btn("닉네임 변경")
		rename.pressed.connect(func():
			for c in _rank_me.get_children():
				c.queue_free()
			_nick_form("변경하기", func(n: String): return await Online.change_nickname(n), Online.nickname))
		row.add_child(rename)
		var del := _small_btn("내 기록 삭제")
		del.pressed.connect(func():
			if not _rank_delete_armed:
				_rank_delete_armed = true
				del.text = "한 번 더 누르면 삭제"
				return
			del.disabled = true
			var r: Dictionary = await Online.delete_account()
			if not is_instance_valid(_rank_me):
				return
			_rank_delete_armed = false
			_build_rank_me("기록과 게스트 계정을 삭제했어요" if r["ok"] else Online.error_text(r))
			if r["ok"]:
				_load_ranking())
		row.add_child(del)
	if info != "":
		var il := Label.new()
		il.text = info
		il.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		il.add_theme_font_size_override("font_size", 22)
		il.add_theme_color_override("font_color", Color("c2506f"))
		_rank_me.add_child(il)


func _small_btn(t: String) -> Button:
	var b := Button.new()
	b.text = t
	b.custom_minimum_size = Vector2(250, 64)
	b.focus_mode = Control.FOCUS_NONE
	b.add_theme_font_size_override("font_size", 22)
	return b


## 닉네임 입력칸 + 확인 버튼. action(닉네임) 은 Online 의 결과 사전을 돌려줍니다.
func _nick_form(btn_text: String, action: Callable, initial: String = "") -> void:
	var row := HBoxContainer.new()
	row.alignment = BoxContainer.ALIGNMENT_CENTER
	row.add_theme_constant_override("separation", 10)
	_rank_me.add_child(row)
	var edit := LineEdit.new()
	edit.name = "NickEdit"
	edit.text = initial
	edit.placeholder_text = "닉네임 (%d~%d자)" % [Online.NICK_MIN, Online.NICK_MAX]
	edit.max_length = Online.NICK_MAX
	edit.custom_minimum_size = Vector2(330, 72)
	edit.add_theme_font_size_override("font_size", 28)
	edit.add_theme_color_override("font_color", BROWN)
	edit.add_theme_color_override("font_placeholder_color", Color(BROWN, 0.45))
	edit.add_theme_color_override("caret_color", BROWN)
	var es := UK.chunky(Color.WHITE, Color("c9b3a3"), 20, 4, false)
	es.content_margin_left = 18
	es.content_margin_right = 18
	edit.add_theme_stylebox_override("normal", es)
	var ef := es.duplicate() as StyleBoxFlat
	ef.border_color = Color("a77bdb")
	edit.add_theme_stylebox_override("focus", ef)
	edit.add_theme_stylebox_override("read_only", es)
	row.add_child(edit)
	var ok := Button.new()
	ok.name = "NickOk"
	ok.text = btn_text
	ok.custom_minimum_size = Vector2(230, 72)
	ok.focus_mode = Control.FOCUS_NONE
	ok.add_theme_font_size_override("font_size", 26)
	UK.style_button(ok, Color("c9a2ff"), Color("5b3d8a"), Color.WHITE, 24)
	row.add_child(ok)
	var err := Label.new()
	err.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	err.add_theme_font_size_override("font_size", 22)
	err.add_theme_color_override("font_color", Color("e0475f"))
	_rank_me.add_child(err)
	var submit := func(_t: String = "") -> void:
		var msg := Online.nickname_error(edit.text)
		if msg != "":
			err.text = msg
			return
		ok.disabled = true
		edit.editable = false
		err.text = "서버에 연결하는 중…"
		var r: Dictionary = await action.call(edit.text)
		if not is_instance_valid(_rank_me):
			return
		if r["ok"]:
			_build_rank_me()
			_load_ranking()
		else:
			ok.disabled = false
			edit.editable = true
			err.text = Online.error_text(r)
	ok.pressed.connect(submit)
	edit.text_submitted.connect(submit)


## 이 기능이 생기기 전에 세운 최고 기록도 참여할 때 올릴 수 있게 정리합니다.
func _local_endless_best() -> Dictionary:
	if GameData.best_endless_time <= 0.0:
		return {}
	var lv := 1
	var kills := 0
	var bosses := GameData.best_endless_bosses
	var ch := GameData.selected_char
	for e in GameData.run_history:
		if e.get("mode", "") == "endless" and int(e.get("time", 0)) == int(GameData.best_endless_time):
			lv = int(e.get("level", 1))
			kills = int(e.get("kills", 0))
			bosses = int(e.get("bosses", 0))
			ch = str(e.get("char", ch))
			break
	return Online.make_record(GameData.best_endless_time, bosses, lv, kills, ch)


func _load_ranking() -> void:
	if not is_instance_valid(_rank_list):
		return
	_rank_status.text = "랭킹을 불러오는 중…"
	if Online.is_joined() and not Online.pending.is_empty():
		await Online.flush_pending()
	var r: Dictionary = await Online.fetch_top()
	if not is_instance_valid(_rank_list):
		return
	for c in _rank_list.get_children():
		c.queue_free()
	if not r["ok"]:
		_rank_status.text = Online.error_text(r)
		return
	var rows: Array = r["rows"]
	if rows.is_empty():
		_rank_status.text = "아직 등록된 기록이 없어요. 첫 번째 주인공이 되어 보세요!"
		return
	_rank_status.text = "생존 시간 순 · 상위 %d명" % rows.size()
	var me_shown := false
	var me_ctl: Control = null
	for row in rows:
		var rc := _rank_row(row)
		_rank_list.add_child(rc)
		if row.get("me", false):
			me_shown = true
			me_ctl = rc
	if Online.is_joined() and not Online.submitted.is_empty():
		var mr: Dictionary = await Online.fetch_my_rank()
		if not is_instance_valid(_rank_status) or not mr["ok"]:
			return
		_rank_status.text = "내 순위 %d위 / %d명 · 최고 %s" % [mr["rank"], mr["total"], GameData.format_time(int(Online.submitted["time_ds"]) / 10.0)]
		if not me_shown:
			var mine: Dictionary = Online.submitted.duplicate()
			mine["rank"] = mr["rank"]
			mine["nickname"] = Online.nickname
			mine["me"] = true
			me_ctl = _rank_row(mine)
			_rank_list.add_child(me_ctl)
		if me_ctl != null:
			_scroll_to.call_deferred(me_ctl)
	elif Online.is_joined():
		_rank_status.text += "\n무한 모드 기록을 세우면 여기에 올라가요"


## 내 줄이 목록 아래쪽에 있으면 보이도록 스크롤합니다.
func _scroll_to(c: Control) -> void:
	await get_tree().process_frame
	if is_instance_valid(c) and c.get_parent() and c.get_parent().get_parent() is ScrollContainer:
		(c.get_parent().get_parent() as ScrollContainer).ensure_control_visible(c)


func _rank_row(row: Dictionary) -> Control:
	var panel := PanelContainer.new()
	var me: bool = row.get("me", false)
	var rank := int(row.get("rank", 0))
	var bg := Color("ffe8f0") if me else (Color("fff6d6") if rank <= 3 else Color(1, 1, 1, 0.0))
	var sb := StyleBoxFlat.new()
	sb.bg_color = bg
	sb.set_corner_radius_all(14)
	sb.content_margin_left = 12
	sb.content_margin_right = 12
	sb.content_margin_top = 6
	sb.content_margin_bottom = 6
	panel.add_theme_stylebox_override("panel", sb)
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 10)
	panel.add_child(hb)
	var rl := Label.new()
	rl.text = str(rank)
	rl.custom_minimum_size = Vector2(56, 0)
	rl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	rl.add_theme_font_size_override("font_size", 28 if rank <= 3 else 24)
	rl.add_theme_color_override("font_color", [Color("6b4f3f"), Color("e0a100"), Color("8f9aa8"), Color("c07a45")][rank] if rank <= 3 and rank > 0 else Color("8a6f60"))
	hb.add_child(rl)
	var nl := Label.new()
	var ch := str(row.get("char", ""))
	var ch_name: String = GameData.CHARACTERS[ch]["name"] if GameData.CHARACTERS.has(ch) else ""
	nl.text = str(row.get("nickname", "?")) + (" (나)" if me else "")
	nl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	nl.clip_text = true
	nl.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	nl.add_theme_font_size_override("font_size", 24)
	nl.add_theme_color_override("font_color", Color("c2506f") if me else BROWN)
	nl.tooltip_text = ch_name
	hb.add_child(nl)
	var cl := Label.new()
	cl.text = ch_name
	cl.add_theme_font_size_override("font_size", 18)
	cl.add_theme_color_override("font_color", Color("9a8070"))
	hb.add_child(cl)
	var tl := Label.new()
	tl.text = "%s · 보스 %d" % [GameData.format_time(int(row.get("time_ds", 0)) / 10.0), int(row.get("bosses", 0))]
	tl.custom_minimum_size = Vector2(170, 0)
	tl.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	tl.add_theme_font_size_override("font_size", 22)
	tl.add_theme_color_override("font_color", BROWN)
	hb.add_child(tl)
	return panel


## 오늘의 도전 안내 창: 휴대폰에서도 규칙을 읽고 시작하도록 (툴팁은 터치로 안 보임)
func _open_daily() -> void:
	_popup_kind = "daily"
	var box := _make_popup("오늘의 도전")
	popup.set_meta("daily", true)
	var dm: Dictionary = GameData.DAILY_MODS[GameData.daily_mod()]
	var st := GameData.daily_stage()
	var l := Label.new()
	l.text = "규칙: %s\n%s\n\n스테이지 %d · %s\n보스: %s\n\n%s" % [dm["name"], dm["desc"], st, GameData.STAGE_NAMES[st - 1],
		Enemy.TYPES[GameData.stage_boss(st)]["name"],
		"오늘 보상은 이미 받았어요 (연습은 언제든 가능)" if GameData.daily_cleared() else "보스를 잡으면 성공! 오늘 첫 성공 보상 +%d코인" % GameData.DAILY_REWARD]
	l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	l.custom_minimum_size = Vector2(560, 0)
	l.add_theme_font_size_override("font_size", 26)
	l.add_theme_color_override("font_color", BROWN)
	box.add_child(l)
	var go := Button.new()
	go.text = "도전 시작 (Enter)"
	go.custom_minimum_size = Vector2(360, 88)
	go.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	go.focus_mode = Control.FOCUS_NONE
	go.add_theme_font_size_override("font_size", 30)
	UK.style_button(go, Color("7ad3ff"), Color("2f6f99"), Color.WHITE, 30)
	go.pressed.connect(func(): daily_pressed.emit())
	box.add_child(go)
	_close_btn(box)


func _close_btn(box: VBoxContainer) -> void:
	var close := Button.new()
	close.text = "닫기 (Esc)"
	close.custom_minimum_size = Vector2(300, 80)
	close.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	close.focus_mode = Control.FOCUS_NONE
	close.pressed.connect(_close_popup)
	box.add_child(close)


func _close_popup() -> void:
	if popup != null:
		popup.queue_free()
		popup = null
	_refresh()


var _popup_kind := ""


func _claim_all_in_popup() -> void:
	if _popup_kind == "attend":
		_on_attend()
	elif _popup_kind == "achievements":
		var total := 0
		for a in GameData.ACHIEVEMENTS:
			total += GameData.claim_achievement(a[0])
		_reward(total)
		_open_achievements()
	elif _popup_kind == "missions":
		var total := 0
		for i in GameData.daily_missions.size():
			total += GameData.claim_mission(i)
		total += GameData.claim_mission_bonus()
		for i in GameData.WEEKLY.size():
			total += GameData.claim_weekly(i)
		_reward(total)
		_open_missions()


## 펫 그림 미리보기 칸
class PetView extends Control:
	const Pet := preload("res://scripts/run/pet.gd")
	var pid := "starling"
	var t := 0.0

	func _process(d: float) -> void:
		t += d
		queue_redraw()

	func _draw() -> void:
		Pet.draw_pet(self, pid, size / 2.0 + Vector2(0, sin(t * 3.0) * 3.0), minf(size.x, size.y) * 0.32, t)


func _open_pets() -> void:
	_popup_kind = "pets"
	var box := _make_popup("펫")
	var sub := Label.new()
	sub.text = "한 마리를 데려가면 판마다 함께 싸워요"
	sub.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	sub.add_theme_font_size_override("font_size", 22)
	sub.add_theme_color_override("font_color", Color("8a6f60"))
	box.add_child(sub)
	for pid in Pet.ORDER:
		var d: Dictionary = Pet.PETS[pid]
		var owned: bool = GameData.owned_pets.has(pid)
		var sel: bool = GameData.selected_pet == pid
		var p := PanelContainer.new()
		p.add_theme_stylebox_override("panel", UK.chunky(Color("fff3d6") if not sel else Color("ffe6f0"), BROWN, 22, 6, false))
		var hb := HBoxContainer.new()
		hb.add_theme_constant_override("separation", 12)
		p.add_child(hb)
		var pv := PetView.new()
		pv.pid = pid
		pv.custom_minimum_size = Vector2(90, 90)
		pv.mouse_filter = Control.MOUSE_FILTER_IGNORE
		hb.add_child(pv)
		var vb := VBoxContainer.new()
		vb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		hb.add_child(vb)
		var nl := Label.new()
		nl.text = d["name"]
		nl.add_theme_font_size_override("font_size", 28)
		vb.add_child(nl)
		var dl := Label.new()
		dl.text = d["desc"]
		dl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		dl.add_theme_font_size_override("font_size", 20)
		dl.add_theme_color_override("font_color", Color("8a6f60"))
		vb.add_child(dl)
		var btn := Button.new()
		btn.custom_minimum_size = Vector2(150, 80)
		btn.size_flags_vertical = Control.SIZE_SHRINK_CENTER
		btn.focus_mode = Control.FOCUS_NONE
		btn.add_theme_font_size_override("font_size", 22)
		if sel:
			btn.text = "함께하는 중"
			UK.style_button(btn, Color("ffb3c7"), BROWN, BROWN, 20)
			btn.pressed.connect(func():
				GameData.select_pet("")
				_open_pets())
		elif owned:
			btn.text = "데려가기"
			UK.style_button(btn, Color("9be39f"), Color("3f7a45"), Color.WHITE, 20)
			btn.pressed.connect(func():
				GameData.select_pet(pid)
				_open_pets())
		else:
			btn.text = "%d 코인" % d["cost"]
			UK.style_button(btn, Color("ffd34d"), BROWN, BROWN, 20)
			btn.disabled = GameData.coins < int(d["cost"])
			btn.pressed.connect(func():
				if GameData.buy_pet(pid):
					Sound.play("reward")
				_refresh()
				_open_pets())
		hb.add_child(btn)
		box.add_child(p)
	_close_btn(box)


func _open_achievements() -> void:
	_popup_kind = "achievements"
	var box := _make_popup("업적")
	var sub := Label.new()
	sub.text = "Space: 받을 수 있는 보상 모두 받기"
	sub.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	sub.add_theme_font_size_override("font_size", 20)
	sub.add_theme_color_override("font_color", Color("8a6f60"))
	box.add_child(sub)
	var scroll := ScrollContainer.new()
	scroll.custom_minimum_size = Vector2(620, 760)
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	box.add_child(scroll)
	var list := VBoxContainer.new()
	list.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	list.add_theme_constant_override("separation", 8)
	scroll.add_child(list)
	# 받을 수 있는 것 → 진행 중 → 받은 것 순서
	var rows: Array = GameData.ACHIEVEMENTS.duplicate()
	rows.sort_custom(func(a, b):
		var ka := 0 if (GameData.ach_done(a) and not GameData.ach_claimed.has(a[0])) else (2 if GameData.ach_claimed.has(a[0]) else 1)
		var kb := 0 if (GameData.ach_done(b) and not GameData.ach_claimed.has(b[0])) else (2 if GameData.ach_claimed.has(b[0]) else 1)
		return ka < kb)
	for a in rows:
		var claimed: bool = GameData.ach_claimed.has(a[0])
		var done := GameData.ach_done(a)
		var p := PanelContainer.new()
		p.add_theme_stylebox_override("panel", UK.chunky(Color("ece6dc") if claimed else (Color("fff1c4") if done else Color("fff3d6")), BROWN, 20, 5, false))
		var hb := HBoxContainer.new()
		hb.add_theme_constant_override("separation", 10)
		p.add_child(hb)
		var vb := VBoxContainer.new()
		vb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		hb.add_child(vb)
		var tl := Label.new()
		tl.text = a[1]
		tl.add_theme_font_size_override("font_size", 26)
		vb.add_child(tl)
		var gl := Label.new()
		gl.text = "%s  (%d / %d)" % [GameData.ach_goal_text(a), mini(GameData.ach_progress(a[2]), a[3]), a[3]]
		gl.add_theme_font_size_override("font_size", 19)
		gl.add_theme_color_override("font_color", Color("8a6f60"))
		vb.add_child(gl)
		var bar := ProgressBar.new()
		bar.show_percentage = false
		bar.custom_minimum_size = Vector2(0, 16)
		bar.max_value = a[3]
		bar.value = mini(GameData.ach_progress(a[2]), a[3])
		var bg := StyleBoxFlat.new()
		bg.bg_color = Color("ece3d6")
		bg.set_corner_radius_all(8)
		var fg := StyleBoxFlat.new()
		fg.bg_color = Color("ffb84d") if not done else Color("8be08f")
		fg.set_corner_radius_all(8)
		bar.add_theme_stylebox_override("background", bg)
		bar.add_theme_stylebox_override("fill", fg)
		vb.add_child(bar)
		var btn := Button.new()
		btn.custom_minimum_size = Vector2(140, 70)
		btn.size_flags_vertical = Control.SIZE_SHRINK_CENTER
		btn.focus_mode = Control.FOCUS_NONE
		btn.add_theme_font_size_override("font_size", 22)
		UK.style_button(btn, Color("9be39f"), Color("3f7a45"), Color.WHITE, 18)
		if claimed:
			btn.text = "완료"
			btn.disabled = true
		elif done:
			btn.text = "+%d" % a[4]
			btn.material = UK.shine(0.0, 0.5, 0.5)
		else:
			btn.text = "%d코인" % a[4]
			btn.disabled = true
		var aid: String = a[0]
		btn.pressed.connect(func():
			_reward(GameData.claim_achievement(aid))
			_open_achievements())
		hb.add_child(btn)
		list.add_child(p)
	_close_btn(box)


func _open_collection() -> void:
	_popup_kind = "collection"
	var box := _make_popup("도감")
	var scroll := ScrollContainer.new()
	scroll.custom_minimum_size = Vector2(620, 820)
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	box.add_child(scroll)
	var inner := VBoxContainer.new()
	inner.add_theme_constant_override("separation", 10)
	scroll.add_child(inner)
	var ml := Label.new()
	ml.text = "몬스터 %d / %d" % [GameData.kills_by_kind.size(), Enemy.TYPES.size()]
	ml.add_theme_font_size_override("font_size", 28)
	inner.add_child(ml)
	var grid := GridContainer.new()
	grid.columns = 4
	grid.add_theme_constant_override("h_separation", 8)
	grid.add_theme_constant_override("v_separation", 8)
	inner.add_child(grid)
	for k in Enemy.TYPES:
		var mc := MW.MobCard.new()
		mc.kind = k
		mc.seen = GameData.kills_by_kind.has(k)
		mc.custom_minimum_size = Vector2(140, 150)
		mc.size = Vector2(140, 150)
		grid.add_child(mc)
	var el := Label.new()
	el.text = "조합 진화 %d / %d" % [GameData.evolved_seen.size(), U.WEAPON_ORDER.size()]
	el.add_theme_font_size_override("font_size", 28)
	inner.add_child(el)
	var grid2 := GridContainer.new()
	grid2.columns = 4
	grid2.add_theme_constant_override("h_separation", 8)
	grid2.add_theme_constant_override("v_separation", 8)
	inner.add_child(grid2)
	for id in U.WEAPON_ORDER:
		var ec := MW.EvoCard.new()
		ec.id = id
		ec.seen = GameData.evolved_seen.has(id)
		ec.custom_minimum_size = Vector2(140, 116)
		grid2.add_child(ec)
	_close_btn(box)


func _open_settings() -> void:
	_popup_kind = "settings"
	var box := _make_popup("설정")
	Settings.build(box)
	var ver := Label.new()
	ver.text = "말랑 대모험 v%s" % ProjectSettings.get_setting("application/config/version", "?")
	ver.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	ver.add_theme_font_size_override("font_size", 18)
	ver.add_theme_color_override("font_color", Color("a8968a"))
	box.add_child(ver)
	_close_btn(box)


func _open_attend() -> void:
	_popup_kind = "attend"
	var box := _make_popup("7일 출석 보상")
	var sub := Label.new()
	sub.text = "매일 접속해서 선물을 받아요! 7일째는 왕 보상"
	sub.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	sub.add_theme_font_size_override("font_size", 22)
	sub.add_theme_color_override("font_color", Color("8a6f60"))
	box.add_child(sub)
	var grid := GridContainer.new()
	grid.columns = 4
	grid.add_theme_constant_override("h_separation", 10)
	grid.add_theme_constant_override("v_separation", 10)
	box.add_child(grid)
	var slot := GameData.attend_slot()
	var can := GameData.can_attend()
	var done_in_cycle := slot
	if not can and slot == 0 and GameData.attend_count > 0:
		done_in_cycle = 7  # 오늘 7일째를 받아서 한 바퀴를 다 채운 상태
	for i in GameData.ATTEND_REWARDS.size():
		var claimed := i < done_in_cycle
		var today := can and i == slot
		var p := PanelContainer.new()
		var col := Color("fff3d6")
		if today:
			col = Color("ffd1dc")
		elif claimed:
			col = Color("e8e2da")
		if i == 6:
			col = col.lerp(Color("ffe68a"), 0.5)
		p.add_theme_stylebox_override("panel", UK.chunky(col, Color("ff6b81") if today else BROWN, 20, 6, false))
		p.custom_minimum_size = Vector2(138, 150)
		var vb := VBoxContainer.new()
		vb.alignment = BoxContainer.ALIGNMENT_CENTER
		p.add_child(vb)
		var dl := Label.new()
		dl.text = "%d일" % (i + 1)
		dl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		dl.add_theme_font_size_override("font_size", 24)
		vb.add_child(dl)
		var ic := UK.Icon.new("gift" if i == 6 else "coin", 50.0, today)
		ic.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
		vb.add_child(ic)
		var rl := Label.new()
		rl.text = "받음" if claimed else str(GameData.ATTEND_REWARDS[i])
		rl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		rl.add_theme_font_size_override("font_size", 24)
		rl.add_theme_color_override("font_color", Color("9a8a7a") if claimed else Color("c98a12"))
		vb.add_child(rl)
		grid.add_child(p)
	var claim := Button.new()
	claim.text = "오늘 보상 받기 (Space)" if can else "내일 또 만나요!"
	claim.disabled = not can
	claim.custom_minimum_size = Vector2(420, 90)
	claim.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	claim.focus_mode = Control.FOCUS_NONE
	UK.style_button(claim, Color("ff8fab"), BROWN, Color.WHITE, 28)
	claim.add_theme_color_override("font_outline_color", Color("c2506f"))
	claim.add_theme_constant_override("outline_size", 8)
	if can:
		claim.material = UK.shine(0.0, 0.5, 0.5)
	claim.pressed.connect(_on_attend)
	box.add_child(claim)
	_close_btn(box)


func _on_attend() -> void:
	var r := GameData.claim_attend()
	if r > 0:
		_reward(r)
		_open_attend()


func _open_missions() -> void:
	_popup_kind = "missions"
	GameData.ensure_daily()
	var box := _make_popup("오늘의 미션")
	var sub := Label.new()
	sub.text = "매일 자정에 새 미션 3개 · 개당 %d코인, 모두 받으면 +%d" % [GameData.MISSION_REWARD, GameData.MISSION_ALL_BONUS]
	sub.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	sub.add_theme_font_size_override("font_size", 22)
	sub.add_theme_color_override("font_color", Color("8a6f60"))
	box.add_child(sub)
	for i in GameData.daily_missions.size():
		var m: Dictionary = GameData.daily_missions[i]
		var p := PanelContainer.new()
		p.add_theme_stylebox_override("panel", UK.chunky(Color("fff3d6") if not m["claimed"] else Color("ece6dc"), BROWN, 22, 6, false))
		var hb := HBoxContainer.new()
		hb.add_theme_constant_override("separation", 12)
		p.add_child(hb)
		var vb := VBoxContainer.new()
		vb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		hb.add_child(vb)
		var tl := Label.new()
		tl.text = GameData.mission_text(m)
		tl.add_theme_font_size_override("font_size", 28)
		vb.add_child(tl)
		var bar := ProgressBar.new()
		bar.show_percentage = false
		bar.custom_minimum_size = Vector2(0, 22)
		bar.max_value = m["goal"]
		bar.value = m["progress"]
		var bg := StyleBoxFlat.new()
		bg.bg_color = Color("ece3d6")
		bg.set_corner_radius_all(11)
		var fg := StyleBoxFlat.new()
		fg.bg_color = Color("6ec6ff") if not GameData.mission_done(m) else Color("8be08f")
		fg.set_corner_radius_all(11)
		fg.border_color = fg.bg_color.lightened(0.45)
		fg.border_width_top = 5
		bar.add_theme_stylebox_override("background", bg)
		bar.add_theme_stylebox_override("fill", fg)
		vb.add_child(bar)
		var pl := Label.new()
		pl.text = "%d / %d" % [m["progress"], m["goal"]]
		pl.add_theme_font_size_override("font_size", 20)
		pl.add_theme_color_override("font_color", Color("8a6f60"))
		vb.add_child(pl)
		var btn := Button.new()
		btn.custom_minimum_size = Vector2(150, 80)
		btn.size_flags_vertical = Control.SIZE_SHRINK_CENTER
		btn.focus_mode = Control.FOCUS_NONE
		btn.add_theme_font_size_override("font_size", 24)
		UK.style_button(btn, Color("9be39f"), Color("3f7a45"), Color.WHITE, 20)
		if m["claimed"]:
			btn.text = "완료"
			btn.disabled = true
		elif GameData.mission_done(m):
			btn.text = "+%d" % GameData.MISSION_REWARD
			btn.material = UK.shine(i * 0.2, 0.5, 0.5)
		else:
			btn.text = "진행 중"
			btn.disabled = true
		btn.pressed.connect(func():
			_reward(GameData.claim_mission(i))
			_open_missions())
		hb.add_child(btn)
		box.add_child(p)
	var bonus := Button.new()
	bonus.custom_minimum_size = Vector2(460, 86)
	bonus.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	bonus.focus_mode = Control.FOCUS_NONE
	UK.style_button(bonus, Color("ffd34d"), BROWN, BROWN, 26)
	if GameData.daily_bonus_claimed:
		bonus.text = "오늘 미션 완료!"
		bonus.disabled = true
	else:
		bonus.text = "모두 완료 보너스 +%d" % GameData.MISSION_ALL_BONUS
		bonus.disabled = not GameData.all_missions_claimed()
	bonus.pressed.connect(func():
		_reward(GameData.claim_mission_bonus())
		_open_missions())
	box.add_child(bonus)
	# 주간 미션: 한 줄짜리 작은 칸
	GameData.ensure_weekly()
	var wt := UK.outlined_label("주간 미션 (월요일마다 초기화)", 26, Color("3f8ac9"), Color.WHITE, 6)
	wt.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	box.add_child(wt)
	for i in GameData.WEEKLY.size():
		var wm: Array = GameData.WEEKLY[i]
		var prog: int = int(GameData.weekly_progress.get(wm[0], 0))
		var claimed: bool = GameData.weekly_claimed.has(wm[0])
		var wp := PanelContainer.new()
		wp.add_theme_stylebox_override("panel", UK.chunky(Color("eaf6ff") if not claimed else Color("ece6dc"), BROWN, 18, 4, false))
		var whb := HBoxContainer.new()
		whb.add_theme_constant_override("separation", 10)
		wp.add_child(whb)
		var wl := Label.new()
		wl.text = "%s  %d/%d" % [String(wm[1]) % int(wm[2]), prog, int(wm[2])]
		wl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		wl.add_theme_font_size_override("font_size", 22)
		whb.add_child(wl)
		var wb := Button.new()
		wb.custom_minimum_size = Vector2(120, 56)
		wb.focus_mode = Control.FOCUS_NONE
		wb.add_theme_font_size_override("font_size", 22)
		UK.style_button(wb, Color("9be39f"), Color("3f7a45"), Color.WHITE, 16)
		if claimed:
			wb.text = "완료"
			wb.disabled = true
		else:
			wb.text = "+%d" % int(wm[3])
			wb.disabled = not GameData.weekly_done(i)
		wb.pressed.connect(func():
			_reward(GameData.claim_weekly(i))
			_open_missions())
		whb.add_child(wb)
		box.add_child(wp)
	_close_btn(box)
