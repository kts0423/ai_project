class_name Hud
extends CanvasLayer
## 모든 UI. 세로 720 기준. 상단 재화 바 / 전투 화면 위 HUD (미니맵·보스 HP·터치 조이스틱) / 하단 메뉴 + 탭.

const TOP_H := 96.0
const VIEW_BOTTOM := 596.0
const TAB_H := 96.0

var main: Node
var g: GameSession
var root: Control
var top_labels := {}
var view_hud: Control
var pad: TouchPad
var minimap: MiniMap
var map_chip: Label
var boss_name: Label
var boss_bar: ProgressBar
var lead_name: Label
var lead_bar: ProgressBar
var lead_shield: ProgressBar
var party_chips: Array = []
var auto_btn: Button
var blink_btn: Button
var exp_bar: ProgressBar
var _last_acc := -1
var _here_card: Control = null
var _exp_flash := 0.0
var rate_box: PanelContainer
var rate_gold: Label
var rate_exp: Label
var rate_note: Label
var content: VBoxContainer
var scroll: ScrollContainer
var tab_buttons: Array = []
var tab := 0
var toast_label: Label
var toast_t := 0.0
var popup_layer: Control
var dyn := {}
var _power_t := 0.0          # 탭별 매 프레임 갱신 라벨
var tabs := ["전투", "영웅", "소환", "장비", "임무", "더보기"]
var tab_icons := ["sword", "helmet", "star", "armor", "scroll", "chest"]
var tab_dots: Array = []
var sub_quest := 0          # 임무 탭: 0 미션, 1 출석, 2 패스, 3 업적
var sub_more := 0           # 더보기: 0 레이드, 1 이벤트, 2 도감, 3 설정
var sub_battle := 0         # 전투: 0 사냥터, 1 출전 영웅, 2 전투 기록
var sub_hero := 0           # 영웅: 0 목록, 1 스킬 각인
var guide_box: PanelContainer
var guide_label: Label
var guide_btn: Button
var _dot_t := 0.0
var _scene_sig := ""


func setup(m: Node, session: GameSession) -> void:
	main = m
	g = session


func _ready() -> void:
	layer = 10
	root = Control.new()
	root.set_anchors_preset(Control.PRESET_FULL_RECT)
	root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	root.theme = build_theme()
	add_child(root)
	_build_top()
	_build_view_hud()
	_build_menu()
	_build_tabs()
	toast_label = _label("", 24, Color.WHITE)
	toast_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	toast_label.theme_type_variation = &"Toast"
	toast_label.visible = false
	root.add_child(toast_label)
	popup_layer = Control.new()
	popup_layer.set_anchors_preset(Control.PRESET_FULL_RECT)
	popup_layer.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(popup_layer)
	select_tab(0)


## 1회차에서 교체되는 테마. 기본은 Godot 기본 테마 + 한글 폰트.
func build_theme() -> Theme:
	return UiKit.theme()


# ── 공용 위젯 ──
func _label(text: String, size := 22, color := Color.WHITE, bold := false) -> Label:
	var l := Label.new()
	l.text = text
	l.add_theme_font_size_override("font_size", size)
	l.add_theme_color_override("font_color", color)
	if bold:
		l.add_theme_font_override("font", Art.font(true))
	l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	return l


func _button(text: String, cb: Callable, variation := &"", min_h := 64.0) -> Button:
	var b := Button.new()
	b.text = text
	b.focus_mode = Control.FOCUS_NONE   # 방향키가 버튼 포커스 이동에 쓰이지 않게 (방향키 = 영웅 이동)
	b.custom_minimum_size = Vector2(0, min_h)
	b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	if variation != &"":
		b.theme_type_variation = variation
	b.pressed.connect(func():
		cb.call()
		main.save_soon())
	return b


func _hbox(children: Array, sep := 10) -> HBoxContainer:
	var h := HBoxContainer.new()
	h.add_theme_constant_override("separation", sep)
	for c in children:
		# 가로 배치에서 줄바꿈 라벨은 폭이 0이 되어 글자 단위로 쪼개지므로, 늘어나지 않는 라벨은 줄바꿈을 끈다
		if c is Label and c.autowrap_mode != TextServer.AUTOWRAP_OFF and not (c.size_flags_horizontal & Control.SIZE_EXPAND):
			c.autowrap_mode = TextServer.AUTOWRAP_OFF
		h.add_child(c)
	return h


func _card(children: Array, variation := &"Card", border := Color(0, 0, 0, 0)) -> PanelContainer:
	var p := PanelContainer.new()
	p.theme_type_variation = variation
	var rar := GC.RARITY_COLORS.find(border)
	if rar >= 0:
		p.add_theme_stylebox_override("panel", UiKit.rarity_card(rar))
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 6)
	for c in children:
		v.add_child(c)
	p.add_child(v)
	return p


func _bar(color: Color, h := 18.0) -> ProgressBar:
	var b := ProgressBar.new()
	b.show_percentage = false
	b.custom_minimum_size = Vector2(0, h)
	b.max_value = 1.0
	b.add_theme_stylebox_override("fill", UiKit.bar_fill(color.to_html(), color.lightened(0.35), color.darkened(0.25)))
	return b


func _header(text: String, icon_name := "") -> Control:
	var p := PanelContainer.new()
	p.theme_type_variation = &"Banner"
	var items := []
	if icon_name != "":
		var ic := TextureRect.new()
		ic.texture = UiKit.icon(icon_name, 2)
		ic.stretch_mode = TextureRect.STRETCH_KEEP_CENTERED
		items.append(ic)
	var l := _label(text, 22, UiKit.GOLD, true)
	l.autowrap_mode = TextServer.AUTOWRAP_OFF
	l.add_theme_color_override("font_outline_color", UiKit.INK)
	l.add_theme_constant_override("outline_size", 4)
	items.append(l)
	p.add_child(_hbox(items, 8))
	return p


func toast(msg: String) -> void:
	if msg == "":
		return
	toast_label.text = msg
	toast_label.visible = true
	toast_t = 2.0


# ── 상단 바 ──
func _pill(icon_name: String, key: String, min_w := 150.0) -> PanelContainer:
	var p := PanelContainer.new()
	p.theme_type_variation = &"Pill"
	p.custom_minimum_size = Vector2(min_w, 40)
	var ic := TextureRect.new()
	ic.texture = UiKit.icon(icon_name, 2)
	ic.stretch_mode = TextureRect.STRETCH_KEEP_CENTERED
	var l := _label("", 22, Color.WHITE, true)
	l.autowrap_mode = TextServer.AUTOWRAP_OFF
	l.add_theme_color_override("font_outline_color", UiKit.INK)
	l.add_theme_constant_override("outline_size", 4)
	top_labels[key] = l
	p.add_child(_hbox([ic, l], 6))
	return p


func _build_top() -> void:
	var p := PanelContainer.new()
	p.theme_type_variation = &"TopBar"
	p.set_anchors_preset(Control.PRESET_TOP_WIDE)
	p.offset_bottom = TOP_H
	root.add_child(p)
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 4)
	p.add_child(v)
	var row1 := _hbox([_pill("gold", "gold", 190), _pill("gem", "gems", 140), _pill("stone", "stones", 130), _pill("star", "skill", 118)], 8)
	row1.alignment = BoxContainer.ALIGNMENT_CENTER
	v.add_child(row1)
	var stage_ic := TextureRect.new()
	stage_ic.texture = UiKit.icon("flame", 2)
	top_labels.info = _label("", 19, UiKit.SUBTEXT, true)
	top_labels.info.autowrap_mode = TextServer.AUTOWRAP_OFF
	var pow_ic := TextureRect.new()
	pow_ic.texture = UiKit.icon("power", 2)
	top_labels.power = _label("", 19, UiKit.GOLD, true)
	top_labels.power.autowrap_mode = TextServer.AUTOWRAP_OFF
	var spacer := Control.new()
	spacer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	v.add_child(_hbox([stage_ic, top_labels.info, spacer, pow_ic, top_labels.power], 6))
	# 원정대 경험치 막대 (상단 바 아래 가장자리)
	exp_bar = _bar(Color(0.45, 0.85, 1.0), 6)
	exp_bar.set_anchors_preset(Control.PRESET_TOP_WIDE)
	exp_bar.offset_top = TOP_H - 6
	exp_bar.offset_bottom = TOP_H
	exp_bar.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(exp_bar)


# ── 전투 화면 위 HUD: 맵 이름·보스 HP·미니맵·대표 HP / 보스 파티 칸·자동 사냥 버튼·터치 조이스틱 ──
func _build_view_hud() -> void:
	view_hud = Control.new()
	view_hud.mouse_filter = Control.MOUSE_FILTER_IGNORE
	view_hud.position = Vector2(0, TOP_H)
	view_hud.size = Vector2(720, VIEW_BOTTOM - TOP_H)
	root.add_child(view_hud)
	var vh := view_hud.size.y
	pad = TouchPad.new()
	pad.bv = main.battle_view
	pad.size = view_hud.size
	view_hud.add_child(pad)
	map_chip = _outlined("", 24, Color.WHITE)
	map_chip.horizontal_alignment = HORIZONTAL_ALIGNMENT_LEFT
	map_chip.position = Vector2(14, 6)
	map_chip.size = Vector2(540, 36)
	view_hud.add_child(map_chip)
	# 분당 획득량 (일반맵): 최근 1분 동안 얻은 골드·경험치
	rate_box = PanelContainer.new()
	rate_box.theme_type_variation = &"Chip"
	rate_box.position = Vector2(12, 44)
	rate_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var gic := TextureRect.new()
	gic.texture = UiKit.icon("gold", 2)
	gic.stretch_mode = TextureRect.STRETCH_KEEP_CENTERED
	rate_gold = _label("", 19, UiKit.GOLD, true)
	rate_gold.autowrap_mode = TextServer.AUTOWRAP_OFF
	rate_exp = _label("", 19, Color(0.6, 0.9, 1.0), true)
	rate_exp.autowrap_mode = TextServer.AUTOWRAP_OFF
	rate_note = _label("", 15, UiKit.SUBTEXT)
	rate_note.autowrap_mode = TextServer.AUTOWRAP_OFF
	rate_box.add_child(_hbox([gic, rate_gold, rate_exp, rate_note], 8))
	view_hud.add_child(rate_box)
	boss_name = _outlined("", 22, Color(1, 0.62, 0.55))
	boss_name.position = Vector2(150, 40)
	boss_name.size = Vector2(400, 30)
	view_hud.add_child(boss_name)
	boss_bar = _bar(Color(0.9, 0.22, 0.25), 20)
	boss_bar.position = Vector2(160, 72)
	boss_bar.size = Vector2(380, 20)
	view_hud.add_child(boss_bar)
	minimap = MiniMap.new()
	minimap.g = g
	minimap.position = Vector2(720 - 150 - 10, 8)
	minimap.size = Vector2(150, 104)
	minimap.mouse_filter = Control.MOUSE_FILTER_IGNORE
	view_hud.add_child(minimap)
	lead_name = _outlined("", 18, Color.WHITE)
	lead_name.horizontal_alignment = HORIZONTAL_ALIGNMENT_LEFT
	lead_name.position = Vector2(16, vh - 76)
	lead_name.size = Vector2(400, 26)
	view_hud.add_child(lead_name)
	lead_bar = _bar(Color(0.3, 0.85, 0.4), 18)
	lead_bar.position = Vector2(16, vh - 46)
	lead_bar.size = Vector2(320, 18)
	view_hud.add_child(lead_bar)
	lead_shield = _bar(Color(0.5, 0.8, 1, 0.9), 6)
	lead_shield.position = Vector2(16, vh - 24)
	lead_shield.size = Vector2(320, 6)
	view_hud.add_child(lead_shield)
	for i in GC.MAX_PARTY:
		var chip := PanelContainer.new()
		chip.theme_type_variation = &"Chip"
		chip.position = Vector2(12 + i * 178, vh - 62)
		chip.custom_minimum_size = Vector2(170, 52)
		chip.size = Vector2(170, 52)
		chip.mouse_filter = Control.MOUSE_FILTER_IGNORE
		var tr := TextureRect.new()
		tr.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
		tr.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
		tr.custom_minimum_size = Vector2(44, 44)
		var nm := _label("", 16, Color.WHITE, true)
		nm.autowrap_mode = TextServer.AUTOWRAP_OFF
		var hb := _bar(Color(0.3, 0.85, 0.4), 12)
		hb.custom_minimum_size = Vector2(104, 12)
		var col := VBoxContainer.new()
		col.add_theme_constant_override("separation", 2)
		col.add_child(nm)
		col.add_child(hb)
		chip.add_child(_hbox([tr, col], 6))
		view_hud.add_child(chip)
		party_chips.append({"panel": chip, "tex": tr, "name": nm, "bar": hb, "cls": -1})
	auto_btn = Button.new()
	auto_btn.focus_mode = Control.FOCUS_NONE
	auto_btn.position = Vector2(720 - 124, vh - 64)
	auto_btn.size = Vector2(112, 52)
	auto_btn.add_theme_font_size_override("font_size", 19)
	auto_btn.pressed.connect(func():
		g.s.auto_hunt = not g.s.auto_hunt
		toast("자동 사냥 ON: 대표 영웅이 알아서 사냥합니다." if g.s.auto_hunt else "자동 사냥 OFF: 직접 이동할 때만 움직입니다. (멈추면 근처 적은 자동 공격)")
		if tab == 0:
			refresh()
		main.save_soon())
	view_hud.add_child(auto_btn)
	# 블링크 (모든 영웅 공통): 누르면 이동 방향(없으면 바라보는 방향)으로 짧게 순간이동. 키보드 Space/Shift
	blink_btn = Button.new()
	blink_btn.focus_mode = Control.FOCUS_NONE
	blink_btn.position = Vector2(720 - 124 - 102, vh - 64)
	blink_btn.size = Vector2(94, 52)
	blink_btn.theme_type_variation = &"PrimaryButton"
	blink_btn.add_theme_font_size_override("font_size", 17)
	blink_btn.pressed.connect(func(): main.battle_view.request_blink())
	view_hud.add_child(blink_btn)


## 조이스틱을 누른 채 다른 손가락으로 블링크 버튼을 눌러도 동작하게 (마우스로 바뀌는 건 첫 손가락뿐이라 터치를 직접 본다)
func _input(e: InputEvent) -> void:
	if e is InputEventScreenTouch and (e as InputEventScreenTouch).pressed and (e as InputEventScreenTouch).index > 0:
		if blink_btn != null and blink_btn.is_visible_in_tree() and blink_btn.get_global_rect().has_point((e as InputEventScreenTouch).position):
			main.battle_view.request_blink()
			get_viewport().set_input_as_handled()


func _outlined(text: String, size: int, color: Color) -> Label:
	var l := Label.new()
	l.text = text
	l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	var ls := LabelSettings.new()
	ls.font = Art.font(true)
	ls.font_size = size
	ls.font_color = color
	ls.outline_size = 8
	ls.outline_color = Color(0.04, 0.02, 0.08)
	l.label_settings = ls
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	return l


# ── 하단 메뉴 ──
func _build_menu() -> void:
	var p := PanelContainer.new()
	p.theme_type_variation = &"MenuPanel"
	p.set_anchors_preset(Control.PRESET_FULL_RECT)
	p.offset_top = VIEW_BOTTOM
	p.offset_bottom = -TAB_H
	root.add_child(p)
	scroll = ScrollContainer.new()
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	p.add_child(scroll)
	scroll.add_theme_constant_override("scrollbar_margin_right", 0)
	content = VBoxContainer.new()
	content.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	content.add_theme_constant_override("separation", 10)
	scroll.add_child(content)


func _build_tabs() -> void:
	var h := HBoxContainer.new()
	h.set_anchors_preset(Control.PRESET_BOTTOM_WIDE)
	h.offset_top = -TAB_H
	h.add_theme_constant_override("separation", 0)
	root.add_child(h)
	for i in tabs.size():
		var b := Button.new()
		b.text = tabs[i]
		b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		b.custom_minimum_size = Vector2(0, TAB_H)
		b.theme_type_variation = &"TabButton"
		b.toggle_mode = true
		b.focus_mode = Control.FOCUS_NONE
		b.icon = UiKit.icon(tab_icons[i], 3)
		b.icon_alignment = HORIZONTAL_ALIGNMENT_CENTER
		b.vertical_icon_alignment = VERTICAL_ALIGNMENT_TOP
		var idx := i
		b.pressed.connect(func(): select_tab(idx))
		h.add_child(b)
		tab_buttons.append(b)
		var dot := Panel.new()
		dot.add_theme_stylebox_override("panel", UiKit.box("reddot", Color("ff6a5a"), Color("d0202e"), Color.WHITE, 9, 2, 0.3, Vector4.ZERO))
		dot.size = Vector2(20, 20)
		dot.position = Vector2(720.0 / tabs.size() - 34, 8)
		dot.visible = false
		dot.mouse_filter = Control.MOUSE_FILTER_IGNORE
		b.add_child(dot)
		tab_dots.append(dot)


func select_tab(i: int) -> void:
	tab = i
	for k in tab_buttons.size():
		tab_buttons[k].button_pressed = k == i
	refresh()
	scroll.scroll_vertical = 0


## 현재 탭 내용을 다시 만든다 (행동 후 호출).
func refresh() -> void:
	for c in content.get_children():
		c.queue_free()
	dyn.clear()
	match tab:
		0: _tab_battle()
		1: _tab_heroes()
		2: _tab_summon()
		3: _tab_equips()
		4: _tab_quests()
		5: _tab_more()


func hero_name(h: Dictionary) -> String:
	return "[%s] %s Lv.%d/%d" % [GC.RARITY_NAMES[h.rar], GC.cls(h.cls).name, h.lv, HeroSystem.max_level(h)]


# ── 탭: 전투 (사냥터 선택 / 출전 영웅 / 전투 기록) ──
func _tab_battle() -> void:
	var s := g.s
	var b := g.battle
	var md := GC.map_def(b.map_id)
	var raid := g.raid.running
	var boss_map: bool = md.kind == "boss"
	var lines := []
	if boss_map:
		lines.append("보스 %s · Lv.%d · 제한 %d초 · 바닥의 빨간 장판을 피하세요" % [md.boss_name, md.lv, int(GC.BOSS_TIME)])
		lines.append("드랍: 스킬 각인석 %.1f%% · 골드 (일반 몹 ×%d) · 보석 +%d · 장비 없음" % [md.stone, int(GC.BOSS_GOLD_MULT), GC.BOSS_GEMS])
	else:
		lines.append("몹 Lv.%d · 처치당 골드 %s · 장비 드랍 %.1f%%" % [md.lv, Fmt.num(GC.gold_per_kill(md.lv)), GC.EQUIP_DROP_CHANCE * 100.0])
		lines.append("장비 등급 확률: " + _drop_text(md.drop))
	var my := HeroSystem.stats_power(HeroSystem.party_stats(s) if boss_map else HeroSystem.leader_stats(s))
	var rows: Array = [
		_label(("레이드 진행 중 · " if raid else "") + ("보스맵  " if boss_map else "일반맵  ") + GC.BIOMES[md.region].name + " · " + md.name, 23, Color(1, 0.62, 0.55) if boss_map else UiKit.GOLD, true),
		_label("\n".join(lines), 18, UiKit.SUBTEXT),
		_power_line(my, HeroSystem.rec_power(b.map_id), 19),
	]
	if not boss_map and not raid:
		dyn.rate_line = _label("", 19, Color(0.6, 0.9, 1.0), true)
		rows.append(dyn.rate_line)
	content.add_child(_card(rows, &"DialogPanel"))
	var go: Button
	if boss_map:
		go = _button("일반맵으로", func(): toast(_enter(s.last_field)), &"SmallButton", 64)
	else:
		var bm := GC.boss_map_of(md.region)
		go = _button("보스 도전: " + GC.map_def(bm).boss_name, func(): toast(_enter(bm)), &"DangerButton", 64)
	go.disabled = raid
	var auto := _button("자동 사냥 " + ("ON" if s.auto_hunt else "OFF"), func():
		s.auto_hunt = not s.auto_hunt
		refresh(), &"PrimaryButton" if s.auto_hunt else &"SmallButton", 64)
	content.add_child(_hbox([go, auto]))
	# 골드로 일반맵 몹 수 +1 (모든 일반맵 공통): 몹이 많을수록 한 번에 쓸어 담는 수와 분당 처치가 늘어난다
	var mob_btn := _button("", func():
		var err := g.battle.buy_mob_up()
		toast(err if err != "" else "일반맵 몹 %d마리 → 분당 처치·골드가 늘어납니다" % GC.field_mobs(s.mob_up))
		main.save_soon(), &"PrimaryButton", 60)
	dyn.mob_btn = mob_btn
	dyn.mob_info = _label("", 17, UiKit.SUBTEXT)
	content.add_child(_card([_hbox([dyn.mob_info, mob_btn], 10)]))
	_update_mob_btn()
	content.add_child(_label("이동: 전투 화면을 끌기(터치) 또는 WASD·방향키 · 블링크: 버튼 또는 Space · 멈춰 있으면 사거리 안의 적을 자동 공격·스킬 사용", 17, UiKit.SUBTEXT))
	content.add_child(_segment(["사냥터", "출전 영웅", "전투 기록"], sub_battle, func(i):
		sub_battle = i
		refresh()))
	match sub_battle:
		0: _battle_maps()
		1: _battle_deploy()
		2: _battle_log()


func _update_mob_btn() -> void:
	if not dyn.has("mob_btn") or not is_instance_valid(dyn.mob_btn):
		return
	var s := g.s
	var n := GC.field_mobs(s.mob_up)
	var maxed := s.mob_up >= GC.MOB_UP_MAX
	var cost := GC.mob_up_cost(s.mob_up)
	(dyn.mob_info as Label).text = "일반맵 몹 수  %d마리 (최대 %d)\n모든 일반맵에 적용 · 많을수록 분당 처치↑" % [n, GC.field_mobs(GC.MOB_UP_MAX)]
	(dyn.mob_info as Label).size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var btn: Button = dyn.mob_btn
	btn.text = "최대" if maxed else "+1마리\n%s G" % Fmt.num(cost)
	btn.custom_minimum_size = Vector2(150, 60)
	btn.disabled = maxed or s.gold < cost


func _enter(id: int) -> String:
	var err := g.battle.enter_map(id)
	if err == "":
		main.save_soon()
		refresh()
	return err


func _drop_text(drop: Array) -> String:
	var parts := []
	for i in drop.size():
		if drop[i] > 0.0:
			parts.append("%s %s%%" % [GC.RARITY_NAMES[i], str(snappedf(drop[i], 0.1)).trim_suffix(".0")])
	return " · ".join(parts)


func _power_line(my: float, rec: float, size := 18) -> Label:
	var c := Color("7dffa0") if my >= rec else (Color("ffd36b") if my >= rec * 0.7 else Color("ff7a6a"))
	var tip := "여유" if my >= rec else ("도전 가능" if my >= rec * 0.7 else "강화 필요")
	return _label("전투력 %s / 권장 %s  (%s)" % [Fmt.num(my), Fmt.num(rec), tip], size, c, true)


## 사냥터 목록: 지역별 일반맵 2곳 + 보스맵 1곳. 다음 지역은 이전 지역 보스를 처음 쓰러뜨리면 열린다.
func _battle_maps() -> void:
	var s := g.s
	for r in GC.BIOMES.size():
		var open := r <= s.bosses_cleared
		content.add_child(_header("%d. %s%s" % [r + 1, GC.BIOMES[r].name, "" if open else "  (잠김)"], "flame" if open else "clock"))
		if not open:
			content.add_child(_label("%s 처치 시 열립니다." % GC.map_def(GC.boss_map_of(r - 1)).boss_name, 18, UiKit.SUBTEXT))
			continue
		for i in GC.MAPS.size():
			if GC.map_def(i).region == r:
				content.add_child(_map_card(i))


func _map_card(id: int) -> Control:
	var s := g.s
	var md := GC.map_def(id)
	var here: bool = g.battle.map_id == id and not g.raid.running
	var boss: bool = md.kind == "boss"
	var my := HeroSystem.stats_power(HeroSystem.party_stats(s) if boss else HeroSystem.leader_stats(s))
	var title := _label(("[보스] " if boss else "") + md.name + ("   ◀ 현재 위치" if here else ""), 21, Color(1, 0.62, 0.55) if boss else UiKit.TEXT, true)
	var sub: String
	if boss:
		sub = "%s · Lv.%d · 스킬 각인석 %.1f%% · 파티 최대 %d명" % [md.boss_name, md.lv, md.stone, GC.MAX_PARTY]
	else:
		sub = "몹 Lv.%d · 처치당 골드 %s · 경험치 %s\n장비: %s" % [md.lv, Fmt.num(GC.gold_per_kill(md.lv)), Fmt.num(GC.exp_per_kill(md.lv)), _drop_text(md.drop)]
		var best := float(s.best_gpm[id])
		if best > 0.0:
			sub += "\n내 최고 분당 골드 %s · 경험치 %s" % [Fmt.num(best), Fmt.num(float(s.best_xpm[id]))]
	if id == recommended_field():
		title.text += "   ★ 추천"
	var info := VBoxContainer.new()
	info.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	info.add_child(title)
	info.add_child(_label(sub, 17, UiKit.SUBTEXT))
	info.add_child(_power_line(my, HeroSystem.rec_power(id), 17))
	var go := _button("사냥 중" if here else ("도전" if boss else "이동"), func(): toast(_enter(id)), &"SmallButton" if here else (&"DangerButton" if boss else &"PrimaryButton"), 56)
	go.custom_minimum_size = Vector2(112, 56)
	go.size_flags_horizontal = Control.SIZE_SHRINK_END
	go.disabled = here or g.raid.running
	var card := _card([_hbox([info, go], 10)])
	if here:
		_here_card = card
	return card


## 추천 일반맵: 열린 일반맵 중 대표 영웅 전투력이 권장 전투력 이상인 가장 높은 맵 (없으면 첫 맵)
func recommended_field() -> int:
	var my := HeroSystem.stats_power(HeroSystem.leader_stats(g.s))
	var best := 0
	for i in GC.MAPS.size():
		var md := GC.map_def(i)
		if md.kind == "field" and md.region <= g.s.bosses_cleared and my >= HeroSystem.rec_power(i):
			best = i
	return best


func _battle_deploy() -> void:
	var s := g.s
	content.add_child(_header("일반맵 출전: 대표 1명", "sword"))
	var lead = HeroSystem.leader(s)
	if lead != null:
		var info := VBoxContainer.new()
		info.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		info.add_child(_label(hero_name(lead), 21, GC.RARITY_COLORS[lead.rar], true))
		info.add_child(_label("혼자 싸울 때 전투력 %s" % Fmt.num(HeroSystem.solo_power(s, lead)), 18, UiKit.TEXT))
		info.add_child(_label("영웅 탭의 [대표 지정]으로 바꿀 수 있습니다. 대표는 보스 파티의 첫 번째 자리입니다.", 17, UiKit.SUBTEXT))
		content.add_child(_card([_hbox([_portrait(lead, 100), info], 12)]))
	content.add_child(_header("보스맵·레이드 파티: 최대 %d명" % GC.MAX_PARTY, "helmet"))
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 10)
	row.alignment = BoxContainer.ALIGNMENT_CENTER
	for uid in s.party:
		var h = HeroSystem.find(s, uid)
		if h != null:
			row.add_child(_portrait(h, 122))
	content.add_child(row)
	var ps := HeroSystem.party_stats(s)
	var syn: Array = ps.get("synergies", [])
	content.add_child(_label(("시너지  " + "  ·  ".join(syn)) if syn.size() > 0 else "시너지 없음 (같은 역할 2명 또는 역할 3종)", 18, Color("ffe7a8")))
	content.add_child(_label("파티 전투력 %s" % Fmt.num(HeroSystem.stats_power(ps)), 19, UiKit.GOLD, true))
	content.add_child(_hbox([
		_button("자동 편성", func():
			HeroSystem.auto_party(s); toast("대표 = 혼자 가장 강한 영웅, 파티 = 탱커 우선 + 전투력 순"); g.changed(); refresh(), &"PrimaryButton", 60),
		_button("영웅 탭으로", func():
			sub_hero = 0
			select_tab(1), &"SmallButton", 60),
	]))


func _battle_log() -> void:
	content.add_child(_header("전투 기록", "scroll"))
	dyn.log = _label("", 19, Color(0.8, 0.82, 0.9))
	content.add_child(dyn.log)


# ── 탭: 영웅 (목록 / 스킬 각인) ──
func _tab_heroes() -> void:
	var s := g.s
	content.add_child(_segment(["영웅 목록", "스킬 각인 (석 %d)" % s.skill_stones], sub_hero, func(i):
		sub_hero = i
		refresh(), [0, 1 if _can_engrave_any() else 0]))
	if sub_hero == 1:
		_hero_engrave()
		return
	content.add_child(_hbox([
		_button("일괄 조합", func():
			var n := HeroSystem.merge_all(s)
			toast("조합 %d회 완료" % n if n > 0 else "조합할 영웅이 없습니다."); g.changed(); refresh(), &"PrimaryButton", 64),
		_button("자동 편성", func():
			HeroSystem.auto_party(s); toast("대표 = 혼자 가장 강한 영웅, 파티 = 탱커 우선 + 전투력 순"); g.changed(); refresh(), &"SmallButton", 64),
		_button("일괄 레벨업", func():
			var n := HeroSystem.level_party_auto(s, 50)
			toast("레벨업 %d회" % n if n > 0 else "골드가 부족합니다."); g.changed(); refresh(), &"SmallButton", 64),
	]))
	content.add_child(_label("보관 %d/%d · 대표 1명 = 일반맵 출전 · 파티 최대 %d명 = 보스맵·레이드 · 같은 클래스·등급 %d명 → 조합 · 도감 +%d%%" % [s.heroes.size(), GC.MAX_HEROES, GC.MAX_PARTY, GC.MERGE_COUNT, roundi(LiveOps.codex_bonus(s) * 100)], 18, UiKit.SUBTEXT))
	var list := s.heroes.duplicate()
	list.sort_custom(func(a, b):
		var pa := s.party.find(a.uid)
		var pb := s.party.find(b.uid)
		if (pa >= 0) != (pb >= 0): return pa >= 0
		if pa >= 0 and pa != pb: return pa < pb
		if a.rar != b.rar: return a.rar > b.rar
		if a.cls != b.cls: return a.cls < b.cls
		return a.lv > b.lv)
	for h in list:
		content.add_child(_hero_card(h))


func _hero_card(h: Dictionary) -> Control:
	var s := g.s
	var d: Dictionary = GC.cls(h.cls)
	var in_party := s.party.has(h.uid)
	var is_lead: bool = not s.party.is_empty() and s.party[0] == h.uid
	var tag := "[대표] " if is_lead else ("[파티] " if in_party else "")
	var title := _label(tag + hero_name(h) + "  [" + GC.ROLE_NAMES[d.role] + "]", 21, GC.RARITY_COLORS[h.rar], true)
	var elv := HeroSystem.engrave_level(s, h.cls)
	var stats := _label("공격 %s · HP %s · 스킬: %s%s" % [Fmt.num(HeroSystem.hero_atk(h)), Fmt.num(HeroSystem.hero_hp(h)), d.skill, (" (각인 %d)" % elv) if elv > 0 else ""], 18, Color(0.85, 0.87, 0.95))
	var uid: int = h.uid
	var lead_btn := _button("대표" if is_lead else "대표 지정", func():
		var err := HeroSystem.set_leader(s, uid)
		toast(err if err != "" else "대표 영웅: %s (일반맵 출전)" % d.name); g.changed(); refresh(), &"SmallButton", 52)
	lead_btn.disabled = is_lead
	var party_btn := _button("파티 해제" if in_party else "파티 편성", func():
		toast(HeroSystem.toggle_party(s, uid)); g.changed(); refresh(), &"SmallButton", 52)
	var lv_btn := _button(("레벨업 " + Fmt.num(HeroSystem.level_cost(h))) if h.lv < HeroSystem.max_level(h) else "최대 Lv (조합 필요)", func():
		toast(HeroSystem.level_up(s, uid)); g.changed(); refresh(), &"SmallButton", 52)
	lv_btn.disabled = h.lv >= HeroSystem.max_level(h)
	var merge := _button("조합", func():
		var r := HeroSystem.merge(s, uid)
		toast(r.error if r.has("error") else "조합 성공: " + hero_name(r))
		g.changed(); refresh(), &"SmallButton", 52)
	merge.disabled = not HeroSystem.can_merge(s, h)
	var info := VBoxContainer.new()
	info.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	info.add_child(title)
	info.add_child(stats)
	info.add_child(_hbox([lead_btn, party_btn], 8))
	info.add_child(_hbox([lv_btn, merge], 8))
	return _card([_hbox([_portrait(h, 100), info], 12)], &"Card", GC.RARITY_COLORS[h.rar])


func _can_engrave_any() -> bool:
	if g.s.skill_stones <= 0:
		return false
	for c in GC.CLASSES.size():
		if HeroSystem.engrave_level(g.s, c) < GC.ENGRAVE_MAX:
			return true
	return false


## 스킬 각인: 보스맵에서 낮은 확률로 얻는 각인석으로 클래스 스킬을 크게 강화
func _hero_engrave() -> void:
	var s := g.s
	var lo := 100.0
	var hi := 0.0
	for md in GC.MAPS:
		if md.kind == "boss":
			lo = minf(lo, md.stone)
			hi = maxf(hi, md.stone)
	var ic := TextureRect.new()
	ic.texture = UiKit.icon("star", 3)
	ic.stretch_mode = TextureRect.STRETCH_KEEP_CENTERED
	content.add_child(_card([
		_hbox([ic, _label("스킬 각인석 %d개" % s.skill_stones, 28, UiKit.GOLD, true)], 10),
		_label("보스맵 보스 처치 시 %.1f~%.1f%% 확률로 획득 (뒤쪽 지역 보스일수록 높음). 각인은 클래스 단위라 같은 클래스 영웅 모두에게 적용됩니다." % [lo, hi], 17, UiKit.SUBTEXT),
		_label("단계마다 스킬 위력 +%d%% · 재사용 대기 -%d%% · 범위 +%d%% · 2단계마다 타격 수 +1 (연속 베기·쌍검 난무·화염 폭풍) · 최대 %d단계" % [roundi(GC.ENGRAVE_POWER * 100), roundi(GC.ENGRAVE_CD * 100), roundi(GC.ENGRAVE_AREA * 100), GC.ENGRAVE_MAX], 17, UiKit.TEXT),
	], &"DialogPanel"))
	for c in GC.CLASSES.size():
		var d: Dictionary = GC.cls(c)
		var lv := HeroSystem.engrave_level(s, c)
		var best := -1
		for h in s.heroes:
			if h.cls == c:
				best = maxi(best, h.rar)
		var in_party := false
		for uid in s.party:
			var ph = HeroSystem.find(s, uid)
			if ph != null and ph.cls == c:
				in_party = true
		var por := _portrait({"cls": c, "rar": maxi(best, 0), "lv": 1}, 84)
		for ch in por.get_children():
			if ch is Label:
				ch.visible = false
		if best < 0:
			por.modulate = Color(1, 1, 1, 0.45)
		var info := VBoxContainer.new()
		info.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		info.add_child(_label("%s · %s%s" % [d.name, d.skill, "  [출전 중]" if in_party else ("" if best >= 0 else "  (미보유)")], 20, UiKit.TEXT, true))
		info.add_child(_label("각인 " + "◆".repeat(lv) + "◇".repeat(GC.ENGRAVE_MAX - lv) + "  %d/%d" % [lv, GC.ENGRAVE_MAX], 19, UiKit.GOLD if lv > 0 else UiKit.SUBTEXT, true))
		info.add_child(_label("현재: " + _engrave_text(c, lv), 16, Color(0.85, 0.87, 0.95)))
		if lv < GC.ENGRAVE_MAX:
			info.add_child(_label("다음: " + _engrave_text(c, lv + 1), 16, Color("7dffa0")))
		var cid := c
		var b := _button("각인\n석 1개" if lv < GC.ENGRAVE_MAX else "최대", func():
			toast(HeroSystem.engrave(s, cid)); g.changed(); refresh(), &"PrimaryButton" if lv < GC.ENGRAVE_MAX and s.skill_stones > 0 else &"SmallButton", 64)
		b.custom_minimum_size = Vector2(104, 64)
		b.size_flags_horizontal = Control.SIZE_SHRINK_END
		b.disabled = lv >= GC.ENGRAVE_MAX or s.skill_stones <= 0
		content.add_child(_card([_hbox([por, info, b], 10)], &"Card", GC.RARITY_COLORS[3] if lv >= GC.ENGRAVE_MAX else Color(0, 0, 0, 0)))


func _engrave_text(c: int, lv: int) -> String:
	if lv <= 0:
		return "각인 없음"
	var d: Dictionary = GC.cls(c)
	var parts := []
	match int(d.stype):
		GC.Skill.HEAL:
			parts.append("회복량 +%d%%" % roundi(GC.ENGRAVE_POWER * 100 * lv))
		GC.Skill.SHIELD:
			parts.append("보호막 +%d%%" % roundi(GC.ENGRAVE_POWER * 100 * lv))
		_:
			parts.append("위력 +%d%%" % roundi(GC.ENGRAVE_POWER * 100 * lv))
	parts.append("대기 -%d%%" % roundi(GC.ENGRAVE_CD * 100 * lv))
	if int(d.stype) == GC.Skill.DAMAGE:
		parts.append("범위 +%d%%" % roundi(GC.ENGRAVE_AREA * 100 * lv))
	if d.key in ["swordsman", "rogue", "elementalist"] and HeroSystem.engrave_hits(0, lv) > 0:
		parts.append("타격 +%d" % HeroSystem.engrave_hits(0, lv))
	return " · ".join(parts)


## 등급색 배경 + 벡터 초상 + 레벨 배지
func _portrait(h: Dictionary, sz: float) -> Control:
	var c: Color = GC.RARITY_COLORS[h.rar]
	var frame := Panel.new()
	frame.custom_minimum_size = Vector2(sz, sz)
	frame.add_theme_stylebox_override("panel", UiKit.box("portrait_r%d" % h.rar, c.darkened(0.15), c.darkened(0.7), c.lightened(0.3), 14, 3, 0.25))
	var t := TextureRect.new()
	t.texture = Art.hero(h.cls, false)
	t.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	t.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	t.position = Vector2(4, 2)
	t.size = Vector2(sz - 8, sz - 8)
	frame.add_child(t)
	var lv := _label("Lv.%d" % h.lv, 16, Color.WHITE, true)
	lv.add_theme_color_override("font_outline_color", UiKit.INK)
	lv.add_theme_constant_override("outline_size", 5)
	lv.autowrap_mode = TextServer.AUTOWRAP_OFF
	lv.position = Vector2(6, sz - 26)
	frame.add_child(lv)
	var stars := _label("★".repeat(h.rar + 1), 15 if sz >= 110 else 12, UiKit.GOLD, true)
	stars.add_theme_color_override("font_outline_color", UiKit.INK)
	stars.add_theme_constant_override("outline_size", 4)
	stars.autowrap_mode = TextServer.AUTOWRAP_OFF
	stars.position = Vector2(6, 2)
	frame.add_child(stars)
	return frame


# ── 탭: 장비 ──
func _tab_equips() -> void:
	var s := g.s
	content.add_child(_label("장비는 일반맵 몬스터가 떨어뜨립니다 (처치당 %.1f%%). 뒤쪽 맵일수록 상위 등급이 잘 나옵니다. 보스맵은 장비 대신 스킬 각인석을 드랍합니다." % (GC.EQUIP_DROP_CHANCE * 100.0), 17, UiKit.SUBTEXT))
	content.add_child(_header("장착 중", "armor"))
	for slot in 3:
		var e = EquipSystem.equipped(s, slot)
		if e == null:
			content.add_child(_label("· %s: 없음" % GC.SLOT_NAMES[slot], 20))
		else:
			content.add_child(_label("· %s  %s" % [EquipSystem.display_name(e), EquipSystem.bonus_text(e)], 20, GC.RARITY_COLORS[e.rar]))
	content.add_child(_hbox([
		_label("보관 %d/%d · 강화는 실패하지 않습니다." % [s.equips.size(), GC.MAX_EQUIPS], 19, Color(0.75, 0.78, 0.9)),
		_button("희귀 이하 일괄 분해", func():
			toast("강화석 +%d" % EquipSystem.salvage_all_up_to(s, GC.Rar.RARE)); refresh(), &"SmallButton", 52),
	]))
	var list := s.equips.duplicate()
	list.sort_custom(func(a, b): return a.slot < b.slot if a.slot != b.slot else EquipSystem.bonus(a) > EquipSystem.bonus(b))
	for e in list:
		var eq := EquipSystem.is_equipped(s, e)
		var uid: int = e.uid
		var b_equip := _button("장착", func(): EquipSystem.equip(s, uid); g.changed(); refresh(), &"SmallButton", 56)
		b_equip.disabled = eq
		var b_enh := _button(("강화 %s / 석 %d" % [Fmt.num(EquipSystem.enhance_gold(e)), EquipSystem.enhance_stones(e)]) if e.enh < EquipSystem.max_enhance(e) else "최대 강화 +%d" % e.enh, func():
			var err := EquipSystem.enhance(s, uid)
			toast(err if err != "" else "강화 성공!"); g.changed(); refresh(), &"SmallButton", 56)
		b_enh.disabled = e.enh >= EquipSystem.max_enhance(e)
		var b_sal := _button("분해", func(): toast(EquipSystem.salvage(s, uid)); refresh(), &"SmallButton", 56)
		b_sal.disabled = eq
		content.add_child(_card([
			_label(("[장착] " if eq else "") + EquipSystem.display_name(e) + "   " + EquipSystem.bonus_text(e), 21, GC.RARITY_COLORS[e.rar], true),
			_hbox([b_equip, b_enh, b_sal]),
		], &"Card", GC.RARITY_COLORS[e.rar]))


# ── 탭: 레이드 ──
func _tab_raid() -> void:
	var s := g.s
	content.add_child(_label("레이드 Lv.%d" % s.raid_level, 30, Color(0.8, 0.7, 1), true))
	content.add_child(_label("보스 파티(최대 %d명)가 %d초 동안 레이드 보스와 싸워 준 피해로 보상이 정해집니다. 바닥 장판을 피하세요." % [GC.MAX_PARTY, int(GC.RAID_DURATION)], 18, UiKit.SUBTEXT))
	content.add_child(_label("오늘 남은 입장권 %d/%d (자정 충전) · 보스 HP %s" % [s.raid_tickets, GC.RAID_TICKETS, Fmt.num(RaidSystem.raid_hp(s.raid_level))], 20))
	for i in GC.RAID_TIERS.size():
		content.add_child(_label("  %d단계 %d%%: 보석 %d, 강화석 %d%s%s" % [i + 1, int(GC.RAID_TIERS[i] * 100), GC.RAID_TIER_GEMS[i],
			GC.RAID_TIER_STONES[i], ", 장비" if i >= 2 else "", ", 레이드 레벨 상승" if i == GC.RAID_TIERS.size() - 1 else ""], 19, Color(0.82, 0.84, 0.92)))
	dyn.raid_status = _label("", 24, Color(1, 0.7, 0.35), true)
	content.add_child(dyn.raid_status)
	var start := _button("도전하기 (입장권 1장)", func(): toast(g.raid.start()), &"PrimaryButton", 80)
	dyn.raid_btn = start
	content.add_child(start)
	if g.raid.last_result != "":
		content.add_child(_label("최근 결과: " + g.raid.last_result, 20))


# ── 탭: 설정 ──
func _tab_settings() -> void:
	content.add_child(_label("잿불 원정대", 32, Color(1, 0.8, 0.45), true))
	content.add_child(_label("Godot %s · 저장 위치 user://save.json" % Engine.get_version_info().string, 19, Color(0.75, 0.78, 0.9)))
	content.add_child(_button("지금 저장", func(): main.save_now(); toast("저장했습니다."), &"SmallButton", 64))
	var reset := _button("데이터 초기화", func(): pass, &"DangerButton", 64)
	reset.pressed.connect(func():
		if reset.text == "데이터 초기화":
			reset.text = "한 번 더 누르면 모든 진행이 지워집니다"
		else:
			main.reset_game()
			toast("초기화했습니다.")
			select_tab(0))
	content.add_child(reset)


# ── 방치 보상 팝업 ──
func show_offline(r: Dictionary) -> void:
	var dim := ColorRect.new()
	dim.color = Color(0, 0, 0, 0.6)
	dim.set_anchors_preset(Control.PRESET_FULL_RECT)
	popup_layer.add_child(dim)
	var box := _card([
		_label("방치 보상", 34, Color(1, 0.85, 0.45), true),
		_label("%s 동안 대표 영웅이 [%s]에서 사냥했습니다. (최대 %d시간)" % [Fmt.time(r.secs), GC.map_def(g.s.last_field).name, int(GC.OFFLINE_MAX_HOURS)], 21),
		_label("처치 %s마리\n골드 +%s\n경험치 +%s\n강화석 +%d" % [Fmt.num(r.get("kills", 0)), Fmt.num(r.gold), Fmt.num(r.get("exp", 0.0)), r.stones], 26, Color.WHITE, true),
		_label(("이 맵에서 잰 최근 분당 획득량의 %d%%로 계산" if r.get("measured", false) else "이 맵 기록이 없어 대표 영웅 공격력으로 추정 · 1분 이상 사냥하면 기록 기준으로 계산 (효율 %d%%)") % roundi(GC.OFFLINE_EFFICIENCY * 100), 17, UiKit.SUBTEXT),
	], &"DialogPanel")
	box.position = Vector2(60, 420)
	box.custom_minimum_size = Vector2(600, 0)
	var ok := _button("받기", func():
		dim.queue_free()
		box.queue_free(), &"PrimaryButton", 72)
	box.get_child(0).add_child(ok)
	popup_layer.add_child(box)


# ── 매 프레임 ──
func _process(dt: float) -> void:
	if g == null:
		return
	var s := g.s
	top_labels.gold.text = Fmt.num(s.gold)
	top_labels.gems.text = Fmt.num(s.gems)
	top_labels.stones.text = Fmt.num(s.stones)
	top_labels.skill.text = str(s.skill_stones)
	var md := GC.map_def(g.battle.map_id)
	top_labels.info.text = "원정대 Lv.%d · " % s.acc_level + (("레이드 Lv.%d" % s.raid_level) if g.raid.running else "%s · %s" % [GC.BIOMES[md.region].name, md.name])
	exp_bar.value = clampf(s.exp / maxf(1.0, GC.exp_to_next(s.acc_level)), 0.0, 1.0)
	# 원정대 레벨이 오르면 경험치 막대를 잠깐 밝게
	if s.acc_level != _last_acc:
		if _last_acc > 0 and s.acc_level > _last_acc:
			_exp_flash = 0.8
		_last_acc = s.acc_level
	_exp_flash = maxf(0.0, _exp_flash - dt)
	exp_bar.modulate = Color(1, 1, 1).lerp(Color(1.8, 1.7, 1.2), _exp_flash / 0.8)
	_power_t -= dt
	if _power_t <= 0:
		_power_t = 0.5
		top_labels.power.text = "전투력 " + Fmt.num(HeroSystem.stats_power(g.battle.stats))
	_update_view_hud()
	_update_live(dt)
	toast_t -= dt
	toast_label.visible = toast_t > 0
	toast_label.position = Vector2(40, root.size.y - TAB_H - 90)
	toast_label.size = Vector2(640, 60)
	# 맵 이동·레이드 시작/종료·지역 해금이 메뉴 밖에서 일어나면 해당 탭을 다시 그린다
	var sig := "%d:%d:%d" % [g.battle.map_id, g.battle.mode, s.bosses_cleared]
	if sig != _scene_sig:
		_scene_sig = sig
		if tab == 0 or tab == 5:
			refresh()
	if dyn.has("log"):
		var logs := g.log.slice(maxi(0, g.log.size() - 14))
		logs.reverse()
		dyn.log.text = "\n".join(logs)
	_update_mob_btn()
	if dyn.has("rate_line") and is_instance_valid(dyn.rate_line):
		var rt: Dictionary = g.battle.rate
		var best := float(s.best_gpm[g.battle.map_id])
		var txt := "분당 획득 (최근 %d초 기준): 처치 %d · 골드 %s · 경험치 %s" % [int(rt.secs), int(rt.kills), Fmt.num(rt.gold), Fmt.num(rt.exp)] if rt.secs >= 10.0 else "분당 획득 측정 중 (%d초)" % int(rt.secs)
		if best > 0.0:
			txt += "\n이 맵 최고 분당 골드 %s · 전체 최고 %s" % [Fmt.num(best), Fmt.num(g.battle.best_gpm_all())]
		dyn.rate_line.text = txt
	if dyn.has("raid_status"):
		var r := g.raid
		dyn.raid_status.text = ("남은 시간 %d초 · 누적 피해 %s (%d%%)" % [ceili(r.time_left), Fmt.num(r.damage), floori(r.damage / r.boss_hp * 100)]) if r.running else ""
		dyn.raid_btn.disabled = r.running or s.raid_tickets <= 0


func _update_view_hud() -> void:
	var s := g.s
	var b := g.battle
	var md := GC.map_def(b.map_id)
	var field := b.mode == BattleSystem.Mode.FIELD
	var raid := b.mode == BattleSystem.Mode.RAID
	var boss = b.boss_unit()
	var boss_on: bool = not field and boss != null and boss.alive
	if raid:
		map_chip.text = "레이드 Lv.%d  ·  남은 시간 %d초" % [s.raid_level, ceili(b.boss_time)]
	elif field:
		map_chip.text = "%s  ·  몹 Lv.%d  ·  %d마리" % [md.name, md.lv, b.mobs.size()]
	elif boss_on:
		map_chip.text = "%s  ·  %d초" % [md.name, ceili(b.boss_time)]
	else:
		map_chip.text = "%s  ·  보스 등장 대기" % md.name
	map_chip.label_settings.font_color = Color.WHITE if field else Color(1, 0.62, 0.55)
	rate_box.visible = field
	if field:
		var rt: Dictionary = b.rate
		var measuring: bool = rt.secs < 10.0
		rate_gold.text = ("분당 %s" % Fmt.num(rt.gold)) if not measuring else "분당 측정 중"
		rate_exp.text = ("EXP %s" % Fmt.num(rt.exp)) if not measuring else ""
		var best := float(s.best_gpm[b.map_id])
		if not rt.full:
			rate_note.text = "(%d초 기준)" % int(rt.secs) if not measuring else "%d초" % int(rt.secs)
		elif best > 0.0 and rt.gold >= best * 0.999:
			rate_note.text = "최고 기록"
		else:
			rate_note.text = ""
		rate_box.size = Vector2.ZERO
	boss_name.visible = boss_on
	boss_bar.visible = boss_on
	if boss_on:
		if raid:
			boss_name.text = "레이드 보스  ·  누적 피해 %d%%" % floori(g.raid.damage / maxf(1.0, g.raid.boss_hp) * 100)
		else:
			boss_name.text = md.boss_name + ("  (분노)" if boss.hp < boss.max_hp * GC.ENRAGE_HP else "")
		boss_bar.value = clampf(boss.hp / maxf(1.0, boss.max_hp), 0, 1)
	var lu = b.leader_unit()
	var show_lead: bool = field and lu != null
	lead_name.visible = show_lead
	lead_bar.visible = show_lead
	lead_shield.visible = show_lead and lu.shield > 0
	if show_lead:
		lead_name.text = "%s  %s / %s%s" % [lu.def.name, Fmt.num(maxf(0, lu.hp)), Fmt.num(lu.max_hp), "" if lu.alive else "  (부활 %d초)" % ceili(lu.down_t)]
		lead_bar.value = clampf(lu.hp / maxf(1.0, lu.max_hp), 0, 1)
		lead_shield.value = clampf(lu.shield / maxf(1.0, lu.max_hp), 0, 1)
	for i in party_chips.size():
		var pc: Dictionary = party_chips[i]
		var on: bool = not field and i < b.heroes.size()
		pc.panel.visible = on
		if on:
			var u: Dictionary = b.heroes[i]
			if pc.cls != u.cls:
				pc.cls = u.cls
				pc.tex.texture = Art.hero(u.cls, false)
			pc.name.text = ("★" if i == 0 else "") + (u.def.name if u.alive else "%s %d초" % [u.def.name, ceili(u.down_t)])
			pc.bar.value = clampf(u.hp / maxf(1.0, u.max_hp), 0, 1)
			pc.panel.modulate = Color.WHITE if u.alive else Color(1, 1, 1, 0.55)
	var bw := b.blink_wait()
	blink_btn.text = "블링크" if bw <= 0.0 else "블링크\n%.1f초" % bw
	blink_btn.modulate = Color.WHITE if bw <= 0.0 else Color(0.7, 0.7, 0.8)
	auto_btn.text = "자동 사냥\nON" if s.auto_hunt else "자동 사냥\nOFF"
	auto_btn.theme_type_variation = &"PrimaryButton" if s.auto_hunt else &"SmallButton"
	auto_btn.add_theme_font_size_override("font_size", 17)


# ═════════ 공용: 하위 탭 버튼 ═════════
func _segment(names: Array, current: int, on_pick: Callable, dots := []) -> Control:
	var h := HBoxContainer.new()
	h.add_theme_constant_override("separation", 6)
	for i in names.size():
		var b := Button.new()
		b.text = names[i]
		b.toggle_mode = true
		b.button_pressed = i == current
		b.theme_type_variation = &"TabButton"
		b.focus_mode = Control.FOCUS_NONE
		b.custom_minimum_size = Vector2(0, 52)
		b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		var idx := i
		b.pressed.connect(func(): on_pick.call(idx))
		if i < dots.size() and dots[i] > 0:
			b.text += " ●"
			b.add_theme_color_override("font_color", Color("ff7a6a"))
		h.add_child(b)
	return h


func _progress_row(text: String, cur: int, goal: int, btn_text: String, can: bool, done: bool, cb: Callable, color := Color("ffb24a")) -> Control:
	var l := _label(text, 21, UiKit.TEXT, true)
	var bar := _bar(color, 16)
	bar.value = float(cur) / maxf(1, goal)
	var cnt := _label("%d/%d" % [cur, goal], 17, UiKit.SUBTEXT)
	cnt.autowrap_mode = TextServer.AUTOWRAP_OFF
	var info := VBoxContainer.new()
	info.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	info.add_child(l)
	info.add_child(_hbox([bar, cnt], 8))
	bar.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var b := _button("완료" if done else btn_text, cb, &"PrimaryButton" if can else &"SmallButton", 56)
	b.custom_minimum_size = Vector2(150, 56)
	b.size_flags_horizontal = Control.SIZE_SHRINK_END
	b.disabled = done or not can
	return _card([_hbox([info, b], 10)])


# ═════════ 7회차: 소환 ═════════
func _tab_summon() -> void:
	var s := g.s
	var banner := _card([
		_label("영웅 소환", 34, UiKit.GOLD, true),
		_label("고급 소환은 희귀 이상 확정 · %d회 안에 전설 확정 (천장)" % LiveOps.PREMIUM_PITY, 19, UiKit.SUBTEXT),
	], &"DialogPanel")
	content.add_child(banner)
	var pity := _bar(Color("b366ff"), 18)
	pity.value = float(s.premium_pity) / LiveOps.PREMIUM_PITY
	content.add_child(_hbox([_label("천장 %d/%d" % [s.premium_pity, LiveOps.PREMIUM_PITY], 19, Color("d8c4ff"), true), pity], 10))
	pity.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	content.add_child(_hbox([
		_button("고급 1회\n보석 %d" % GC.PREMIUM_SUMMON_GEMS, func():
			var h := HeroSystem.summon_gems(s, g.rng)
			_summon_result([h]), &"GemButton", 88),
		_button("고급 10회\n보석 %d (10%% 할인)" % LiveOps.PREMIUM_10_GEMS, func():
			_summon_result(HeroSystem.summon_gems_10(s, g.rng)), &"GemButton", 88),
	]))
	content.add_child(_hbox([
		_button("일반 1회\n골드 %s" % Fmt.num(HeroSystem.summon_gold_cost(s)), func():
			_summon_result([HeroSystem.summon_gold(s, g.rng)]), &"PrimaryButton", 84),
		_button("일반 10회\n골드 소환 연속", func():
			_summon_result(HeroSystem.summon_gold_multi(s, g.rng, 10)), &"PrimaryButton", 84),
	]))
	var t1 := _button("영웅 확정 소환권 (%d)" % s.summon_tickets, func(): _summon_result([HeroSystem.summon_ticket(s, g.rng, false)]), &"SmallButton", 60)
	t1.disabled = s.summon_tickets <= 0
	var t2 := _button("전설 확정 소환권 (%d)" % s.legend_tickets, func(): _summon_result([HeroSystem.summon_ticket(s, g.rng, true)]), &"SmallButton", 60)
	t2.disabled = s.legend_tickets <= 0
	content.add_child(_hbox([t1, t2]))
	content.add_child(_header("확률 정보 (확률형 아이템 표시)", "scroll"))
	var rows := ["등급          일반    희귀    영웅    전설    신화"]
	for pair in [["일반 소환", GC.NORMAL_SUMMON_RATES], ["고급 소환", GC.PREMIUM_SUMMON_RATES]]:
		var r := "%-8s" % pair[0]
		for v in pair[1]:
			r += "  %5.1f%%" % v
		rows.append(r)
	rows.append("영웅 확정 소환권: 영웅 85%, 전설 15% · 전설 확정 소환권: 전설 100%")
	rows.append("클래스 8종은 각 12.5%% 균등. 고급 소환 %d회째에 전설 미획득 시 전설로 확정되고, 전설 이상 획득 시 천장 카운트가 0으로 초기화됩니다." % LiveOps.PREMIUM_PITY)
	content.add_child(_label("\n".join(rows), 17, UiKit.SUBTEXT))


## 소환 결과 팝업: 카드가 한 장씩 등급색 빛과 함께 나타난다.
func _summon_result(list: Array) -> void:
	if list.is_empty():
		return
	if list[0].has("error"):
		toast(list[0].error)
		return
	g.changed()
	refresh()
	main.save_soon()
	var dim := ColorRect.new()
	dim.color = Color(0.02, 0.01, 0.06, 0.82)
	dim.set_anchors_preset(Control.PRESET_FULL_RECT)
	popup_layer.add_child(dim)
	var best := 0
	for h in list:
		best = maxi(best, h.rar)
	var glow := TextureRect.new()
	glow.texture = FxKit.glow(256, 0.8)
	glow.material = FxKit.additive()
	glow.modulate = GC.RARITY_COLORS[best]
	glow.size = Vector2(900, 900)
	glow.position = Vector2(-90, 140)
	glow.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	dim.add_child(glow)
	var title := _outlined("소환 결과", 44, UiKit.GOLD)
	title.label_settings.font = Art.title_font()
	title.position = Vector2(0, 250)
	title.size = Vector2(720, 60)
	dim.add_child(title)
	var grid := GridContainer.new()
	grid.columns = 5 if list.size() > 1 else 1
	grid.add_theme_constant_override("h_separation", 10)
	grid.add_theme_constant_override("v_separation", 12)
	var card_sz := 124.0 if list.size() > 1 else 220.0
	grid.position = Vector2((720 - (card_sz * grid.columns + 10 * (grid.columns - 1))) / 2.0, 340)
	dim.add_child(grid)
	var tw := create_tween()
	for i in list.size():
		var h: Dictionary = list[i]
		var holder := Control.new()
		holder.custom_minimum_size = Vector2(card_sz, card_sz + 30)
		var p := _portrait(h, card_sz)
		p.pivot_offset = Vector2(card_sz / 2, card_sz / 2)
		p.scale = Vector2.ZERO
		holder.add_child(p)
		var nm := _label(GC.cls(h.cls).name, 17, GC.RARITY_COLORS[h.rar], true)
		nm.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		nm.position = Vector2(0, card_sz + 2)
		nm.size = Vector2(card_sz, 26)
		nm.modulate.a = 0
		holder.add_child(nm)
		grid.add_child(holder)
		tw.tween_property(p, "scale", Vector2.ONE * 1.15, 0.12).set_trans(Tween.TRANS_BACK)
		tw.tween_property(p, "scale", Vector2.ONE, 0.06)
		tw.parallel().tween_property(nm, "modulate:a", 1.0, 0.1)
		if h.rar >= GC.Rar.LEGEND:
			tw.tween_interval(0.25)
	var ok := _button("확인", func(): dim.queue_free(), &"PrimaryButton", 72)
	ok.position = Vector2(200, 340 + ceili(list.size() / 5.0) * (card_sz + 42) + 30)
	ok.size = Vector2(320, 72)
	dim.add_child(ok)


# ═════════ 4·5회차: 임무 ═════════
func _tab_quests() -> void:
	var s := g.s
	content.add_child(_segment(["일일 미션", "출석", "성장 패스", "업적"], sub_quest, func(i):
		sub_quest = i
		refresh(),
		[LiveOps.claimable_missions(s), 1 if LiveOps.can_attend(s, g.today) else 0, LiveOps.claimable_pass(s), LiveOps.claimable_ach(s)]))
	match sub_quest:
		0: _quest_daily()
		1: _quest_attend()
		2: _quest_pass()
		3: _quest_ach()


func _quest_daily() -> void:
	var s := g.s
	content.add_child(_label("매일 자정(기기 시간)에 초기화됩니다. 보상: 보석 + 성장 패스 경험치", 18, UiKit.SUBTEXT))
	for i in LiveOps.MISSIONS.size():
		var m: Dictionary = LiveOps.MISSIONS[i]
		var idx := i
		var claimed: bool = i < s.daily_claimed.size() and s.daily_claimed[i]
		content.add_child(_progress_row("%s  ·  보석 %d / XP %d" % [m.name, m.gems, m.xp], LiveOps.mission_progress(s, i), m.goal, "받기",
			LiveOps.mission_done(s, i), claimed, func(): toast(LiveOps.claim_mission(s, idx)); refresh()))
	var all_done := LiveOps.all_missions_claimed(s)
	content.add_child(_progress_row("전체 완료 보너스  ·  보석 %d + 영웅 확정 소환권" % LiveOps.DAILY_BONUS_GEMS,
		s.daily_claimed.count(true), LiveOps.MISSIONS.size(), "받기", all_done, s.daily_bonus,
		func(): toast(LiveOps.claim_daily_bonus(s)); refresh(), Color("b366ff")))


func _quest_attend() -> void:
	var s := g.s
	content.add_child(_label("7일 주기 출석 보상. 하루 1회 받을 수 있습니다.", 18, UiKit.SUBTEXT))
	var grid := GridContainer.new()
	grid.columns = 4
	grid.add_theme_constant_override("h_separation", 10)
	grid.add_theme_constant_override("v_separation", 10)
	var today_idx := s.attend_count % LiveOps.ATTEND.size()
	var can := LiveOps.can_attend(s, g.today)
	var icons := {"gems": "gem", "stones": "stone", "ticket": "ticket", "legend": "star"}
	var names := {"gems": "보석", "stones": "강화석", "ticket": "영웅 소환권", "legend": "전설 소환권"}
	for d in LiveOps.ATTEND.size():
		var r: Array = LiveOps.ATTEND[d]
		var got := d < today_idx or (d == today_idx and not can)
		var ic := TextureRect.new()
		ic.texture = UiKit.icon(icons[r[0]], 3)
		ic.stretch_mode = TextureRect.STRETCH_KEEP_CENTERED
		var card := _card([_label("%d일차" % (d + 1), 18, UiKit.GOLD, true), ic, _label("%s ×%d" % [names[r[0]], r[1]], 16), _label("받음 ✓" if got else ("오늘!" if d == today_idx else ""), 16, Color("7dffa0") if got else Color("ff9a6a"), true)],
			&"Card", GC.RARITY_COLORS[3] if d == today_idx and can else Color(0, 0, 0, 0))
		card.custom_minimum_size = Vector2(160, 0)
		card.modulate = Color(1, 1, 1, 0.55) if got else Color.WHITE
		grid.add_child(card)
	content.add_child(grid)
	var b := _button("오늘 출석 보상 받기" if can else "내일 다시 오세요", func(): toast(LiveOps.attend(s, g.today)); refresh(), &"PrimaryButton", 72)
	b.disabled = not can
	content.add_child(b)


func _quest_pass() -> void:
	var s := g.s
	var tier := LiveOps.pass_tier(s)
	var bar := _bar(Color("ffd36b"), 18)
	bar.value = float(s.pass_xp % LiveOps.PASS_XP_PER_TIER) / LiveOps.PASS_XP_PER_TIER if tier < LiveOps.PASS_TIERS else 1.0
	bar.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	content.add_child(_card([
		_label("성장 패스  %d / %d 단계" % [tier, LiveOps.PASS_TIERS], 26, UiKit.GOLD, true),
		_hbox([_label("XP %d" % s.pass_xp, 18, UiKit.SUBTEXT), bar], 8),
		_label("경험치: 일일 미션 보상, 보스 처치 +%d" % LiveOps.PASS_XP_BOSS, 17, UiKit.SUBTEXT),
	], &"DialogPanel"))
	var all_b := _button("일괄 받기 (%d)" % LiveOps.claimable_pass(s), func():
		toast("%d개 받음" % LiveOps.claim_pass_all(s)); refresh(), &"PrimaryButton", 64)
	all_b.disabled = LiveOps.claimable_pass(s) == 0
	content.add_child(all_b)
	var names := {"gems": "보석", "stones": "강화석", "ticket": "영웅 소환권", "legend": "전설 소환권"}
	for t in range(1, LiveOps.PASS_TIERS + 1):
		var fr := LiveOps.pass_reward(t)
		var reached := t <= tier
		var lv := _label("%d" % t, 24, UiKit.GOLD if reached else UiKit.SUBTEXT, true)
		lv.custom_minimum_size = Vector2(50, 0)
		lv.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		var f := _label("%s ×%d" % [names[fr[0]], fr[1]], 20, UiKit.TEXT, true)
		f.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		var st := _label("받음 ✓" if s.pass_free.has(t) else ("받기 가능" if reached else ""), 18, Color("7dffa0") if s.pass_free.has(t) else UiKit.GOLD, true)
		var c := _card([_hbox([lv, f, st], 8)])
		c.modulate = Color.WHITE if reached else Color(1, 1, 1, 0.6)
		content.add_child(c)


func _quest_ach() -> void:
	var s := g.s
	for i in LiveOps.ACHIEVEMENTS.size():
		var a: Dictionary = LiveOps.ACHIEVEMENTS[i]
		var lv := LiveOps.ach_level(s, i)
		var done: bool = lv >= a.goals.size()
		var goal: int = a.goals[mini(lv, a.goals.size() - 1)]
		var cur: int = s.bosses_cleared if a.stat < 0 else s.stat(a.stat)
		var idx := i
		content.add_child(_progress_row("%s %s  ·  보석 %d" % [a.name, "★".repeat(lv) + "☆".repeat(a.goals.size() - lv), LiveOps.ACH_GEMS[mini(lv, 4)]],
			mini(cur, goal), goal, "받기", LiveOps.ach_ready(s, i), done, func(): toast(LiveOps.claim_ach(s, idx)); refresh(), Color("4aa3ff")))


# ═════════ 더보기: 레이드 / 이벤트 / 도감 / 설정 ═════════
func _tab_more() -> void:
	var s := g.s
	content.add_child(_segment(["레이드", "이벤트", "도감", "설정"], sub_more, func(i):
		sub_more = i
		refresh(), [s.raid_tickets if LiveOps.raid_unlocked(s) else 0, 0, 0, 0]))
	match sub_more:
		0:
			if LiveOps.raid_unlocked(s):
				_tab_raid()
			else:
				_locked("레이드", "보스맵에서 %s을(를) 처음 쓰러뜨리면 열립니다." % GC.map_def(GC.boss_map_of(0)).boss_name, "")
		1:
			if LiveOps.event_unlocked(s):
				_more_event()
			else:
				_locked("기간 한정 이벤트", "몬스터를 %d마리 처치하면 열립니다." % LiveOps.UNLOCK.event_kills, "현재 %d마리" % s.stat(GameState.Stat.KILLS))
		2: _more_codex()
		3: _tab_settings()


func _locked(name: String, how: String, cur: String) -> void:
	var ic := TextureRect.new()
	ic.texture = UiKit.icon("clock", 5)
	ic.stretch_mode = TextureRect.STRETCH_KEEP_CENTERED
	var items: Array = [ic, _label(name, 26, UiKit.GOLD, true), _label(how, 21, UiKit.TEXT, true)]
	if cur != "":
		items.append(_label(cur, 19, UiKit.SUBTEXT))
	content.add_child(_card(items, &"DialogPanel"))




func _more_event() -> void:
	var s := g.s
	var ic := TextureRect.new()
	ic.texture = UiKit.icon("flame", 4)
	content.add_child(_card([
		_hbox([ic, _label(LiveOps.EVENT_NAME, 32, Color("ffb24a"), true)], 10),
		_label("기간 한정! 이번 시즌 종료까지 %d일 (매주 월요일 새 시즌)" % LiveOps.event_days_left(g.today), 20, Color("ffd36b"), true),
		_label("몬스터 처치 시 %.1f%% 확률로 불씨 1개 · 보스 %d개 · 레이드 %d개\n시즌이 바뀌면 불씨와 구매 기록이 초기화됩니다." % [LiveOps.EVENT_TOKEN_CHANCE * 100.0, LiveOps.EVENT_TOKENS_BOSS, LiveOps.EVENT_TOKENS_RAID], 18, UiKit.SUBTEXT),
		_label("보유 불씨 %d" % s.event_tokens, 26, UiKit.TEXT, true),
	], &"DialogPanel"))
	for i in LiveOps.EVENT_SHOP.size():
		var it: Dictionary = LiveOps.EVENT_SHOP[i]
		var bought: int = s.event_bought[i] if i < s.event_bought.size() else 0
		var idx := i
		var b := _button("불씨 %d" % it.cost, func(): toast(LiveOps.buy_event(s, idx)); refresh(), &"PrimaryButton", 56)
		b.custom_minimum_size = Vector2(150, 56)
		b.size_flags_horizontal = Control.SIZE_SHRINK_END
		b.disabled = bought >= it.limit or s.event_tokens < it.cost
		var nm := _label("%s\n구매 %d/%d" % [it.name, bought, it.limit], 20, UiKit.TEXT, true)
		nm.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		content.add_child(_card([_hbox([nm, b])]))


func _more_codex() -> void:
	var s := g.s
	content.add_child(_label("영웅 도감 %d/40 · 칸마다 파티 공격력·HP +1%% (현재 +%d%%)" % [LiveOps.codex_count(s), roundi(LiveOps.codex_bonus(s) * 100)], 20, UiKit.GOLD, true))
	var grid := GridContainer.new()
	grid.columns = 6
	grid.add_theme_constant_override("h_separation", 8)
	grid.add_theme_constant_override("v_separation", 8)
	grid.add_child(_label("", 16))
	for r in 5:
		var l := _label(GC.RARITY_NAMES[r], 17, GC.RARITY_COLORS[r], true)
		l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		l.custom_minimum_size = Vector2(100, 0)
		grid.add_child(l)
	for c in GC.CLASSES.size():
		var nm := _label(GC.cls(c).name, 17, UiKit.TEXT, true)
		nm.custom_minimum_size = Vector2(96, 0)
		grid.add_child(nm)
		for r in 5:
			var has := LiveOps.codex_has(s, c, r)
			var cell: Control
			if has:
				cell = _portrait({"cls": c, "rar": r, "lv": 1}, 96)
				for ch in cell.get_children():
					if ch is Label:
						ch.visible = false
			else:
				cell = Panel.new()
				cell.custom_minimum_size = Vector2(96, 96)
				cell.add_theme_stylebox_override("panel", UiKit.box("codex_empty", Color("161a30"), Color("0e1022"), Color("2c3260"), 14, 2, 0.0))
				var q := _label("?", 34, Color(0.35, 0.37, 0.55), true)
				q.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
				q.size = Vector2(96, 96)
				q.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
				cell.add_child(q)
			grid.add_child(cell)
	content.add_child(grid)


# ═════════ 10회차: 가이드 바 · 버프 · 알림 점 ═════════
func _build_guide() -> void:
	guide_box = PanelContainer.new()
	guide_box.theme_type_variation = &"Chip"
	guide_box.position = Vector2(12, 96)
	guide_box.custom_minimum_size = Vector2(420, 0)
	view_hud.add_child(guide_box)
	var ic := TextureRect.new()
	ic.texture = UiKit.icon("scroll", 2)
	ic.stretch_mode = TextureRect.STRETCH_KEEP_CENTERED
	guide_label = _label("", 18, UiKit.TEXT, true)
	guide_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	guide_btn = Button.new()
	guide_btn.focus_mode = Control.FOCUS_NONE
	guide_btn.theme_type_variation = &"PrimaryButton"
	guide_btn.add_theme_font_size_override("font_size", 17)
	guide_btn.custom_minimum_size = Vector2(84, 40)
	guide_btn.pressed.connect(func():
		if LiveOps.guide_ready(g.s):
			toast(LiveOps.claim_guide(g.s))
			main.save_soon()
		else:
			var q = LiveOps.guide_current(g.s)
			if q != null:
				if q.tab == 5:
					sub_more = 0
				if q.tab == 0:
					sub_battle = 0
				select_tab(q.tab))
	guide_box.add_child(_hbox([ic, guide_label, guide_btn], 6))


func _update_live(dt: float) -> void:
	if guide_box == null:
		_build_guide()
	var s := g.s
	var q = LiveOps.guide_current(s)
	guide_box.visible = q != null and g.battle.mode == BattleSystem.Mode.FIELD   # 보스전·레이드 중에는 시야를 가리지 않게 숨김
	if q != null:
		var ready := LiveOps.guide_ready(s)
		guide_label.text = "가이드 %d. %s (%d/%d)" % [s.guide_step + 1, q.text, LiveOps.guide_progress(s), q.goal]
		guide_btn.text = "받기" if ready else "이동"
		guide_btn.theme_type_variation = &"PrimaryButton" if ready else &"SmallButton"
	_dot_t -= dt
	if _dot_t <= 0:
		_dot_t = 0.5
		tab_dots[1].visible = _any_merge()
		tab_dots[2].visible = s.summon_tickets + s.legend_tickets > 0 or s.gems >= LiveOps.PREMIUM_10_GEMS
		tab_dots[4].visible = LiveOps.claimable_missions(s) + LiveOps.claimable_pass(s) + LiveOps.claimable_ach(s) > 0 or LiveOps.can_attend(s, g.today)
		tab_dots[5].visible = LiveOps.raid_unlocked(s) and s.raid_tickets > 0


func _any_merge() -> bool:
	for h in g.s.heroes:
		if HeroSystem.can_merge(g.s, h):
			return true
	return false


## 검증용 데모 (명령줄 --demo=summon10 등)
func demo(what: String) -> void:
	match what:
		"summon10":
			g.s.gems += 300
			_summon_result(HeroSystem.summon_gems_10(g.s, g.rng))
		"offline":
			show_offline(GameSession.calc_offline(g.s, 5 * 3600 + 1200))
		"maplist":   # 사냥터 목록을 열고 현재 맵 카드가 보이게 내린다
			sub_battle = 0
			select_tab(0)
			await get_tree().process_frame
			await get_tree().process_frame
			scroll.scroll_vertical = maxi(0, int(_here_card.position.y) - 260) if is_instance_valid(_here_card) else 330
		"deploy":
			sub_battle = 1
			select_tab(0)
		"engrave":
			sub_hero = 1
			select_tab(1)
		"heroes":
			sub_hero = 0
			select_tab(1)
		_:
			if what.begins_with("more"):
				sub_more = int(what.substr(4))
				select_tab(5)
			elif what.begins_with("quest"):
				sub_quest = int(what.substr(5))
				select_tab(4)


# ═════════ 전투 화면 위젯: 터치 조이스틱 · 미니맵 ═════════
## 터치 조이스틱: 전투 화면 아무 곳이나 누른 채 끌면 그 방향으로 대표 영웅이 움직인다 (마우스로도 동작).
class TouchPad extends Control:
	const R := 70.0
	var bv: BattleView
	var active := false
	var used := false
	var base := Vector2.ZERO
	var knob := Vector2.ZERO

	func _ready() -> void:
		mouse_filter = Control.MOUSE_FILTER_STOP

	func _gui_input(e: InputEvent) -> void:
		if e is InputEventMouseButton and (e as InputEventMouseButton).button_index == MOUSE_BUTTON_LEFT:
			active = (e as InputEventMouseButton).pressed
			base = (e as InputEventMouseButton).position
			knob = base
			if active:
				used = true
			_push()
			accept_event()
		elif e is InputEventMouseMotion and active:
			knob = (e as InputEventMouseMotion).position
			_push()
			accept_event()

	func _push() -> void:
		var v := Vector2.ZERO
		if active:
			v = ((knob - base) / R).limit_length(1.0)
			if v.length() < 0.15:
				v = Vector2.ZERO
		if bv != null:
			bv.joy_vec = v
		queue_redraw()

	func _draw() -> void:
		if active:
			draw_circle(base, R, Color(1, 1, 1, 0.10))
			draw_arc(base, R, 0.0, TAU, 48, Color(1, 1, 1, 0.5), 3.0, true)
			var k := base + (knob - base).limit_length(R)
			draw_circle(k, 30.0, Color(1, 1, 1, 0.55))
			draw_arc(k, 30.0, 0.0, TAU, 32, Color(0.1, 0.1, 0.2, 0.6), 2.0, true)
		elif not used:
			var c := Vector2(size.x / 2.0, size.y - 64.0)
			draw_arc(c, 40.0, 0.0, TAU, 40, Color(1, 1, 1, 0.28), 2.0, true)
			draw_circle(c, 16.0, Color(1, 1, 1, 0.2))
			for a in 4:
				var d := Vector2.from_angle(a * PI / 2.0)
				var tip := c + d * 54.0
				draw_colored_polygon(PackedVector2Array([tip, tip - d * 9.0 + d.orthogonal() * 7.0, tip - d * 9.0 - d.orthogonal() * 7.0]), Color(1, 1, 1, 0.3))


## 미니맵: 이동 범위, 몹(빨강)·보스(큰 빨강), 대표(노랑)·파티(초록), 보스 장판(빨간 원)
class MiniMap extends Control:
	var g: GameSession

	func _process(_dt: float) -> void:
		queue_redraw()

	func _draw() -> void:
		if g == null:
			return
		var b := g.battle
		var hx: float = b.half.x
		var hz: float = b.half.y
		var sc := minf((size.x - 12.0) / (hx * 2.0), (size.y - 12.0) / (hz * 2.0))
		var c := size / 2.0
		draw_rect(Rect2(Vector2.ZERO, size), Color(0.03, 0.02, 0.09, 0.6))
		draw_rect(Rect2(Vector2.ZERO, size), Color(1, 1, 1, 0.25), false, 1.5)
		if b.mode == BattleSystem.Mode.FIELD:
			var r := Rect2(c - Vector2(hx, hz) * sc, Vector2(hx, hz) * 2.0 * sc)
			draw_rect(r, Color(1, 1, 1, 0.07))
			var lu = b.leader_unit()
			if lu != null and lu.alive:   # 몹이 생겨나는 고리 (영웅 둘레)
				draw_arc(c + (lu.pos as Vector2) * sc, GC.SPAWN_MAX * sc, 0.0, TAU, 32, Color(1, 0.45, 0.35, 0.22), 1.0)
		else:
			var pts := PackedVector2Array()
			for i in 33:
				var a := i * TAU / 32.0
				pts.append(c + Vector2(cos(a) * (hx + 1.2), sin(a) * (hz + 1.2)) * sc)
			draw_colored_polygon(pts, Color(1, 1, 1, 0.07))
		for tl in b.teles:
			draw_circle(c + (tl.pos as Vector2) * sc, float(tl.r) * sc, Color(1, 0.2, 0.1, 0.45))
		for m in b.mobs:
			if m.alive:
				draw_circle(c + (m.pos as Vector2) * sc, 5.5 if m.boss else 2.4, Color(1, 0.25, 0.25) if m.boss else Color(1, 0.45, 0.4))
		for i in range(b.heroes.size() - 1, -1, -1):
			var u: Dictionary = b.heroes[i]
			if u.alive:
				draw_circle(c + (u.pos as Vector2) * sc, 4.0 if i == 0 else 3.0, Color(1, 0.9, 0.3) if i == 0 else Color(0.45, 1, 0.55))
