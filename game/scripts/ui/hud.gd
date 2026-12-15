extends CanvasLayer
## 전투 화면 UI: 경험치바, 레벨, 시간, 처치 수, 코인, 보스 체력, 알림 배너, 일시정지 메뉴

signal pause_toggled(paused: bool)
signal give_up

const U := preload("res://scripts/run/upgrades.gd")
const Settings := preload("res://scripts/ui/settings.gd")
const UK := preload("res://scripts/ui/ui_kit.gd")
const A := preload("res://scripts/run/fx_atlas.gd")
const SI := preload("res://scripts/ui/skill_icons.gd")

var run  # run.gd

var root: Control
var xp_bar: ProgressBar
var lv_label: Label
var time_label: Label
var kill_label: Label
var coin_label: Label
var boss_box: VBoxContainer
var boss_name_label: Label
var boss_bar: ProgressBar
var banner_label: Label
var pause_panel: Control
var is_paused := false
var give_up_btn: Button
var give_up_armed := false
var banner_tween: Tween
var flash_rect: ColorRect
var slots: SkillSlots
var combo_label: RichTextLabel
var top_bg: Panel
var top_box: VBoxContainer
var dash_btn: DashButton
var streak_label: Label
var coin_fly: CoinFly
var buff_label: Label
var pause_stats: Label
var tip_label: Label
var _last_streak := 0
var edge_marks: EdgeMarks


## 오른쪽 아래 대시 버튼 (Space/Shift 와 같음). 쿨타임은 시계방향으로 차오름.
class DashButton extends Control:
	const A := preload("res://scripts/run/fx_atlas.gd")
	const BROWN_C := Color("6b4f3f")
	var run
	var glow := 0.0  # 회피로 쿨타임을 돌려받았을 때 잠깐 빛나는 테두리

	func _ready() -> void:
		mouse_filter = Control.MOUSE_FILTER_STOP

	func _gui_input(event: InputEvent) -> void:
		var down: bool = (event is InputEventScreenTouch and event.pressed) \
			or (event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT)
		if down and run:
			run.try_dash()
			accept_event()

	func _process(d: float) -> void:
		glow = maxf(0.0, glow - d * 2.0)
		queue_redraw()

	func _draw() -> void:
		if run == null:
			return
		var c := size / 2.0
		var r := minf(size.x, size.y) / 2.0 - 4.0
		var p = run.player
		var can: bool = p.dash_cd <= 0.0
		# 전부 이펙트 아틀라스 한 장으로 그려 드로우콜을 묶습니다.
		var tex := A.texture()
		A.ellipse(self, tex, c + Vector2(0, 5), r, r, Color(0.25, 0.15, 0.12, 0.35))
		A.disc(self, tex, c, r - 2.0, Color(1.0, 0.82, 0.9, 0.9) if can else Color(0.85, 0.8, 0.8, 0.75), BROWN_C, 4.0)
		if not can:
			var k: float = 1.0 - p.dash_cd / maxf(0.01, p.DASH_CD * p.cooldown_mult)
			var n := 24
			var prev := c + Vector2(0, -1) * (r - 4.0)
			for i in range(1, n + 1):
				var a := -PI / 2.0 + TAU * k * i / n
				var cur := c + Vector2(cos(a), sin(a)) * (r - 4.0)
				A.tri(self, tex, c, prev, cur, Color(1.0, 0.7, 0.85, 0.75))
				prev = cur
		if glow > 0.0:
			A.ring(self, tex, c, r + 6.0 + (1.0 - glow) * 10.0, 6.0, Color(0.48, 0.83, 1.0, glow))
		# 바람 세 줄 모양 아이콘
		for i in 3:
			var y := (i - 1) * r * 0.32
			var x0 := -r * 0.45 + absf(i - 1) * r * 0.15
			A.line(self, tex, c + Vector2(x0, y), c + Vector2(r * 0.4, y), 6.0, BROWN_C)
		draw_string(ThemeDB.fallback_font, c + Vector2(-r, r + 22), "대시", HORIZONTAL_ALIGNMENT_CENTER, r * 2.0, 20, Color("6b4f3f"))


## 화면 밖에 있는 보스·정예 몬스터를 가장자리 화살표로 알려줌
class EdgeMarks extends Control:
	const A := preload("res://scripts/run/fx_atlas.gd")
	var run

	func _process(_d: float) -> void:
		queue_redraw()

	func _draw() -> void:
		if run == null or run.finished:
			return
		var targets: Array = []
		if run.boss != null and not run.boss.dead:
			targets.append([run.boss.position, Color("ff5d73")])
		if run.shrine != null and not run.shrine.dead:
			targets.append([run.shrine.position, Color("b28bff")])
		for e in run.special_enemies():
			targets.append([e.position, Color("ffb627") if e.kind == "elite" else Color("e8a25c")])
		var half := size / 2.0
		var margin := 46.0
		for t in targets:
			var d: Vector2 = t[0] - run.camera.position
			if absf(d.x) < half.x - 10.0 and absf(d.y) < half.y - 10.0:
				continue
			var k := minf((half.x - margin) / maxf(0.001, absf(d.x)), (half.y - margin - 60.0) / maxf(0.001, absf(d.y)))
			var p: Vector2 = half + d * k
			var dir := d.normalized()
			var side := Vector2(-dir.y, dir.x)
			var pulse := 0.75 + 0.25 * sin(Time.get_ticks_msec() * 0.01)
			var tip := p + dir * 26.0
			var tex := A.texture()
			var l := p - dir * 10.0 + side * 20.0
			var rr := p - dir * 10.0 - side * 20.0
			A.tri(self, tex, tip, l, rr, Color(t[1], pulse))
			A.polyline(self, tex, PackedVector2Array([tip, l, rr, tip]), 3.0, Color("6b4f3f"))


## 화면 하단의 보유 스킬 아이콘 (진화하면 반짝이는 테두리)
## 주운 코인이 화면 위 코인 숫자로 날아가는 연출 (최대 14개, 아틀라스 한 장)
class CoinFly extends Control:
	const A := preload("res://scripts/run/fx_atlas.gd")
	var items: Array = []  # [from, to, t, dur]

	func add(from: Vector2, to: Vector2) -> void:
		if items.size() >= 14:
			return
		items.append([from, to, 0.0, randf_range(0.45, 0.6)])

	func _process(delta: float) -> void:
		if items.is_empty():
			return
		var keep: Array = []
		for it in items:
			it[2] += delta
			if it[2] < it[3]:
				keep.append(it)
		items = keep
		queue_redraw()

	func _draw() -> void:
		var tex := A.texture()
		for it in items:
			var k: float = it[2] / it[3]
			var e := k * k * (3.0 - 2.0 * k)
			var a: Vector2 = it[0]
			var b: Vector2 = it[1]
			# 살짝 휘어서 날아가도록 중간점을 옆으로 띄움
			var mid := (a + b) * 0.5 + Vector2(-120.0, 60.0)
			var p := a.lerp(mid, e).lerp(mid.lerp(b, e), e)
			var r := lerpf(11.0, 8.0, k)
			A.disc(self, tex, p, r, Color("ffd34d"), Color("c98a12"), 3.0)


class SkillSlots extends Control:
	var run
	var t := 0.0

	func _process(delta: float) -> void:
		t += delta
		queue_redraw()

	func _draw() -> void:
		if run == null or run.player == null:
			return
		# 성능: 같은 종류끼리 몰아서 그립니다(그림자·후광 → 몸통 → 테두리 → 광택 → 글자). 슬롯마다 번갈아 그리면 배칭이 끊깁니다.
		var font: Font = GameData.font
		var tex := A.texture()
		var r := 26.0
		var slots_list: Array = []
		var x := 0.0
		for id in U.WEAPON_ORDER:
			if not run.player.weapons.has(id):
				continue
			slots_list.append([id, Vector2(x + r + 4.0, size.y / 2.0)])
			x += r * 2.0 + 14.0
		for e in slots_list:
			var c: Vector2 = e[1]
			A.ellipse(self, tex, c + Vector2(0, 5), r, r, Color(0, 0, 0, 0.18))
			if run.player.evolved.has(e[0]):
				var rainbow := Color.from_hsv(fmod(t * 0.5 + c.x * 0.002, 1.0), 0.55, 1.0)
				A.glow_at(self, tex, c, r * 1.9, Color(rainbow, 0.9))
		var at: Texture2D = SI.atlas
		for e in slots_list:
			if at != null:
				var rr := r * SI.CELL / (SI.CELL - 8.0)
				draw_texture_rect_region(at, Rect2(e[1] - Vector2(rr, rr), Vector2(rr, rr) * 2.0), SI.region(e[0]))
			else:
				SI.draw(self, e[0], e[1], r, U.WEAPONS[e[0]]["color"])
		# 레벨 배지 (오른쪽 아래)
		for e in slots_list:
			A.ellipse(self, tex, e[1] + Vector2(r * 0.72, r * 0.62), 12.0, 12.0, Color("6b4f3f"))
		if font == null:
			return
		for e in slots_list:
			var ev: bool = run.player.evolved.has(e[0])
			var s := "★" if ev else str(run.player.weapons[e[0]])
			var w := font.get_string_size(s, HORIZONTAL_ALIGNMENT_LEFT, -1, 18).x
			draw_string(font, e[1] + Vector2(r * 0.72 - w / 2.0, r * 0.62 + 6.0), s, HORIZONTAL_ALIGNMENT_LEFT, -1, 18, Color("ffd34d") if ev else Color.WHITE)


func _bar_style(bg: Color, fill: Color) -> Array:
	var b := StyleBoxFlat.new()
	b.bg_color = bg
	b.set_corner_radius_all(10)
	b.border_color = Color("6b4f3f")
	b.set_border_width_all(3)
	var f := StyleBoxFlat.new()
	f.bg_color = fill
	f.set_corner_radius_all(10)
	# 윗부분 밝은 띠로 유리알 같은 광택
	f.border_color = fill.lightened(0.5)
	f.border_width_top = 6
	return [b, f]


func _make_bar(fill: Color, h: float) -> ProgressBar:
	var bar := ProgressBar.new()
	bar.show_percentage = false
	bar.custom_minimum_size = Vector2(0, h)
	var st := _bar_style(Color("fff3e6"), fill)
	bar.add_theme_stylebox_override("background", st[0])
	bar.add_theme_stylebox_override("fill", st[1])
	bar.mouse_filter = Control.MOUSE_FILTER_IGNORE
	return bar


func _label(size: int, col := Color("6b4f3f")) -> Label:
	var l := Label.new()
	l.add_theme_font_size_override("font_size", size)
	l.add_theme_color_override("font_color", col)
	l.add_theme_color_override("font_outline_color", Color.WHITE)
	l.add_theme_constant_override("outline_size", 8)
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	return l


func _ready() -> void:
	layer = 5
	process_mode = Node.PROCESS_MODE_ALWAYS
	root = Control.new()
	root.theme = GameData.ui_theme
	root.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(root)

	top_bg = Panel.new()
	var gsb := StyleBoxFlat.new()
	gsb.bg_color = Color(1, 0.99, 0.96, 0.55)
	gsb.set_corner_radius_all(26)
	gsb.border_color = Color(1, 1, 1, 0.8)
	gsb.set_border_width_all(2)
	gsb.shadow_color = Color(0, 0, 0, 0.12)
	gsb.shadow_size = 10
	top_bg.add_theme_stylebox_override("panel", gsb)
	top_bg.mouse_filter = Control.MOUSE_FILTER_IGNORE
	top_bg.position = Vector2(8, 6 + GameData.safe_margins(get_viewport())["top"])
	root.add_child(top_bg)
	var top := VBoxContainer.new()
	top.set_anchors_preset(Control.PRESET_TOP_WIDE)
	top.offset_left = 20
	top.offset_right = -20
	var safe := GameData.safe_margins(get_viewport())
	top.offset_top = 16 + safe["top"]
	top.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(top)

	top_box = top
	xp_bar = _make_bar(Color("6ec6ff"), 22)
	xp_bar.material = UK.shine(0.0, 0.6, 0.5)
	top.add_child(xp_bar)

	var row := HBoxContainer.new()
	row.mouse_filter = Control.MOUSE_FILTER_IGNORE
	top.add_child(row)
	lv_label = _label(34)
	row.add_child(lv_label)
	var sp1 := Control.new()
	sp1.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	sp1.mouse_filter = Control.MOUSE_FILTER_IGNORE
	row.add_child(sp1)
	time_label = _label(34)
	row.add_child(time_label)
	var sp2 := Control.new()
	sp2.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	sp2.mouse_filter = Control.MOUSE_FILTER_IGNORE
	row.add_child(sp2)
	var pause_btn := Button.new()
	pause_btn.text = "| |"
	pause_btn.custom_minimum_size = Vector2(70, 60)
	pause_btn.focus_mode = Control.FOCUS_NONE
	pause_btn.pressed.connect(toggle_pause)
	row.add_child(pause_btn)

	var row2 := HBoxContainer.new()
	row2.mouse_filter = Control.MOUSE_FILTER_IGNORE
	top.add_child(row2)
	kill_label = _label(26)
	row2.add_child(kill_label)
	var sp3 := Control.new()
	sp3.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	sp3.mouse_filter = Control.MOUSE_FILTER_IGNORE
	row2.add_child(sp3)
	coin_label = _label(28, Color("c98a12"))
	coin_label.pivot_offset = Vector2(60, 16)
	row2.add_child(coin_label)

	boss_box = VBoxContainer.new()
	boss_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	boss_box.visible = false
	top.add_child(boss_box)
	boss_name_label = _label(28, Color("5b6475"))
	boss_name_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	boss_box.add_child(boss_name_label)
	boss_bar = _make_bar(Color("ff6b81"), 26)
	boss_box.add_child(boss_bar)
	# 50% 지점 눈금: 여기서 보스가 화나요 (2페이즈)
	var tick := ColorRect.new()
	tick.color = Color("6b4f3f")
	tick.mouse_filter = Control.MOUSE_FILTER_IGNORE
	tick.anchor_left = 0.5
	tick.anchor_right = 0.5
	tick.anchor_bottom = 1.0
	tick.offset_left = -2
	tick.offset_right = 2
	boss_bar.add_child(tick)

	banner_label = _label(48)
	banner_label.set_anchors_preset(Control.PRESET_CENTER)
	banner_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	banner_label.anchor_left = 0.0
	banner_label.anchor_right = 1.0
	banner_label.anchor_top = 0.3
	banner_label.anchor_bottom = 0.3
	banner_label.offset_left = 0
	banner_label.offset_right = 0
	banner_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	banner_label.add_theme_constant_override("outline_size", 14)
	banner_label.modulate.a = 0.0
	root.add_child(banner_label)

	slots = SkillSlots.new()
	slots.run = run
	slots.mouse_filter = Control.MOUSE_FILTER_IGNORE
	slots.anchor_left = 0.0
	slots.anchor_right = 1.0
	slots.anchor_top = 1.0
	slots.anchor_bottom = 1.0
	slots.offset_left = 20
	slots.offset_right = -20
	slots.offset_top = -86 - safe["bottom"]
	slots.offset_bottom = -20 - safe["bottom"]
	root.add_child(slots)

	streak_label = UK.outlined_label("", 34, Color("ff6fd8"), Color.WHITE, 10)
	streak_label.anchor_left = 1.0
	streak_label.anchor_right = 1.0
	streak_label.offset_left = -260
	streak_label.offset_right = -24
	streak_label.offset_top = 210 + safe["top"]
	streak_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	streak_label.mouse_filter = Control.MOUSE_FILTER_IGNORE
	streak_label.visible = false
	root.add_child(streak_label)

	buff_label = UK.outlined_label("", 26, Color.WHITE, Color("6b4f3f"), 8)
	buff_label.offset_left = 24
	buff_label.offset_right = 420
	buff_label.mouse_filter = Control.MOUSE_FILTER_IGNORE
	buff_label.visible = false
	root.add_child(buff_label)

	coin_fly = CoinFly.new()
	coin_fly.mouse_filter = Control.MOUSE_FILTER_IGNORE
	coin_fly.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	root.add_child(coin_fly)

	edge_marks = EdgeMarks.new()
	edge_marks.run = run
	edge_marks.mouse_filter = Control.MOUSE_FILTER_IGNORE
	edge_marks.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	root.add_child(edge_marks)

	dash_btn = DashButton.new()
	dash_btn.run = run
	dash_btn.anchor_top = 1.0
	dash_btn.anchor_bottom = 1.0
	dash_btn.offset_top = -250 - safe["bottom"]
	dash_btn.offset_bottom = -130 - safe["bottom"]
	root.add_child(dash_btn)
	place_dash_button()

	flash_rect = ColorRect.new()
	flash_rect.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	flash_rect.mouse_filter = Control.MOUSE_FILTER_IGNORE
	flash_rect.color = Color(1, 1, 1, 0)
	root.add_child(flash_rect)

	_build_pause_panel()


func _build_pause_panel() -> void:
	pause_panel = ColorRect.new()
	pause_panel.color = Color(0.2, 0.15, 0.12, 0.55)
	pause_panel.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	pause_panel.visible = false
	root.add_child(pause_panel)
	var center := CenterContainer.new()
	center.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	pause_panel.add_child(center)
	var panel := PanelContainer.new()
	center.add_child(panel)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 18)
	panel.add_child(box)
	var title := _label(44)
	title.text = "잠깐 쉬는 중"
	title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	box.add_child(title)
	tip_label = _label(20, Color("3f8ac9"))
	tip_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	tip_label.custom_minimum_size = Vector2(540, 0)
	tip_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	pause_stats = _label(24, Color("c2506f"))
	pause_stats.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	box.add_child(pause_stats)
	box.add_child(tip_label)
	var hint := _label(22, Color("9a8070"))
	hint.text = "대시: Space / Shift\n이동: WASD / 방향키 / 마우스 드래그\n선택: 1·2·3 키 또는 클릭, 다시뽑기: R, 카드 제외: B\n일시정지: Esc / P"
	hint.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	box.add_child(hint)
	var ctitle := _label(30, Color("ff6fd8"))
	ctitle.text = "스킬 조합 도감"
	ctitle.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	box.add_child(ctitle)
	combo_label = RichTextLabel.new()
	combo_label.bbcode_enabled = true
	combo_label.fit_content = true
	combo_label.custom_minimum_size = Vector2(560, 0)
	combo_label.add_theme_font_size_override("normal_font_size", 21)
	combo_label.add_theme_color_override("default_color", Color("6b4f3f"))
	combo_label.mouse_filter = Control.MOUSE_FILTER_IGNORE
	# 조합 도감은 길어서 스크롤 상자에 담습니다 (작은 화면에서 버튼이 밀려나지 않게).
	var cscroll := ScrollContainer.new()
	cscroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	cscroll.custom_minimum_size = Vector2(570, 300)
	cscroll.add_child(combo_label)
	box.add_child(cscroll)
	var sbtn := Button.new()
	sbtn.text = "설정 열기"
	sbtn.custom_minimum_size = Vector2(360, 70)
	sbtn.focus_mode = Control.FOCUS_NONE
	box.add_child(sbtn)
	var sbox := VBoxContainer.new()
	sbox.visible = false
	sbox.add_theme_constant_override("separation", 10)
	box.add_child(sbox)
	Settings.build(sbox, func():
		place_dash_button()
		if run and run.atmosphere:
			run.atmosphere.apply_quality())
	sbtn.pressed.connect(func():
		sbox.visible = not sbox.visible
		cscroll.visible = not sbox.visible
		ctitle.visible = not sbox.visible
		sbtn.text = "설정 닫기" if sbox.visible else "설정 열기")
	var resume := Button.new()
	resume.text = "계속하기"
	resume.custom_minimum_size = Vector2(360, 80)
	resume.pressed.connect(toggle_pause)
	box.add_child(resume)
	var quit := Button.new()
	quit.text = "포기하고 결과 보기"
	quit.custom_minimum_size = Vector2(360, 80)
	quit.pressed.connect(func(): _ask_give_up(quit))
	box.add_child(quit)
	give_up_btn = quit


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_ESCAPE or event.keycode == KEY_P:
			if run and (run.levelup.visible or run.finished):
				return
			toggle_pause()
			get_viewport().set_input_as_handled()


func toggle_pause() -> void:
	if run and (run.levelup.visible or run.finished):
		return
	is_paused = not is_paused
	pause_panel.visible = is_paused
	_disarm_give_up()
	if is_paused:
		_refresh_combos()
		tip_label.text = "도움말: " + GameData.TIPS[randi() % GameData.TIPS.size()]
		if run:
			pause_stats.text = "%s · Lv.%d · 처치 %d · 코인 %d\n%s" % [GameData.format_time(run.time), run.level, run.kills, run.coins,
				stat_summary(run.player)]
			if not run.player.banned.is_empty():
				var names: Array[String] = []
				for id in run.player.banned:
					names.append(U.WEAPONS[id]["name"] if U.WEAPONS.has(id) else U.PASSIVES[id]["name"])
				pause_stats.text += "\n제외한 카드: " + ", ".join(names)
			if run.daily_mod != "":
				var dm: Dictionary = GameData.DAILY_MODS[run.daily_mod]
				pause_stats.text = "오늘의 도전 · %s\n%s\n%s" % [dm["name"], dm["desc"], pause_stats.text]
	pause_toggled.emit(is_paused)


## 일시정지 화면에 보여 줄 지금 능력치 요약 (빌드 확인용)
static func stat_summary(p) -> String:
	return "공격 %d%% · 쿨타임 %d%% · 치명 %d%% (×%.1f)\n범위 %d%% · 받는 피해 %+d%% · 재생 %.1f/초 · 이동 %d" % [
		roundi(p.damage_mult * 100.0), roundi(p.cooldown_mult * 100.0), roundi(p.crit_chance * 100.0), p.crit_mult,
		roundi(p.area_mult * 100.0), roundi(-p.armor * 100.0), p.regen, roundi(p.speed)]


# Two-step give up: the first press arms the button, the second confirms.
func _ask_give_up(btn: Button) -> void:
	if give_up_armed:
		_on_give_up()
		return
	give_up_armed = true
	btn.text = "정말 포기할까요? (한 번 더 누르기)"
	UK.style_button(btn, Color(0.95, 0.45, 0.4), Color(0.7, 0.25, 0.22), Color.WHITE, 22)
	get_tree().create_timer(3.0, true).timeout.connect(_disarm_give_up)


func _disarm_give_up() -> void:
	if not give_up_armed or give_up_btn == null:
		return
	give_up_armed = false
	give_up_btn.text = "포기하고 결과 보기"
	for k in ["normal", "hover", "pressed", "hover_pressed", "disabled", "focus"]:
		give_up_btn.remove_theme_stylebox_override(k)
	for k in ["font_color", "font_hover_color", "font_pressed_color", "font_focus_color", "font_hover_pressed_color"]:
		give_up_btn.remove_theme_color_override(k)


func _on_give_up() -> void:
	give_up_armed = false
	is_paused = false
	pause_panel.visible = false
	give_up.emit()


func update_info(r) -> void:
	top_bg.size = Vector2(root.size.x - 16.0, top_box.size.y + 22.0)
	xp_bar.max_value = r.xp_next
	xp_bar.value = r.xp
	lv_label.text = "Lv.%d" % r.level
	if r.mode == "endless":
		if r.boss != null:
			time_label.text = "%s · 보스전!" % GameData.format_time(r.time)
		else:
			time_label.text = "%s · 보스 %s" % [GameData.format_time(r.time), GameData.format_time(r.time_to_boss())]
	elif r.boss_spawned:
		time_label.text = GameData.format_time(r.time)
	else:
		time_label.text = "보스까지 %s" % GameData.format_time(r.time_to_boss())
	kill_label.text = "처치 %d" % r.kills
	buff_label.visible = r.buff_id != ""
	if buff_label.visible:
		buff_label.position.y = top_bg.position.y + top_bg.size.y + 8.0
		buff_label.text = "%s  %d초" % [r.BUFFS[r.buff_id][0].get_slice("! ", 1), ceili(r.buff_t)]
		buff_label.add_theme_color_override("font_color", r.BUFFS[r.buff_id][1])
	var st: int = r.streak
	streak_label.visible = st >= 10
	if streak_label.visible:
		streak_label.position.y = top_bg.position.y + top_bg.size.y + 8.0
	if st != _last_streak:
		if st >= 10:
			streak_label.text = "%d 콤보" % st
			if st / 10 != _last_streak / 10:
				streak_label.pivot_offset = streak_label.size * Vector2(1.0, 0.5)
				streak_label.scale = Vector2(1.35, 1.35)
				streak_label.create_tween().tween_property(streak_label, "scale", Vector2.ONE, 0.2)
		_last_streak = st
	coin_label.text = "코인 %d" % r.coins
	if r.boss != null and not r.boss.dead:
		boss_box.visible = true
		boss_name_label.text = r.boss.TYPES[r.boss.kind]["name"] + ("  (화남!)" if r.boss.enraged else "")
		boss_bar.max_value = r.boss.max_hp
		boss_bar.value = r.boss.hp
	else:
		boss_box.visible = false


func _refresh_combos() -> void:
	var lines: Array[String] = []
	for id in U.WEAPON_ORDER:
		var w: Dictionary = U.WEAPONS[id]
		var p: Dictionary = U.PASSIVES[w["partner"]]
		var lv: int = run.player.weapons.get(id, 0) if run else 0
		var plv: int = run.player.passives.get(w["partner"], 0) if run else 0
		var state := ""
		if run and run.player.evolved.has(id):
			state = "[color=#ff6fd8]완성![/color]"
		else:
			state = "[color=#9a8070](Lv.%d/%d, %s %s)[/color]" % [lv, w["max"], p["name"], "O" if plv > 0 else "X"]
		lines.append("%s Lv.%d + %s → [b]%s[/b] %s" % [w["name"], w["max"], p["name"], w["evo"], state])
	combo_label.text = "\n".join(lines)


## 보스 4초 전: 화면 가장자리 붉은 깜빡임 + 경고 문구
func boss_warning() -> void:
	banner("보스가 다가와요!", Color("ff5d73"))
	var tw := create_tween()
	for i in 3:
		tw.tween_callback(flash.bind(Color(1, 0.2, 0.3), 0.25))
		tw.tween_interval(0.5)


## 보스 등장 컷인: 화면을 가로지르는 띠 + 경고 줄무늬 + 보스 얼굴 + 이름·공략 한 줄
func boss_cutin(kind: String, boss_name: String, hint: String, col: Color) -> void:
	var c := BossCutin.new()
	c.kind = kind
	c.boss_name = boss_name
	c.hint = hint
	c.col = col
	c.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	c.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(c)


class BossCutin extends Control:
	const EnemyArt := preload("res://scripts/run/enemy_art.gd")
	const Enemy := preload("res://scripts/run/enemy.gd")
	var kind := "boss"
	var boss_name := ""
	var hint := ""
	var col := Color.WHITE
	var t := 0.0
	var art: Node2D
	const LIFE := 2.2

	func _ready() -> void:
		art = EnemyArt.new()
		art.kind = kind
		art.radius = 70.0
		art.color = col
		art.is_boss = true
		art.baking = true
		art.set_process(false)
		add_child(art)

	func _process(delta: float) -> void:
		t += delta
		if t >= LIFE:
			queue_free()
			return
		queue_redraw()

	func _ease_in(k: float) -> float:
		return 1.0 - pow(1.0 - clampf(k, 0.0, 1.0), 3.0)

	func _draw() -> void:
		var w := size.x
		var cy := size.y * 0.42
		var h := 230.0
		var k_in := _ease_in(t / 0.25)
		var k_out := clampf((t - (LIFE - 0.3)) / 0.3, 0.0, 1.0)
		var hh := h * 0.5 * k_in * (1.0 - k_out)
		draw_rect(Rect2(0, 0, w, size.y), Color(0.05, 0.02, 0.08, 0.35 * (1.0 - k_out)))
		# 띠
		draw_rect(Rect2(0, cy - hh, w, hh * 2.0), Color(col.darkened(0.55), 0.92))
		draw_rect(Rect2(0, cy - hh, w, 6), Color(1, 0.85, 0.3, 0.9))
		draw_rect(Rect2(0, cy + hh - 6, w, 6), Color(1, 0.85, 0.3, 0.9))
		# 경고 줄무늬 (위·아래로 흐름)
		var sw := 34.0
		var off := fmod(t * 180.0, sw * 2.0)
		for side in [-1.0, 1.0]:
			var y0: float = cy + side * (hh + 6.0) - (26.0 if side < 0 else 0.0)
			if hh < 10.0:
				continue
			draw_rect(Rect2(0, y0, w, 26), Color(0.12, 0.1, 0.1, 0.9 * (1.0 - k_out)))
			var x: float = -sw * 2.0 + off * side
			while x < w + sw:
				draw_colored_polygon(PackedVector2Array([Vector2(x, y0 + 26), Vector2(x + sw, y0 + 26), Vector2(x + sw * 2.0, y0), Vector2(x + sw, y0)]),
					Color(1, 0.8, 0.2, 0.95 * (1.0 - k_out)))
				x += sw * 2.0
		if hh < 40.0:
			art.visible = false
			return
		# 보스 얼굴: 왼쪽에서 미끄러져 들어옴
		art.visible = true
		var slide := _ease_in((t - 0.1) / 0.35)
		art.position = Vector2(lerpf(-150.0, 150.0, slide), cy + 10.0)
		art.scale = Vector2.ONE * (1.0 + 0.04 * sin(t * 10.0))
		art.anim_t = t
		art.queue_redraw()
		var f: Font = GameData.font
		if f == null:
			return
		var tx := lerpf(w + 50.0, 270.0, _ease_in((t - 0.15) / 0.35))
		draw_string_outline(f, Vector2(tx, cy - 40), "WARNING", HORIZONTAL_ALIGNMENT_LEFT, -1, 30, 8, Color(0.1, 0.05, 0.05))
		draw_string(f, Vector2(tx, cy - 40), "WARNING", HORIZONTAL_ALIGNMENT_LEFT, -1, 30, Color("ff5d73"))
		draw_string_outline(f, Vector2(tx, cy + 22), boss_name, HORIZONTAL_ALIGNMENT_LEFT, -1, 56, 14, Color(0.15, 0.08, 0.05))
		draw_string(f, Vector2(tx, cy + 22), boss_name, HORIZONTAL_ALIGNMENT_LEFT, -1, 56, Color.WHITE)
		draw_string(f, Vector2(tx, cy + 70), hint, HORIZONTAL_ALIGNMENT_LEFT, w - tx - 20.0, 24, Color(1, 0.93, 0.75))


func flash(col: Color, strength: float = 0.7) -> void:
	flash_rect.color = Color(col, strength)
	var tw := create_tween()
	tw.tween_property(flash_rect, "color:a", 0.0, 0.45).set_ease(Tween.EASE_OUT)


## 왼손 모드면 왼쪽 아래, 아니면 오른쪽 아래
func place_dash_button() -> void:
	var left: bool = GameData.left_hand
	dash_btn.anchor_left = 0.0 if left else 1.0
	dash_btn.anchor_right = 0.0 if left else 1.0
	dash_btn.offset_left = 30 if left else -150
	dash_btn.offset_right = 150 if left else -30


## world_pos: 코인을 주운 월드 좌표. 화면 좌표로 바꿔 코인 숫자 쪽으로 날립니다.
func fly_coin(world_pos: Vector2) -> void:
	if run == null or GameData.gfx_quality == 0:
		return
	var half := root.size / 2.0
	var from: Vector2 = world_pos - run.camera.position + half
	var to := coin_label.get_global_rect().get_center()
	coin_fly.add(from, to)


func pulse_coins() -> void:
	coin_label.scale = Vector2(1.25, 1.25)
	var tw := create_tween()
	tw.tween_property(coin_label, "scale", Vector2.ONE, 0.15)


func banner(text: String, col: Color) -> void:
	banner_label.text = text
	banner_label.add_theme_color_override("font_color", col.darkened(0.25))
	if banner_tween:
		banner_tween.kill()
	banner_label.modulate.a = 0.0
	banner_label.scale = Vector2(0.7, 0.7)
	banner_label.pivot_offset = Vector2(banner_label.size.x / 2.0, 30)
	banner_tween = create_tween()
	banner_tween.set_parallel(true)
	banner_tween.tween_property(banner_label, "modulate:a", 1.0, 0.2)
	banner_tween.tween_property(banner_label, "scale", Vector2.ONE, 0.25).set_trans(Tween.TRANS_BACK).set_ease(Tween.EASE_OUT)
	banner_tween.chain().tween_interval(1.4)
	banner_tween.chain().tween_property(banner_label, "modulate:a", 0.0, 0.4)
