## 모든 화면이 같이 쓰는 색과 단추·목록·막대 모양. assets/ui_theme.tres로 구워 두고(project.godot gui/theme/custom) 모든 창이 그대로 받는다.
## 모양을 고친 뒤: godot --headless --path . res://tools/gen_ui_theme.tscn
class_name UiTheme
extends RefCounted

const ACCENT := Color("e8b04a")
const INK := Color(0.93, 0.93, 0.91)
const SOFT := Color(0.72, 0.73, 0.73)
const FAINT := Color(0.52, 0.53, 0.54)
const GOOD := Color("9ccf6b")
const BAD := Color("ef7a62")
const PANEL := Color(0.075, 0.082, 0.088, 0.94)
const EDGE := Color(0.45, 0.46, 0.46, 0.35)
const CELL := Color(1, 1, 1, 0.055)


static func box(bg: Color, radius := 3, margin := Vector2(12, 6), edge := Color.TRANSPARENT, width := 0) -> StyleBoxFlat:
	var b := StyleBoxFlat.new()
	b.bg_color = bg
	b.set_corner_radius_all(radius)
	b.content_margin_left = margin.x
	b.content_margin_right = margin.x
	b.content_margin_top = margin.y
	b.content_margin_bottom = margin.y
	if width > 0:
		b.border_color = edge
		b.set_border_width_all(width)
	return b


## 왼쪽에 색 띠가 있는 바탕(고른 줄, 목표·상태 칸).
static func strip(bg: Color, edge: Color, margin := Vector2(12, 6), width := 3) -> StyleBoxFlat:
	var b := box(bg, 2, margin)
	b.border_color = edge
	b.border_width_left = width
	return b


static func build() -> Theme:
	var t := Theme.new()
	t.default_font_size = 16
	_buttons(t, "Button", box(CELL), box(Color(1, 1, 1, 0.13)), box(Color(ACCENT, 0.28)), box(Color(1, 1, 1, 0.025)))
	_buttons(t, "OptionButton", box(CELL), box(Color(1, 1, 1, 0.13)), box(Color(ACCENT, 0.28)), box(Color(1, 1, 1, 0.025)))
	# 큰 메뉴 줄: 바탕 없이 글자만, 가리키면 왼쪽에 색 띠
	t.add_type("MenuEntry")
	t.set_type_variation("MenuEntry", "Button")
	var on := strip(Color(1, 1, 1, 0.1), ACCENT, Vector2(18, 8), 4)
	_buttons(t, "MenuEntry", strip(Color(0, 0, 0, 0.28), Color.TRANSPARENT, Vector2(18, 8), 4), on, on, strip(Color(0, 0, 0, 0.16), Color.TRANSPARENT, Vector2(18, 8), 4))
	t.set_stylebox("focus", "MenuEntry", on)
	t.set_font_size("font_size", "MenuEntry", 21)
	# 가장 중요한 단추
	t.add_type("PrimaryButton")
	t.set_type_variation("PrimaryButton", "Button")
	_buttons(t, "PrimaryButton", box(Color(ACCENT, 0.85)), box(ACCENT.lightened(0.15)), box(ACCENT.darkened(0.2)), box(Color(1, 1, 1, 0.04)))
	for c in ["font_color", "font_hover_color", "font_pressed_color", "font_focus_color", "font_hover_pressed_color"]:
		t.set_color(c, "PrimaryButton", Color(0.1, 0.085, 0.05))
	# 창 위쪽의 갈래 단추: 고르면 아래에 색 줄
	t.add_type("TabButton")
	t.set_type_variation("TabButton", "Button")
	var tab := box(Color.TRANSPARENT, 0, Vector2(14, 7))
	var tab_on := box(Color(1, 1, 1, 0.07), 0, Vector2(14, 7), ACCENT, 1)
	tab_on.set_border_width_all(0)
	tab_on.border_width_bottom = 3
	_buttons(t, "TabButton", tab, box(Color(1, 1, 1, 0.07), 0, Vector2(14, 7)), tab_on, tab)
	t.set_stylebox("hover_pressed", "TabButton", tab_on)
	t.set_color("font_color", "TabButton", SOFT)
	t.set_color("font_pressed_color", "TabButton", INK)
	# 켬·끔 칸
	_buttons(t, "CheckBox", box(Color.TRANSPARENT, 3, Vector2(4, 3)), box(Color(1, 1, 1, 0.06), 3, Vector2(4, 3)), box(Color.TRANSPARENT, 3, Vector2(4, 3)), box(Color.TRANSPARENT, 3, Vector2(4, 3)))
	for pair: Array in [["unchecked", false], ["checked", true], ["unchecked_disabled", false], ["checked_disabled", true]]:
		t.set_icon(pair[0], "CheckBox", _check_icon(pair[1]))
	# 막대
	t.set_stylebox("slider", "HSlider", _thin(Color(1, 1, 1, 0.14)))
	t.set_stylebox("grabber_area", "HSlider", _thin(Color(ACCENT, 0.8)))
	t.set_stylebox("grabber_area_highlight", "HSlider", _thin(ACCENT))
	t.set_stylebox("background", "ProgressBar", box(Color(1, 1, 1, 0.12), 2, Vector2.ZERO))
	t.set_stylebox("fill", "ProgressBar", box(Color(ACCENT, 0.9), 2, Vector2.ZERO))
	for bar in ["VScrollBar", "HScrollBar"]:
		t.set_stylebox("scroll", bar, box(Color(1, 1, 1, 0.05), 3, Vector2(4, 4)))
		t.set_stylebox("grabber", bar, box(Color(1, 1, 1, 0.24), 3, Vector2(4, 4)))
		t.set_stylebox("grabber_highlight", bar, box(Color(1, 1, 1, 0.4), 3, Vector2(4, 4)))
		t.set_stylebox("grabber_pressed", bar, box(ACCENT, 3, Vector2(4, 4)))
	# 창·목록·글 칸
	t.set_stylebox("panel", "PanelContainer", box(PANEL, 4, Vector2(14, 12), EDGE, 1))
	t.set_stylebox("panel", "ItemList", box(Color(0, 0, 0, 0.22), 3, Vector2(6, 6)))
	t.set_stylebox("focus", "ItemList", box(Color.TRANSPARENT, 3, Vector2(6, 6), Color(ACCENT, 0.35), 1))
	var pick := box(Color(ACCENT, 0.26), 2, Vector2(4, 2), Color(ACCENT, 0.7), 1)
	for s in ["selected", "selected_focus", "hovered_selected", "hovered_selected_focus"]:
		t.set_stylebox(s, "ItemList", pick)
	t.set_stylebox("hovered", "ItemList", box(Color(1, 1, 1, 0.08), 2, Vector2(4, 2)))
	t.set_stylebox("cursor", "ItemList", box(Color.TRANSPARENT, 2, Vector2(4, 2), Color(ACCENT, 0.7), 1))
	t.set_stylebox("cursor_unfocused", "ItemList", StyleBoxEmpty.new())
	t.set_color("guide_color", "ItemList", Color(1, 1, 1, 0.05))
	t.set_color("font_selected_color", "ItemList", Color.WHITE)
	t.set_stylebox("normal", "LineEdit", box(Color(0, 0, 0, 0.35), 3, Vector2(10, 6), EDGE, 1))
	t.set_stylebox("focus", "LineEdit", box(Color.TRANSPARENT, 3, Vector2(10, 6), ACCENT, 1))
	t.set_stylebox("panel", "PopupMenu", box(Color(0.1, 0.11, 0.115, 0.98), 3, Vector2(6, 6), EDGE, 1))
	t.set_stylebox("hover", "PopupMenu", box(Color(ACCENT, 0.28), 2, Vector2(6, 2)))
	t.set_stylebox("panel", "TooltipPanel", box(Color(0.05, 0.055, 0.06, 0.96), 3, Vector2(10, 6), EDGE, 1))
	t.set_font_size("font_size", "TooltipLabel", 15)
	return t


static func _buttons(t: Theme, type: String, normal: StyleBox, hover: StyleBox, pressed: StyleBox, off: StyleBox) -> void:
	t.set_stylebox("normal", type, normal)
	t.set_stylebox("hover", type, hover)
	t.set_stylebox("pressed", type, pressed)
	t.set_stylebox("hover_pressed", type, pressed)
	t.set_stylebox("disabled", type, off)
	t.set_stylebox("focus", type, box(Color.TRANSPARENT, 3, Vector2(12, 6), ACCENT, 2))
	t.set_color("font_color", type, INK)
	for c in ["font_hover_color", "font_focus_color", "font_pressed_color", "font_hover_pressed_color"]:
		t.set_color(c, type, Color.WHITE)
	t.set_color("font_disabled_color", type, FAINT)


static func _thin(c: Color) -> StyleBoxFlat:
	return box(c, 2, Vector2(3, 3))


## 20×20 네모. 켜면 색을 채우고 체크를 그린다(기본 그림은 끈 칸이 어두운 창에서 안 보인다).
static func _check_icon(on: bool) -> ImageTexture:
	var img := Image.create(20, 20, false, Image.FORMAT_RGBA8)
	var edge := ACCENT if on else Color(0.72, 0.73, 0.73, 0.9)
	img.fill_rect(Rect2i(1, 1, 18, 18), edge)
	if not on:
		img.fill_rect(Rect2i(3, 3, 14, 14), Color(0.06, 0.065, 0.07, 1.0))
	else:
		for i in 10:  # 짧은 획 3칸 + 긴 획 7칸
			var at := Vector2i(5 + i, 10 + i if i < 3 else 14 - i + 1)
			img.fill_rect(Rect2i(at.x, at.y - 1, 2, 3), Color(0.1, 0.085, 0.05))
	return ImageTexture.create_from_image(img)


static func title(msgid: String, px := 24) -> Label:
	var l := Label.new()
	L.set_text(l, msgid)
	l.add_theme_font_size_override("font_size", px)
	return l


## 단추 하나(누르면 딸깍). variation은 위의 MenuEntry·PrimaryButton·TabButton.
static func button(msgid: String, cb: Callable, variation := "", size := Vector2(0, 38)) -> Button:
	var b := Button.new()
	if not variation.is_empty():
		b.theme_type_variation = variation
	b.custom_minimum_size = size
	L.set_text(b, msgid)
	b.pressed.connect(func() -> void:
		Sfx.play_ui("ui_click")
		cb.call())
	return b


## 유닉스 초 → 이 컴퓨터 시각 "2026-12-23 07:14".
static func local_time(unix: int) -> String:
	var bias := int(Time.get_time_zone_from_system().get("bias", 0)) * 60
	return Time.get_datetime_string_from_unix_time(unix + bias, true).left(16)


## "3시간 12분"
static func span(sec: float) -> String:
	var m := int(sec / 60.0)
	return L.t("%d시간 %d분") % [m / 60, m % 60] if m >= 60 else L.t("%d분") % m
