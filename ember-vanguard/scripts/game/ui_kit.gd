class_name UiKit
extends RefCounted
## 1회차: UI 테마. 그라데이션·테두리·광택이 들어간 박스 텍스처를 코드로 그려서 9분할 스타일박스로 쓴다.

static var _box_cache := {}
static var _icon_cache := {}
static var _theme: Theme

const INK := Color(0.04, 0.03, 0.08)
const GOLD := Color("ffd36b")
const EMBER := Color("ff8a3d")
const TEXT := Color("f4f1ff")
const SUBTEXT := Color("aab0d0")


## 둥근 사각형 + 세로 그라데이션 + 테두리 + 위쪽 광택선. 안티앨리어싱 처리.
static func box_image(sz: int, radius: float, top: Color, bottom: Color, border: Color, border_w: float,
		gloss := 0.18, border_bottom := Color(0, 0, 0, 0)) -> Image:
	var img := Image.create(sz, sz, false, Image.FORMAT_RGBA8)
	var bb := border_bottom if border_bottom.a > 0 else border
	for y in sz:
		var ty := float(y) / (sz - 1)
		var fill := top.lerp(bottom, ty)
		var bcol := border.lerp(bb, ty)
		for x in sz:
			var px := x + 0.5
			var py := y + 0.5
			# 둥근 사각형까지의 부호 거리
			var cx := clampf(px, radius, sz - radius)
			var cy := clampf(py, radius, sz - radius)
			var d := Vector2(px - cx, py - cy).length() - radius   # <0 내부
			var cover := clampf(0.5 - d, 0.0, 1.0)
			if cover <= 0.0:
				continue
			var col := fill
			# 위쪽 광택 (안쪽 상단 40%)
			if gloss > 0 and ty < 0.45:
				col = col.lerp(Color(1, 1, 1, col.a), gloss * (1.0 - ty / 0.45))
			# 테두리
			var inner := -d
			if border_w > 0:
				var bmix := clampf(border_w + 0.5 - inner, 0.0, 1.0)
				col = col.lerp(bcol, bmix * bcol.a) if bcol.a < 1 else col.lerp(Color(bcol.r, bcol.g, bcol.b, 1), bmix)
				# 테두리 바로 안쪽 하이라이트 1px
				if ty < 0.5:
					var hl := clampf(1.0 - absf(inner - border_w - 1.0), 0.0, 1.0) * 0.25 * (1.0 - ty * 2.0)
					col = col.lerp(Color.WHITE, hl)
			col.a *= cover
			img.set_pixel(x, y, col)
	return img


static func box(key: String, top: Color, bottom: Color, border: Color, radius := 14.0, border_w := 2.0,
		gloss := 0.18, content := Vector4(16, 10, 16, 10), border_bottom := Color(0, 0, 0, 0)) -> StyleBoxTexture:
	if _box_cache.has(key):
		return _box_cache[key]
	var sz := int(radius * 2 + 24)
	var tex := ImageTexture.create_from_image(box_image(sz, radius, top, bottom, border, border_w, gloss, border_bottom))
	var sb := StyleBoxTexture.new()
	sb.texture = tex
	var m := radius + border_w + 1
	sb.texture_margin_left = m
	sb.texture_margin_right = m
	sb.texture_margin_top = m
	sb.texture_margin_bottom = m
	sb.content_margin_left = content.x
	sb.content_margin_top = content.y
	sb.content_margin_right = content.z
	sb.content_margin_bottom = content.w
	_box_cache[key] = sb
	return sb


## 도트 아이콘을 정수배 확대한 텍스처.
static func icon(name: String, scale := 3) -> Texture2D:
	var key := "%s@%d" % [name, scale]
	if _icon_cache.has(key):
		return _icon_cache[key]
	var t := Art.tex("icon_" + name)
	var img := t.get_image()
	if img.is_compressed():
		img.decompress()
	img.resize(16 * scale, 16 * scale, Image.INTERPOLATE_LANCZOS)
	var out := ImageTexture.create_from_image(img)
	_icon_cache[key] = out
	return out


static func rarity_card(rar: int) -> StyleBoxTexture:
	var c: Color = GC.RARITY_COLORS[rar]
	var top := Color("232947").lerp(c, 0.10)
	var bottom := Color("141830").lerp(c, 0.04)
	return box("card_r%d" % rar, top, bottom, c.lerp(Color.WHITE, 0.15), 16, 3, 0.10, Vector4(14, 12, 14, 12), c.darkened(0.45))


static func _button_set(th: Theme, type: StringName, top: Color, bottom: Color, border: Color, font_col := Color.WHITE, radius := 16.0) -> void:
	if type != &"Button":
		th.set_type_variation(type, &"Button")
	th.set_stylebox("normal", type, box(type + "_n", top, bottom, border, radius, 2, 0.22, Vector4(14, 8, 14, 10), border.darkened(0.35)))
	th.set_stylebox("hover", type, box(type + "_h", top.lightened(0.12), bottom.lightened(0.1), border.lightened(0.2), radius, 2, 0.26, Vector4(14, 8, 14, 10)))
	th.set_stylebox("pressed", type, box(type + "_p", bottom.darkened(0.1), top.darkened(0.15), border.darkened(0.2), radius, 2, 0.0, Vector4(14, 11, 14, 7)))
	var dis_top := Color(top.v * 0.35, top.v * 0.35, top.v * 0.42)
	th.set_stylebox("disabled", type, box(type + "_d", dis_top, dis_top.darkened(0.25), Color(0.35, 0.36, 0.45), radius, 2, 0.08, Vector4(14, 8, 14, 10)))
	th.set_stylebox("focus", type, StyleBoxEmpty.new())
	th.set_color("font_color", type, font_col)
	th.set_color("font_hover_color", type, font_col)
	th.set_color("font_pressed_color", type, font_col.darkened(0.1))
	th.set_color("font_disabled_color", type, Color(0.6, 0.62, 0.72))
	th.set_color("font_outline_color", type, INK)
	th.set_constant("outline_size", type, 5)
	th.set_font("font", type, Art.font(true))


static func theme() -> Theme:
	if _theme != null:
		return _theme
	var th := Theme.new()
	th.default_font = Art.font()
	th.default_font_size = 22
	th.set_color("font_color", "Label", TEXT)

	_button_set(th, &"Button", Color("4a5687"), Color("2b3260"), Color("8a9ad8"))
	_button_set(th, &"SmallButton", Color("46588f"), Color("27305e"), Color("7f93d6"))
	th.set_font_size("font_size", &"SmallButton", 19)
	_button_set(th, &"PrimaryButton", Color("ffb24a"), Color("e3541c"), Color("ffe08a"))
	th.set_font_size("font_size", &"PrimaryButton", 23)
	_button_set(th, &"GemButton", Color("9a6bff"), Color("4a2bc0"), Color("d8c4ff"))
	th.set_font_size("font_size", &"GemButton", 23)
	_button_set(th, &"DangerButton", Color("ff6a6a"), Color("a81c2e"), Color("ffc0c0"))
	_button_set(th, &"AdButton", Color("4fe0a0"), Color("138a5a"), Color("b8ffd8"))
	th.set_font_size("font_size", &"AdButton", 20)

	# 탭 버튼: 평소 어둡게, 눌림(선택) 상태는 금빛 테두리 + 밝은 배경
	th.set_type_variation(&"TabButton", &"Button")
	var tab_n := box("tab_n", Color("1b2040"), Color("0f1228"), Color("2c3364"), 0, 1, 0.06, Vector4(4, 8, 4, 6))
	var tab_p := box("tab_p", Color("3b3a6e"), Color("1d1d44"), GOLD, 14, 3, 0.25, Vector4(4, 8, 4, 6), EMBER)
	th.set_stylebox("normal", &"TabButton", tab_n)
	th.set_stylebox("hover", &"TabButton", box("tab_h", Color("262c58"), Color("151938"), Color("3c4480"), 0, 1, 0.1, Vector4(4, 8, 4, 6)))
	th.set_stylebox("pressed", &"TabButton", tab_p)
	th.set_stylebox("hover_pressed", &"TabButton", tab_p)
	th.set_stylebox("focus", &"TabButton", StyleBoxEmpty.new())
	th.set_color("font_color", &"TabButton", SUBTEXT)
	th.set_color("font_pressed_color", &"TabButton", GOLD)
	th.set_color("font_hover_pressed_color", &"TabButton", GOLD)
	th.set_color("font_hover_color", &"TabButton", TEXT)
	th.set_color("font_outline_color", &"TabButton", INK)
	th.set_constant("outline_size", &"TabButton", 4)
	th.set_constant("icon_max_width", &"TabButton", 48)
	th.set_font("font", &"TabButton", Art.font(true))
	th.set_font_size("font_size", &"TabButton", 18)

	# 패널
	th.set_type_variation(&"Card", &"PanelContainer")
	th.set_stylebox("panel", &"Card", box("card", Color("242a4a"), Color("151932"), Color("3d4680"), 16, 2, 0.10, Vector4(14, 12, 14, 12)))
	th.set_type_variation(&"TopBar", &"PanelContainer")
	th.set_stylebox("panel", &"TopBar", box("topbar", Color("2a2350"), Color("110f26"), Color("6a5aa8"), 0, 2, 0.12, Vector4(14, 8, 14, 8), EMBER))
	th.set_type_variation(&"MenuPanel", &"PanelContainer")
	th.set_stylebox("panel", &"MenuPanel", box("menu", Color("1a1d3a"), Color("0c0e22"), Color("ff9a4a"), 22, 2, 0.04, Vector4(14, 14, 14, 10), Color("2a2f5a")))
	th.set_type_variation(&"DialogPanel", &"PanelContainer")
	th.set_stylebox("panel", &"DialogPanel", box("popup", Color("332a60"), Color("15122e"), GOLD, 22, 4, 0.14, Vector4(26, 22, 26, 22), EMBER))
	th.set_type_variation(&"Pill", &"PanelContainer")
	th.set_stylebox("panel", &"Pill", box("pill", Color("0d0b1e"), Color("1c1838"), Color("4e4690"), 18, 2, 0.0, Vector4(8, 2, 14, 2)))
	th.set_type_variation(&"Chip", &"PanelContainer")
	th.set_stylebox("panel", &"Chip", box("chip", Color("3a2f70"), Color("231c4c"), Color("7c6ad0"), 12, 2, 0.15, Vector4(10, 2, 10, 2)))
	th.set_type_variation(&"Banner", &"PanelContainer")
	th.set_stylebox("panel", &"Banner", box("banner", Color("5a2a18"), Color("2a1010"), EMBER, 14, 2, 0.18, Vector4(16, 6, 16, 6)))
	th.set_type_variation(&"Toast", &"Label")
	th.set_stylebox("normal", &"Toast", box("toast", Color(0.12, 0.1, 0.25, 0.95), Color(0.06, 0.05, 0.14, 0.95), GOLD, 18, 2, 0.1, Vector4(18, 10, 18, 12)))
	th.set_font("font", &"Toast", Art.font(true))

	# 진행 막대
	th.set_stylebox("background", "ProgressBar", box("pb_bg", Color(0, 0, 0, 0.7), Color(0.08, 0.06, 0.16, 0.8), Color(0, 0, 0, 0.9), 8, 2, 0.0, Vector4.ZERO))
	th.set_stylebox("fill", "ProgressBar", box("pb_fill", Color("ffd36b"), Color("ff7a2a"), Color(0, 0, 0, 0), 8, 0, 0.35, Vector4.ZERO))

	# 스크롤바 얇게
	var grab := box("grab", Color(1, 0.8, 0.5, 0.5), Color(1, 0.6, 0.3, 0.5), Color(0, 0, 0, 0), 4, 0, 0, Vector4(3, 3, 3, 3))
	th.set_stylebox("grabber", "VScrollBar", grab)
	th.set_stylebox("grabber_highlight", "VScrollBar", grab)
	th.set_stylebox("grabber_pressed", "VScrollBar", grab)
	var sbg := StyleBoxFlat.new()
	sbg.bg_color = Color(0, 0, 0, 0.2)
	sbg.content_margin_left = 3
	sbg.content_margin_right = 3
	th.set_stylebox("scroll", "VScrollBar", sbg)

	th.set_color("font_color", "CheckButton", TEXT)
	th.set_font("font", "CheckButton", Art.font(true))
	_theme = th
	return th


## 막대 색 지정용 (빨강 HP, 초록 파티 등)
static func bar_fill(key: String, top: Color, bottom: Color) -> StyleBoxTexture:
	return box("fill_" + key, top, bottom, Color(0, 0, 0, 0), 8, 0, 0.35, Vector4.ZERO)
