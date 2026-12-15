extends RefCounted
## UI 꾸미기 도구 모음: 입체 버튼, 반짝 지나가는 빛, 하늘 배경, 회전 햇살 셰이더, 아이콘 그리기.
## 이미지 파일 없이 셰이더·도형으로만 만듭니다.

const D := preload("res://scripts/ui/ui_draw.gd")
const BROWN := Color("6b4f3f")

## 화면을 비스듬히 훑고 지나가는 빛 (버튼·카드·글자 공용). 화면 좌표 기준이라 크기 정보가 필요 없습니다.
const SHINE := """
shader_type canvas_item;
uniform float speed = 0.35;
uniform float width = 0.07;
uniform float strength = 0.5;
uniform float offset = 0.0;
void fragment() {
	vec4 c = texture(TEXTURE, UV) * COLOR;
	float x = SCREEN_UV.x + SCREEN_UV.y * 0.45;
	float ph = fract(TIME * speed + offset) * 2.6 - 0.6;
	float band = 1.0 - smoothstep(0.0, width, abs(x - ph));
	float lum = dot(c.rgb, vec3(0.299, 0.587, 0.114));
	c.rgb = mix(c.rgb, vec3(1.0), band * strength * smoothstep(0.25, 0.75, lum));
	COLOR = c;
}
"""

## 메뉴 하늘: 세로 그라데이션 + 위에서 퍼지는 햇살 + 떠오르는 빛망울(보케)
const SKY := """
shader_type canvas_item;
uniform vec4 top_col : source_color = vec4(0.75, 0.91, 1.0, 1.0);
uniform vec4 bottom_col : source_color = vec4(0.91, 0.98, 0.85, 1.0);
uniform vec4 glow_col : source_color = vec4(1.0, 1.0, 0.9, 0.35);
uniform float aspect = 0.5625;
float h1(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float bokeh(vec2 uv, float scale, float spd, float seed) {
	vec2 g = vec2(uv.x * scale, uv.y * scale / aspect + TIME * spd);
	vec2 id = floor(g);
	vec2 f = fract(g) - 0.5;
	float r = h1(id + seed);
	if (r < 0.55) return 0.0;
	vec2 off = vec2(h1(id + seed + 1.3) - 0.5, h1(id + seed + 2.7) - 0.5) * 0.5;
	f.x += sin(TIME * 0.6 + r * 6.28) * 0.08;
	float rad = 0.12 + 0.18 * h1(id + seed + 4.1);
	float d = length(f - off);
	float tw = 0.6 + 0.4 * sin(TIME * 1.5 + r * 30.0);
	return (smoothstep(rad, rad * 0.55, d) * 0.6 + smoothstep(rad, rad * 0.9, d) * 0.4) * tw;
}
void fragment() {
	vec2 uv = UV;
	vec3 col = mix(top_col.rgb, bottom_col.rgb, smoothstep(0.0, 1.0, uv.y));
	vec2 d = uv - vec2(0.5, -0.05);
	d.y /= aspect;
	float ang = atan(d.y, d.x);
	float rays = pow(0.5 + 0.5 * sin(ang * 16.0 + TIME * 0.25), 3.0);
	float fall = smoothstep(1.6, 0.0, length(d));
	col = mix(col, glow_col.rgb, rays * fall * glow_col.a);
	col = mix(col, glow_col.rgb, fall * fall * 0.35 * glow_col.a);
	float b = bokeh(uv, 5.0, -0.08, 0.0) * 0.22 + bokeh(uv, 9.0, -0.14, 17.0) * 0.14;
	col = mix(col, vec3(1.0), b);
	COLOR = vec4(col, 1.0);
}
"""

## 가운데서 빙글빙글 도는 햇살 (결과·레벨업 화면 뒤)
const SUNBURST := """
shader_type canvas_item;
uniform vec4 ray_col : source_color = vec4(1.0, 0.85, 0.4, 0.5);
uniform vec2 center = vec2(0.5, 0.3);
uniform float aspect = 0.5625;
uniform float rays = 12.0;
uniform float spin = 0.15;
uniform float radius = 0.9;
void fragment() {
	vec2 d = UV - center;
	d.y /= aspect;
	float ang = atan(d.y, d.x) + TIME * spin;
	float r = length(d);
	float k = smoothstep(0.35, 0.6, 0.5 + 0.5 * sin(ang * rays));
	float fade = smoothstep(radius, 0.0, r);
	float core = smoothstep(0.35, 0.0, r);
	COLOR = vec4(ray_col.rgb, (k * fade * 0.8 + core * 0.6) * ray_col.a);
}
"""

static var _cache := {}


## 한글은 글자 단위로 줄이 바뀌어 한 글자만 다음 줄로 넘어가곤 합니다.
## 띄어쓰기 단위로 max_chars 글자 안쪽에서 직접 줄을 나눕니다 (원래 줄바꿈은 유지).
static func wrap_ko(text: String, max_chars: int) -> String:
	var out: Array[String] = []
	for para in text.split("\n"):
		var line := ""
		for w in para.split(" "):
			if line != "" and line.length() + 1 + w.length() > max_chars:
				out.append(line)
				line = w
			else:
				line = w if line == "" else line + " " + w
		out.append(line)
	return "\n".join(out)


static func shader(code: String) -> Shader:
	if not _cache.has(code):
		var s := Shader.new()
		s.code = code
		_cache[code] = s
	return _cache[code]


static func material(code: String, params: Dictionary = {}) -> ShaderMaterial:
	var m := ShaderMaterial.new()
	m.shader = shader(code)
	for k in params:
		m.set_shader_parameter(k, params[k])
	return m


static func shine(offset: float = 0.0, strength: float = 0.5, speed: float = 0.35) -> ShaderMaterial:
	return material(SHINE, {"offset": offset, "strength": strength, "speed": speed})


## 입체감 있는 둥근 상자: 아래 테두리를 두껍게 해서 눌리는 버튼처럼 보이게
static func chunky(bg: Color, border: Color = BROWN, radius: int = 26, bottom: int = 10, shadow: bool = true) -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = bg
	sb.border_color = border
	sb.set_border_width_all(4)
	sb.border_width_bottom = bottom
	sb.set_corner_radius_all(radius)
	sb.content_margin_left = 18
	sb.content_margin_right = 18
	sb.content_margin_top = 10
	sb.content_margin_bottom = 10 + bottom - 4
	sb.anti_aliasing = true
	if shadow:
		sb.shadow_color = Color(0.25, 0.15, 0.1, 0.22)
		sb.shadow_size = 10
		sb.shadow_offset = Vector2(0, 6)
	return sb


## 버튼 한 개를 색 테마로 꾸밉니다. 누르면 아래로 꾹 들어가는 느낌.
static func style_button(btn: Button, bg: Color, border: Color = BROWN, font_col: Color = BROWN, radius: int = 26) -> void:
	var n := chunky(bg, border, radius)
	var h := chunky(bg.lightened(0.12), border, radius)
	var p := chunky(bg.darkened(0.06), border, radius, 4)
	p.content_margin_top = 16
	p.shadow_size = 4
	p.shadow_offset = Vector2(0, 2)
	var d := chunky(Color(bg.lerp(Color("e9e2d8"), 0.7)), Color(border, 0.45), radius, 6, false)
	btn.add_theme_stylebox_override("normal", n)
	btn.add_theme_stylebox_override("hover", h)
	btn.add_theme_stylebox_override("pressed", p)
	btn.add_theme_stylebox_override("hover_pressed", p)
	btn.add_theme_stylebox_override("disabled", d)
	btn.add_theme_stylebox_override("focus", StyleBoxEmpty.new())
	for k in ["font_color", "font_hover_color", "font_pressed_color", "font_focus_color", "font_hover_pressed_color"]:
		btn.add_theme_color_override(k, font_col)
	btn.add_theme_color_override("font_disabled_color", Color(font_col, 0.45))


## 반투명 유리 느낌 패널
static func glass(alpha: float = 0.78, radius: int = 28, border: Color = Color(1, 1, 1, 0.9)) -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(1, 0.99, 0.96, alpha)
	sb.border_color = border
	sb.set_border_width_all(3)
	sb.set_corner_radius_all(radius)
	sb.shadow_color = Color(0.2, 0.12, 0.1, 0.18)
	sb.shadow_size = 14
	sb.shadow_offset = Vector2(0, 6)
	sb.content_margin_left = 20
	sb.content_margin_right = 20
	sb.content_margin_top = 14
	sb.content_margin_bottom = 14
	sb.anti_aliasing = true
	return sb


static func outlined_label(text: String, size: int, col: Color, outline: Color = BROWN, osize: int = 10) -> Label:
	var l := Label.new()
	l.text = text
	l.add_theme_font_size_override("font_size", size)
	l.add_theme_color_override("font_color", col)
	l.add_theme_color_override("font_outline_color", outline)
	l.add_theme_constant_override("outline_size", osize)
	return l


static func draw_star(ci: CanvasItem, c: Vector2, r: float, filled: bool) -> void:
	D.draw_star(ci, c, r, filled)


static func draw_coin(ci: CanvasItem, c: Vector2, r: float) -> void:
	D.draw_coin(ci, c, r)


## 아이콘을 그리는 작은 Control (코인, 별, 선물상자, 달력, 깃발)
class Icon extends Control:
	const UK := preload("res://scripts/ui/ui_draw.gd")
	var kind := "coin"
	var t := 0.0
	var animate := false

	func _init(k: String = "coin", sz: float = 44.0, anim: bool = false) -> void:
		kind = k
		custom_minimum_size = Vector2(sz, sz)
		animate = anim
		mouse_filter = Control.MOUSE_FILTER_IGNORE

	func _process(delta: float) -> void:
		if animate:
			t += delta
			queue_redraw()

	func _draw() -> void:
		var c := size / 2.0
		var r := minf(size.x, size.y) * 0.42
		var bob := sin(t * 3.0) * r * 0.08
		c.y += bob
		match kind:
			"coin":
				UK.draw_coin(self, c, r)
			"star":
				UK.draw_star(self, c, r * 1.1, true)
			"gift":
				var box := Rect2(c - Vector2(r, r * 0.55), Vector2(r * 2.0, r * 1.45))
				draw_rect(box, Color("ff8fab"))
				draw_rect(Rect2(c - Vector2(r * 1.12, r * 0.85), Vector2(r * 2.24, r * 0.45)), Color("ffa8c0"))
				draw_rect(Rect2(c - Vector2(r * 0.18, r * 0.85), Vector2(r * 0.36, r * 1.75)), Color("ffd34d"))
				for s in [-1.0, 1.0]:
					draw_circle(c + Vector2(s * r * 0.35, -r * 1.0), r * 0.3, Color("ffd34d"), true, -1.0, true)
				draw_rect(Rect2(c - Vector2(r * 1.12, r * 0.85), Vector2(r * 2.24, r * 1.75)), UK.BROWN, false, maxf(2.0, r * 0.1))
			"calendar":
				var rc := Rect2(c - Vector2(r, r * 0.85), Vector2(r * 2.0, r * 1.8))
				draw_rect(rc, Color("fffaf2"))
				draw_rect(Rect2(rc.position, Vector2(rc.size.x, r * 0.55)), Color("ff6b81"))
				for i in 3:
					for j in 2:
						draw_rect(Rect2(rc.position + Vector2(r * 0.25 + i * r * 0.6, r * 0.8 + j * r * 0.45), Vector2(r * 0.35, r * 0.28)), Color("ffd1a8"))
				draw_rect(rc, UK.BROWN, false, maxf(2.0, r * 0.1))
			"flag":
				draw_line(c + Vector2(-r * 0.6, r), c + Vector2(-r * 0.6, -r), UK.BROWN, maxf(3.0, r * 0.14), true)
				draw_colored_polygon(PackedVector2Array([c + Vector2(-r * 0.55, -r), c + Vector2(r * 0.9, -r * 0.6), c + Vector2(-r * 0.55, -r * 0.15)]), Color("6ec6ff"))
				draw_circle(c + Vector2(-r * 0.6, -r * 1.05), r * 0.16, Color("ffd34d"), true, -1.0, true)
			"paw":
				draw_circle(c + Vector2(0, r * 0.35), r * 0.55, Color("ffb3c7"), true, -1.0, true)
				for i in 4:
					var a := -PI * 0.85 + i * PI * 0.233
					draw_circle(c + Vector2(cos(a), sin(a)) * r * 0.85 + Vector2(0, r * 0.2), r * 0.24, Color("ffb3c7"), true, -1.0, true)
				draw_arc(c + Vector2(0, r * 0.35), r * 0.55, 0.0, TAU, 24, UK.BROWN, maxf(2.0, r * 0.08), true)
			"bag":
				draw_circle(c + Vector2(0, r * 0.2), r * 0.85, Color("c9a2ff"), true, -1.0, true)
				draw_arc(c + Vector2(0, r * 0.2), r * 0.85, 0.0, TAU, 28, UK.BROWN, maxf(2.0, r * 0.1), true)
				draw_rect(Rect2(c - Vector2(r * 0.45, r * 0.85), Vector2(r * 0.9, r * 0.4)), Color("b08ae8"))
				UK.draw_coin(self, c + Vector2(0, r * 0.25), r * 0.4)


## 빨간 알림 점
class Badge extends Control:
	var count := 0

	func _init() -> void:
		custom_minimum_size = Vector2(34, 34)
		size = Vector2(34, 34)
		mouse_filter = Control.MOUSE_FILTER_IGNORE

	func _draw() -> void:
		if count <= 0:
			return
		var c := size / 2.0
		draw_circle(c, 16.0, Color("ff4d6a"), true, -1.0, true)
		draw_arc(c, 16.0, 0.0, TAU, 24, Color.WHITE, 3.0, true)
		var f: Font = GameData.font
		if f:
			var s := str(count)
			var w := f.get_string_size(s, HORIZONTAL_ALIGNMENT_LEFT, -1, 22).x
			draw_string(f, c + Vector2(-w / 2.0, 8), s, HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Color.WHITE)


## 화면 위로 흩날리는 색종이 (UI 화면용)
class Confetti extends Control:
	var items: Array = []
	var t := 0.0

	func _init() -> void:
		mouse_filter = Control.MOUSE_FILTER_IGNORE

	func burst(origin: Vector2, n: int, spd: float = 700.0) -> void:
		var cols := [Color("ff8fab"), Color("ffd34d"), Color("6ec6ff"), Color("8be08f"), Color("c9a2ff"), Color("ffffff")]
		for i in n:
			var a := randf_range(-PI * 0.95, -PI * 0.05)
			items.append({"p": origin, "v": Vector2(cos(a), sin(a)) * randf_range(spd * 0.35, spd),
				"r": randf() * TAU, "w": randf_range(-8, 8), "c": cols[i % cols.size()], "life": randf_range(1.6, 2.6), "t": 0.0,
				"s": randf_range(0.7, 1.3)})

	func _process(delta: float) -> void:
		for it in items:
			it["t"] += delta
			it["v"].y += 900.0 * delta
			it["v"] *= 0.985
			it["p"] += it["v"] * delta
			it["r"] += it["w"] * delta
		items = items.filter(func(it): return it["t"] < it["life"])
		queue_redraw()

	func _draw() -> void:
		for it in items:
			var a: float = 1.0 - maxf(0.0, (it["t"] - it["life"] + 0.5) / 0.5)
			var s: float = it["s"]
			var flip := cos(it["t"] * 9.0 + it["r"])
			var xf := Transform2D(it["r"], it["p"])
			draw_set_transform_matrix(xf)
			draw_rect(Rect2(-7 * s, -4 * s * absf(flip), 14 * s, 8 * s * absf(flip) + 1.0), Color(it["c"], a))
		draw_set_transform_matrix(Transform2D.IDENTITY)
