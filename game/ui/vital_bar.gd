## 화면 오른쪽 아래 생존 수치 한 줄: 왼쪽 칸에 그림, 그 옆에 차오르는 막대와 숫자.
## thin이면 그림과 숫자 없이 가는 줄(스태미나·휴식).
class_name VitalBar
extends Control

const ROW_H := 27.0
const THIN_H := 5.0
const BACK := Color(0.16, 0.15, 0.14, 0.62)
const LOW := 0.2  ## 이보다 적으면 깜빡인다

var kind := ""
var color := Color.WHITE
var thin := false
var max_value := 100.0
var value := 100.0:
	set(v):
		if not is_equal_approx(v, value):
			var redraw := roundi(v * 2.0) != roundi(value * 2.0)
			value = v
			if redraw or v < max_value * LOW:
				queue_redraw()
var _blink := 0.0


func _init(kind_ := "", color_ := Color.WHITE, thin_ := false) -> void:
	kind = kind_
	color = color_
	thin = thin_
	name = kind.capitalize() + "Bar"
	custom_minimum_size = Vector2(0, THIN_H if thin else ROW_H)
	mouse_filter = Control.MOUSE_FILTER_IGNORE


func ratio() -> float:
	return clampf(value / maxf(max_value, 0.001), 0.0, 1.0)


func _process(delta: float) -> void:
	if thin or ratio() >= LOW:
		if _blink != 0.0:
			_blink = 0.0
			queue_redraw()
		return
	_blink = fmod(_blink + delta, 1.0)
	queue_redraw()


func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), BACK)
	if thin:
		draw_rect(Rect2(0, 0, size.x * ratio(), size.y), color)
		return
	var h := size.y
	var inner := Rect2(h, 3.0, size.x - h - 3.0, h - 6.0)
	var c := color.lerp(Color.WHITE, 0.45 * absf(sin(_blink * PI))) if _blink > 0.0 else color
	draw_rect(Rect2(inner.position, Vector2(inner.size.x * ratio(), inner.size.y)), c)
	_icon(Vector2(h * 0.5, h * 0.5), h * 0.27)
	var font := get_theme_default_font()
	var at := Vector2(inner.position.x + 7.0, h * 0.5 + 5.5)
	var text := str(ceili(value))
	draw_string_outline(font, at, text, HORIZONTAL_ALIGNMENT_LEFT, -1, 15, 3, Color(0, 0, 0, 0.45))
	draw_string(font, at, text, HORIZONTAL_ALIGNMENT_LEFT, -1, 15, Color(1, 1, 1, 0.95))


## 직접 그린 단순한 그림: 십자(체력), 물방울(물), 사과(음식).
func _icon(c: Vector2, r: float) -> void:
	var ink := Color(1, 1, 1, 0.82)
	match kind:
		"health":
			draw_rect(Rect2(c.x - r, c.y - r * 0.36, r * 2.0, r * 0.72), ink)
			draw_rect(Rect2(c.x - r * 0.36, c.y - r, r * 0.72, r * 2.0), ink)
		"thirst":
			var pts := PackedVector2Array([c + Vector2(0, -r * 1.15)])
			for i in 13:
				var a := lerpf(-0.18, PI + 0.18, i / 12.0)
				pts.append(c + Vector2(cos(a) * r * 0.78, r * 0.3 + sin(a) * r * 0.78))
			draw_colored_polygon(pts, ink)
		"hunger":
			draw_circle(c + Vector2(-r * 0.36, r * 0.2), r * 0.68, ink)
			draw_circle(c + Vector2(r * 0.36, r * 0.2), r * 0.68, ink)
			draw_line(c + Vector2(0, -r * 0.4), c + Vector2(r * 0.25, -r * 1.1), ink, 2.0)
