## 화면 위 가운데 나침반 띠: 바라보는 쪽이 가운데에 오고, 방위 이름과 15도마다 숫자가 좌우로 흐른다(-Z가 북쪽).
class_name CompassBar
extends Control

const SPAN := 130.0  ## 띠에 보이는 각도 폭
const STEP := 15
const TICK := 5  ## 작은 눈금 간격
const FADE := 0.32  ## 양 끝에서 흐려지는 폭(절반 폭 대비)

## 바라보는 방위각(도, 북 0 → 동 90)
var heading := 0.0
## 띠 아래에 붙는 표시 [{deg, color, glyph}] (숨긴 물건 ×, 쌍안경으로 본 곳 ?)
var marks: Array = []
var _drawn := INF


func _init() -> void:
	name = "Compass"
	mouse_filter = Control.MOUSE_FILTER_IGNORE


## 카메라 앞 방향으로 방위각을 정한다. 눈에 띄게 돌았을 때만 다시 그린다.
func look(forward: Vector3) -> void:
	if Vector2(forward.x, forward.z).length() < 0.01:
		return  # 똑바로 위나 아래를 볼 때는 그대로
	heading = fposmod(rad_to_deg(atan2(forward.x, -forward.z)), 360.0)
	if absf(angle_difference(deg_to_rad(heading), deg_to_rad(_drawn if _drawn != INF else heading + 90.0))) > deg_to_rad(0.15):
		_drawn = heading
		queue_redraw()


func set_marks(list: Array) -> void:
	if list != marks:
		marks = list
		queue_redraw()


## 방위각 deg의 가로 자리(가운데 0). 띠 밖이면 INF.
func offset_of(deg: float) -> float:
	var d := rad_to_deg(angle_difference(deg_to_rad(heading), deg_to_rad(deg)))
	return d / SPAN * size.x if absf(d) <= SPAN * 0.5 else INF


static func label(deg: int) -> String:
	if deg % 45 != 0:
		return str(deg)
	return GuardSystem.compass(Vector3(sin(deg_to_rad(deg)), 0.0, -cos(deg_to_rad(deg))))


func _draw() -> void:
	var font := get_theme_default_font()
	var mid := size.x * 0.5
	for deg in range(0, 360, TICK):
		var x := offset_of(deg)
		if x == INF:
			continue
		var a := clampf((1.0 - absf(x) / mid) / FADE, 0.0, 1.0)
		var named := deg % 45 == 0
		var tall := deg % STEP == 0
		_line(mid + x, 0.0, 7.0 if tall else 4.0, a * (0.95 if tall else 0.5))
		if tall:
			var text := label(deg)
			var px := 17 if named else 12
			var w := font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, px).x
			var at := Vector2(mid + x - w * 0.5, 25.0 if named else 22.0)
			draw_string_outline(font, at, text, HORIZONTAL_ALIGNMENT_LEFT, -1, px, 4, Color(0, 0, 0, 0.55 * a))
			draw_string(font, at, text, HORIZONTAL_ALIGNMENT_LEFT, -1, px, Color(1, 1, 1, a if named else a * 0.8))
	for m: Dictionary in marks:
		var x := offset_of(float(m["deg"]))
		if x != INF:
			var w := font.get_string_size(m["glyph"], HORIZONTAL_ALIGNMENT_LEFT, -1, 16).x
			var at := Vector2(mid + x - w * 0.5, 41.0)
			var col := Color(m["color"], clampf((1.0 - absf(x) / mid) / FADE, 0.0, 1.0))
			draw_string_outline(font, at, m["glyph"], HORIZONTAL_ALIGNMENT_LEFT, -1, 16, 4, Color(0, 0, 0, 0.6 * col.a))
			draw_string(font, at, m["glyph"], HORIZONTAL_ALIGNMENT_LEFT, -1, 16, col)
	draw_colored_polygon(PackedVector2Array([Vector2(mid - 4.0, -6.0), Vector2(mid + 4.0, -6.0), Vector2(mid, -1.0)]), Color(1, 1, 1, 0.9))


func _line(x: float, top: float, h: float, a: float) -> void:
	draw_rect(Rect2(x - 1.5, top, 3.0, h + 1.0), Color(0, 0, 0, 0.35 * a))
	draw_rect(Rect2(x - 0.5, top, 1.0, h), Color(1, 1, 1, a))
