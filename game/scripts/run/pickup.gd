extends Node2D
## 떨어진 아이템: 경험치 사탕, 코인, 하트, 자석, 보물상자

const Shapes := preload("res://scripts/util/shapes.gd")

var kind := "xp"
var value := 1
var attracted := false
var pull_speed := 0.0
var anim_t := 0.0
var dead := false


func _ready() -> void:
	anim_t = randf() * 6.0
	set_process(kind != "xp")


func _process(delta: float) -> void:
	anim_t += delta
	queue_redraw()


func xp_color() -> Color:
	if value >= 10:
		return Color("ff7eb6")
	if value >= 3:
		return Color("7ee081")
	return Color("6ec6ff")


func _draw() -> void:
	match kind:
		"xp":
			var c := xp_color()
			var s := 7.0 if value < 3 else (9.0 if value < 10 else 12.0)
			var pts := PackedVector2Array([Vector2(0, -s * 1.3), Vector2(s, 0), Vector2(0, s * 1.3), Vector2(-s, 0)])
			draw_colored_polygon(pts, c)
			pts.append(pts[0])
			draw_polyline(pts, c.darkened(0.35), 2.0, true)
			draw_line(Vector2(-s * 0.3, -s * 0.5), Vector2(0, -s * 0.9), Color(1, 1, 1, 0.8), 2.0, true)
		"coin":
			var sx := absf(cos(anim_t * 4.0)) * 0.8 + 0.2
			Shapes.ellipse(self, Vector2.ZERO, 10.0 * sx, 10.0, Color("ffd34d"), Color("c98a12"), 2.5)
		"heart":
			var b := 1.0 + 0.08 * sin(anim_t * 6.0)
			Shapes.circle(self, Vector2(-5, -3) * b, 7.0 * b, Color("ff6b81"))
			Shapes.circle(self, Vector2(5, -3) * b, 7.0 * b, Color("ff6b81"))
			draw_colored_polygon(PackedVector2Array([Vector2(-11.5, -1) * b, Vector2(11.5, -1) * b, Vector2(0, 12) * b]), Color("ff6b81"))
		"magnet":
			var b := 1.0 + 0.1 * sin(anim_t * 5.0)
			Shapes.circle(self, Vector2.ZERO, 16.0 * b, Color(1, 1, 1, 0.5))
			draw_arc(Vector2.ZERO, 8.0, PI, TAU, 12, Color("ff5d73"), 6.0, true)
			draw_line(Vector2(-8, 0), Vector2(-8, 8), Color("ff5d73"), 6.0)
			draw_line(Vector2(8, 0), Vector2(8, 8), Color("ff5d73"), 6.0)
			draw_line(Vector2(-8, 6), Vector2(-8, 10), Color.WHITE, 6.0)
			draw_line(Vector2(8, 6), Vector2(8, 10), Color.WHITE, 6.0)
		"chest":
			var y := sin(anim_t * 3.0) * 3.0
			Shapes.circle(self, Vector2(0, y), 30.0 + 4.0 * sin(anim_t * 4.0), Color(1, 0.9, 0.4, 0.35))
			draw_rect(Rect2(Vector2(-18, -8 + y), Vector2(36, 22)), Color("c98a4b"))
			draw_rect(Rect2(Vector2(-20, -16 + y), Vector2(40, 10)), Color("e0a764"))
			draw_rect(Rect2(Vector2(-20, -16 + y), Vector2(40, 32)), Shapes.OUTLINE, false, 3.0)
			draw_rect(Rect2(Vector2(-4, -6 + y), Vector2(8, 8)), Color("ffd34d"))
