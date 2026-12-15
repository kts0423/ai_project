extends RefCounted
## UI 아이콘 그리기 함수 (별, 동전)

const BROWN := Color("6b4f3f")


static func star_points(c: Vector2, r_out: float, r_in: float) -> PackedVector2Array:
	var pts := PackedVector2Array()
	for i in 10:
		var r := r_out if i % 2 == 0 else r_in
		var a := TAU * float(i) / 10.0 - PI / 2.0
		pts.append(c + Vector2(cos(a), sin(a)) * r)
	return pts


## 통통한 별 (채움 여부에 따라 금색 / 회색)
static func draw_star(ci: CanvasItem, c: Vector2, r: float, filled: bool) -> void:
	var outer := star_points(c, r, r * 0.5)
	var closed := outer.duplicate()
	closed.append(outer[0])
	ci.draw_colored_polygon(star_points(c + Vector2(0, r * 0.12), r, r * 0.5), Color(0.3, 0.2, 0.1, 0.25))
	ci.draw_colored_polygon(outer, Color("ffd34d") if filled else Color("e3dcd2"))
	if filled:
		ci.draw_colored_polygon(star_points(c + Vector2(-r * 0.08, -r * 0.1), r * 0.55, r * 0.28), Color("fff2a8"))
	ci.draw_polyline(closed, BROWN if filled else Color("b9aea2"), maxf(2.0, r * 0.12), true)


## 동전 아이콘
static func draw_coin(ci: CanvasItem, c: Vector2, r: float) -> void:
	ci.draw_circle(c + Vector2(0, r * 0.12), r, Color("c98a12"), true, -1.0, true)
	ci.draw_circle(c, r, Color("ffd34d"), true, -1.0, true)
	ci.draw_circle(c, r * 0.68, Color("ffe68a"), true, -1.0, true)
	ci.draw_arc(c, r, 0.0, TAU, 28, BROWN, maxf(2.0, r * 0.14), true)
	ci.draw_line(c + Vector2(0, -r * 0.38), c + Vector2(0, r * 0.38), Color("c98a12"), maxf(2.0, r * 0.18), true)
