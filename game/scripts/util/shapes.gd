extends RefCounted
## 외부 이미지 없이 코드로 귀여운 캐릭터를 그리는 도우미 함수 모음.

const OUTLINE := Color("6b4f3f")
const EYE := Color("3b2a22")
const BLUSH := Color(1.0, 0.7, 0.76, 0.85)


## 단위 원 점 목록 캐시 (분할 수별). 매번 cos/sin 을 계산하지 않도록 한 번만 만듭니다.
static var _unit_cache := {}
static var _unit_closed_cache := {}


static func _unit(seg: int, closed: bool) -> PackedVector2Array:
	var cache: Dictionary = _unit_closed_cache if closed else _unit_cache
	if not cache.has(seg):
		var pts := PackedVector2Array()
		for i in seg:
			var a := TAU * float(i) / float(seg)
			pts.append(Vector2(cos(a), sin(a)))
		if closed:
			pts.append(pts[0])
		cache[seg] = pts
	return cache[seg]


static func ellipse_pts(c: Vector2, rx: float, ry: float, seg: int = 24) -> PackedVector2Array:
	return Transform2D(Vector2(rx, 0), Vector2(0, ry), c) * _unit(seg, false)


static func ellipse(ci: CanvasItem, c: Vector2, rx: float, ry: float, col: Color, outline := Color(0, 0, 0, 0), width := 3.0) -> void:
	var xf := Transform2D(Vector2(rx, 0), Vector2(0, ry), c)
	ci.draw_colored_polygon(xf * _unit(24, false), col)
	if outline.a > 0.0:
		ci.draw_polyline(xf * _unit(24, true), outline, width, true)


static func circle(ci: CanvasItem, c: Vector2, r: float, col: Color, outline := Color(0, 0, 0, 0), width := 3.0) -> void:
	ci.draw_circle(c, r, col, true, -1.0, true)
	if outline.a > 0.0:
		ci.draw_arc(c, r, 0.0, TAU, 32, outline, width, true)


static func star_pts(c: Vector2, r_out: float, r_in: float, rot: float) -> PackedVector2Array:
	var pts := PackedVector2Array()
	for i in 10:
		var r := r_out if i % 2 == 0 else r_in
		var a := rot + TAU * float(i) / 10.0 - PI / 2.0
		pts.append(c + Vector2(cos(a), sin(a)) * r)
	return pts


## 눈 + 볼터치 + 입. s = 크기 배율, look = 바라보는 방향(-1..1)
static func face(ci: CanvasItem, c: Vector2, s: float, look: Vector2, mood: String = "happy") -> void:
	var off := look * 3.0 * s
	var ex := 9.0 * s
	var ey := -2.0 * s
	if mood == "dead":
		for sx in [-1.0, 1.0]:
			var p := c + Vector2(sx * ex, ey)
			ci.draw_line(p + Vector2(-4, -4) * s, p + Vector2(4, 4) * s, EYE, 2.5 * s, true)
			ci.draw_line(p + Vector2(-4, 4) * s, p + Vector2(4, -4) * s, EYE, 2.5 * s, true)
		ci.draw_arc(c + Vector2(0, 9 * s), 4.0 * s, PI + 0.4, TAU - 0.4, 10, EYE, 2.0 * s, true)
		return
	for sx in [-1.0, 1.0]:
		var p := c + Vector2(sx * ex, ey) + off
		ellipse(ci, p, 3.2 * s, 4.4 * s, EYE)
		circle(ci, p + Vector2(-1.0, -1.6) * s, 1.3 * s, Color.WHITE)
		if mood == "angry":
			var b := p + Vector2(0, -7.5 * s)
			ci.draw_line(b + Vector2(-4.5 * sx, -2.5) * s, b + Vector2(3.5 * sx, 1.5) * s, EYE, 2.2 * s, true)
	if mood != "angry":
		ellipse(ci, c + Vector2(-ex - 5.0 * s, 6.0 * s) + off, 4.5 * s, 2.8 * s, BLUSH)
		ellipse(ci, c + Vector2(ex + 5.0 * s, 6.0 * s) + off, 4.5 * s, 2.8 * s, BLUSH)
	var m := c + Vector2(0, 6.0 * s) + off
	if mood == "angry":
		ci.draw_arc(m + Vector2(0, 4 * s), 3.5 * s, PI + 0.5, TAU - 0.5, 10, EYE, 2.0 * s, true)
	else:
		# 'ω' 모양 입
		ci.draw_arc(m + Vector2(-2.6 * s, 0), 2.6 * s, 0.2, PI - 0.2, 8, EYE, 1.8 * s, true)
		ci.draw_arc(m + Vector2(2.6 * s, 0), 2.6 * s, 0.2, PI - 0.2, 8, EYE, 1.8 * s, true)


## 주인공 '말랑이': 머리에 새싹이 난 동글동글 떡 같은 생물 (오리지널 캐릭터)
static func draw_mallang(ci: CanvasItem, pos: Vector2, r: float, t: float, look: Vector2, moving: bool, flash: float, dead: bool) -> void:
	var bounce := sin(t * (14.0 if moving else 4.0))
	var sx := 1.0 + 0.07 * bounce
	var sy := 1.0 - 0.07 * bounce
	if dead:
		sx = 1.35
		sy = 0.6
	# 그림자
	ellipse(ci, pos + Vector2(0, r * 0.95), r * 0.95, r * 0.32, Color(0, 0, 0, 0.16))
	var body_c := pos + Vector2(0, r * (1.0 - sy))
	var col := Color("fffaf2")
	if flash > 0.0:
		col = Color("ffc2c2")
	ellipse(ci, body_c, r * sx, r * sy, col, OUTLINE, 3.5)
	# 새싹
	var top := body_c + Vector2(0, -r * sy + 2.0)
	var sway := sin(t * 3.0) * 0.25
	var stem_end := top + Vector2(sin(sway) * 10.0, -12.0)
	ci.draw_line(top, stem_end, Color("5aa45a"), 3.5, true)
	var leaf_col := Color("7fcf6f")
	for side in [-1.0, 1.0]:
		var lc: Vector2 = stem_end + Vector2(side * 8.0, -2.0)
		var pts := ellipse_pts(Vector2.ZERO, 8.5, 4.5, 16)
		var rot: float = side * (0.45 + sway)
		var xf := Transform2D(rot, lc)
		var tp := xf * pts
		ci.draw_colored_polygon(tp, leaf_col)
		var closed := tp.duplicate()
		closed.append(tp[0])
		ci.draw_polyline(closed, Color("5aa45a"), 2.0, true)
	face(ci, body_c + Vector2(0, 2.0), r / 22.0, look, "dead" if dead else "happy")
