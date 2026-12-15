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
static func draw_mallang(ci: CanvasItem, pos: Vector2, r: float, t: float, look: Vector2, moving: bool, flash: float, dead: bool, skin: Dictionary = {}) -> void:
	var bounce := sin(t * (14.0 if moving else 4.0))
	var sx := 1.0 + 0.07 * bounce
	var sy := 1.0 - 0.07 * bounce
	if dead:
		sx = 1.35
		sy = 0.6
	var k := r / 24.0  # 머리 장식 크기 배율
	# 그림자
	ellipse(ci, pos + Vector2(0, r * 0.95), r * 0.95, r * 0.32, Color(0, 0, 0, 0.16))
	var body_c := pos + Vector2(0, r * (1.0 - sy))
	var col: Color = skin.get("body", Color("fffaf2"))
	if flash > 0.0:
		col = Color("ffc2c2")
	ellipse(ci, body_c, r * sx, r * sy, col, OUTLINE, 3.5)
	# 몸 무늬 (콩떡이의 콩, 딸기의 씨앗)
	match skin.get("pattern", ""):
		"beans":
			for p in [Vector2(-0.55, 0.35), Vector2(0.5, 0.45), Vector2(0.05, 0.62)]:
				ellipse(ci, body_c + p * r, r * 0.13, r * 0.09, Color("8a5a3c"))
		"seeds":
			for p in [Vector2(-0.6, 0.15), Vector2(0.62, 0.2), Vector2(-0.3, 0.6), Vector2(0.32, 0.62), Vector2(0.0, 0.42)]:
				ellipse(ci, body_c + p * r, r * 0.05, r * 0.08, Color("fff3a8"))
		"drip":
			# 머리에서 흘러내린 꿀 자국
			for p in [Vector2(-0.8, -0.3), Vector2(0.78, -0.22)]:
				ellipse(ci, body_c + p * r, r * 0.11, r * 0.2, Color("ffc24d"))
				ellipse(ci, body_c + (p + Vector2(0, 0.22)) * r, r * 0.08, r * 0.08, Color("ffc24d"))
	var top := body_c + Vector2(0, -r * sy + 2.0)
	var sway := sin(t * 3.0) * 0.25
	match skin.get("top", "sprout"):
		"strawberry":
			# 딸기 꼭지: 초록 별 모양 잎
			for i in 5:
				var a := -PI / 2.0 + (i - 2) * 0.55 + sway * 0.3
				var lc := top + Vector2(cos(a), sin(a) * 0.6) * 9.0 * k + Vector2(0, 2.0 * k)
				var xf := Transform2D(a, lc)
				ci.draw_colored_polygon(xf * ellipse_pts(Vector2.ZERO, 7.0 * k, 3.2 * k, 12), Color("6fc46a"))
			ci.draw_line(top, top + Vector2(0, -9.0 * k), Color("4f9a4f"), 3.0 * k, true)
		"cloud":
			# 머리 위 작은 구름
			var cc := top + Vector2(sin(t * 2.0) * 3.0 * k, -9.0 * k)
			for p in [Vector2(-7, 2), Vector2(0, -3), Vector2(7, 2), Vector2(0, 3)]:
				ci.draw_circle(cc + p * k, 6.5 * k, Color("ffffff"), true, -1.0, true)
			ci.draw_arc(cc, 13.0 * k, PI * 1.1, PI * 1.9, 10, Color("9bb7d6"), 2.0, true)
		"honey":
			# 머리 위 꿀 한 방울 (말랑말랑 흔들림)
			var hc := top + Vector2(sin(sway) * 3.0 * k, -5.0 * k)
			ci.draw_colored_polygon(ellipse_pts(hc, 11.0 * k, 7.5 * k * (1.0 + 0.08 * sin(t * 5.0)), 18), Color("ffc24d"))
			ci.draw_colored_polygon(ellipse_pts(hc + Vector2(-3.5, -2.5) * k, 3.0 * k, 2.0 * k, 10), Color(1, 1, 1, 0.7))
		"mint":
			# 민트 잎 두 장 (끝이 뾰족)
			var me := top + Vector2(sin(sway) * 4.0 * k, -7.0 * k)
			ci.draw_line(top, me, Color("3f9f7f"), 3.0 * k, true)
			for side in [-1.0, 1.0]:
				var xm := Transform2D(side * (0.7 + sway), me + Vector2(side * 7.0, -2.0) * k)
				ci.draw_colored_polygon(xm * PackedVector2Array([Vector2(-9, 0) * k, Vector2(0, -5) * k, Vector2(10, 0) * k, Vector2(0, 5) * k]), Color("5fd3a8"))
		"bean":
			# 콩 잎 하나
			var be := top + Vector2(sin(sway) * 6.0 * k, -10.0 * k)
			ci.draw_line(top, be, Color("6b8f3a"), 3.0 * k, true)
			var xf2 := Transform2D(0.6 + sway, be + Vector2(6, -2) * k)
			ci.draw_colored_polygon(xf2 * ellipse_pts(Vector2.ZERO, 10.0 * k, 5.5 * k, 16), Color("a3c95a"))
		_:
			# 새싹
			var stem_end := top + Vector2(sin(sway) * 10.0 * k, -12.0 * k)
			ci.draw_line(top, stem_end, Color("5aa45a"), 3.5 * maxf(1.0, k * 0.8), true)
			var leaf_col := Color("7fcf6f")
			for side in [-1.0, 1.0]:
				var lc: Vector2 = stem_end + Vector2(side * 8.0, -2.0) * k
				var pts := ellipse_pts(Vector2.ZERO, 8.5 * k, 4.5 * k, 16)
				var rot: float = side * (0.45 + sway)
				var xf := Transform2D(rot, lc)
				var tp := xf * pts
				ci.draw_colored_polygon(tp, leaf_col)
				var closed := tp.duplicate()
				closed.append(tp[0])
				ci.draw_polyline(closed, Color("5aa45a"), 2.0, true)
	face(ci, body_c + Vector2(0, 2.0), r / 22.0, look, "dead" if dead else "happy")
