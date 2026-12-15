extends Node2D
## 모든 아이템을 한 노드에서 그립니다. 화면 밖 아이템은 건너뜁니다.

const Shapes := preload("res://scripts/util/shapes.gd")

var run
var anim_t := 0.0
var _groups := {}  # 텍스처 -> Array[pickup] (같은 텍스처끼리 이어 그려야 한 번에 묶임)


func _process(delta: float) -> void:
	anim_t += delta
	queue_redraw()


func _draw() -> void:
	if run == null:
		return
	var half: Vector2 = get_viewport_rect().size * 0.5 + Vector2(60, 60)
	var view := Rect2(run.camera.position - half, half * 2.0)
	var art: Dictionary = GameData.pickup_art
	for g in _groups:
		_groups[g].clear()
	for k in run.pickups:
		if k.dead or not view.has_point(k.position):
			continue
		var tex = art.get(art_key(k.kind, k.value))
		if tex == null:
			draw_pickup(self, k.kind, k.value, k.position, anim_t + k.phase)
		elif _groups.has(tex):
			_groups[tex].append(k)
		else:
			_groups[tex] = [k]
	for tex in _groups:
		var ts: Vector2 = tex.get_size()
		for k in _groups[tex]:
			var t: float = anim_t + k.phase
			match k.kind:
				"coin":
					var sx := absf(cos(t * 4.0)) * 0.8 + 0.2
					draw_texture_rect(tex, Rect2(k.position - Vector2(ts.x * sx, ts.y) / 2.0, Vector2(ts.x * sx, ts.y)), false)
				"shrine":
					var big := ts * 1.5
					draw_texture_rect(tex, Rect2(k.position - big / 2.0 + Vector2(0, sin(t * 2.0) * 3.0), big), false)
				"heart", "magnet", "bomb", "clock":
					var b := 1.0 + 0.08 * sin(t * 6.0)
					draw_texture_rect(tex, Rect2(k.position - ts * b / 2.0, ts * b), false)
				"chest":
					draw_texture(tex, k.position - ts / 2.0 + Vector2(0, sin(t * 3.0) * 3.0))
				_:
					draw_texture(tex, k.position - ts / 2.0)


static func art_key(kind: String, value: int) -> String:
	if kind == "xp":
		return "xp10" if value >= 10 else ("xp3" if value >= 3 else "xp1")
	return kind


static func xp_color(value: int) -> Color:
	if value >= 10:
		return Color("ff7eb6")
	if value >= 3:
		return Color("7ee081")
	return Color("6ec6ff")


## 아이템 하나를 도형으로 그립니다. (텍스처 굽기와, 굽기 전 대체 그리기에 함께 사용)
static func draw_pickup(ci: CanvasItem, kind: String, value: int, p: Vector2, t: float) -> void:
	match kind:
		"xp":
			var c: Color = xp_color(value)
			var s := 7.0 if value < 3 else (9.0 if value < 10 else 12.0)
			var pts := PackedVector2Array([p + Vector2(0, -s * 1.3), p + Vector2(s, 0), p + Vector2(0, s * 1.3), p + Vector2(-s, 0)])
			ci.draw_colored_polygon(pts, c)
			pts.append(pts[0])
			ci.draw_polyline(pts, c.darkened(0.35), 2.0)
			ci.draw_line(p + Vector2(-s * 0.3, -s * 0.5), p + Vector2(0, -s * 0.9), Color(1, 1, 1, 0.8), 2.0)
		"coin":
			var sx := absf(cos(t * 4.0)) * 0.8 + 0.2
			Shapes.ellipse(ci, p, 10.0 * sx, 10.0, Color("ffd34d"), Color("c98a12"), 2.5)
		"heart":
			var b := 1.0 + 0.08 * sin(t * 6.0)
			ci.draw_circle(p + Vector2(-5, -3) * b, 7.0 * b, Color("ff6b81"))
			ci.draw_circle(p + Vector2(5, -3) * b, 7.0 * b, Color("ff6b81"))
			ci.draw_colored_polygon(PackedVector2Array([p + Vector2(-11.5, -1) * b, p + Vector2(11.5, -1) * b, p + Vector2(0, 12) * b]), Color("ff6b81"))
		"magnet":
			var b := 1.0 + 0.1 * sin(t * 5.0)
			ci.draw_circle(p, 16.0 * b, Color(1, 1, 1, 0.5))
			ci.draw_arc(p, 8.0, PI, TAU, 12, Color("ff5d73"), 6.0)
			ci.draw_line(p + Vector2(-8, 0), p + Vector2(-8, 8), Color("ff5d73"), 6.0)
			ci.draw_line(p + Vector2(8, 0), p + Vector2(8, 8), Color("ff5d73"), 6.0)
			ci.draw_line(p + Vector2(-8, 6), p + Vector2(-8, 10), Color.WHITE, 6.0)
			ci.draw_line(p + Vector2(8, 6), p + Vector2(8, 10), Color.WHITE, 6.0)
		"shrine":
			ci.draw_circle(p + Vector2(0, -6), 34.0, Color(0.75, 0.6, 1.0, 0.25))
			ci.draw_colored_polygon(PackedVector2Array([p + Vector2(-24, 26), p + Vector2(24, 26), p + Vector2(18, 14), p + Vector2(-18, 14)]), Color("b9ad9f"))
			ci.draw_rect(Rect2(p + Vector2(-14, 4), Vector2(28, 10)), Color("d8cfc4"))
			var cr := PackedVector2Array([p + Vector2(0, -30), p + Vector2(11, -12), p + Vector2(0, 4), p + Vector2(-11, -12)])
			ci.draw_colored_polygon(cr, Color("b28bff"))
			ci.draw_colored_polygon(PackedVector2Array([p + Vector2(0, -30), p + Vector2(5, -12), p + Vector2(0, 0), p + Vector2(-3, -14)]), Color("e3d4ff"))
			cr.append(cr[0])
			ci.draw_polyline(cr, Shapes.OUTLINE, 2.5)
		"bomb":
			ci.draw_circle(p, 18.0, Color(1, 0.6, 0.4, 0.35))
			ci.draw_circle(p + Vector2(0, 2), 12.0, Color("4a3f4f"))
			ci.draw_circle(p + Vector2(-4, -2), 3.5, Color(1, 1, 1, 0.5))
			ci.draw_line(p + Vector2(5, -8), p + Vector2(10, -15), Color("c98a4b"), 3.0)
			ci.draw_circle(p + Vector2(11, -16), 4.0, Color("ffb627"))
			ci.draw_circle(p + Vector2(11, -16), 2.0, Color("fff3a8"))
		"clock":
			ci.draw_circle(p, 18.0, Color(0.7, 0.9, 1.0, 0.4))
			ci.draw_circle(p, 12.5, Color("6ec6ff"))
			ci.draw_circle(p, 9.5, Color("f2fbff"))
			ci.draw_line(p, p + Vector2(0, -7), Color("3f6fa0"), 2.5)
			ci.draw_line(p, p + Vector2(5, 2), Color("3f6fa0"), 2.5)
			ci.draw_rect(Rect2(p + Vector2(-3, -17), Vector2(6, 4)), Color("6ec6ff"))
		"chest":
			var y := sin(t * 3.0) * 3.0
			ci.draw_circle(p + Vector2(0, y), 30.0 + 4.0 * sin(t * 4.0), Color(1, 0.9, 0.4, 0.35))
			ci.draw_rect(Rect2(p + Vector2(-18, -8 + y), Vector2(36, 22)), Color("c98a4b"))
			ci.draw_rect(Rect2(p + Vector2(-20, -16 + y), Vector2(40, 10)), Color("e0a764"))
			ci.draw_rect(Rect2(p + Vector2(-20, -16 + y), Vector2(40, 32)), Shapes.OUTLINE, false, 3.0)
			ci.draw_rect(Rect2(p + Vector2(-4, -6 + y), Vector2(8, 8)), Color("ffd34d"))
