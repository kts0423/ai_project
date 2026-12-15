extends RefCounted
## 스킬·패시브 모양 아이콘 (원 안에 흰 그림). 레벨업 카드와 하단 스킬 칸에서 씁니다.

const W := Color.WHITE
## 성능: 하단 스킬 칸은 매 프레임 그려지므로, 아이콘을 시작할 때 아틀라스 한 장으로 구워 두고 그 조각만 찍습니다.
const CELL := 96
const COLS := 6
const ATLAS_IDS := ["star", "orbit", "pulse", "bolt", "balloon", "boomerang", "frost", "beam", "petal", "meteor", "bubble", "spirit", "honey"]
static var atlas: Texture2D


static func region(id: String) -> Rect2:
	var i := ATLAS_IDS.find(id)
	return Rect2((i % COLS) * CELL, int(i / COLS) * CELL, CELL, CELL)


## 아틀라스 굽기용: 칸마다 아이콘을 그림 (반지름 = 칸 절반 - 4)
static func draw_atlas(ci: CanvasItem) -> void:
	var U := load("res://scripts/run/upgrades.gd")
	for i in ATLAS_IDS.size():
		var id: String = ATLAS_IDS[i]
		var c := Vector2((i % COLS) * CELL, int(i / COLS) * CELL) + Vector2(CELL, CELL) * 0.5
		draw(ci, id, c, CELL * 0.5 - 4.0, U.WEAPONS[id]["color"])
const O := Color("6b4f3f")


static func _star(c: Vector2, ro: float, ri: float, rot: float = 0.0) -> PackedVector2Array:
	var pts := PackedVector2Array()
	for i in 10:
		var r := ro if i % 2 == 0 else ri
		var a := rot + TAU * i / 10.0 - PI / 2.0
		pts.append(c + Vector2(cos(a), sin(a)) * r)
	return pts


static func _heart(c: Vector2, s: float) -> PackedVector2Array:
	var pts := PackedVector2Array()
	for i in 32:
		var t := TAU * i / 32.0
		var x := 16.0 * pow(sin(t), 3)
		var y := -(13.0 * cos(t) - 5.0 * cos(2 * t) - 2.0 * cos(3 * t) - cos(4 * t))
		pts.append(c + Vector2(x, y) * s / 17.0)
	return pts


## 아이콘 그리기. r = 원 반지름. 배경 원(색) + 테두리 + 흰 그림
static func draw(ci: CanvasItem, id: String, c: Vector2, r: float, col: Color, with_bg: bool = true) -> void:
	if with_bg:
		ci.draw_circle(c, r, col, true, -1.0, true)
		ci.draw_circle(c + Vector2(-r * 0.3, -r * 0.38), r * 0.3, Color(1, 1, 1, 0.35), true, -1.0, true)
		ci.draw_arc(c, r, 0.0, TAU, 36, O, maxf(2.0, r * 0.09), true)
	var s := r * 0.58
	var lw := maxf(2.0, r * 0.12)
	var ink := col.darkened(0.55)
	match id:
		"star":
			ci.draw_colored_polygon(_star(c, s, s * 0.45), W)
		"orbit":
			ci.draw_arc(c, s, 0.3, TAU - 0.3, 24, W, lw, true)
			ci.draw_circle(c + Vector2(s, 0).rotated(-0.3), s * 0.32, W, true, -1.0, true)
			ci.draw_circle(c, s * 0.38, W, true, -1.0, true)
			ci.draw_circle(c + Vector2(-s * 0.1, -s * 0.1), s * 0.08, ink, true, -1.0, true)
			ci.draw_circle(c + Vector2(s * 0.15, s * 0.1), s * 0.08, ink, true, -1.0, true)
		"pulse":
			for i in 3:
				ci.draw_arc(c, s * (0.35 + 0.33 * i), 0.0, TAU, 28, Color(W, 1.0 - 0.25 * i), lw * 0.8, true)
		"bolt":
			ci.draw_colored_polygon(PackedVector2Array([c + Vector2(0.15, -1.0) * s, c + Vector2(-0.45, 0.1) * s, c + Vector2(-0.02, 0.1) * s,
				c + Vector2(-0.2, 1.0) * s, c + Vector2(0.5, -0.2) * s, c + Vector2(0.06, -0.2) * s]), W)
		"balloon":
			ci.draw_circle(c + Vector2(0, -s * 0.2), s * 0.62, W, true, -1.0, true)
			ci.draw_line(c + Vector2(0, s * 0.42), c + Vector2(s * 0.15, s * 1.0), W, lw * 0.6, true)
			ci.draw_circle(c + Vector2(-s * 0.2, -s * 0.42), s * 0.14, col, true, -1.0, true)
		"boomerang":
			ci.draw_polyline(PackedVector2Array([c + Vector2(-0.8, -0.5) * s, c + Vector2(0.1, 0.55) * s, c + Vector2(0.85, -0.45) * s]), W, lw * 1.5, true)
			ci.draw_circle(c + Vector2(0.1, 0.55) * s, lw, W, true, -1.0, true)
		"frost":
			for i in 3:
				var a := PI * i / 3.0
				var d := Vector2(cos(a), sin(a)) * s
				ci.draw_line(c - d, c + d, W, lw * 0.8, true)
				for sg in [-1.0, 1.0]:
					var tip: Vector2 = c + d * sg * 0.6
					ci.draw_line(tip, tip + d.rotated(0.8 * sg) * 0.3 * sg, W, lw * 0.6, true)
					ci.draw_line(tip, tip + d.rotated(-0.8 * sg) * 0.3 * sg, W, lw * 0.6, true)
		"beam":
			var cols := [Color("ff8fab"), Color("ffd36e"), Color("8fd3ff")]
			for i in 3:
				ci.draw_arc(c + Vector2(0, s * 0.5), s * (1.0 - 0.28 * i), PI, TAU, 24, W if i == 1 else Color(cols[i]).lightened(0.4), lw, true)
		"petal":
			for i in 5:
				var a := TAU * i / 5.0
				var pc := c + Vector2(cos(a), sin(a)) * s * 0.5
				ci.draw_set_transform(pc, a, Vector2(1.0, 0.55))
				ci.draw_circle(Vector2.ZERO, s * 0.42, W, true, -1.0, true)
				ci.draw_set_transform(Vector2.ZERO, 0.0, Vector2.ONE)
			ci.draw_circle(c, s * 0.2, col.darkened(0.15), true, -1.0, true)
		"meteor":
			ci.draw_line(c + Vector2(-0.9, -0.9) * s, c + Vector2(0.1, 0.1) * s, Color(W, 0.7), lw * 1.6, true)
			ci.draw_line(c + Vector2(-0.4, -0.95) * s, c + Vector2(0.2, -0.3) * s, Color(W, 0.5), lw, true)
			ci.draw_colored_polygon(_star(c + Vector2(0.25, 0.25) * s, s * 0.55, s * 0.25), W)
		"bubble":
			ci.draw_arc(c, s * 0.85, 0.0, TAU, 32, W, lw, true)
			ci.draw_arc(c, s * 0.55, PI * 1.05, PI * 1.45, 10, W, lw * 0.8, true)
			ci.draw_circle(c + Vector2(s * 0.55, s * 0.6), s * 0.18, W, true, -1.0, true)
		"spirit":
			ci.draw_circle(c + Vector2(0, -s * 0.15), s * 0.6, W, true, -1.0, true)
			ci.draw_colored_polygon(PackedVector2Array([c + Vector2(-0.6, -0.15) * s, c + Vector2(0.6, -0.15) * s, c + Vector2(0.35, 0.9) * s,
				c + Vector2(0.1, 0.6) * s, c + Vector2(-0.15, 0.9) * s, c + Vector2(-0.4, 0.6) * s]), W)
			ci.draw_circle(c + Vector2(-s * 0.22, -s * 0.2), s * 0.1, ink, true, -1.0, true)
			ci.draw_circle(c + Vector2(s * 0.22, -s * 0.2), s * 0.1, ink, true, -1.0, true)
		"honey":
			ci.draw_rect(Rect2(c + Vector2(-0.55, -0.35) * s, Vector2(1.1, 1.15) * s), W)
			ci.draw_rect(Rect2(c + Vector2(-0.7, -0.6) * s, Vector2(1.4, 0.3) * s), W)
			ci.draw_rect(Rect2(c + Vector2(-0.35, -0.05) * s, Vector2(0.7, 0.35) * s), ink)
			ci.draw_circle(c + Vector2(0.75, 0.75) * s, s * 0.2, W, true, -1.0, true)
		# ---- 패시브
		"sweet":
			ci.draw_circle(c, s * 0.55, W, true, -1.0, true)
			for sx in [-1.0, 1.0]:
				ci.draw_colored_polygon(PackedVector2Array([c + Vector2(sx * 0.5, 0) * s, c + Vector2(sx * 1.0, -0.4) * s, c + Vector2(sx * 1.0, 0.4) * s]), W)
			ci.draw_arc(c, s * 0.3, 0.3, PI * 1.5, 12, ink, lw * 0.6, true)
		"might":
			ci.draw_circle(c + Vector2(0, -s * 0.15), s * 0.55, W, true, -1.0, true)
			ci.draw_colored_polygon(PackedVector2Array([c + Vector2(-0.85, 0.05) * s, c + Vector2(0.85, 0.05) * s, c + Vector2(0.55, 0.8) * s, c + Vector2(-0.55, 0.8) * s]), W)
			ci.draw_line(c + Vector2(-0.85, 0.05) * s, c + Vector2(0.85, 0.05) * s, ink, lw * 0.5, true)
		"haste":
			ci.draw_arc(c, s * 0.8, 0.0, TAU, 28, W, lw, true)
			ci.draw_line(c, c + Vector2(0, -s * 0.55), W, lw, true)
			ci.draw_line(c, c + Vector2(s * 0.4, 0), W, lw, true)
		"swift":
			for i in 2:
				var ox := (i - 0.5) * s * 0.7
				ci.draw_polyline(PackedVector2Array([c + Vector2(ox - s * 0.3, -s * 0.6), c + Vector2(ox + s * 0.3, 0), c + Vector2(ox - s * 0.3, s * 0.6)]), W, lw * 1.2, true)
		"heart":
			ci.draw_colored_polygon(_heart(c + Vector2(0, s * 0.05), s * 0.95), W)
		"magnet":
			ci.draw_arc(c + Vector2(0, -s * 0.05), s * 0.55, 0.0, PI, 16, W, lw * 2.0, true)
			ci.draw_line(c + Vector2(-s * 0.55, -s * 0.05), c + Vector2(-s * 0.55, -s * 0.75), W, lw * 2.0, true)
			ci.draw_line(c + Vector2(s * 0.55, -s * 0.05), c + Vector2(s * 0.55, -s * 0.75), W, lw * 2.0, true)
		"lucky":
			for i in 4:
				var a := PI * 0.25 + PI * 0.5 * i
				ci.draw_circle(c + Vector2(cos(a), sin(a)) * s * 0.38, s * 0.33, W, true, -1.0, true)
			ci.draw_line(c, c + Vector2(s * 0.3, s * 0.9), W, lw * 0.7, true)
		"regen":
			ci.draw_rect(Rect2(c + Vector2(-0.6, -0.3) * s, Vector2(1.0, 0.95) * s), W)
			ci.draw_arc(c + Vector2(0.45, 0.15) * s, s * 0.28, -PI * 0.5, PI * 0.5, 10, W, lw, true)
			for i in 2:
				ci.draw_line(c + Vector2(-0.3 + 0.4 * i, -0.45) * s, c + Vector2(-0.2 + 0.4 * i, -0.85) * s, Color(W, 0.8), lw * 0.6, true)
		"wisdom":
			ci.draw_colored_polygon(_star(c, s, s * 0.3), W)
			ci.draw_circle(c + Vector2(s * 0.7, -s * 0.6), s * 0.15, W, true, -1.0, true)
		"bloom":
			for i in 5:
				var a := TAU * i / 5.0
				ci.draw_circle(c + Vector2(cos(a), sin(a)) * s * 0.48, s * 0.36, W, true, -1.0, true)
			ci.draw_circle(c, s * 0.3, Color("ffd34d"), true, -1.0, true)
		"focus":
			ci.draw_set_transform(c, 0.0, Vector2(1.0, 0.6))
			ci.draw_circle(Vector2.ZERO, s * 0.9, W, true, -1.0, true)
			ci.draw_set_transform(Vector2.ZERO, 0.0, Vector2.ONE)
			ci.draw_circle(c, s * 0.38, ink, true, -1.0, true)
			ci.draw_circle(c + Vector2(-s * 0.12, -s * 0.12), s * 0.12, W, true, -1.0, true)
		"armor":
			ci.draw_colored_polygon(PackedVector2Array([c + Vector2(0, -0.9) * s, c + Vector2(0.75, -0.6) * s, c + Vector2(0.65, 0.2) * s,
				c + Vector2(0, 0.95) * s, c + Vector2(-0.65, 0.2) * s, c + Vector2(-0.75, -0.6) * s]), W)
			ci.draw_line(c + Vector2(0, -0.6) * s, c + Vector2(0, 0.6) * s, col, lw * 0.7, true)
		"greed":
			ci.draw_circle(c + Vector2(0, s * 0.2), s * 0.65, W, true, -1.0, true)
			ci.draw_colored_polygon(PackedVector2Array([c + Vector2(-0.35, -0.45) * s, c + Vector2(0.35, -0.45) * s, c + Vector2(0.55, -0.85) * s, c + Vector2(-0.55, -0.85) * s]), W)
			ci.draw_circle(c + Vector2(0, s * 0.22), s * 0.25, Color("ffd34d"), true, -1.0, true)
		"snack":
			ci.draw_circle(c + Vector2(-s * 0.25, s * 0.15), s * 0.5, W, true, -1.0, true)
			ci.draw_circle(c + Vector2(s * 0.3, s * 0.15), s * 0.5, Color("ffe1ea"), true, -1.0, true)
			ci.draw_circle(c + Vector2(0, -s * 0.35), s * 0.45, Color("d6f5c8"), true, -1.0, true)
		_:
			ci.draw_circle(c, s * 0.4, W, true, -1.0, true)


## 레벨업 카드용 아이콘 Control
class IconBox extends Control:
	const SI := preload("res://scripts/ui/skill_icons.gd")
	var id := ""
	var col := Color.WHITE
	var key := ""
	var t := 0.0
	var shine := false

	func _process(delta: float) -> void:
		t += delta
		if shine:
			queue_redraw()

	func _draw() -> void:
		var c := size / 2.0
		var r := minf(size.x, size.y) * 0.5 - 4.0
		if shine:
			var rb := Color.from_hsv(fmod(t * 0.6, 1.0), 0.5, 1.0)
			draw_circle(c, r + 4.0, Color(rb, 0.8), true, -1.0, true)
		SI.draw(self, id, c, r, col)
		if key != "":
			var f: Font = GameData.font
			var bc := c + Vector2(r * 0.72, r * 0.72)
			draw_circle(bc, 15.0, Color("6b4f3f"), true, -1.0, true)
			if f:
				draw_string(f, bc + Vector2(-6, 8), key, HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Color.WHITE)
