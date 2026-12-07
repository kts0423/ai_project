extends Node2D
## 데미지 숫자, 파티클, 파동, 번개 등 잠깐 보였다 사라지는 효과를 한 노드에서 그립니다.

const FONT := preload("res://assets/fonts/Jua-Regular.ttf")

var texts: Array = []
var parts: Array = []
var rings: Array = []
var bolts: Array = []


func text(pos: Vector2, s: String, col: Color, size: int = 26, life: float = 0.7) -> void:
	texts.append({"pos": pos, "s": s, "col": col, "size": size, "t": 0.0, "life": life})


func damage_number(pos: Vector2, amount: float, crit: bool) -> void:
	if texts.size() > 80:
		return
	if crit:
		text(pos, "%d!" % int(amount), Color("ffb627"), 36, 0.8)
	else:
		text(pos, str(int(amount)), Color.WHITE, 24, 0.55)


func burst(pos: Vector2, col: Color, n: int = 8, spd: float = 220.0) -> void:
	for i in n:
		var a := randf() * TAU
		parts.append({"pos": pos, "vel": Vector2(cos(a), sin(a)) * spd * randf_range(0.4, 1.0),
			"col": col, "t": 0.0, "life": randf_range(0.3, 0.6), "r": randf_range(3.0, 6.0)})


func ring(pos: Vector2, radius: float, col: Color, life: float = 0.4) -> void:
	rings.append({"pos": pos, "r": radius, "col": col, "t": 0.0, "life": life})


func bolt(target: Vector2) -> void:
	var pts := PackedVector2Array()
	var start := target + Vector2(randf_range(-40, 40), -360)
	var steps := 7
	for i in steps + 1:
		var p := start.lerp(target, float(i) / steps)
		if i > 0 and i < steps:
			p.x += randf_range(-18, 18)
		pts.append(p)
	bolts.append({"pts": pts, "t": 0.0, "life": 0.25})


func _process(delta: float) -> void:
	for arr in [texts, parts, rings, bolts]:
		for e in arr:
			e["t"] += delta
	for p in parts:
		p["pos"] += p["vel"] * delta
		p["vel"] *= 0.9
	for t in texts:
		t["pos"] += Vector2(0, -50.0 * delta)
	texts = texts.filter(func(e): return e["t"] < e["life"])
	parts = parts.filter(func(e): return e["t"] < e["life"])
	rings = rings.filter(func(e): return e["t"] < e["life"])
	bolts = bolts.filter(func(e): return e["t"] < e["life"])
	queue_redraw()


func _draw() -> void:
	for r in rings:
		var k: float = r["t"] / r["life"]
		var c: Color = r["col"]
		draw_circle(r["pos"], r["r"] * (0.3 + 0.7 * k), Color(c, 0.18 * (1.0 - k)))
		draw_arc(r["pos"], r["r"] * (0.3 + 0.7 * k), 0.0, TAU, 48, Color(c, 0.9 * (1.0 - k)), 6.0, true)
	for b in bolts:
		var k: float = b["t"] / b["life"]
		draw_polyline(b["pts"], Color(0.85, 0.75, 1.0, 1.0 - k), 9.0, true)
		draw_polyline(b["pts"], Color(1, 1, 1, 1.0 - k), 3.5, true)
	for p in parts:
		var k: float = p["t"] / p["life"]
		draw_circle(p["pos"], p["r"] * (1.0 - k * 0.6), Color(p["col"], 1.0 - k))
	for t in texts:
		var k: float = t["t"] / t["life"]
		var a := 1.0 if k < 0.6 else 1.0 - (k - 0.6) / 0.4
		var sz: int = t["size"]
		var pos: Vector2 = t["pos"] - Vector2(sz * 0.5 * t["s"].length() * 0.5, 0)
		draw_string_outline(FONT, pos, t["s"], HORIZONTAL_ALIGNMENT_LEFT, -1, sz, 6, Color(0.42, 0.31, 0.25, a))
		draw_string(FONT, pos, t["s"], HORIZONTAL_ALIGNMENT_LEFT, -1, sz, Color(t["col"], a))
