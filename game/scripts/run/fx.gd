extends Node2D
## 잠깐 보였다 사라지는 모든 효과를 그립니다.
## - 이 노드(일반 합성): 파티클, 폭죽 종이, 데미지 숫자
## - glow 자식: 빛 번짐, 충격파, 번개, 빔, 반짝이 (밝은 파스텔 배경에서 색이 살도록 일반 합성 + 부드러운 후광)

const MAX_PARTS := 700
const MAX_TEXTS := 90

var texts: Array = []
var parts: Array = []     # 둥근 파티클
var confetti: Array = []  # 회전하는 종이 조각
var glow: GlowLayer


class GlowLayer extends Node2D:
	var rings: Array = []
	var orbs: Array = []      # 부드럽게 퍼지는 빛
	var sparks: Array = []    # 4갈래 반짝이
	var bolts: Array = []
	var beams: Array = []

	func step(delta: float) -> void:
		for arr in [rings, orbs, sparks, bolts, beams]:
			for e in arr:
				e["t"] += delta
		rings = rings.filter(func(e): return e["t"] < e["life"])
		orbs = orbs.filter(func(e): return e["t"] < e["life"])
		sparks = sparks.filter(func(e): return e["t"] < e["life"])
		bolts = bolts.filter(func(e): return e["t"] < e["life"])
		beams = beams.filter(func(e): return e["t"] < e["life"])
		for s in sparks:
			s["pos"] += s["vel"] * delta
			s["vel"] *= 0.88
		queue_redraw()

	func soft_circle(c: Vector2, r: float, col: Color) -> void:
		# 여러 겹 원으로 가장자리가 부드러운 빛을 흉내냅니다.
		for i in 4:
			var k := 1.0 - float(i) / 4.0
			draw_circle(c, r * k, Color(col, col.a * 0.28), true, -1.0, true)

	func _draw() -> void:
		for o in orbs:
			var k: float = o["t"] / o["life"]
			var col: Color = o["col"]
			soft_circle(o["pos"], o["r"] * (0.6 + 0.6 * k), Color(col, (1.0 - k) * col.a))
		for r in rings:
			var k: float = r["t"] / r["life"]
			var e := 1.0 - pow(1.0 - k, 3.0)  # ease-out
			var c: Color = r["col"]
			var rad: float = r["r"] * (0.15 + 0.85 * e)
			var a := 1.0 - k
			draw_circle(r["pos"], rad, Color(c, 0.10 * a), true, -1.0, true)
			draw_arc(r["pos"], rad, 0.0, TAU, 64, Color(c, 0.35 * a), r["w"] * 2.6, true)
			draw_arc(r["pos"], rad, 0.0, TAU, 64, Color(c.lightened(0.5), 0.9 * a), r["w"], true)
		for b in beams:
			var k: float = b["t"] / b["life"]
			var a := 1.0 - k * k
			var w: float = b["w"] * (1.0 + 0.12 * sin(b["t"] * 60.0)) * (1.0 - 0.6 * k)
			var cols: Array = b["cols"]
			var n := cols.size()
			var band := w / float(n)
			# 바깥 후광
			draw_line(b["a"], b["b"], Color(1, 1, 1, 0.35 * a), w * 1.6, true)
			for i in n:
				var off: Vector2 = b["perp"] * (float(i) - float(n - 1) / 2.0) * band
				draw_line(b["a"] + off, b["b"] + off, Color(cols[i], 0.9 * a), band * 1.15, true)
			draw_line(b["a"], b["b"], Color(1, 1, 1, 0.8 * a), band * 1.2, true)
			soft_circle(b["a"], w * 0.9, Color(1, 1, 1, 0.7 * a))
			soft_circle(b["b"], w * 0.7, Color(cols[0], 0.5 * a))
		for b in bolts:
			var k: float = b["t"] / b["life"]
			var col: Color = b["col"]
			draw_polyline(b["pts"], Color(col, 0.45 * (1.0 - k)), 16.0, true)
			draw_polyline(b["pts"], Color(col.lightened(0.4), 1.0 - k), 7.0, true)
			draw_polyline(b["pts"], Color(1, 1, 1, 1.0 - k), 2.5, true)
		for s in sparks:
			var k: float = s["t"] / s["life"]
			var sz: float = s["size"] * (1.0 - k)
			if sz < 1.0:
				continue
			var c: Color = s["col"]
			var p: Vector2 = s["pos"]
			var rot: float = s["rot"] + s["t"] * 4.0
			var d1 := Vector2(cos(rot), sin(rot)) * sz
			var d2 := Vector2(-d1.y, d1.x)
			draw_colored_polygon(PackedVector2Array([p - d1, p + d2 * 0.22, p + d1, p - d2 * 0.22]), Color(c, 1.0 - k))
			draw_colored_polygon(PackedVector2Array([p - d2, p + d1 * 0.22, p + d2, p - d1 * 0.22]), Color(c, 1.0 - k))
			draw_circle(p, sz * 0.25, Color(1, 1, 1, 1.0 - k), true, -1.0, true)


func _ready() -> void:
	glow = GlowLayer.new()
	add_child(glow)


# ---------------------------------------------------------------- 생성 함수

func text(pos: Vector2, s: String, col: Color, size: int = 26, life: float = 0.7) -> void:
	if texts.size() >= MAX_TEXTS:
		texts.pop_front()
	texts.append({"pos": pos, "s": s, "col": col, "size": size, "t": 0.0, "life": life,
		"vel": Vector2(randf_range(-30, 30), -90.0)})


func damage_number(pos: Vector2, amount: float, crit: bool) -> void:
	if crit:
		text(pos, "%d!" % int(amount), Color("ffb627"), 38, 0.85)
		spark(pos, Color("ffd36e"), 3, 26.0)
	else:
		text(pos, str(int(amount)), Color.WHITE, 24, 0.55)


func burst(pos: Vector2, col: Color, n: int = 8, spd: float = 220.0) -> void:
	for i in n:
		if parts.size() >= MAX_PARTS:
			return
		var a := randf() * TAU
		parts.append({"pos": pos, "vel": Vector2(cos(a), sin(a)) * spd * randf_range(0.4, 1.0),
			"col": col, "t": 0.0, "life": randf_range(0.3, 0.6), "r": randf_range(3.0, 6.5)})


const CONFETTI_COLS := [Color("ff8fab"), Color("ffd36e"), Color("8fd3ff"), Color("b8f2a0"), Color("c7a2ff"), Color("ffffff")]


func confetti_burst(pos: Vector2, n: int = 20, spd: float = 360.0) -> void:
	for i in n:
		if confetti.size() >= 350:
			return
		var a := randf() * TAU
		confetti.append({"pos": pos, "vel": Vector2(cos(a), sin(a)) * spd * randf_range(0.3, 1.0) + Vector2(0, -120),
			"col": CONFETTI_COLS[randi() % CONFETTI_COLS.size()], "t": 0.0, "life": randf_range(0.6, 1.1),
			"rot": randf() * TAU, "spin": randf_range(-12, 12), "w": randf_range(5, 9), "h": randf_range(3, 5)})


func ring(pos: Vector2, radius: float, col: Color, life: float = 0.4, width: float = 5.0) -> void:
	glow.rings.append({"pos": pos, "r": radius, "col": col, "t": 0.0, "life": life, "w": width})


func orb(pos: Vector2, radius: float, col: Color, life: float = 0.35) -> void:
	glow.orbs.append({"pos": pos, "r": radius, "col": col, "t": 0.0, "life": life})


func spark(pos: Vector2, col: Color, n: int = 4, size: float = 16.0, spd: float = 160.0) -> void:
	for i in n:
		if glow.sparks.size() >= 300:
			return
		var a := randf() * TAU
		glow.sparks.append({"pos": pos, "vel": Vector2(cos(a), sin(a)) * spd * randf_range(0.3, 1.0), "col": col,
			"t": 0.0, "life": randf_range(0.25, 0.5), "size": size * randf_range(0.6, 1.0), "rot": randf() * TAU})


## 맞은 자리의 작은 타격 스파크
func hit(pos: Vector2, col: Color) -> void:
	if glow.sparks.size() < 200:
		glow.sparks.append({"pos": pos, "vel": Vector2.ZERO, "col": col.lightened(0.3), "t": 0.0, "life": 0.18,
			"size": 18.0, "rot": randf() * TAU})
	burst(pos, col, 2, 160.0)


func _bolt_points(a: Vector2, b: Vector2, jag: float) -> PackedVector2Array:
	var pts := PackedVector2Array()
	var steps := maxi(3, int(a.distance_to(b) / 45.0))
	var perp := (b - a).normalized().orthogonal()
	for i in steps + 1:
		var p := a.lerp(b, float(i) / steps)
		if i > 0 and i < steps:
			p += perp * randf_range(-jag, jag)
		pts.append(p)
	return pts


## 하늘에서 떨어지는 번개
func bolt(target: Vector2, col: Color = Color("c7a2ff")) -> void:
	var start := target + Vector2(randf_range(-40, 40), -380)
	glow.bolts.append({"pts": _bolt_points(start, target, 20.0), "t": 0.0, "life": 0.28, "col": col})
	orb(target, 46.0, col, 0.3)


## 두 지점을 잇는 번개 (연쇄 번개)
func arc_bolt(a: Vector2, b: Vector2, col: Color) -> void:
	glow.bolts.append({"pts": _bolt_points(a, b, 14.0), "t": 0.0, "life": 0.25, "col": col})


const RAINBOW := [Color("ff7b9c"), Color("ffb36e"), Color("ffe66e"), Color("8fe388"), Color("7ec8ff"), Color("b59cff")]


func beam(a: Vector2, b: Vector2, width: float, life: float = 0.35) -> void:
	glow.beams.append({"a": a, "b": b, "w": width, "t": 0.0, "life": life, "cols": RAINBOW,
		"perp": (b - a).normalized().orthogonal()})


# ---------------------------------------------------------------- 갱신 / 그리기

func _process(delta: float) -> void:
	for arr in [texts, parts, confetti]:
		for e in arr:
			e["t"] += delta
	for p in parts:
		p["pos"] += p["vel"] * delta
		p["vel"] *= 0.9
	for c in confetti:
		c["pos"] += c["vel"] * delta
		c["vel"] = c["vel"] * 0.94 + Vector2(0, 520.0 * delta)
		c["rot"] += c["spin"] * delta
	for t in texts:
		t["pos"] += t["vel"] * delta
		t["vel"] *= 0.92
	texts = texts.filter(func(e): return e["t"] < e["life"])
	parts = parts.filter(func(e): return e["t"] < e["life"])
	confetti = confetti.filter(func(e): return e["t"] < e["life"])
	glow.step(delta)
	queue_redraw()


func _draw() -> void:
	for p in parts:
		var k: float = p["t"] / p["life"]
		draw_circle(p["pos"], p["r"] * (1.0 - k * 0.6), Color(p["col"], 1.0 - k), true, -1.0, true)
	for c in confetti:
		var k: float = c["t"] / c["life"]
		var xf := Transform2D(c["rot"], c["pos"])
		var w: float = c["w"]
		var h: float = maxf(0.8, c["h"] * absf(cos(c["t"] * 9.0)))
		var quad := PackedVector2Array([Vector2(-w, -h), Vector2(w, -h), Vector2(w, h), Vector2(-w, h)])
		draw_colored_polygon(xf * quad, Color(c["col"], 1.0 - k * k))
	var font: Font = GameData.font
	if font == null:
		return
	for t in texts:
		var k: float = t["t"] / t["life"]
		var a := 1.0 if k < 0.6 else 1.0 - (k - 0.6) / 0.4
		# 처음에 크게 튀어나왔다가 줄어드는 팝 효과
		var pop := 1.0 + 0.5 * maxf(0.0, 1.0 - t["t"] / 0.12)
		var sz := int(t["size"] * pop)
		var s: String = t["s"]
		var w := font.get_string_size(s, HORIZONTAL_ALIGNMENT_LEFT, -1, sz).x
		var pos: Vector2 = t["pos"] - Vector2(w / 2.0, 0)
		draw_string_outline(font, pos, s, HORIZONTAL_ALIGNMENT_LEFT, -1, sz, 7, Color(0.42, 0.31, 0.25, a))
		draw_string(font, pos, s, HORIZONTAL_ALIGNMENT_LEFT, -1, sz, Color(t["col"], a))
