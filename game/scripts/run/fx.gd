extends Node2D
## 잠깐 보였다 사라지는 모든 효과를 그립니다.
## - 이 노드(일반 합성): 파티클, 폭죽 종이, 데미지 숫자
## - glow 자식: 빛 번짐, 충격파, 번개, 빔, 반짝이 (밝은 파스텔 배경에서 색이 살도록 일반 합성 + 부드러운 후광)

const A := preload("res://scripts/run/fx_atlas.gd")
const MAX_PARTS := 700
const MAX_TEXTS := 45
const MAX_FLARES := 160
const MAX_STREAKS := 500
const MAX_PETALS := 300

var texts: Array = []
var parts: Array = []     # 둥근 파티클
var confetti: Array = []  # 회전하는 종이 조각
var streaks: Array = []   # 속도선: 진행 방향으로 늘어난 빛 조각
var petals: Array = []    # 흩날리는 꽃잎
var glow: GlowLayer
var add_layer: AddLayer   # 가산 합성(빛이 겹칠수록 밝아짐): 작고 밝은 섬광만


## 작고 밝은 섬광 전용. 크게 쓰면 파스텔 배경이 하얗게 날아가므로 반지름을 작게 유지합니다.
class AddLayer extends Node2D:
	var flares: Array = []

	func _init() -> void:
		var m := CanvasItemMaterial.new()
		m.blend_mode = CanvasItemMaterial.BLEND_MODE_ADD
		material = m

	func step(delta: float) -> void:
		for f in flares:
			f["t"] += delta
		flares = flares.filter(func(f): return f["t"] < f["life"])
		queue_redraw()

	func _draw() -> void:
		var tex: Texture2D = A.texture()
		for f in flares:
			var k: float = f["t"] / f["life"]
			var col: Color = f["col"]
			var r: float = f["r"] * (0.7 + 0.5 * k)
			A.glow_at(self, tex, f["pos"], r, Color(col, col.a * (1.0 - k) * 0.8))
			if f["star"]:
				var s: float = r * 1.3 * (1.0 - k)
				A.quad(self, tex, A.STAR, f["pos"], Vector2(s, 0), Vector2(0, s), Color(col, (1.0 - k)))


class GlowLayer extends Node2D:
	var pillars: Array = []   # 위로 솟는 빛기둥
	var rings: Array = []
	var orbs: Array = []      # 부드럽게 퍼지는 빛
	var sparks: Array = []    # 4갈래 반짝이
	var bolts: Array = []
	var beams: Array = []

	func step(delta: float) -> void:
		for arr in [rings, orbs, sparks, bolts, beams, pillars]:
			for e in arr:
				e["t"] += delta
		pillars = pillars.filter(func(e): return e["t"] < e["life"])
		rings = rings.filter(func(e): return e["t"] < e["life"])
		orbs = orbs.filter(func(e): return e["t"] < e["life"])
		sparks = sparks.filter(func(e): return e["t"] < e["life"])
		bolts = bolts.filter(func(e): return e["t"] < e["life"])
		beams = beams.filter(func(e): return e["t"] < e["life"])
		for s in sparks:
			s["pos"] += s["vel"] * delta
			s["vel"] *= 0.88
		queue_redraw()

	func _draw() -> void:
		var tex: Texture2D = A.texture()
		for p in pillars:
			var k: float = p["t"] / p["life"]
			var a := sin(minf(1.0, k * 4.0) * PI * 0.5) * (1.0 - k)
			var h: float = p["h"] * (0.4 + 0.6 * minf(1.0, k * 3.0))
			var w: float = p["w"] * (1.0 - k * 0.5)
			var base: Vector2 = p["pos"]
			var c := base - Vector2(0, h * 0.5)
			A.quad(self, tex, A.LINE, c, Vector2(0, h * 0.5), Vector2(w * 1.8, 0), Color(p["col"], 0.35 * a))
			A.quad(self, tex, A.LINE, c, Vector2(0, h * 0.5), Vector2(w * 0.6, 0), Color(1, 1, 1, 0.8 * a))
			A.ellipse(self, tex, base, w * 2.2, w * 0.8, Color(p["col"], 0.5 * a))
		for o in orbs:
			var k: float = o["t"] / o["life"]
			var col: Color = o["col"]
			A.glow_at(self, tex, o["pos"], o["r"] * (0.6 + 0.6 * k), Color(col, (1.0 - k) * col.a))
		for r in rings:
			var k: float = r["t"] / r["life"]
			var e := 1.0 - pow(1.0 - k, 3.0)  # ease-out
			var c: Color = r["col"]
			var rad: float = maxf(r["r"] * (0.15 + 0.85 * e), 1.0)
			var a := 1.0 - k
			A.rect(self, tex, A.DOT, r["pos"], rad / 0.94, Color(c, 0.10 * a))
			A.ring(self, tex, r["pos"], rad, r["w"] * 2.6, Color(c, 0.35 * a))
			A.ring(self, tex, r["pos"], rad, r["w"], Color(c.lightened(0.5), 0.9 * a))
		for b in beams:
			var k: float = b["t"] / b["life"]
			var a := 1.0 - k * k
			var w: float = b["w"] * (1.0 + 0.12 * sin(b["t"] * 60.0)) * (1.0 - 0.6 * k)
			var cols: Array = b["cols"]
			var n := cols.size()
			var band := w / float(n)
			# 바깥 후광
			A.line(self, tex, b["a"], b["b"], w * 1.6, Color(1, 1, 1, 0.35 * a))
			for i in n:
				var off: Vector2 = b["perp"] * (float(i) - float(n - 1) / 2.0) * band
				A.line(self, tex, b["a"] + off, b["b"] + off, band * 1.15, Color(cols[i], 0.9 * a))
			A.line(self, tex, b["a"], b["b"], band * 1.2, Color(1, 1, 1, 0.8 * a))
			A.glow_at(self, tex, b["a"], w * 0.9, Color(1, 1, 1, 0.7 * a))
			A.glow_at(self, tex, b["b"], w * 0.7, Color(cols[0], 0.5 * a))
		for b in bolts:
			var k: float = b["t"] / b["life"]
			var col: Color = b["col"]
			var pts: PackedVector2Array = b["pts"]
			A.polyline(self, tex, pts, 16.0, Color(col, 0.45 * (1.0 - k)))
			A.polyline(self, tex, pts, 7.0, Color(col.lightened(0.4), 1.0 - k))
			A.polyline(self, tex, pts, 2.5, Color(1, 1, 1, 1.0 - k))
		for s in sparks:
			var k: float = s["t"] / s["life"]
			var sz: float = s["size"] * (1.0 - k)
			if sz < 1.0:
				continue
			var rot: float = s["rot"] + s["t"] * 4.0
			var d1 := Vector2(cos(rot), sin(rot)) * sz / 0.96
			A.quad(self, tex, A.STAR, s["pos"], d1, Vector2(-d1.y, d1.x), Color(s["col"], 1.0 - k))
		for s in sparks:
			var k: float = s["t"] / s["life"]
			var sz: float = s["size"] * (1.0 - k)
			if sz >= 1.0:
				A.rect(self, tex, A.DOT, s["pos"], sz * 0.25 / 0.94, Color(1, 1, 1, 1.0 - k))


func _ready() -> void:
	A.texture()  # 아틀라스를 미리 만들어 첫 이펙트 때 멈칫하지 않게
	glow = GlowLayer.new()
	add_child(glow)
	add_layer = AddLayer.new()
	add_child(add_layer)


# ---------------------------------------------------------------- 생성 함수

func text(pos: Vector2, s: String, col: Color, size: int = 26, life: float = 0.7) -> void:
	if texts.size() >= MAX_TEXTS:
		texts.pop_front()
	texts.append({"pos": pos, "s": s, "col": col, "size": size, "t": 0.0, "life": life,
		"vel": Vector2(randf_range(-30, 30), -90.0)})


func damage_number(pos: Vector2, amount: float, crit: bool) -> void:
	if not GameData.damage_numbers:
		return
	if crit:
		text(pos, "%d!" % int(amount), Color("ffb627"), 38, 0.85)
		spark(pos, Color("ffd36e"), 3, 26.0)
		flare(pos + Vector2(0, 20), 34.0, Color(1.0, 0.85, 0.5), 0.18)
		streak_burst(pos + Vector2(0, 20), Color("fff0b0"), 4, 480.0)
	elif texts.size() < 30:
		text(pos, str(int(amount)), Color.WHITE, 24, 0.55)


## 그래픽 품질 설정에 따라 입자 수를 줄입니다 (낮음 40%, 보통 70%, 높음 100%).
static func q(n: int) -> int:
	return maxi(1, int(round(n * [0.4, 0.7, 1.0][GameData.gfx_quality])))


func burst(pos: Vector2, col: Color, n: int = 8, spd: float = 220.0) -> void:
	for i in q(n):
		if parts.size() >= MAX_PARTS:
			return
		var a := randf() * TAU
		parts.append({"pos": pos, "vel": Vector2(cos(a), sin(a)) * spd * randf_range(0.4, 1.0),
			"col": col, "t": 0.0, "life": randf_range(0.3, 0.6), "r": randf_range(3.0, 6.5)})


const CONFETTI_COLS := [Color("ff8fab"), Color("ffd36e"), Color("8fd3ff"), Color("b8f2a0"), Color("c7a2ff"), Color("ffffff")]


func confetti_burst(pos: Vector2, n: int = 20, spd: float = 360.0) -> void:
	for i in q(n):
		if confetti.size() >= 350:
			return
		var a := randf() * TAU
		confetti.append({"pos": pos, "vel": Vector2(cos(a), sin(a)) * spd * randf_range(0.3, 1.0) + Vector2(0, -120),
			"col": CONFETTI_COLS[randi() % CONFETTI_COLS.size()], "t": 0.0, "life": randf_range(0.6, 1.1),
			"rot": randf() * TAU, "spin": randf_range(-12, 12), "w": randf_range(5, 9), "h": randf_range(3, 5)})


## 가산 섬광 (star=true 면 십자 반짝임도)
func flare(pos: Vector2, radius: float, col: Color, life: float = 0.2, star: bool = true) -> void:
	if add_layer.flares.size() >= MAX_FLARES:
		return
	add_layer.flares.append({"pos": pos, "r": radius, "col": col, "t": 0.0, "life": life, "star": star})


## 사방으로 튀는 속도선
func streak_burst(pos: Vector2, col: Color, n: int = 6, spd: float = 420.0) -> void:
	for i in q(n):
		if streaks_list_full():
			return
		var a := randf() * TAU
		streaks.append({"pos": pos, "vel": Vector2(cos(a), sin(a)) * spd * randf_range(0.5, 1.0), "col": col,
			"t": 0.0, "life": randf_range(0.18, 0.32), "w": randf_range(2.0, 3.5)})


func streaks_list_full() -> bool:
	return streaks.size() >= MAX_STREAKS


func petal_burst(pos: Vector2, col: Color, n: int = 8, spd: float = 200.0) -> void:
	for i in q(n):
		if petals.size() >= MAX_PETALS:
			return
		var a := randf() * TAU
		petals.append({"pos": pos, "vel": Vector2(cos(a), sin(a)) * spd * randf_range(0.3, 1.0), "col": col,
			"t": 0.0, "life": randf_range(0.5, 0.9), "rot": randf() * TAU, "spin": randf_range(-8, 8)})


## 불씨: 위로 떠오르는 작은 불똥
func ember(pos: Vector2) -> void:
	if parts.size() >= MAX_PARTS:
		return
	parts.append({"pos": pos, "vel": Vector2(randf_range(-20, 20), randf_range(-140, -70)),
		"col": Color("ffb36e") if randf() < 0.6 else Color("ffe08a"), "t": 0.0, "life": randf_range(0.35, 0.6),
		"r": randf_range(2.5, 4.5)})


## 물방울: 비눗방울이 터질 때
func droplets(pos: Vector2, n: int, spd: float) -> void:
	burst(pos, Color("bfefff"), n, spd * 0.5)
	streak_burst(pos, Color(0.85, 0.97, 1.0), maxi(2, n >> 1), spd)


## 빛기둥: 레벨업·진화
func pillar(pos: Vector2, col: Color, h: float = 420.0, w: float = 46.0, life: float = 0.7) -> void:
	glow.pillars.append({"pos": pos, "col": col, "h": h, "w": w, "t": 0.0, "life": life})


func ring(pos: Vector2, radius: float, col: Color, life: float = 0.4, width: float = 5.0) -> void:
	glow.rings.append({"pos": pos, "r": radius, "col": col, "t": 0.0, "life": life, "w": width})


func orb(pos: Vector2, radius: float, col: Color, life: float = 0.35) -> void:
	glow.orbs.append({"pos": pos, "r": radius, "col": col, "t": 0.0, "life": life})


func spark(pos: Vector2, col: Color, n: int = 4, size: float = 16.0, spd: float = 160.0) -> void:
	for i in q(n):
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
	if randf() < 0.35:
		flare(pos, 14.0, col.lightened(0.4), 0.12, false)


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
	for arr in [texts, parts, confetti, streaks, petals]:
		for e in arr:
			e["t"] += delta
	for st in streaks:
		st["pos"] += st["vel"] * delta
		st["vel"] *= 0.86
	for pt in petals:
		pt["pos"] += pt["vel"] * delta
		pt["vel"] = pt["vel"] * 0.93 + Vector2(0, 60.0 * delta)
		pt["rot"] += pt["spin"] * delta
	streaks = streaks.filter(func(e): return e["t"] < e["life"])
	petals = petals.filter(func(e): return e["t"] < e["life"])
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
	add_layer.step(delta)
	queue_redraw()


func _draw() -> void:
	var tex: Texture2D = A.texture()
	for p in parts:
		var k: float = p["t"] / p["life"]
		A.rect(self, tex, A.DOT, p["pos"], p["r"] * (1.0 - k * 0.6) / 0.94, Color(p["col"], 1.0 - k))
	for c in confetti:
		var k: float = c["t"] / c["life"]
		var rot: float = c["rot"]
		var h: float = maxf(0.8, c["h"] * absf(cos(c["t"] * 9.0)))
		var ax := Vector2(cos(rot), sin(rot))
		A.quad(self, tex, A.SQUARE, c["pos"], ax * c["w"], Vector2(-ax.y, ax.x) * h, Color(c["col"], 1.0 - k * k))
	for pt in petals:
		var k: float = pt["t"] / pt["life"]
		var ax := Vector2(cos(pt["rot"]), sin(pt["rot"]))
		var sq: float = 0.4 + 0.6 * absf(sin(pt["t"] * 7.0))
		A.quad(self, tex, A.DOT, pt["pos"], ax * 7.0, Vector2(-ax.y, ax.x) * 4.0 * sq, Color(pt["col"], 1.0 - k * k))
	for st in streaks:
		var k: float = st["t"] / st["life"]
		var v: Vector2 = st["vel"]
		var l := v.length()
		if l < 1.0:
			continue
		var d := v / l
		var sl := clampf(l * 0.05, 4.0, 26.0)
		A.quad(self, tex, A.DOT, st["pos"] - d * sl * 0.5, d * sl, d.orthogonal() * st["w"], Color(st["col"], 1.0 - k))
	var font: Font = GameData.font
	if font == null:
		return
	# 글자는 외곽선 → 본문 순서로, 크기별로 모아서 그려야 글꼴 텍스처가 덜 바뀝니다.
	var items: Array = []
	for t in texts:
		var k: float = t["t"] / t["life"]
		var a := 1.0 if k < 0.6 else 1.0 - (k - 0.6) / 0.4
		# 처음에 크게 튀어나왔다가 줄어드는 팝 효과 (크기는 4단위로 맞춰 글꼴 캐시를 줄임)
		var pop := 1.0 + 0.5 * maxf(0.0, 1.0 - t["t"] / 0.12)
		var sz := (int(t["size"] * pop) >> 2) << 2
		var s: String = t["s"]
		var w := font.get_string_size(s, HORIZONTAL_ALIGNMENT_LEFT, -1, sz).x
		items.append([sz, t["pos"] - Vector2(w / 2.0, 0), s, a, t["col"]])
	items.sort_custom(func(x, y): return x[0] < y[0])
	for it in items:
		draw_string_outline(font, it[1], it[2], HORIZONTAL_ALIGNMENT_LEFT, -1, it[0], 7, Color(0.42, 0.31, 0.25, it[3]))
	for it in items:
		draw_string(font, it[1], it[2], HORIZONTAL_ALIGNMENT_LEFT, -1, it[0], Color(it[4], it[3]))
