extends Node2D
## 적의 공격: 탄환(씨앗·탄막)과 장판(예고 원 → 폭발). 판정은 run.gd 에서 합니다.

const A := preload("res://scripts/run/fx_atlas.gd")

var bullets: Array = []   # {pos, vel, r, dmg, col, life}
var zones: Array = []     # {pos, r, t, T, dmg, kind}
var anim_t := 0.0


func _process(delta: float) -> void:
	anim_t += delta
	queue_redraw()


func _draw() -> void:
	# 이펙트 아틀라스 한 장으로 그려서 탄이 수백 개여도 한 번에 묶입니다.
	var tex: Texture2D = A.texture()
	# 점액은 바닥에 깔리므로 먼저
	for z in zones:
		if z["kind"] != "slime":
			continue
		var k: float = z["t"] / maxf(z["T"], 0.001)
		var a := minf(1.0, z["t"] * 4.0) * (1.0 - k * k)
		var zp: Vector2 = z["pos"]
		var r: float = z["r"]
		A.ellipse(self, tex, zp, r * 1.15, r * 0.75, Color(0.72, 0.55, 0.9, 0.35 * a))
		A.ellipse(self, tex, zp + Vector2(r * 0.25, -r * 0.1), r * 0.5, r * 0.3, Color(0.85, 0.75, 1.0, 0.35 * a))
	for z in zones:
		if z["kind"] == "slime":
			continue
		var k: float = clampf(z["t"] / maxf(z["T"], 0.001), 0.0, 1.0)
		var r: float = z["r"]
		var col := Color("ff6b6b")
		if z["kind"] == "warn":
			col = Color("ff9f43")
		elif z["kind"] == "zap":
			col = Color("6f9cff")
		var zp: Vector2 = z["pos"]
		A.ellipse(self, tex, zp, r, r, Color(col, 0.10 + 0.12 * k))
		A.ellipse(self, tex, zp, r * k, r * k, Color(col, 0.22))
		A.ring(self, tex, zp, r, 3.0, Color(col, 0.85))
		# 깜빡이는 '!' 대신 안쪽 점선 원 (짧은 띠 8개)
		var n := 16
		for i in n:
			if i % 2 == 0:
				var a0 := TAU * i / n + anim_t
				var a1 := a0 + TAU / n
				A.line(self, tex, zp + Vector2(cos(a0), sin(a0)) * r * 0.7, zp + Vector2(cos(a1), sin(a1)) * r * 0.7, 2.6, Color(col, 0.6))
	for b in bullets:
		var col: Color = b["col"]
		var r: float = b["r"]
		var bp: Vector2 = b["pos"]
		A.ellipse(self, tex, bp, r * 1.7, r * 1.7, Color(col, 0.25))
		A.disc(self, tex, bp, r, col, col.darkened(0.45), 2.0)
		A.ellipse(self, tex, bp + Vector2(-r * 0.3, -r * 0.3), r * 0.3, r * 0.3, Color(1, 1, 1, 0.8))
