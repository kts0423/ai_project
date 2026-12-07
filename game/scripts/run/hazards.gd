extends Node2D
## 적의 공격: 탄환(씨앗·탄막)과 장판(예고 원 → 폭발). 판정은 run.gd 에서 합니다.

var bullets: Array = []   # {pos, vel, r, dmg, col, life}
var zones: Array = []     # {pos, r, t, T, dmg, kind}
var anim_t := 0.0


func _process(delta: float) -> void:
	anim_t += delta
	queue_redraw()


func _draw() -> void:
	for z in zones:
		var k: float = clampf(z["t"] / maxf(z["T"], 0.001), 0.0, 1.0)
		var r: float = z["r"]
		var col := Color("ff6b6b") if z["kind"] != "warn" else Color("ff9f43")
		draw_circle(z["pos"], r, Color(col, 0.10 + 0.12 * k), true, -1.0, true)
		draw_circle(z["pos"], r * k, Color(col, 0.22), true, -1.0, true)
		draw_arc(z["pos"], r, 0.0, TAU, 48, Color(col, 0.85), 3.0, true)
		# 깜빡이는 '!' 대신 안쪽 점선 원
		var n := 16
		for i in n:
			if i % 2 == 0:
				var a0 := TAU * i / n + anim_t
				draw_arc(z["pos"], r * 0.7, a0, a0 + TAU / n, 4, Color(col, 0.6), 2.0, true)
	for b in bullets:
		var col: Color = b["col"]
		var r: float = b["r"]
		draw_circle(b["pos"], r * 1.7, Color(col, 0.25), true, -1.0, true)
		draw_circle(b["pos"], r, col, true, -1.0, true)
		draw_arc(b["pos"], r, 0.0, TAU, 16, col.darkened(0.45), 2.0, true)
		draw_circle(b["pos"] + Vector2(-r * 0.3, -r * 0.3), r * 0.3, Color(1, 1, 1, 0.8), true, -1.0, true)
