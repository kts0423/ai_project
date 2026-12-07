extends Node2D
## 끝없이 이어지는 파스텔 풀밭. 카메라 중심(focus) 주변만 그립니다.

const CELL := 150.0

var focus := Vector2.ZERO


func _process(_delta: float) -> void:
	queue_redraw()


func _hash(x: int, y: int) -> int:
	var h := (x * 73856093) ^ (y * 19349663)
	h = (h ^ (h >> 13)) * 1274126177
	return absi(h ^ (h >> 16))


func _draw() -> void:
	var half := get_viewport_rect().size * 0.5 + Vector2(CELL, CELL)
	draw_rect(Rect2(focus - half, half * 2.0), Color("cfeec0"))
	var x0 := int(floor((focus.x - half.x) / CELL))
	var x1 := int(floor((focus.x + half.x) / CELL))
	var y0 := int(floor((focus.y - half.y) / CELL))
	var y1 := int(floor((focus.y + half.y) / CELL))
	for x in range(x0, x1 + 1):
		for y in range(y0, y1 + 1):
			var h := _hash(x, y)
			var base := Vector2(x, y) * CELL + Vector2(h % 97, (h >> 8) % 97) + Vector2(25, 25)
			var kind := (h >> 16) % 10
			if kind < 3:
				# 풀 한 줌
				var g := Color("a8d99a")
				draw_line(base, base + Vector2(-6, -12), g, 3.0, true)
				draw_line(base, base + Vector2(0, -15), g, 3.0, true)
				draw_line(base, base + Vector2(6, -12), g, 3.0, true)
			elif kind < 5:
				# 작은 꽃
				var cols := [Color("ffd1dc"), Color("fff3a8"), Color("d9c8ff"), Color("ffffff")]
				var pc: Color = cols[(h >> 4) % cols.size()]
				for i in 5:
					var a := TAU * i / 5.0
					draw_circle(base + Vector2(cos(a), sin(a)) * 6.0, 4.5, pc)
				draw_circle(base, 3.5, Color("ffc94d"))
			elif kind == 5:
				draw_circle(base, 10.0, Color(1, 1, 1, 0.18))
