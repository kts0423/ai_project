extends Node2D
## 별사탕 탄환. 충돌 판정은 run.gd 에서 합니다.

const Shapes := preload("res://scripts/util/shapes.gd")

var vel := Vector2.ZERO
var dmg := 10.0
var pierce := 0
var life := 1.4
var radius := 11.0
var hit_ids := {}
var spin := 0.0
var dead := false


func _process(delta: float) -> void:
	if dead:
		return
	position += vel * delta
	spin += delta * 9.0
	life -= delta
	if life <= 0.0:
		dead = true
		visible = false
	queue_redraw()


func _draw() -> void:
	var pts := Shapes.star_pts(Vector2.ZERO, radius + 2.0, radius * 0.5, spin)
	draw_colored_polygon(pts, Color("ffe27a"))
	var closed := pts.duplicate()
	closed.append(pts[0])
	draw_polyline(closed, Color("e0912f"), 2.0, true)
