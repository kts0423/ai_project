extends Node2D
## 적 그림 (도형). 텍스처로 구울 때와 보스를 그릴 때 사용합니다.
## 상태는 sync() 로 enemy.gd 데이터에서 복사해 옵니다.

const Shapes := preload("res://scripts/util/shapes.gd")
const A := preload("res://scripts/run/fx_atlas.gd")

var kind := "jelly"
var max_hp := 10.0
var hp := 10.0
var radius := 20.0
var color := Color.WHITE
var target: Node2D
var flash := 0.0
var anim_t := 0.0
var is_boss := false
var slow_t := 0.0
var freeze_t := 0.0
var squash := 0.0
var telegraph := 0.0
var fade := 1.0
var baking := false  # 텍스처로 구울 때: 몸통만 그림
var src  # enemy.gd 데이터 (보스)


func sync(e) -> void:
	src = e
	kind = e.kind
	max_hp = e.max_hp
	hp = e.hp
	radius = e.radius
	color = e.color
	target = e.target
	flash = e.flash
	anim_t = e.anim_t
	is_boss = e.is_boss
	slow_t = e.slow_t
	freeze_t = e.freeze_t
	squash = e.squash
	telegraph = e.telegraph
	fade = e.fade
	position = e.position


func _process(_delta: float) -> void:
	if src != null:
		sync(src)
		visible = not src.dead
		queue_redraw()


func _draw() -> void:
	if baking:
		_draw_body()
		return
	# 맞으면 납작해졌다가 돌아오는 말랑한 타격감
	if is_boss:
		# 보스 발밑의 그림자 + 은은하게 맥박치는 후광 (이펙트 아틀라스 2장)
		var at := A.texture()
		var k := 0.5 + 0.5 * sin(anim_t * 2.5)
		A.ellipse(self, at, Vector2(0, radius * 0.95), radius * 1.05, radius * 0.3, Color(0, 0, 0, 0.18))
		A.glow_at(self, at, Vector2.ZERO, radius * (2.0 + 0.15 * k), Color(color.lightened(0.3), 0.22 + 0.12 * k))
		var sq := squash * 0.35
		draw_set_transform(Vector2.ZERO, 0.0, Vector2(1.0 + sq, 1.0 - sq))
		_draw_body()
		draw_set_transform(Vector2.ZERO, 0.0, Vector2.ONE)
	else:
		var shake := Vector2.ZERO
		if telegraph > 0.0:
			shake = Vector2(randf_range(-2, 2), randf_range(-2, 2))
		draw_set_transform(shake, 0.0, Vector2.ONE)
		_draw_body()
		draw_set_transform(Vector2.ZERO, 0.0, Vector2.ONE)
	_draw_overlays()


func _draw_overlays() -> void:
	if is_boss and src != null and src.enraged:
		# 2페이즈: 몸 주위로 붉은 기운이 일렁임
		var k := 0.5 + 0.5 * sin(anim_t * 8.0)
		draw_arc(Vector2.ZERO, radius * (1.18 + 0.06 * k), 0.0, TAU, 40, Color(1.0, 0.3, 0.35, 0.35 + 0.3 * k), 6.0, true)
		draw_arc(Vector2.ZERO, radius * (1.32 + 0.08 * k), 0.0, TAU, 40, Color(1.0, 0.55, 0.4, 0.2 + 0.2 * k), 3.0, true)
	if kind == "dasher" and telegraph > 0.0:
		draw_arc(Vector2.ZERO, radius * 1.4, 0.0, TAU, 24, Color(1, 0.4, 0.4, 0.8), 3.0)
	if freeze_t > 0.0:
		draw_circle(Vector2.ZERO, radius * 1.15, Color(0.75, 0.93, 1.0, 0.55))
		draw_arc(Vector2.ZERO, radius * 1.15, 0.0, TAU, 24, Color(1, 1, 1, 0.9), 2.5)
		for i in 3:
			var a := TAU * i / 3.0 + 0.4
			var p := Vector2(cos(a), sin(a)) * radius * 0.7
			draw_line(p - Vector2(5, 0), p + Vector2(5, 0), Color.WHITE, 2.0)
			draw_line(p - Vector2(0, 5), p + Vector2(0, 5), Color.WHITE, 2.0)
	elif slow_t > 0.0:
		draw_arc(Vector2.ZERO, radius * 1.05, 0.0, TAU, 24, Color(0.6, 0.88, 1.0, 0.7), 3.0)
	if not is_boss and hp < max_hp:
		var w := radius * 1.6
		draw_rect(Rect2(Vector2(-w / 2.0, -radius - 12.0), Vector2(w, 4)), Color(0, 0, 0, 0.25))
		draw_rect(Rect2(Vector2(-w / 2.0, -radius - 12.0), Vector2(w * hp / max_hp, 4)), Color("ff6b81"))


func _draw_body() -> void:
	var col := Color.WHITE if flash > 0.0 else color
	if freeze_t > 0.0:
		col = col.lerp(Color("cdefff"), 0.6)
	if telegraph > 0.0 and int(telegraph * 12.0) % 2 == 0:
		col = Color("ff9a9a")
	if kind == "owl":
		col.a = fade
	var look := Vector2.ZERO
	if target:
		look = (target.position - position).normalized()
	var wob := sin(anim_t * 6.0) if is_boss else 0.0
	match kind:
		"jelly", "elite":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.9), r * 0.9, r * 0.3, Color(0, 0, 0, 0.15))
			Shapes.ellipse(self, Vector2(0, wob * 1.5), r * (1.0 + 0.06 * wob), r * (0.9 - 0.06 * wob), col, Shapes.OUTLINE, 3.0)
			Shapes.ellipse(self, Vector2(-r * 0.4, -r * 0.4), r * 0.22, r * 0.14, Color(1, 1, 1, 0.6))
			Shapes.face(self, Vector2(0, 2), r / 22.0, look * 0.6, "angry")
			if kind == "elite":
				var c := Vector2(0, -r * 0.95)
				var crown := PackedVector2Array([c + Vector2(-16, 6), c + Vector2(-16, -8), c + Vector2(-8, 0), c + Vector2(0, -12),
					c + Vector2(8, 0), c + Vector2(16, -8), c + Vector2(16, 6)])
				draw_colored_polygon(crown, Color("ffb627"))
				crown.append(crown[0])
				draw_polyline(crown, Shapes.OUTLINE, 2.5, true)
		"thief":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.95), r * 0.85, r * 0.28, Color(0, 0, 0, 0.15))
			# 동그랗게 말린 큰 꼬리
			Shapes.ellipse(self, Vector2(-r * 0.85, -r * 0.35), r * 0.62, r * 0.85, col.lightened(0.15), Shapes.OUTLINE, 3.0)
			Shapes.ellipse(self, Vector2(-r * 0.8, -r * 0.45), r * 0.3, r * 0.45, col.lightened(0.35))
			# 등에 멘 보물 자루
			Shapes.circle(self, Vector2(r * 0.75, -r * 0.1), r * 0.5, Color("c9a06a"), Shapes.OUTLINE, 2.5)
			Shapes.circle(self, Vector2(r * 0.75, -r * 0.62), r * 0.16, Color("ffd84d"), Shapes.OUTLINE, 2.0)
			for sx in [-1.0, 1.0]:
				Shapes.circle(self, Vector2(sx * r * 0.45, -r * 0.78), r * 0.22, col, Shapes.OUTLINE, 2.5)
			Shapes.ellipse(self, Vector2.ZERO, r * 0.82, r * 0.86, col, Shapes.OUTLINE, 3.0)
			Shapes.ellipse(self, Vector2(0, r * 0.3), r * 0.48, r * 0.4, Color("fff1dc"))
			Shapes.face(self, Vector2(0, -r * 0.05), r / 24.0, look * 0.5, "happy")
		"bat":
			var r := radius
			var flap := sin(anim_t * 18.0) * 6.0
			for s in [-1.0, 1.0]:
				var wing := PackedVector2Array([Vector2(s * r * 0.6, -2), Vector2(s * r * 1.9, -8 - flap), Vector2(s * r * 1.5, 6), Vector2(s * r * 1.1, 2)])
				draw_colored_polygon(wing, col.darkened(0.15))
			Shapes.circle(self, Vector2.ZERO, r, col, Shapes.OUTLINE, 3.0)
			Shapes.face(self, Vector2(0, 1), r / 22.0, look * 0.5, "angry")
		"mush":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.95), r * 0.8, r * 0.28, Color(0, 0, 0, 0.15))
			Shapes.ellipse(self, Vector2(0, r * 0.35), r * 0.6, r * 0.6, Color("fff1dc"), Shapes.OUTLINE, 3.0)
			Shapes.face(self, Vector2(0, r * 0.35), r / 30.0, look * 0.4, "angry")
			var cap := Shapes.ellipse_pts(Vector2(0, -r * 0.2), r * 1.1, r * 0.75, 24)
			var half := PackedVector2Array()
			for p in cap:
				if p.y <= -r * 0.2 + 0.5:
					half.append(p)
			draw_colored_polygon(half, col)
			half.append(half[0])
			draw_polyline(half, Shapes.OUTLINE, 3.0, true)
			Shapes.circle(self, Vector2(-r * 0.45, -r * 0.55), r * 0.16, Color.WHITE)
			Shapes.circle(self, Vector2(r * 0.35, -r * 0.7), r * 0.12, Color.WHITE)
		"rock":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.85), r, r * 0.3, Color(0, 0, 0, 0.18))
			Shapes.ellipse(self, Vector2.ZERO, r * 1.05, r * 0.85, col, Shapes.OUTLINE, 3.5)
			Shapes.circle(self, Vector2(r * 0.5, -r * 0.4), r * 0.15, col.darkened(0.2))
			Shapes.circle(self, Vector2(-r * 0.55, r * 0.3), r * 0.1, col.darkened(0.2))
			Shapes.face(self, Vector2(0, 2), r / 24.0, look * 0.5, "angry")
		"boss":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.95), r * 1.1, r * 0.3, Color(0, 0, 0, 0.2))
			var puffs := [Vector2(-r * 0.6, 0), Vector2(r * 0.6, 0), Vector2(0, -r * 0.35), Vector2(-r * 0.3, r * 0.25), Vector2(r * 0.3, r * 0.25)]
			for p in puffs:
				Shapes.circle(self, p + Vector2(0, wob * 2.0), r * 0.55, Shapes.OUTLINE)
			for p in puffs:
				Shapes.circle(self, p + Vector2(0, wob * 2.0), r * 0.55 - 3.5, col)
			Shapes.face(self, Vector2(0, 6), r / 24.0, look * 0.5, "angry")
		"dasher":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.9), r * 0.9, r * 0.3, Color(0, 0, 0, 0.15))
			for sx in [-1.0, 1.0]:
				draw_colored_polygon(PackedVector2Array([Vector2(sx * r * 0.35, -r * 0.7), Vector2(sx * r * 0.85, -r * 1.05), Vector2(sx * r * 0.8, -r * 0.45)]), col.darkened(0.1))
			Shapes.ellipse(self, Vector2.ZERO, r * 1.05, r * 0.92, col, Shapes.OUTLINE, 3.0)
			Shapes.ellipse(self, Vector2(look.x * 4.0, r * 0.25), r * 0.38, r * 0.26, col.darkened(0.12), Shapes.OUTLINE, 2.0)
			Shapes.circle(self, Vector2(look.x * 4.0 - 3.0, r * 0.25), 1.8, Shapes.EYE)
			Shapes.circle(self, Vector2(look.x * 4.0 + 3.0, r * 0.25), 1.8, Shapes.EYE)
			Shapes.face(self, Vector2(0, -r * 0.25), r / 26.0, look * 0.5, "angry")
		"spitter":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 1.1), r * 0.7, r * 0.25, Color(0, 0, 0, 0.15))
			draw_line(Vector2(0, r * 0.3), Vector2(0, r * 1.1), Color("5aa45a"), 5.0, true)
			Shapes.ellipse(self, Vector2(-r * 0.45, r * 0.85), r * 0.35, r * 0.16, Color("7fcf6f"))
			for i in 6:
				var a := TAU * i / 6.0 + sin(anim_t * 2.0) * 0.1
				Shapes.circle(self, Vector2.from_angle(a) * r * 0.75, r * 0.45, col, Shapes.OUTLINE, 2.5)
			Shapes.circle(self, Vector2.ZERO, r * 0.72, Color("fff3a8"), Shapes.OUTLINE, 2.5)
			Shapes.face(self, Vector2(0, 0), r / 28.0, look * 0.5, "angry")
		"splitter", "minijelly":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.9), r * 0.9, r * 0.3, Color(0, 0, 0, 0.15))
			Shapes.ellipse(self, Vector2(0, wob * 1.5), r * (1.0 + 0.06 * wob), r * (0.9 - 0.06 * wob), col, Shapes.OUTLINE, 3.0)
			if kind == "splitter":
				draw_polyline(PackedVector2Array([Vector2(-2, -r * 0.85), Vector2(3, -r * 0.5), Vector2(-3, -r * 0.2), Vector2(2, 0)]), Shapes.OUTLINE, 2.5, true)
			Shapes.ellipse(self, Vector2(-r * 0.4, -r * 0.4), r * 0.22, r * 0.14, Color(1, 1, 1, 0.6))
			Shapes.face(self, Vector2(0, 3), r / 22.0, look * 0.6, "angry")
		"ghost":
			var r := radius
			var pts := PackedVector2Array()
			for i in 13:
				var a := PI + PI * i / 12.0
				pts.append(Vector2(cos(a), sin(a)) * r)
			for i in 7:
				var x := r - 2.0 * r * i / 6.0
				pts.append(Vector2(x, r * 0.9 + (6.0 if i % 2 == 0 else 0.0) + sin(anim_t * 8.0 + i) * 2.0))
			draw_colored_polygon(pts, col)
			var closed := pts.duplicate()
			closed.append(pts[0])
			draw_polyline(closed, Color(Shapes.OUTLINE, col.a), 2.5, true)
			Shapes.face(self, Vector2(0, -2), r / 24.0, look * 0.6, "happy")
		"bomber":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.9), r * 0.9, r * 0.3, Color(0, 0, 0, 0.15))
			for i in 12:
				var a := TAU * i / 12.0
				var b := Vector2.from_angle(a)
				draw_colored_polygon(PackedVector2Array([b.rotated(0.22) * r * 0.9, b * r * 1.35, b.rotated(-0.22) * r * 0.9]), col.darkened(0.25))
			Shapes.circle(self, Vector2.ZERO, r, col, Shapes.OUTLINE, 3.0)
			draw_line(Vector2(0, -r), Vector2(6, -r - 10), Shapes.OUTLINE, 2.5, true)
			var spark_col := Color("ffd36e") if int(anim_t * 10.0) % 2 == 0 else Color("ff6b6b")
			Shapes.circle(self, Vector2(7, -r - 12), 4.0 + (3.0 if telegraph > 0.0 else 0.0), spark_col)
			Shapes.face(self, Vector2(0, 2), r / 22.0, look * 0.5, "angry")
		"bee":
			var r := radius
			var flap := sin(anim_t * 30.0) * 0.5 + 0.5
			for sx in [-1.0, 1.0]:
				Shapes.ellipse(self, Vector2(sx * r * 0.55, -r * 0.85), r * 0.45, r * (0.35 + 0.25 * flap), Color(1, 1, 1, 0.85), Shapes.OUTLINE, 2.0)
			Shapes.ellipse(self, Vector2.ZERO, r * 1.1, r * 0.9, col, Shapes.OUTLINE, 2.5)
			for i in 2:
				var x := r * (0.05 + 0.45 * i)
				draw_line(Vector2(x, -r * 0.8), Vector2(x, r * 0.8), Color("6b4f3f"), r * 0.22)
			draw_colored_polygon(PackedVector2Array([Vector2(r * 1.05, -3), Vector2(r * 1.45, 0), Vector2(r * 1.05, 3)]), Shapes.OUTLINE)
			Shapes.face(self, Vector2(-r * 0.35, 0), r / 24.0, look * 0.4, "angry")
		"frog":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.9), r * 0.95, r * 0.3, Color(0, 0, 0, 0.15))
			for sx in [-1.0, 1.0]:
				Shapes.ellipse(self, Vector2(sx * r * 0.75, r * 0.6), r * 0.35, r * 0.22, col.darkened(0.12), Shapes.OUTLINE, 2.5)
			Shapes.ellipse(self, Vector2(0, r * 0.05), r * 1.08, r * 0.85, col, Shapes.OUTLINE, 3.0)
			Shapes.ellipse(self, Vector2(0, r * 0.35), r * 0.6, r * 0.4, Color("e4f7c8"))
			for sx in [-1.0, 1.0]:
				var ep := Vector2(sx * r * 0.45, -r * 0.7)
				Shapes.circle(self, ep, r * 0.3, col, Shapes.OUTLINE, 2.5)
				Shapes.circle(self, ep + Vector2(0, r * 0.03), r * 0.15, Shapes.EYE)
				Shapes.circle(self, ep + Vector2(-r * 0.05, -r * 0.05), r * 0.06, Color.WHITE)
			draw_arc(Vector2(0, r * 0.05), r * 0.35, 0.3, PI - 0.3, 12, Shapes.OUTLINE, 2.5, true)
		"snail":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.75), r * 1.15, r * 0.28, Color(0, 0, 0, 0.15))
			# 몸 (발)
			Shapes.ellipse(self, Vector2(-r * 0.1, r * 0.5), r * 1.1, r * 0.32, Color("ffe1c4"), Shapes.OUTLINE, 2.5)
			for sx in [0.0, 1.0]:
				var tip := Vector2(-r * 0.95 - sx * 8.0, -r * 0.35 - sx * 4.0)
				draw_line(Vector2(-r * 0.8, r * 0.25), tip, Shapes.OUTLINE, 2.5, true)
				Shapes.circle(self, tip, 3.5, Shapes.EYE)
			# 소용돌이 껍데기
			Shapes.circle(self, Vector2(r * 0.15, -r * 0.05), r * 0.75, col, Shapes.OUTLINE, 3.0)
			var spiral := PackedVector2Array()
			for i in 24:
				var a := float(i) / 23.0 * TAU * 1.6
				spiral.append(Vector2(r * 0.15, -r * 0.05) + Vector2(cos(a), sin(a)) * r * (0.6 - 0.5 * float(i) / 23.0))
			draw_polyline(spiral, col.darkened(0.3), 3.0, true)
			Shapes.face(self, Vector2(-r * 0.75, r * 0.35), r / 40.0, look * 0.3, "angry")
		"cloudlet":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 1.2), r * 0.7, r * 0.2, Color(0, 0, 0, 0.12))
			var puffs := [Vector2(-r * 0.55, r * 0.1), Vector2(r * 0.55, r * 0.1), Vector2(0, -r * 0.3)]
			for pp in puffs:
				Shapes.circle(self, pp, r * 0.58, Shapes.OUTLINE)
			for pp in puffs:
				Shapes.circle(self, pp, r * 0.58 - 2.5, col)
			Shapes.ellipse(self, Vector2(0, r * 0.2), r * 0.95, r * 0.45, col)
			# 작은 번개
			draw_polyline(PackedVector2Array([Vector2(-2, r * 0.6), Vector2(-6, r * 1.0), Vector2(1, r * 0.95), Vector2(-3, r * 1.35)]), Color("ffd84d"), 3.0, true)
			Shapes.face(self, Vector2(0, r * 0.05), r / 26.0, look * 0.5, "angry")
		"healer":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.9), r * 0.85, r * 0.28, Color(0, 0, 0, 0.15))
			for sx in [-1.0, 1.0]:
				Shapes.ellipse(self, Vector2(sx * r * 0.4, -r * 1.05), r * 0.22, r * 0.6, col, Shapes.OUTLINE, 2.5)
				Shapes.ellipse(self, Vector2(sx * r * 0.4, -r * 1.0), r * 0.1, r * 0.4, Color("ffc4d6"))
			Shapes.circle(self, Vector2.ZERO, r, col, Shapes.OUTLINE, 3.0)
			# 간호모 + 초록 십자
			draw_rect(Rect2(-r * 0.4, -r * 0.95, r * 0.8, r * 0.35), Color.WHITE)
			draw_rect(Rect2(-r * 0.4, -r * 0.95, r * 0.8, r * 0.35), Shapes.OUTLINE, false, 2.0)
			draw_rect(Rect2(-2.5, -r * 0.92, 5, r * 0.29), Color("5fd35f"))
			draw_rect(Rect2(-r * 0.13, -r * 0.8, r * 0.26, 5), Color("5fd35f"))
			Shapes.face(self, Vector2(0, r * 0.15), r / 24.0, look * 0.5, "happy")
		"knight":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.9), r * 0.9, r * 0.3, Color(0, 0, 0, 0.16))
			# 도토리 몸
			Shapes.ellipse(self, Vector2(0, r * 0.12), r * 0.9, r * 0.85, col, Shapes.OUTLINE, 3.0)
			# 모자 (깍정이)
			var cap := Shapes.ellipse_pts(Vector2(0, -r * 0.35), r * 1.0, r * 0.6, 24)
			var half := PackedVector2Array()
			for p in cap:
				if p.y <= -r * 0.3:
					half.append(p)
			draw_colored_polygon(half, Color("8a5a35"))
			half.append(half[0])
			draw_polyline(half, Shapes.OUTLINE, 3.0, true)
			draw_line(Vector2(0, -r * 0.95), Vector2(3, -r * 1.25), Shapes.OUTLINE, 3.0, true)
			for i in 3:
				var x := -r * 0.5 + r * 0.5 * i
				draw_line(Vector2(x - 5, -r * 0.55), Vector2(x + 5, -r * 0.75), Color("6b4428"), 2.0, true)
			Shapes.face(self, Vector2(0, r * 0.2), r / 25.0, look * 0.4, "angry")
		"tank":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.75), r * 1.05, r * 0.3, Color(0, 0, 0, 0.18))
			var hl := look * r * 0.85
			Shapes.circle(self, hl, r * 0.42, Color("cdeec0"), Shapes.OUTLINE, 3.0)
			Shapes.face(self, hl, r / 60.0, look * 0.3, "angry")
			for sx in [-1.0, 1.0]:
				Shapes.ellipse(self, Vector2(sx * r * 0.7, r * 0.55), r * 0.22, r * 0.15, Color("cdeec0"), Shapes.OUTLINE, 2.5)
			Shapes.ellipse(self, Vector2(0, 0), r, r * 0.8, col, Shapes.OUTLINE, 3.5)
			for p in [Vector2(0, -r * 0.2), Vector2(-r * 0.5, r * 0.05), Vector2(r * 0.5, r * 0.05), Vector2(0, r * 0.38)]:
				Shapes.circle(self, p, r * 0.2, col.darkened(0.15), col.darkened(0.35), 2.0)
		"queen":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.95), r * 1.05, r * 0.3, Color(0, 0, 0, 0.2))
			# 망토
			draw_colored_polygon(PackedVector2Array([Vector2(-r * 0.9, -r * 0.1), Vector2(r * 0.9, -r * 0.1), Vector2(r * 1.15, r * 0.9), Vector2(-r * 1.15, r * 0.9)]), Color("b06bd6"))
			Shapes.ellipse(self, Vector2(0, wob * 2.0), r * (1.0 + 0.04 * wob), r * (0.88 - 0.04 * wob), col, Shapes.OUTLINE, 4.0)
			Shapes.ellipse(self, Vector2(-r * 0.42, -r * 0.42), r * 0.2, r * 0.12, Color(1, 1, 1, 0.6))
			var c := Vector2(0, -r * 0.85)
			var crown := PackedVector2Array([c + Vector2(-30, 10), c + Vector2(-30, -14), c + Vector2(-15, -2), c + Vector2(0, -22),
				c + Vector2(15, -2), c + Vector2(30, -14), c + Vector2(30, 10)])
			draw_colored_polygon(crown, Color("ffcf4d"))
			crown.append(crown[0])
			draw_polyline(crown, Shapes.OUTLINE, 3.0, true)
			Shapes.circle(self, c + Vector2(0, -2), 5.0, Color("ff6fd8"))
			Shapes.face(self, Vector2(0, 8), r / 24.0, look * 0.5, "angry")
		"golem":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.9), r * 1.1, r * 0.3, Color(0, 0, 0, 0.22))
			for sx in [-1.0, 1.0]:
				Shapes.circle(self, Vector2(sx * r * 1.05, r * 0.25 + wob * 3.0 * sx), r * 0.32, col.darkened(0.1), Shapes.OUTLINE, 3.0)
			var body := PackedVector2Array([Vector2(-r * 0.9, r * 0.7), Vector2(-r, -r * 0.2), Vector2(-r * 0.55, -r * 0.85),
				Vector2(r * 0.5, -r * 0.9), Vector2(r, -r * 0.15), Vector2(r * 0.85, r * 0.7)])
			draw_colored_polygon(body, col)
			body.append(body[0])
			draw_polyline(body, Shapes.OUTLINE, 4.0, true)
			Shapes.ellipse(self, Vector2(-r * 0.1, -r * 0.75), r * 0.55, r * 0.16, Color("8fcf8a"))
			Shapes.circle(self, Vector2(r * 0.45, r * 0.35), r * 0.1, col.darkened(0.2))
			Shapes.face(self, Vector2(0, -r * 0.05), r / 26.0, look * 0.4, "angry")
		"hive":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.92), r * 1.05, r * 0.3, Color(0, 0, 0, 0.2))
			# 등 뒤 투명 날개 (파닥파닥)
			for sx in [-1.0, 1.0]:
				var wa := 0.25 * sin(anim_t * 22.0)
				Shapes.ellipse(self, Vector2(sx * r * 0.85, -r * 0.55).rotated(sx * wa), r * 0.42, r * 0.26, Color(1, 1, 1, 0.55), Shapes.OUTLINE, 2.5)
			# 층층이 쌓인 벌집 몸통
			Shapes.ellipse(self, Vector2(0, r * 0.35 + wob * 1.5), r * 0.98, r * 0.52, col.darkened(0.08), Shapes.OUTLINE, 4.0)
			Shapes.ellipse(self, Vector2(0, -r * 0.05 + wob), r * 0.86, r * 0.46, col, Shapes.OUTLINE, 4.0)
			Shapes.ellipse(self, Vector2(0, -r * 0.45 + wob * 0.5), r * 0.62, r * 0.36, col.lightened(0.1), Shapes.OUTLINE, 4.0)
			# 장군 투구 끝 + 꿀 방울
			draw_colored_polygon(PackedVector2Array([Vector2(-r * 0.2, -r * 0.74), Vector2(0, -r * 1.12), Vector2(r * 0.2, -r * 0.74)]), Color("6b4f3f"))
			Shapes.ellipse(self, Vector2(r * 0.55, r * 0.72), r * 0.09, r * 0.14, Color("ffb627"))
			Shapes.face(self, Vector2(0, -r * 0.02), r / 26.0, look * 0.5, "angry")
		"frost":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.95), r * 0.95, r * 0.28, Color(0, 0, 0, 0.18))
			# 등 뒤 눈꽃 (천천히 회전)
			for i in 6:
				var a := anim_t * 0.8 + TAU * i / 6.0
				var tip := Vector2.from_angle(a) * r * 1.3
				draw_line(Vector2.ZERO, tip, Color("e8f6ff"), 6.0)
				draw_line(tip * 0.7, tip * 0.7 + Vector2.from_angle(a + 0.7) * r * 0.22, Color("e8f6ff"), 4.0)
				draw_line(tip * 0.7, tip * 0.7 + Vector2.from_angle(a - 0.7) * r * 0.22, Color("e8f6ff"), 4.0)
			Shapes.circle(self, Vector2(0, wob * 1.5), r * 0.92, col, Shapes.OUTLINE, 4.0)
			Shapes.ellipse(self, Vector2(-r * 0.38, -r * 0.4), r * 0.2, r * 0.12, Color(1, 1, 1, 0.7))
			# 얼음 왕관
			var c := Vector2(0, -r * 0.82)
			var crown := PackedVector2Array([c + Vector2(-26, 8), c + Vector2(-20, -16), c + Vector2(-8, 0), c + Vector2(0, -26),
				c + Vector2(8, 0), c + Vector2(20, -16), c + Vector2(26, 8)])
			draw_colored_polygon(crown, Color("8fd3ff"))
			crown.append(crown[0])
			draw_polyline(crown, Shapes.OUTLINE, 3.0, true)
			for sx in [-1.0, 1.0]:
				Shapes.circle(self, Vector2(sx * r * 0.5, r * 0.2), r * 0.1, Color(1.0, 0.7, 0.8, 0.6))
			Shapes.face(self, Vector2(0, 4), r / 24.0, look * 0.5, "angry")
		"owl":
			var r := radius
			Shapes.ellipse(self, Vector2(0, r * 0.95), r, r * 0.28, Color(0, 0, 0, 0.2 * fade))
			for sx in [-1.0, 1.0]:
				draw_colored_polygon(PackedVector2Array([Vector2(sx * r * 0.35, -r * 0.75), Vector2(sx * r * 0.75, -r * 1.2), Vector2(sx * r * 0.85, -r * 0.55)]), Color(col.darkened(0.2), fade))
				Shapes.ellipse(self, Vector2(sx * r * 0.95, r * 0.15 + wob * 4.0), r * 0.25, r * 0.5, Color(col.darkened(0.15), fade), Color(Shapes.OUTLINE, fade), 3.0)
			Shapes.ellipse(self, Vector2.ZERO, r * 0.95, r, col, Color(Shapes.OUTLINE, fade), 4.0)
			Shapes.ellipse(self, Vector2(0, r * 0.35), r * 0.55, r * 0.5, Color(Color("f3e1c6"), fade))
			for sx in [-1.0, 1.0]:
				var e := Vector2(sx * r * 0.36, -r * 0.2)
				Shapes.circle(self, e, r * 0.27, Color(1, 1, 1, fade), Color(Shapes.OUTLINE, fade), 3.0)
				Shapes.circle(self, e + look * r * 0.08, r * 0.12, Color(Shapes.EYE, fade))
			draw_line(Vector2(-r * 0.1, -r * 0.2), Vector2(r * 0.1, -r * 0.2), Color(Shapes.OUTLINE, fade), 3.0)
			draw_colored_polygon(PackedVector2Array([Vector2(-7, -r * 0.02), Vector2(7, -r * 0.02), Vector2(0, r * 0.14)]), Color(Color("ffb627"), fade))
			# 학사모
			draw_colored_polygon(PackedVector2Array([Vector2(-r * 0.6, -r * 0.95), Vector2(0, -r * 1.2), Vector2(r * 0.6, -r * 0.95), Vector2(0, -r * 0.75)]), Color(Color("4a3b5c"), fade))
