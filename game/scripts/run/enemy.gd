extends Node2D
## 적. 이동/그리기만 하고, 피해 판정과 처치 보상은 run.gd 가 처리합니다.

const Shapes := preload("res://scripts/util/shapes.gd")

## 모든 적은 오리지널 디자인입니다.
## unlock: 이 시간(초)부터 등장. weight: 등장 비중
const TYPES := {
	"jelly": {"name": "심술 젤리", "hp": 12.0, "speed": 78.0, "dmg": 8.0, "r": 20.0, "xp": 1, "coin": 0.08, "color": Color("b79cf2")},
	"bat": {"name": "깜박 박쥐", "hp": 7.0, "speed": 140.0, "dmg": 6.0, "r": 16.0, "xp": 1, "coin": 0.06, "color": Color("7c6f9c")},
	"mush": {"name": "투덜 버섯", "hp": 32.0, "speed": 62.0, "dmg": 12.0, "r": 24.0, "xp": 3, "coin": 0.15, "color": Color("ff8f8f")},
	"rock": {"name": "바위콩", "hp": 95.0, "speed": 46.0, "dmg": 18.0, "r": 33.0, "xp": 6, "coin": 0.3, "color": Color("a9a39b")},
	"dasher": {"name": "씽씽 꿀꿀이", "hp": 20.0, "speed": 80.0, "dmg": 10.0, "r": 21.0, "xp": 2, "coin": 0.1, "color": Color("ffb0b8")},
	"spitter": {"name": "퉤퉤 꽃봉오리", "hp": 18.0, "speed": 72.0, "dmg": 6.0, "r": 20.0, "xp": 2, "coin": 0.12, "color": Color("ff9ecf")},
	"splitter": {"name": "쪼개 젤리", "hp": 40.0, "speed": 60.0, "dmg": 10.0, "r": 26.0, "xp": 2, "coin": 0.12, "color": Color("ffb36e")},
	"minijelly": {"name": "꼬마 젤리", "hp": 8.0, "speed": 115.0, "dmg": 5.0, "r": 13.0, "xp": 1, "coin": 0.03, "color": Color("ffd09e")},
	"ghost": {"name": "소심 유령", "hp": 22.0, "speed": 118.0, "dmg": 9.0, "r": 19.0, "xp": 2, "coin": 0.1, "color": Color("f4f1ff")},
	"bomber": {"name": "폭탄 밤송이", "hp": 30.0, "speed": 96.0, "dmg": 6.0, "r": 20.0, "xp": 3, "coin": 0.15, "color": Color("a0663f")},
	"tank": {"name": "철통 거북", "hp": 260.0, "speed": 40.0, "dmg": 22.0, "r": 36.0, "xp": 10, "coin": 0.4, "color": Color("8fcf8a")},
	"elite": {"name": "왕관 젤리", "hp": 420.0, "speed": 72.0, "dmg": 20.0, "r": 40.0, "xp": 15, "coin": 1.0, "color": Color("ffd36e")},
	"boss": {"name": "먹구름 대왕", "hp": 3200.0, "speed": 66.0, "dmg": 30.0, "r": 78.0, "xp": 0, "coin": 1.0, "color": Color("8e9aaf")},
	"queen": {"name": "젤리 여왕", "hp": 3000.0, "speed": 58.0, "dmg": 28.0, "r": 74.0, "xp": 0, "coin": 1.0, "color": Color("ff9ecf")},
	"golem": {"name": "바위 거인", "hp": 4200.0, "speed": 42.0, "dmg": 36.0, "r": 84.0, "xp": 0, "coin": 1.0, "color": Color("b3a99c")},
	"owl": {"name": "부엉 박사", "hp": 2800.0, "speed": 74.0, "dmg": 26.0, "r": 70.0, "xp": 0, "coin": 1.0, "color": Color("c9a77c")},
}
const BOSSES := ["boss", "queen", "golem", "owl"]

var run  # run.gd: 공격 패턴(탄환, 장판, 소환)을 요청할 때 사용
var kind := "jelly"
var max_hp := 10.0
var hp := 10.0
var speed := 70.0
var dmg := 8.0
var radius := 20.0
var xp := 1
var coin_chance := 0.1
var color := Color.WHITE
var target: Node2D
var knock := Vector2.ZERO
var sep := Vector2.ZERO
var flash := 0.0
var anim_t := 0.0
var orbit_cd := 0.0
var dead := false
var is_boss := false
var slow_t := 0.0
var slow_amt := 0.0
var freeze_t := 0.0
var squash := 0.0
var knock_resist := 1.0

# 행동 패턴 공용 상태
var ai_t := 0.0
var ai_t2 := 0.0
var dash_t := 0.0
var dash_dir := Vector2.ZERO
var telegraph := 0.0
var fade := 1.0


func setup(k: String, hp_scale: float, tgt: Node2D, dmg_scale: float = 1.0) -> void:
	kind = k
	var d: Dictionary = TYPES[k]
	max_hp = d["hp"] * hp_scale
	hp = max_hp
	speed = d["speed"] * randf_range(0.9, 1.1)
	dmg = d["dmg"] * dmg_scale
	radius = d["r"]
	xp = d["xp"]
	coin_chance = d["coin"]
	color = d["color"]
	target = tgt
	is_boss = BOSSES.has(k)
	anim_t = randf() * 10.0
	ai_t = randf_range(0.5, 2.0)
	if k == "tank" or is_boss:
		knock_resist = 0.15 if k == "tank" else 0.05


func _process(delta: float) -> void:
	if dead:
		return
	flash = max(0.0, flash - delta)
	orbit_cd = max(0.0, orbit_cd - delta)
	squash = max(0.0, squash - delta * 5.0)
	slow_t = max(0.0, slow_t - delta)
	freeze_t = max(0.0, freeze_t - delta)
	var mult := 1.0
	if freeze_t > 0.0:
		mult = 0.5 if is_boss else 0.0
	elif slow_t > 0.0:
		mult = 1.0 - slow_amt * (0.5 if is_boss else 1.0)
	anim_t += delta * maxf(mult, 0.1)
	var v := Vector2.ZERO
	if target:
		var to := target.position - position
		var dist := to.length()
		var dir := to / dist if dist > 1.0 else Vector2.ZERO
		v = dir * speed
		var d2 := delta * maxf(mult, 0.3 if is_boss else 0.0)
		match kind:
			"dasher":
				v = _dasher(d2, dir, v)
			"spitter":
				v = _spitter(d2, dir, dist, v)
			"ghost":
				v = v.rotated(sin(anim_t * 3.0) * 0.6)
			"bomber":
				v = _bomber(d2, dist, v)
			"boss":
				v = _cloud(d2, dir, v)
			"queen":
				v = _queen(d2, dir, v)
			"golem":
				v = _golem(d2, v)
			"owl":
				v = _owl(d2, dir, v)
	position += (v * mult + knock + sep) * delta
	knock = knock.move_toward(Vector2.ZERO, 1100.0 * delta)
	queue_redraw()


# ---------------------------------------------------------------- 잡몹 패턴

## 씽씽 꿀꿀이: 잠깐 몸을 떨며 준비하다가 일직선으로 돌진
func _dasher(delta: float, dir: Vector2, v: Vector2) -> Vector2:
	if telegraph > 0.0:
		telegraph -= delta
		if telegraph <= 0.0:
			dash_t = 0.45
			dash_dir = dir
		return Vector2.ZERO
	if dash_t > 0.0:
		dash_t -= delta
		return dash_dir * speed * 4.5
	ai_t -= delta
	if ai_t <= 0.0:
		ai_t = randf_range(2.5, 3.5)
		telegraph = 0.55
	return v


## 퉤퉤 꽃봉오리: 거리를 두고 씨앗을 뱉음
func _spitter(delta: float, dir: Vector2, dist: float, v: Vector2) -> Vector2:
	ai_t -= delta
	if ai_t <= 0.0 and dist < 520.0:
		ai_t = randf_range(2.0, 2.6)
		squash = 1.0
		if run:
			run.enemy_shoot(position + dir * radius, dir * 230.0, 9.0, dmg, Color("9be07a"))
	if dist < 240.0:
		return -dir * speed * 0.6
	if dist < 300.0:
		return dir.orthogonal() * speed * 0.5
	return v


## 폭탄 밤송이: 가까이 오면 멈춰서 부풀다가 펑!
func _bomber(delta: float, dist: float, v: Vector2) -> Vector2:
	if telegraph > 0.0:
		telegraph -= delta
		if telegraph <= 0.0 and run:
			run.add_hazard(position, 110.0, 0.0, 22.0, "boom")
			run.kill_silent(self)
		return Vector2.ZERO
	if dist < 95.0:
		telegraph = 0.9
		if run:
			run.add_hazard(position, 110.0, 0.9, 0.0, "warn")
		return Vector2.ZERO
	return v


# ---------------------------------------------------------------- 보스 패턴

## 먹구름 대왕: 돌진 + 박쥐 소환
func _cloud(delta: float, dir: Vector2, v: Vector2) -> Vector2:
	ai_t2 += delta
	if telegraph > 0.0:
		telegraph -= delta
		if telegraph <= 0.0:
			dash_t = 0.7
			dash_dir = dir
		return v * 0.15
	if dash_t > 0.0:
		dash_t -= delta
		return dash_dir * speed * 5.5
	ai_t -= delta
	if ai_t <= 0.0:
		ai_t = 4.5
		telegraph = 0.8
	if ai_t2 > 7.0:
		ai_t2 = 0.0
		if run:
			run.boss_summon(position, "bat", 6)
	return v


## 젤리 여왕: 원형 탄막 + 젤리 호위대 소환
func _queen(delta: float, dir: Vector2, v: Vector2) -> Vector2:
	ai_t -= delta
	ai_t2 += delta
	if ai_t <= 0.0 and run:
		ai_t = 3.0
		var n := 14
		var off := randf() * TAU
		for i in n:
			var a := off + TAU * i / n
			run.enemy_shoot(position, Vector2.from_angle(a) * 190.0, 11.0, dmg * 0.5, Color("ff8fc8"))
		squash = 1.0
	if ai_t2 > 8.0 and run:
		ai_t2 = 0.0
		run.boss_summon(position, "minijelly", 8)
	return v


## 바위 거인: 플레이어 발밑에 예고 원 → 쿵! 충격파
func _golem(delta: float, v: Vector2) -> Vector2:
	ai_t -= delta
	if telegraph > 0.0:
		telegraph -= delta
		return Vector2.ZERO
	if ai_t <= 0.0 and run:
		ai_t = 3.6
		telegraph = 1.0
		run.add_hazard(target.position, 150.0, 1.0, dmg * 0.9, "slam")
		# 한 번 더: 주변에도 작은 낙석
		for i in 3:
			run.add_hazard(target.position + Vector2.from_angle(randf() * TAU) * randf_range(160, 280), 80.0, 1.3, dmg * 0.6, "slam")
	return v


## 부엉 박사: 회전 탄막 + 순간이동
func _owl(delta: float, dir: Vector2, v: Vector2) -> Vector2:
	ai_t -= delta
	ai_t2 += delta
	if fade < 1.0:
		fade = minf(1.0, fade + delta * 2.5)
	if ai_t <= 0.0 and run:
		ai_t = 2.6
		var n := 8
		for w in 3:
			var off := anim_t * 0.7 + w * 0.25
			for i in n:
				var a := off + TAU * i / n
				run.enemy_shoot(position, Vector2.from_angle(a) * (170.0 + w * 45.0), 10.0, dmg * 0.45, Color("c7a2ff"))
	if ai_t2 > 6.5 and run:
		ai_t2 = 0.0
		run.fx.ring(position, radius * 1.5, Color("c7a2ff"), 0.4, 5.0)
		position = target.position + Vector2.from_angle(randf() * TAU) * 330.0
		run.fx.ring(position, radius * 1.5, Color("c7a2ff"), 0.4, 5.0)
		fade = 0.0
	return v * 0.7


func apply_slow(amount: float, dur: float) -> void:
	slow_amt = maxf(slow_amt if slow_t > 0.0 else 0.0, amount)
	slow_t = maxf(slow_t, dur)


func _draw() -> void:
	# 맞으면 납작해졌다가 돌아오는 말랑한 타격감
	var sq := squash * 0.35
	var shake := Vector2.ZERO
	if telegraph > 0.0 and not is_boss:
		shake = Vector2(randf_range(-2, 2), randf_range(-2, 2))
	if kind == "bomber" and telegraph > 0.0:
		sq = -0.25 * (1.0 - telegraph / 0.9)  # 부풀어 오름
	draw_set_transform(shake, 0.0, Vector2(1.0 + sq, 1.0 - sq) if kind != "bomber" else Vector2(1.0 - sq, 1.0 - sq))
	_draw_body()
	draw_set_transform(Vector2.ZERO, 0.0, Vector2.ONE)
	if kind == "dasher" and telegraph > 0.0:
		draw_arc(Vector2.ZERO, radius * 1.4, 0.0, TAU, 24, Color(1, 0.4, 0.4, 0.8), 3.0, true)
	if freeze_t > 0.0:
		draw_circle(Vector2.ZERO, radius * 1.15, Color(0.75, 0.93, 1.0, 0.55), true, -1.0, true)
		draw_arc(Vector2.ZERO, radius * 1.15, 0.0, TAU, 24, Color(1, 1, 1, 0.9), 2.5, true)
		for i in 3:
			var a := TAU * i / 3.0 + 0.4
			var p := Vector2(cos(a), sin(a)) * radius * 0.7
			draw_line(p - Vector2(5, 0), p + Vector2(5, 0), Color.WHITE, 2.0)
			draw_line(p - Vector2(0, 5), p + Vector2(0, 5), Color.WHITE, 2.0)
	elif slow_t > 0.0:
		draw_arc(Vector2.ZERO, radius * 1.05, 0.0, TAU, 24, Color(0.6, 0.88, 1.0, 0.7), 3.0, true)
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
	if kind == "ghost":
		col.a = 0.55 + 0.25 * sin(anim_t * 4.0)
	if kind == "owl":
		col.a = fade
	var look := Vector2.ZERO
	if target:
		look = (target.position - position).normalized()
	var wob := sin(anim_t * 6.0)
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
