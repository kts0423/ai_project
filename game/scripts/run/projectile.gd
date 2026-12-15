extends RefCounted
## 탄환 데이터: 별사탕(star), 분열 별(mini), 리본 부메랑(boomerang). 충돌 판정은 run.gd,
## 그리기는 ProjLayer 한 곳에서 모아서 합니다(노드 없음).

const Shapes := preload("res://scripts/util/shapes.gd")
const TRAIL_LEN := 8

const BAKE_R := 24.0  # 구운 텍스처의 기준 반지름

var position := Vector2.ZERO
var visible := true
var kind := "star"
var src := ""  # 어느 스킬이 쏜 탄인지 (피해 통계)
var vel := Vector2.ZERO
var dmg := 10.0
var pierce := 0
var life := 1.4
var radius := 11.0
var hit_ids := {}        # 적 id -> 다시 맞힐 수 있는 시각 (부메랑은 여러 번 맞힘)
var rehit := -1.0        # < 0 이면 같은 적은 한 번만
var spin := 0.0
var dead := false
var split := false       # 은하수 별사탕: 맞히면 분열
var col := Color("ffe27a")
var homing = null        # 꼬마 정령 별빛: 쫓아갈 적
var trail: Array[Vector2] = []
var age := 0.0

# 부메랑
var owner_node: Node2D
var out_dir := Vector2.RIGHT
var range_dist := 320.0
var out_time := 0.45
var returning := false
var evolved := false


func update(delta: float) -> void:
	if dead:
		return
	age += delta
	trail.push_front(position)
	if trail.size() > TRAIL_LEN:
		trail.pop_back()
	if kind == "boomerang":
		_boomerang(delta)
	else:
		if homing != null:
			if homing.dead:
				homing = null
			else:
				# 목표 쪽으로 부드럽게 꺾입니다.
				var spd := vel.length()
				var want: Vector2 = (homing.position - position).normalized() * spd
				vel = vel.lerp(want, minf(1.0, 7.0 * delta)).normalized() * spd
		position += vel * delta
		spin += delta * 9.0
	life -= delta
	if life <= 0.0:
		dead = true
		visible = false


func _boomerang(delta: float) -> void:
	spin += delta * (22.0 if evolved else 16.0)
	if not returning:
		# 처음엔 빠르게, 끝에서 느려지며 멈췄다가 돌아옵니다.
		var k := clampf(age / out_time, 0.0, 1.0)
		var spd := range_dist / out_time * 2.0 * (1.0 - k)
		if evolved:
			out_dir = out_dir.rotated(delta * 1.6)
		position += out_dir * spd * delta
		if k >= 1.0:
			returning = true
	else:
		var to := owner_node.global_position - position
		var spd2 := minf(1400.0, 300.0 + (age - out_time) * 1600.0)
		if to.length() < 30.0:
			dead = true
			visible = false
			return
		position += to.normalized() * spd2 * delta


func can_hit(id: int, now: float) -> bool:
	if not hit_ids.has(id):
		return true
	return rehit > 0.0 and now >= hit_ids[id]


func mark_hit(id: int, now: float) -> void:
	hit_ids[id] = now + rehit if rehit > 0.0 else INF


## 구운 텍스처 키 (색이 다르면 따로 굽습니다)
func art_key() -> String:
	return ("boom:" if kind == "boomerang" else "star:") + col.to_html(false)


## 몸통 그리기 (굽기용·텍스처 없을 때 공용)
## halo=false: 반투명 후광 없이 (굽기용. 반투명은 구우면 탁해져서 후광은 그릴 때 따로 찍습니다)
static func draw_body(ci: CanvasItem, kind: String, c: Vector2, radius: float, col: Color, spin: float, halo := true) -> void:
	match kind:
		"star", "mini", "homing":
			if halo:
				ci.draw_circle(c, radius * 1.7, Color(col, 0.22), true, -1.0, true)
			var pts := Shapes.star_pts(c, radius + 2.0, radius * 0.5, spin)
			ci.draw_colored_polygon(pts, col)
			var closed := pts.duplicate()
			closed.append(pts[0])
			ci.draw_polyline(closed, col.darkened(0.35), 2.0 * radius / 11.0, true)
			ci.draw_circle(c + Vector2(-2, -2) * radius / 11.0, radius * 0.25, Color(1, 1, 1, 0.9), true, -1.0, true)
		"boomerang":
			var r := radius
			if halo:
				ci.draw_circle(c, r * 1.5, Color(col, 0.2), true, -1.0, true)
			# 리본 모양: 두 개의 날개 + 매듭
			for side in [0.0, PI]:
				var a: float = spin + side
				var tip := c + Vector2(cos(a), sin(a)) * r * 1.2
				var l := c + Vector2(cos(a + 0.55), sin(a + 0.55)) * r * 0.9
				var rr := c + Vector2(cos(a - 0.55), sin(a - 0.55)) * r * 0.9
				var wing := PackedVector2Array([c, l, tip, rr])
				ci.draw_colored_polygon(wing, col)
				wing.append(c)
				ci.draw_polyline(wing, col.darkened(0.4), 2.5 * r / 18.0, true)
			ci.draw_circle(c, r * 0.32, col.lightened(0.3), true, -1.0, true)
			ci.draw_arc(c, r * 0.32, 0.0, TAU, 16, col.darkened(0.4), 2.5 * r / 18.0, true)
