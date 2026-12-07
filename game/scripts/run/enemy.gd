extends Node2D
## 적. 이동/그리기만 하고, 피해 판정과 처치 보상은 run.gd 가 처리합니다.

signal summon(pos: Vector2)

const Shapes := preload("res://scripts/util/shapes.gd")

## 모든 적은 오리지널 디자인입니다.
const TYPES := {
	"jelly": {"name": "심술 젤리", "hp": 12.0, "speed": 78.0, "dmg": 8.0, "r": 20.0, "xp": 1, "coin": 0.08, "color": Color("b79cf2")},
	"bat": {"name": "깜박 박쥐", "hp": 7.0, "speed": 140.0, "dmg": 6.0, "r": 16.0, "xp": 1, "coin": 0.06, "color": Color("7c6f9c")},
	"mush": {"name": "투덜 버섯", "hp": 32.0, "speed": 62.0, "dmg": 12.0, "r": 24.0, "xp": 3, "coin": 0.15, "color": Color("ff8f8f")},
	"rock": {"name": "바위콩", "hp": 95.0, "speed": 46.0, "dmg": 18.0, "r": 33.0, "xp": 6, "coin": 0.3, "color": Color("a9a39b")},
	"elite": {"name": "왕관 젤리", "hp": 420.0, "speed": 72.0, "dmg": 20.0, "r": 40.0, "xp": 15, "coin": 1.0, "color": Color("ffd36e")},
	"boss": {"name": "먹구름 대왕", "hp": 3200.0, "speed": 66.0, "dmg": 30.0, "r": 78.0, "xp": 0, "coin": 1.0, "color": Color("8e9aaf")},
}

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

# 보스 패턴
var dash_t := 0.0
var dash_dir := Vector2.ZERO
var telegraph := 0.0
var boss_timer := 0.0
var summon_timer := 0.0


func setup(k: String, hp_scale: float, tgt: Node2D) -> void:
	kind = k
	var d: Dictionary = TYPES[k]
	max_hp = d["hp"] * hp_scale
	hp = max_hp
	speed = d["speed"] * randf_range(0.9, 1.1)
	dmg = d["dmg"]
	radius = d["r"]
	xp = d["xp"]
	coin_chance = d["coin"]
	color = d["color"]
	target = tgt
	is_boss = k == "boss"
	anim_t = randf() * 10.0


func _process(delta: float) -> void:
	if dead:
		return
	anim_t += delta
	flash = max(0.0, flash - delta)
	orbit_cd = max(0.0, orbit_cd - delta)
	var v := Vector2.ZERO
	if target:
		var to := target.position - position
		var dir := to.normalized() if to.length() > 1.0 else Vector2.ZERO
		v = dir * speed
		if is_boss:
			v = _boss_update(delta, dir, v)
	position += (v + knock + sep) * delta
	knock = knock.move_toward(Vector2.ZERO, 1100.0 * delta)
	queue_redraw()


func _boss_update(delta: float, dir: Vector2, v: Vector2) -> Vector2:
	boss_timer += delta
	summon_timer += delta
	if telegraph > 0.0:
		telegraph -= delta
		if telegraph <= 0.0:
			dash_t = 0.7
			dash_dir = dir
		return v * 0.15
	if dash_t > 0.0:
		dash_t -= delta
		return dash_dir * speed * 5.5
	if boss_timer > 4.5:
		boss_timer = 0.0
		telegraph = 0.8
	if summon_timer > 7.0:
		summon_timer = 0.0
		summon.emit(position)
	return v


func _draw() -> void:
	var col := Color.WHITE if flash > 0.0 else color
	if is_boss and telegraph > 0.0 and int(telegraph * 12.0) % 2 == 0:
		col = Color("ff9a9a")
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
	if not is_boss and hp < max_hp:
		var w := radius * 1.6
		draw_rect(Rect2(Vector2(-w / 2.0, -radius - 12.0), Vector2(w, 4)), Color(0, 0, 0, 0.25))
		draw_rect(Rect2(Vector2(-w / 2.0, -radius - 12.0), Vector2(w * hp / max_hp, 4)), Color("ff6b81"))
