extends Node2D
## 주인공 말랑이. 이동과 능력치만 담당하고 전투 판정은 run.gd 가 합니다.

const Shapes := preload("res://scripts/util/shapes.gd")

var max_hp := 100.0
var hp := 100.0
var speed := 270.0
var damage_mult := 1.0
var cooldown_mult := 1.0
var magnet := 110.0
var crit_chance := 0.05
var xp_mult := 1.0
var regen := 0.0
var radius := 24.0

var weapons := {}   # id -> level
var passives := {}  # id -> level
var evolved := {}   # id -> true (조합 진화 완료)

var move_input := Vector2.ZERO
var facing := Vector2.RIGHT
var invuln := 0.0
var hurt_flash := 0.0
var anim_t := 0.0
var dead := false


func heal(amount: float) -> void:
	hp = min(max_hp, hp + amount)


func _process(delta: float) -> void:
	anim_t += delta
	if dead:
		queue_redraw()
		return
	invuln = max(0.0, invuln - delta)
	hurt_flash = max(0.0, hurt_flash - delta)
	if regen > 0.0 and hp < max_hp:
		hp = min(max_hp, hp + regen * delta)
	var dir := move_input
	if dir.length() > 1.0:
		dir = dir.normalized()
	position += dir * speed * delta
	if dir.length() > 0.1:
		facing = dir.normalized()
	queue_redraw()


func _draw() -> void:
	var blink := invuln > 0.0 and int(invuln * 20.0) % 2 == 0
	if not blink:
		Shapes.draw_mallang(self, Vector2.ZERO, radius, anim_t, facing, move_input.length() > 0.1, hurt_flash, dead)
	# 체력바
	if not dead:
		var w := 54.0
		var p := Vector2(-w / 2.0, radius + 14.0)
		draw_rect(Rect2(p - Vector2(2, 2), Vector2(w + 4, 10)), Color("6b4f3f"))
		draw_rect(Rect2(p, Vector2(w, 6)), Color("f3e1d6"))
		draw_rect(Rect2(p, Vector2(w * clamp(hp / max_hp, 0.0, 1.0), 6)), Color("ff6b81"))
