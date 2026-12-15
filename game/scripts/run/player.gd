extends Node2D
## 주인공 말랑이. 이동과 능력치만 담당하고 전투 판정은 run.gd 가 합니다.

const Shapes := preload("res://scripts/util/shapes.gd")
const A := preload("res://scripts/run/fx_atlas.gd")

var max_hp := 100.0
var hp := 100.0
var speed := 270.0
var damage_mult := 1.0
var cooldown_mult := 1.0
var magnet := 110.0
var crit_chance := 0.05
var xp_mult := 1.0
var regen := 0.0
var area_mult := 1.0   # 스킬 범위 (꽃내음)
var crit_mult := 2.0   # 치명타 피해 배율 (반짝 눈빛)
var armor := 0.0       # 받는 피해 감소 비율 (말랑 방패)
var coin_mult := 1.0   # 코인 획득 (복주머니)
var slow_t := 0.0      # 끈적 점액 위에서 느려짐
var radius := 24.0
var skin: Dictionary = {}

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
	slow_t = max(0.0, slow_t - delta)
	if regen > 0.0 and hp < max_hp:
		hp = min(max_hp, hp + regen * delta)
	var dir := move_input
	if dir.length() > 1.0:
		dir = dir.normalized()
	position += dir * speed * (0.6 if slow_t > 0.0 else 1.0) * delta
	if dir.length() > 0.1:
		facing = dir.normalized()
	queue_redraw()


func _draw() -> void:
	var blink := invuln > 0.0 and int(invuln * 20.0) % 2 == 0
	if not dead:
		# 발밑의 은은한 빛 + 천천히 도는 마법진 고리: 주인공이 어디 있는지 한눈에 보이게
		var tex := A.texture()
		var pulse := 0.5 + 0.5 * sin(anim_t * 2.5)
		A.glow_at(self, tex, Vector2(0, radius * 0.6), radius * 3.2, Color(1.0, 0.97, 0.8, 0.28 + 0.1 * pulse))
		A.quad(self, tex, A.ring_rect(1), Vector2(0, radius * 0.95), Vector2(radius * 1.9, 0), Vector2(0, radius * 0.62),
			Color(1.0, 0.95, 0.7, 0.35 + 0.2 * pulse))
		for i in 3:
			var a := anim_t * 1.4 + TAU * i / 3.0
			var sp := Vector2(cos(a) * radius * 1.75, radius * 0.95 + sin(a) * radius * 0.56)
			A.quad(self, tex, A.STAR, sp, Vector2(6, 0), Vector2(0, 6), Color(1, 1, 0.85, 0.8))
	if not blink:
		Shapes.draw_mallang(self, Vector2.ZERO, radius, anim_t, facing, move_input.length() > 0.1, hurt_flash, dead, skin)
	# 체력바
	if not dead:
		var w := 54.0
		var p := Vector2(-w / 2.0, radius + 14.0)
		draw_rect(Rect2(p - Vector2(2, 2), Vector2(w + 4, 10)), Color("6b4f3f"))
		draw_rect(Rect2(p, Vector2(w, 6)), Color("f3e1d6"))
		draw_rect(Rect2(p, Vector2(w * clamp(hp / max_hp, 0.0, 1.0), 6)), Color("ff6b81"))
