extends Node2D
## 플레이어가 가진 무기를 자동으로 발동합니다. 빙글 쿠키는 여기서 그립니다.

const U := preload("res://scripts/run/upgrades.gd")
const Shapes := preload("res://scripts/util/shapes.gd")

var run      # run.gd
var player   # player.gd
var timers := {"star": 0.3, "pulse": 1.0, "bolt": 1.5}
var orbit_angle := 0.0
var cookie_pos: Array[Vector2] = []


func _process(delta: float) -> void:
	cookie_pos.clear()
	if player == null or player.dead or run.finished:
		queue_redraw()
		return
	for id in player.weapons:
		var st := U.weapon_stats(id, player.weapons[id])
		match id:
			"star":
				timers["star"] -= delta
				if timers["star"] <= 0.0:
					timers["star"] = _fire_star(st)
			"pulse":
				timers["pulse"] -= delta
				if timers["pulse"] <= 0.0:
					timers["pulse"] = st["cd"] * player.cooldown_mult
					_pulse(st)
			"bolt":
				timers["bolt"] -= delta
				if timers["bolt"] <= 0.0:
					timers["bolt"] = _bolt(st)
			"orbit":
				_orbit(delta, st)
	queue_redraw()


## 반환값: 다음 발사까지 대기 시간
func _fire_star(st: Dictionary) -> float:
	var target = run.nearest_enemy(player.position, 700.0)
	if target == null:
		return 0.1
	var base_dir: Vector2 = (target.position - player.position).normalized()
	var n: int = st["count"]
	for i in n:
		var ang := (float(i) - float(n - 1) / 2.0) * 0.2
		run.spawn_projectile(player.position, base_dir.rotated(ang) * st["speed"], st["dmg"], st["pierce"])
	return st["cd"] * player.cooldown_mult


func _pulse(st: Dictionary) -> void:
	var r: float = st["radius"]
	run.fx.ring(player.position, r, Color("8fd3ff"), 0.45)
	for e in run.enemies_in_radius(player.position, r):
		var dir: Vector2 = (e.position - player.position).normalized()
		run.deal_damage(e, st["dmg"], dir, 420.0)


func _bolt(st: Dictionary) -> float:
	var cands: Array = run.enemies_in_radius(player.position, 560.0)
	if cands.is_empty():
		return 0.2
	cands.shuffle()
	var n: int = mini(st["count"], cands.size())
	for i in n:
		var e = cands[i]
		run.fx.bolt(e.position)
		run.fx.burst(e.position, Color("c7a2ff"), 6, 180.0)
		run.deal_damage(e, st["dmg"], Vector2.ZERO, 0.0)
	run.add_shake(3.0)
	return st["cd"] * player.cooldown_mult


func _orbit(delta: float, st: Dictionary) -> void:
	orbit_angle = fmod(orbit_angle + st["spin"] * delta, TAU)
	var n: int = st["count"]
	var r: float = st["radius"]
	for i in n:
		var a := orbit_angle + TAU * float(i) / float(n)
		var p: Vector2 = player.position + Vector2(cos(a), sin(a)) * r
		cookie_pos.append(p)
		for e in run.enemies_in_radius(p, 16.0):
			if e.orbit_cd <= 0.0:
				e.orbit_cd = 0.4
				run.deal_damage(e, st["dmg"], (e.position - player.position).normalized(), 260.0)


func _draw() -> void:
	for p in cookie_pos:
		Shapes.circle(self, p, 15.0, Color("e9a86b"), Color("8a5a35"), 3.0)
		Shapes.circle(self, p + Vector2(-5, -4), 2.5, Color("6b3f22"))
		Shapes.circle(self, p + Vector2(5, -1), 2.5, Color("6b3f22"))
		Shapes.circle(self, p + Vector2(-1, 6), 2.5, Color("6b3f22"))
