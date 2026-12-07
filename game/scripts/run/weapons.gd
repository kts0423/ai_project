extends Node2D
## 플레이어가 가진 스킬을 자동으로 발동합니다.
## 쿠키(궤도), 눈송이 오라, 풍선 폭탄처럼 계속 화면에 남는 것은 여기서 직접 그립니다.

const U := preload("res://scripts/run/upgrades.gd")
const Shapes := preload("res://scripts/util/shapes.gd")
const BALLOON_COLS := [Color("ff8fab"), Color("8fd3ff"), Color("ffd36e"), Color("b8f2a0")]

var run      # run.gd
var player   # player.gd
var timers := {}
var orbit_angle := 0.0
var cookie_pos: Array[Vector2] = []
var cookie_size := 15.0
var frost_radius := 0.0
var frost_tick := 0.0
var frost_freeze_t := 0.0
var frost_evolved := false
var bombs: Array = []       # 날아가는 풍선
var pending: Array = []     # 잠시 후 발동(두 번째 북소리, 작은 폭죽)
var anim_t := 0.0


func _cd(base: float) -> float:
	return base * player.cooldown_mult


func _process(delta: float) -> void:
	anim_t += delta
	cookie_pos.clear()
	frost_radius = 0.0
	if player == null or player.dead or run.finished:
		bombs.clear()
		pending.clear()
		queue_redraw()
		return
	for id in player.weapons:
		var ev: bool = player.evolved.has(id)
		var st := U.weapon_stats(id, player.weapons[id], ev)
		if id == "orbit":
			_orbit(delta, st, ev)
			continue
		if id == "frost":
			_frost(delta, st, ev)
			continue
		var tm: float = float(timers.get(id, 0.4)) - delta
		if tm <= 0.0:
			match id:
				"star":
					tm = _fire_star(st, ev)
				"pulse":
					tm = _pulse(st, ev)
				"bolt":
					tm = _bolt(st, ev)
				"balloon":
					tm = _balloon(st, ev)
				"boomerang":
					tm = _boomerang(st, ev)
				"beam":
					tm = _beam(st, ev)
		timers[id] = tm
	_update_bombs(delta)
	_update_pending(delta)
	queue_redraw()


# ---------------------------------------------------------------- 별사탕 / 은하수 별사탕

func _fire_star(st: Dictionary, ev: bool) -> float:
	var target = run.nearest_enemy(player.position, 700.0)
	if target == null:
		return 0.1
	var base_dir: Vector2 = (target.position - player.position).normalized()
	var n: int = st["count"]
	var spread := 0.16 if ev else 0.2
	for i in n:
		var ang := (float(i) - float(n - 1) / 2.0) * spread
		var p = run.spawn_projectile(player.position, base_dir.rotated(ang) * float(st["speed"]), st["dmg"], st["pierce"])
		if ev:
			p.split = true
			p.col = Color("ffe9a8")
			p.radius = 13.0
	run.fx.orb(player.position + base_dir * 20.0, 22.0, Color("ffe27a"), 0.15)
	return _cd(st["cd"])


# ---------------------------------------------------------------- 쿠키 궤도 / 하트 쿠키 성벽

func _orbit(delta: float, st: Dictionary, ev: bool) -> void:
	orbit_angle = fmod(orbit_angle + float(st["spin"]) * delta, TAU * 10.0)
	cookie_size = st["size"]
	var rings: Array = [[int(st["count"]), float(st["radius"]), 1.0]]
	if ev:
		rings = [[5, float(st["radius"]), 1.0], [3, float(st["radius"]) * 0.55, -1.4]]
	for ring in rings:
		var n: int = ring[0]
		for i in n:
			var a: float = orbit_angle * float(ring[2]) + TAU * float(i) / float(n)
			var p: Vector2 = player.position + Vector2(cos(a), sin(a)) * float(ring[1])
			cookie_pos.append(p)
			for e in run.enemies_in_radius(p, cookie_size):
				if e.orbit_cd <= 0.0:
					e.orbit_cd = 0.4
					run.deal_damage(e, st["dmg"], (e.position - player.position).normalized(), 280.0)
					run.fx.hit(e.position, Color("ffcf99"))
					if ev:
						player.heal(0.4)


# ---------------------------------------------------------------- 파동 / 대지의 북소리

func _pulse(st: Dictionary, ev: bool) -> float:
	_do_pulse(player.position, st["radius"], st["dmg"], ev)
	if ev:
		pending.append({"t": 0.3, "fn": "pulse", "r": float(st["radius"]) * 1.25, "dmg": float(st["dmg"]) * 0.7})
	return _cd(st["cd"])


func _do_pulse(pos: Vector2, r: float, dmg: float, ev: bool) -> void:
	var col := Color("ffc36e") if ev else Color("8fd3ff")
	run.fx.ring(pos, r, col, 0.5, 7.0 if ev else 5.0)
	run.fx.ring(pos, r * 0.6, Color.WHITE, 0.35, 3.0)
	run.fx.orb(pos, r * 0.35, col, 0.3)
	run.add_shake(4.0 if ev else 2.0)
	for e in run.enemies_in_radius(pos, r):
		var dir: Vector2 = (e.position - pos).normalized()
		run.deal_damage(e, dmg, dir, 420.0)
		if ev:
			e.freeze_t = maxf(e.freeze_t, 0.6)


# ---------------------------------------------------------------- 번개 / 천둥 폭풍

func _bolt(st: Dictionary, ev: bool) -> float:
	var cands: Array = run.enemies_in_radius(player.position, 560.0)
	if cands.is_empty():
		return 0.2
	cands.shuffle()
	var n: int = mini(int(st["count"]), cands.size())
	var col := Color("ffe66e") if ev else Color("c7a2ff")
	for i in n:
		var e = cands[i]
		if e.dead:
			continue
		run.fx.bolt(e.position, col)
		run.fx.spark(e.position, col, 4, 20.0)
		var pos: Vector2 = e.position
		run.deal_damage(e, st["dmg"], Vector2.ZERO, 0.0)
		if ev:
			_chain(e, pos, float(st["dmg"]) * 0.8, 4)
	run.add_shake(3.0)
	return _cd(st["cd"])


## 연쇄 번개: 가까운 다른 적으로 계속 튕깁니다.
func _chain(from, from_pos: Vector2, dmg: float, jumps: int) -> void:
	var visited := {from.get_instance_id(): true}
	var cur_pos := from_pos
	for j in jumps:
		var best = null
		var bd := 260.0
		for e in run.enemies_in_radius(cur_pos, 260.0):
			if visited.has(e.get_instance_id()):
				continue
			var d: float = e.position.distance_to(cur_pos)
			if d < bd:
				bd = d
				best = e
		if best == null:
			return
		visited[best.get_instance_id()] = true
		run.fx.arc_bolt(cur_pos, best.position, Color("ffe66e"))
		run.fx.spark(best.position, Color("fff3a0"), 2, 16.0)
		cur_pos = best.position
		run.deal_damage(best, dmg, Vector2.ZERO, 0.0)


# ---------------------------------------------------------------- 풍선 폭탄 / 축제 폭죽

func _balloon(st: Dictionary, ev: bool) -> float:
	var cands: Array = run.enemies_in_radius(player.position, 520.0)
	var n: int = st["count"]
	for i in n:
		var to: Vector2
		if cands.is_empty():
			to = player.position + Vector2.from_angle(randf() * TAU) * randf_range(150, 300)
		else:
			to = cands[randi() % cands.size()].position
		bombs.append({"from": player.position, "to": to, "t": 0.0, "T": 0.6, "dmg": float(st["dmg"]),
			"r": float(st["radius"]), "ev": ev, "col": BALLOON_COLS[(i + randi()) % BALLOON_COLS.size()]})
	return _cd(st["cd"])


func _update_bombs(delta: float) -> void:
	var keep: Array = []
	for b in bombs:
		b["t"] += delta
		if b["t"] >= b["T"]:
			_explode(b["to"], b["r"], b["dmg"], b["col"])
			if b["ev"]:
				for k in 4:
					var off := Vector2.from_angle(TAU * k / 4.0 + randf() * 0.5) * float(b["r"]) * 0.9
					pending.append({"t": 0.15 + 0.07 * k, "fn": "mini", "pos": b["to"] + off,
						"r": float(b["r"]) * 0.55, "dmg": float(b["dmg"]) * 0.5})
		else:
			keep.append(b)
	bombs = keep


func _explode(pos: Vector2, r: float, dmg: float, col: Color) -> void:
	run.fx.orb(pos, r * 0.9, col, 0.35)
	run.fx.ring(pos, r, col, 0.4, 6.0)
	run.fx.confetti_burst(pos, 14, r * 3.2)
	run.fx.spark(pos, Color.WHITE, 3, 22.0, 220.0)
	run.add_shake(3.0)
	for e in run.enemies_in_radius(pos, r):
		run.deal_damage(e, dmg, (e.position - pos).normalized(), 300.0)


# ---------------------------------------------------------------- 리본 부메랑 / 회오리 리본

func _boomerang(st: Dictionary, ev: bool) -> float:
	var n: int = st["count"]
	var base: Vector2 = player.facing
	if not ev and player.move_input.length() < 0.1:
		var target = run.nearest_enemy(player.position, 500.0)
		if target != null:
			base = (target.position - player.position).normalized()
	for i in n:
		var dir: Vector2
		if ev:
			dir = base.rotated(TAU * float(i) / float(n))
		else:
			dir = base.rotated((float(i) - float(n - 1) / 2.0) * 0.5)
		run.spawn_boomerang(dir, st, ev)
	return _cd(st["cd"])


# ---------------------------------------------------------------- 눈송이 오라 / 눈보라 결계

func _frost(delta: float, st: Dictionary, ev: bool) -> void:
	frost_radius = st["radius"]
	frost_evolved = ev
	frost_tick -= delta
	if frost_tick <= 0.0:
		frost_tick = 0.5
		for e in run.enemies_in_radius(player.position, frost_radius):
			e.apply_slow(st["slow"], 0.7)
			run.deal_damage(e, st["dmg"], Vector2.ZERO, 0.0, true)
	if ev:
		frost_freeze_t -= delta
		if frost_freeze_t <= 0.0:
			frost_freeze_t = 3.5
			run.fx.ring(player.position, frost_radius, Color("bdf0ff"), 0.6, 8.0)
			run.fx.spark(player.position, Color("e8fbff"), 12, 22.0, 380.0)
			for e in run.enemies_in_radius(player.position, frost_radius):
				e.freeze_t = maxf(e.freeze_t, 1.4)
				run.deal_damage(e, float(st["dmg"]) * 4.0, Vector2.ZERO, 0.0)


# ---------------------------------------------------------------- 무지개 빔 / 프리즘 레이저

func _beam(st: Dictionary, ev: bool) -> float:
	var target = run.nearest_enemy(player.position, st["length"])
	if target == null:
		return 0.2
	var base: Vector2 = (target.position - player.position).normalized()
	var dirs: Array[Vector2] = [base]
	if ev:
		dirs = [base.rotated(-0.35), base, base.rotated(0.35)]
	for d in dirs:
		_fire_beam(player.position, d, st["length"], st["width"], st["dmg"])
	run.add_shake(5.0 if ev else 3.0)
	return _cd(st["cd"])


func _fire_beam(origin: Vector2, dir: Vector2, length: float, width: float, dmg: float) -> void:
	var a := origin + dir * 20.0
	var b := origin + dir * length
	run.fx.beam(a, b, width, 0.4)
	run.fx.spark(b, Color.WHITE, 3, 20.0)
	var mid := (a + b) / 2.0
	for e in run.enemies_in_radius(mid, length / 2.0 + 20.0):
		var closest := Geometry2D.get_closest_point_to_segment(e.position, a, b)
		if closest.distance_to(e.position) <= width / 2.0 + e.radius:
			run.deal_damage(e, dmg, dir, 200.0)
			run.fx.hit(e.position, Color.WHITE)


# ---------------------------------------------------------------- 지연 발동

func _update_pending(delta: float) -> void:
	var keep: Array = []
	for p in pending:
		p["t"] -= delta
		if p["t"] > 0.0:
			keep.append(p)
			continue
		match p["fn"]:
			"pulse":
				_do_pulse(player.position, p["r"], p["dmg"], true)
			"mini":
				_explode(p["pos"], p["r"], p["dmg"], BALLOON_COLS[randi() % BALLOON_COLS.size()])
	pending = keep


# ---------------------------------------------------------------- 그리기

func _draw() -> void:
	if frost_radius > 0.0:
		_draw_frost()
	for p in cookie_pos:
		var s := cookie_size
		draw_circle(p, s * 1.6, Color(1.0, 0.85, 0.6, 0.18), true, -1.0, true)
		Shapes.circle(self, p, s, Color("e9a86b"), Color("8a5a35"), 3.0)
		if s > 16.0:
			# 진화: 하트 쿠키
			var h := s * 0.45
			draw_circle(p + Vector2(-h * 0.5, -h * 0.2), h * 0.55, Color("ff6b81"), true, -1.0, true)
			draw_circle(p + Vector2(h * 0.5, -h * 0.2), h * 0.55, Color("ff6b81"), true, -1.0, true)
			draw_colored_polygon(PackedVector2Array([p + Vector2(-h, 0), p + Vector2(h, 0), p + Vector2(0, h * 1.1)]), Color("ff6b81"))
		else:
			Shapes.circle(self, p + Vector2(-5, -4), 2.5, Color("6b3f22"))
			Shapes.circle(self, p + Vector2(5, -1), 2.5, Color("6b3f22"))
			Shapes.circle(self, p + Vector2(-1, 6), 2.5, Color("6b3f22"))
	for b in bombs:
		var k: float = b["t"] / b["T"]
		var ground_p: Vector2 = b["from"].lerp(b["to"], k)
		var h := sin(k * PI) * 120.0
		var p := ground_p - Vector2(0, h)
		var col: Color = b["col"]
		# 그림자 + 착지 예고 원
		Shapes.ellipse(self, ground_p, 12.0, 5.0, Color(0, 0, 0, 0.15))
		draw_arc(b["to"], float(b["r"]) * (1.0 - k * 0.3), 0.0, TAU, 32, Color(col, 0.35 + 0.4 * k), 2.5, true)
		# 풍선 + 끈
		draw_line(p + Vector2(0, 16), p + Vector2(sin(anim_t * 12.0) * 4.0, 28), Color("6b4f3f"), 1.5, true)
		Shapes.ellipse(self, p, 13.0, 16.0, col, Shapes.OUTLINE, 2.5)
		Shapes.ellipse(self, p + Vector2(-4, -6), 3.5, 5.0, Color(1, 1, 1, 0.75))
		draw_colored_polygon(PackedVector2Array([p + Vector2(-3, 15), p + Vector2(3, 15), p + Vector2(0, 19)]), col.darkened(0.2))


func _draw_frost() -> void:
	var r := frost_radius
	var c: Vector2 = player.position
	var base := Color("bdf0ff") if frost_evolved else Color("a8e6ff")
	draw_circle(c, r, Color(base, 0.13), true, -1.0, true)
	draw_arc(c, r, 0.0, TAU, 64, Color(base, 0.55), 3.0, true)
	draw_arc(c, r * (0.92 + 0.04 * sin(anim_t * 3.0)), 0.0, TAU, 64, Color(1, 1, 1, 0.25), 2.0, true)
	var n := 10 if frost_evolved else 6
	for i in n:
		var a := anim_t * 0.8 + TAU * float(i) / float(n)
		var p := c + Vector2(cos(a), sin(a)) * r * (0.75 + 0.15 * sin(anim_t * 2.0 + i))
		_snowflake(p, 7.0 if frost_evolved else 5.5, a * 2.0)


func _snowflake(p: Vector2, s: float, rot: float) -> void:
	for k in 3:
		var a := rot + PI * k / 3.0
		var d := Vector2(cos(a), sin(a)) * s
		draw_line(p - d, p + d, Color(1, 1, 1, 0.9), 2.0, true)
