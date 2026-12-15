extends Node2D
## 플레이어가 가진 스킬을 자동으로 발동합니다.
## 쿠키(궤도), 눈송이 오라, 풍선 폭탄처럼 계속 화면에 남는 것은 여기서 직접 그립니다.

const U := preload("res://scripts/run/upgrades.gd")
const A := preload("res://scripts/run/fx_atlas.gd")
const Shapes := preload("res://scripts/util/shapes.gd")
const PETAL_COLS := [Color("ffb7d5"), Color("ffd1e6"), Color("ffffff"), Color("ff9ec7")]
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
var winds: Array = []       # 꽃잎 회오리
var meteors: Array = []     # 떨어지는 별똥별
var burns: Array = []       # 유성우가 남긴 불타는 자리
var bubbles: Array = []     # 비눗방울
var honeys: Array = []      # 꿀 웅덩이 {pos, r, t, life, tick, dmg, slow, ev}
var spirit_pos: Array[Vector2] = []
var spirit_evolved := false
var anim_t := 0.0


func _cd(base: float) -> float:
	return base * player.cooldown_mult


func _process(delta: float) -> void:
	var t0 := Time.get_ticks_usec()
	_tick(delta)
	if run.profile:
		run.prof["weapons"] = run.prof.get("weapons", 0) + Time.get_ticks_usec() - t0


func _tick(delta: float) -> void:
	anim_t += delta
	cookie_pos.clear()
	spirit_pos.clear()
	frost_radius = 0.0
	if player == null or player.dead or run.finished:
		bombs.clear()
		pending.clear()
		winds.clear()
		meteors.clear()
		burns.clear()
		honeys.clear()
		bubbles.clear()
		queue_redraw()
		return
	for id in player.weapons:
		var ev: bool = player.evolved.has(id)
		var st := U.weapon_stats(id, player.weapons[id], ev)
		# 꽃내음: 스킬 범위 증가
		if player.area_mult != 1.0:
			for key in ["radius", "size"]:
				if st.has(key):
					st[key] = float(st[key]) * player.area_mult
		run.dmg_src = id
		if id == "orbit":
			_orbit(delta, st, ev)
			continue
		if id == "frost":
			_frost(delta, st, ev)
			continue
		if id == "spirit":
			_spirits(st, ev)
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
				"petal":
					tm = _petal(st, ev)
				"meteor":
					tm = _meteor(st, ev)
				"bubble":
					tm = _bubble(st, ev)
				"spirit":
					tm = _spirit_fire(st, ev)
				"honey":
					tm = _honey(st, ev)
		timers[id] = tm
	run.dmg_src = "petal"
	_update_winds(delta)
	run.dmg_src = "meteor"
	_update_meteors(delta)
	run.dmg_src = "bubble"
	_update_bubbles(delta)
	run.dmg_src = "balloon"
	_update_bombs(delta)
	run.dmg_src = "honey"
	_update_honey(delta)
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


# ---------------------------------------------------------------- 꽃잎 회오리 / 벚꽃 폭풍

func _petal(st: Dictionary, ev: bool) -> float:
	var n: int = st["count"]
	var base: Vector2 = player.facing
	var target = run.nearest_enemy(player.position, 600.0)
	if target != null:
		base = (target.position - player.position).normalized()
	for i in n:
		var w := {"pos": player.position, "r": float(st["radius"]), "t": 0.0,
			"life": float(st["life"]), "tick": 0.0, "dmg": float(st["dmg"]), "ev": ev, "spin": randf() * TAU,
			"ang": TAU * float(i) / float(n) + randf() * 0.4,
			"vel": base.rotated((float(i) - float(n - 1) / 2.0) * 0.45) * 150.0}
		winds.append(w)
	run.fx.ring(player.position, 60.0, Color("ffb7d5"), 0.3, 4.0)
	return _cd(st["cd"])


func _update_winds(delta: float) -> void:
	var keep: Array = []
	for w in winds:
		w["t"] += delta
		if w["t"] >= w["life"]:
			run.fx.petal_burst(w["pos"], Color("ffb7d5"), 10, float(w["r"]) * 3.0)
			continue
		var t: float = w["t"]
		if w["ev"]:
			# 벚꽃 폭풍: 주인공 주위를 나선으로 돌며 점점 멀어짐
			var a: float = w["ang"] + t * 2.4
			w["pos"] = player.position + Vector2(cos(a), sin(a)) * (70.0 + t * 75.0)
		else:
			w["pos"] += w["vel"] * delta
			w["vel"] *= 0.995
		w["spin"] += delta * 9.0
		w["tick"] -= delta
		if w["tick"] <= 0.0:
			w["tick"] = 0.25
			var c: Vector2 = w["pos"]
			var r: float = w["r"]
			for e in run.enemies_in_radius(c, r):
				var to: Vector2 = c - e.position
				# 빨아들이기 (보스는 거의 안 끌려옴)
				if not e.is_boss:
					e.knock += to.limit_length(1.0) * (170.0 if w["ev"] else 110.0)
				run.deal_damage(e, w["dmg"], Vector2.ZERO, 0.0, true)
			if randf() < 0.5:
				run.fx.petal_burst(c + Vector2.from_angle(randf() * TAU) * r * 0.6, Color("ffd1e6"), 2, 90.0)
		keep.append(w)
	winds = keep


# ---------------------------------------------------------------- 별똥별 / 유성우

func _meteor(st: Dictionary, ev: bool) -> float:
	var cands: Array = run.enemies_in_radius(player.position, 560.0)
	var n: int = st["count"]
	for i in n:
		var to: Vector2
		if cands.is_empty():
			to = player.position + Vector2.from_angle(randf() * TAU) * randf_range(120, 320)
		else:
			to = cands[randi() % cands.size()].position + Vector2(randf_range(-20, 20), randf_range(-20, 20))
		meteors.append({"to": to, "from": to + Vector2(-240, -640), "t": -0.12 * i, "T": 0.5,
			"dmg": float(st["dmg"]), "r": float(st["radius"]), "ev": ev, "trail": []})
	return _cd(st["cd"])


func _update_meteors(delta: float) -> void:
	var keep: Array = []
	for m in meteors:
		m["t"] += delta
		if m["t"] < 0.0:
			keep.append(m)
			continue
		var k: float = minf(1.0, m["t"] / m["T"])
		var pos: Vector2 = m["from"].lerp(m["to"], k * k)
		var tr: Array = m["trail"]
		tr.push_front(pos)
		if tr.size() > 7:
			tr.pop_back()
		if k >= 1.0:
			_meteor_impact(m["to"], m["r"], m["dmg"], m["ev"])
		else:
			keep.append(m)
	meteors = keep
	var kb: Array = []
	for b in burns:
		b["t"] += delta
		b["tick"] -= delta
		if b["tick"] <= 0.0:
			b["tick"] = 0.3
			for e in run.enemies_in_radius(b["pos"], b["r"]):
				run.deal_damage(e, b["dmg"], Vector2.ZERO, 0.0, true)
			run.fx.ember(b["pos"] + Vector2.from_angle(randf() * TAU) * randf() * float(b["r"]) * 0.8)
		if b["t"] < b["life"]:
			kb.append(b)
	burns = kb


func _meteor_impact(pos: Vector2, r: float, dmg: float, ev: bool) -> void:
	var col := Color("ffa36e")
	run.fx.orb(pos, r * 1.1, col, 0.4)
	run.fx.flare(pos, r * 0.6, Color("fff3c4"), 0.25)
	run.fx.ring(pos, r, col, 0.45, 7.0)
	run.fx.ring(pos, r * 1.5, Color("ffe0b0"), 0.6, 3.0)
	run.fx.streak_burst(pos, Color("ffd08a"), 10, 520.0)
	run.fx.burst(pos, Color("ff8a5c"), 8, 300.0)
	run.add_shake(5.0)
	for e in run.enemies_in_radius(pos, r):
		run.deal_damage(e, dmg, (e.position - pos).normalized(), 340.0)
	if ev:
		if burns.size() < 24:
			burns.append({"pos": pos, "r": r * 0.8, "t": 0.0, "life": 1.6, "tick": 0.1, "dmg": dmg * 0.12})
		var base := randf() * TAU
		for i in 3:
			var p = run.spawn_projectile(pos, Vector2.from_angle(base + TAU * i / 3.0) * 480.0, dmg * 0.25, 0)
			p.kind = "mini"
			p.radius = 7.0
			p.life = 0.5
			p.col = Color("fff6c8")


# ---------------------------------------------------------------- 비눗방울 감옥 / 무지개 거품

func _bubble(st: Dictionary, ev: bool) -> float:
	var n: int = st["count"]
	var target = run.nearest_enemy(player.position, 650.0)
	var base: Vector2 = player.facing if target == null else (target.position - player.position).normalized()
	for i in n:
		_spawn_bubble(player.position, base.rotated(randf_range(-0.6, 0.6)) * randf_range(230.0, 300.0),
			float(st["size"]), float(st["dmg"]), float(st["trap"]), ev)
	return _cd(st["cd"])


func _spawn_bubble(pos: Vector2, vel: Vector2, r: float, dmg: float, trap: float, ev: bool) -> void:
	if bubbles.size() >= 40:
		return
	bubbles.append({"pos": pos, "vel": vel, "r": r, "dmg": dmg, "trap": trap, "ev": ev, "life": 3.5,
		"held": null, "hold_t": 0.0, "t": randf() * 5.0})


func _update_bubbles(delta: float) -> void:
	var keep: Array = []
	var spawn: Array = []
	for b in bubbles:
		b["t"] += delta
		var held = b["held"]
		if held != null:
			# 적을 가둔 채 둥실둥실
			if held.dead:
				b["hold_t"] = 0.0
			else:
				b["pos"] = held.position
				held.freeze_t = maxf(held.freeze_t, 0.1)
			b["hold_t"] -= delta
			if b["hold_t"] <= 0.0:
				_bubble_pop(b, spawn)
				continue
		else:
			b["life"] -= delta
			b["pos"] += b["vel"] * delta
			b["vel"] *= 0.985
			if b["life"] <= 0.0:
				_bubble_pop(b, spawn)
				continue
			for e in run.enemies_in_radius(b["pos"], b["r"] * 0.8):
				if e.is_boss:
					_bubble_pop(b, spawn)  # 보스는 가둘 수 없어서 바로 터짐
				else:
					b["held"] = e
					b["hold_t"] = b["trap"]
					run.fx.ring(e.position, b["r"] * 1.2, Color("c9f3ff"), 0.25, 3.0)
				break
			if b.get("popped", false):
				continue
		keep.append(b)
	bubbles = keep
	for s in spawn:
		_spawn_bubble(s[0], s[1], s[2], s[3], s[4], false)


func _bubble_pop(b: Dictionary, spawn: Array) -> void:
	b["popped"] = true
	var pos: Vector2 = b["pos"]
	var r: float = b["r"] * 1.7
	run.fx.ring(pos, r, Color("9fe6ff"), 0.35, 4.0)
	run.fx.flare(pos, r * 0.5, Color(0.8, 0.95, 1.0), 0.2)
	run.fx.droplets(pos, 9, r * 4.0)
	for e in run.enemies_in_radius(pos, r):
		run.deal_damage(e, b["dmg"], (e.position - pos).normalized(), 260.0)
	if b["ev"]:
		var base := randf() * TAU
		for i in 3:
			spawn.append([pos, Vector2.from_angle(base + TAU * i / 3.0) * 260.0, float(b["r"]) * 0.6, float(b["dmg"]) * 0.5,
				float(b["trap"]) * 0.6])


# ---------------------------------------------------------------- 꼬마 정령 / 정령 합창단

func _spirits(st: Dictionary, ev: bool) -> void:
	spirit_evolved = ev
	var n: int = st["count"]
	for i in n:
		var a := anim_t * 1.6 + TAU * float(i) / float(n)
		spirit_pos.append(player.position + Vector2(cos(a) * 58.0, sin(a) * 30.0 - 46.0 + sin(anim_t * 4.0 + i) * 6.0))


func _spirit_fire(st: Dictionary, ev: bool) -> float:
	if spirit_pos.is_empty():
		return 0.1
	var fired := false
	for sp in spirit_pos:
		var target = run.nearest_enemy(sp, 650.0)
		if target == null:
			continue
		var dir: Vector2 = (target.position - sp).normalized().rotated(randf_range(-0.9, 0.9))
		var p = run.spawn_projectile(sp, dir * float(st["speed"]), st["dmg"], st["pierce"])
		p.kind = "homing"
		p.homing = target
		p.radius = 8.0 if not ev else 9.5
		p.life = 1.8
		p.col = Color("fff0a0")
		p.split = ev
		run.fx.flare(sp, 16.0, Color("fff6c8"), 0.15)
		fired = true
	return _cd(st["cd"]) if fired else 0.15


# ---------------------------------------------------------------- 지연 발동

func _update_pending(delta: float) -> void:
	var keep: Array = []
	for p in pending:
		p["t"] -= delta
		if p["t"] > 0.0:
			keep.append(p)
			continue
		run.dmg_src = "pulse" if p["fn"] == "pulse" else "balloon"
		match p["fn"]:
			"pulse":
				_do_pulse(player.position, p["r"], p["dmg"], true)
			"mini":
				_explode(p["pos"], p["r"], p["dmg"], BALLOON_COLS[randi() % BALLOON_COLS.size()])
	pending = keep


# ---------------------------------------------------------------- 꿀단지 / 꿀 폭포

func _honey(st: Dictionary, ev: bool) -> float:
	var cands: Array = run.enemies_in_radius(player.position, 420.0)
	for i in int(st["count"]):
		var to: Vector2
		if cands.is_empty():
			to = player.position + Vector2.from_angle(randf() * TAU) * randf_range(100, 260)
		else:
			to = cands[randi() % cands.size()].position
		if honeys.size() >= 12:
			honeys.pop_front()
		honeys.append({"pos": to, "r": float(st["radius"]), "t": 0.0, "life": 4.5 if ev else 3.5, "tick": 0.0,
			"dmg": float(st["dmg"]), "slow": float(st["slow"]), "ev": ev})
		run.fx.droplets(to, 6, 160.0)
	return _cd(st["cd"])


func _update_honey(delta: float) -> void:
	var keep: Array = []
	for h in honeys:
		h["t"] += delta
		h["tick"] -= delta
		var tick: bool = h["tick"] <= 0.0
		if tick:
			h["tick"] = 0.25
		for e in run.enemies_in_radius(h["pos"], h["r"]):
			e.apply_slow(h["slow"], 0.4)
			if h["ev"] and not e.is_boss:
				# 꿀 폭포: 가운데로 천천히 끌어당김
				e.knock += (h["pos"] - e.position).normalized() * 220.0 * delta * 10.0
			if tick:
				run.deal_damage(e, h["dmg"], Vector2.ZERO, 0.0, true)
		if h["t"] < h["life"]:
			keep.append(h)
	honeys = keep


func _draw_honey(tex: Texture2D) -> void:
	for h in honeys:
		var k: float = h["t"] / h["life"]
		var a := minf(1.0, h["t"] * 6.0) * (1.0 - k * k)
		var r: float = h["r"]
		A.ellipse(self, tex, h["pos"], r, r * 0.78, Color(1.0, 0.72, 0.2, 0.45 * a))
		A.ellipse(self, tex, h["pos"] + Vector2(-r * 0.25, -r * 0.2), r * 0.35, r * 0.18, Color(1.0, 0.95, 0.7, 0.5 * a))
		A.ring(self, tex, h["pos"], r, 3.0, Color(0.85, 0.5, 0.1, 0.55 * a))


# ---------------------------------------------------------------- 그리기

func _draw() -> void:
	# 전부 이펙트 아틀라스 한 장으로 그려서 다른 이펙트와 한 번에 묶입니다.
	var tex: Texture2D = A.texture()
	if frost_radius > 0.0:
		_draw_frost(tex)
	for p in cookie_pos:
		var s := cookie_size
		A.ellipse(self, tex, p, s * 1.6, s * 1.6, Color(1.0, 0.85, 0.6, 0.18))
		A.disc(self, tex, p, s, Color("e9a86b"), Color("8a5a35"), 3.0)
		if s > 16.0:
			# 진화: 하트 쿠키
			var h := s * 0.45
			var hc := Color("ff6b81")
			A.ellipse(self, tex, p + Vector2(-h * 0.5, -h * 0.2), h * 0.55, h * 0.55, hc)
			A.ellipse(self, tex, p + Vector2(h * 0.5, -h * 0.2), h * 0.55, h * 0.55, hc)
			A.tri(self, tex, p + Vector2(-h, 0), p + Vector2(h, 0), p + Vector2(0, h * 1.1), hc)
		else:
			var cc := Color("6b3f22")
			A.ellipse(self, tex, p + Vector2(-5, -4), 2.5, 2.5, cc)
			A.ellipse(self, tex, p + Vector2(5, -1), 2.5, 2.5, cc)
			A.ellipse(self, tex, p + Vector2(-1, 6), 2.5, 2.5, cc)
	for b in bombs:
		var k: float = b["t"] / b["T"]
		var ground_p: Vector2 = b["from"].lerp(b["to"], k)
		var h := sin(k * PI) * 120.0
		var p := ground_p - Vector2(0, h)
		var col: Color = b["col"]
		# 그림자 + 착지 예고 원
		A.ellipse(self, tex, ground_p, 12.0, 5.0, Color(0, 0, 0, 0.15))
		A.ring(self, tex, b["to"], float(b["r"]) * (1.0 - k * 0.3), 2.5, Color(col, 0.35 + 0.4 * k))
		# 풍선 + 끈
		A.line(self, tex, p + Vector2(0, 16), p + Vector2(sin(anim_t * 12.0) * 4.0, 28), 2.0, Color("6b4f3f"))
		A.ellipse(self, tex, p, 14.25, 17.25, Shapes.OUTLINE)
		A.ellipse(self, tex, p, 11.75, 14.75, col)
		A.ellipse(self, tex, p + Vector2(-4, -6), 3.5, 5.0, Color(1, 1, 1, 0.75))
		A.tri(self, tex, p + Vector2(-3, 15), p + Vector2(3, 15), p + Vector2(0, 19), col.darkened(0.2))
	_draw_honey(tex)
	_draw_burns(tex)
	_draw_winds(tex)
	_draw_bubbles(tex)
	_draw_meteors(tex)
	_draw_spirits(tex)


func _draw_winds(tex: Texture2D) -> void:
	for w in winds:
		var c: Vector2 = w["pos"]
		var r: float = w["r"]
		var k: float = w["t"] / w["life"]
		var a := minf(1.0, w["t"] * 5.0) * (1.0 - maxf(0.0, k - 0.8) * 5.0)
		A.glow_at(self, tex, c, r * 1.2, Color(1.0, 0.75, 0.86, 0.35 * a))
		A.ring(self, tex, c, r * 0.95, 3.0, Color(1, 1, 1, 0.35 * a))
		var n := 16 if w["ev"] else 11
		var spin: float = w["spin"]
		for i in n:
			var f := float(i) / float(n)
			var ang := spin * (1.0 + f * 0.6) + f * TAU * 2.0
			var rr := r * (0.25 + 0.75 * fmod(f * 3.7 + w["t"] * 0.8, 1.0))
			var pp := c + Vector2(cos(ang), sin(ang)) * rr
			var tang := Vector2(-sin(ang), cos(ang))
			var col: Color = PETAL_COLS[i % PETAL_COLS.size()]
			A.quad(self, tex, A.DOT, pp, tang * 8.0, tang.orthogonal() * 4.2, Color(col, 0.95 * a))


func _draw_meteors(tex: Texture2D) -> void:
	for m in meteors:
		if m["t"] < 0.0:
			continue
		var k: float = minf(1.0, m["t"] / m["T"])
		var to: Vector2 = m["to"]
		var r: float = m["r"]
		# 떨어질 자리 예고
		A.ellipse(self, tex, to, r * k, r * k * 0.45, Color(1.0, 0.45, 0.25, 0.18))
		A.ring(self, tex, to, r, 2.5, Color(1.0, 0.55, 0.3, 0.5 * k))
		var tr: Array = m["trail"]
		for i in tr.size() - 1:
			var f := 1.0 - float(i) / float(tr.size())
			A.line(self, tex, tr[i], tr[i + 1], 26.0 * f, Color(1.0, 0.6, 0.35, 0.45 * f))
			A.line(self, tex, tr[i], tr[i + 1], 9.0 * f, Color(1.0, 0.95, 0.8, 0.9 * f))
		if not tr.is_empty():
			var head: Vector2 = tr[0]
			A.glow_at(self, tex, head, 34.0, Color(1.0, 0.7, 0.4, 0.9))
			A.rect(self, tex, A.DOT, head, 9.0, Color(1, 1, 0.92))


func _draw_burns(tex: Texture2D) -> void:
	for b in burns:
		var k: float = b["t"] / b["life"]
		var a := 1.0 - k * k
		var flick := 0.85 + 0.15 * sin(anim_t * 25.0 + b["r"])
		A.glow_at(self, tex, b["pos"], b["r"] * 1.2 * flick, Color(1.0, 0.5, 0.25, 0.45 * a))
		A.ring(self, tex, b["pos"], b["r"], 3.0, Color(1.0, 0.7, 0.4, 0.6 * a))


func _draw_bubbles(tex: Texture2D) -> void:
	for b in bubbles:
		var c: Vector2 = b["pos"]
		var t: float = b["t"]
		var r: float = b["r"] * (1.0 + 0.05 * sin(t * 6.0))
		if b["held"] != null:
			r = maxf(r, b["held"].radius * 1.35)
		var hue := fmod(t * 0.25, 1.0)
		A.ellipse(self, tex, c, r, r, Color(0.75, 0.93, 1.0, 0.22))
		A.ring(self, tex, c, r, 2.5, Color(1, 1, 1, 0.85))
		A.ring(self, tex, c, r * 0.9, 3.0, Color.from_hsv(hue, 0.35, 1.0, 0.55))
		A.ellipse(self, tex, c + Vector2(-r * 0.4, -r * 0.45), r * 0.22, r * 0.14, Color(1, 1, 1, 0.9))
		A.ellipse(self, tex, c + Vector2(r * 0.35, r * 0.4), r * 0.08, r * 0.08, Color(1, 1, 1, 0.7))


func _draw_spirits(tex: Texture2D) -> void:
	for i in spirit_pos.size():
		var p: Vector2 = spirit_pos[i]
		var flap := sin(anim_t * 20.0 + i) * 0.35
		A.glow_at(self, tex, p, 30.0, Color(1.0, 0.95, 0.6, 0.55))
		for sx in [-1.0, 1.0]:
			var wd := Vector2(sx * 9.0, -4.0 - flap * 6.0)
			A.quad(self, tex, A.DOT, p + wd, Vector2(sx * 7.0, -2.0), Vector2(1.5, -4.0 + flap * 2.0), Color(1, 1, 1, 0.75))
		A.disc(self, tex, p, 8.5, Color("fffbe0"), Color("e0b84a"), 2.0)
		A.ellipse(self, tex, p + Vector2(-2.6, -0.5), 1.2, 1.6, Shapes.OUTLINE)
		A.ellipse(self, tex, p + Vector2(2.6, -0.5), 1.2, 1.6, Shapes.OUTLINE)
		if spirit_evolved:
			A.quad(self, tex, A.STAR, p + Vector2(0, -15), Vector2(5, 0), Vector2(0, 5), Color("ffd36e"))


func _draw_frost(tex: Texture2D) -> void:
	var r := frost_radius
	var c: Vector2 = player.position
	var base := Color("bdf0ff") if frost_evolved else Color("a8e6ff")
	A.ellipse(self, tex, c, r, r, Color(base, 0.13))
	A.ring(self, tex, c, r, 3.0, Color(base, 0.55))
	A.ring(self, tex, c, r * (0.92 + 0.04 * sin(anim_t * 3.0)), 2.0, Color(1, 1, 1, 0.25))
	var n := 10 if frost_evolved else 6
	for i in n:
		var a := anim_t * 0.8 + TAU * float(i) / float(n)
		var p := c + Vector2(cos(a), sin(a)) * r * (0.75 + 0.15 * sin(anim_t * 2.0 + i))
		_snowflake(tex, p, 7.0 if frost_evolved else 5.5, a * 2.0)


func _snowflake(tex: Texture2D, p: Vector2, s: float, rot: float) -> void:
	for k in 3:
		var a := rot + PI * k / 3.0
		var d := Vector2(cos(a), sin(a)) * s
		A.line(self, tex, p - d, p + d, 2.4, Color(1, 1, 1, 0.9))
