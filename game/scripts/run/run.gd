extends Node2D
## 한 판(Run)의 진행: 적 생성, 충돌/피해, 아이템, 경험치/레벨업, 보스, 종료.

signal run_finished(stats: Dictionary)

const Player := preload("res://scripts/run/player.gd")
const Enemy := preload("res://scripts/run/enemy.gd")
const Projectile := preload("res://scripts/run/projectile.gd")
const Pickup := preload("res://scripts/run/pickup.gd")
const FX := preload("res://scripts/run/fx.gd")
const Weapons := preload("res://scripts/run/weapons.gd")
const Ground := preload("res://scripts/run/ground.gd")
const HUD := preload("res://scripts/ui/hud.gd")
const LevelUp := preload("res://scripts/ui/levelup.gd")
const Joystick := preload("res://scripts/ui/joystick.gd")
const U := preload("res://scripts/run/upgrades.gd")
const Hazards := preload("res://scripts/run/hazards.gd")

const BOSS_TIME := 180.0
const ENDLESS_BOSS_INTERVAL := 150.0
const MAX_BULLETS := 260

## 잡몹 등장표: [등장 시각(초), 기본 비중, 시간당 증가]
const SPAWN_TABLE := {
	"jelly": [0.0, 10.0, 0.0],
	"bat": [25.0, 4.0, 0.02],
	"dasher": [45.0, 2.5, 0.012],
	"mush": [55.0, 3.0, 0.02],
	"spitter": [75.0, 2.0, 0.01],
	"rock": [100.0, 1.5, 0.01],
	"splitter": [110.0, 2.0, 0.012],
	"ghost": [135.0, 2.5, 0.012],
	"bomber": [160.0, 1.8, 0.01],
	"tank": [200.0, 1.0, 0.006],
}
const MAX_ENEMIES := 260
const MAX_XP_PICKUPS := 300
const CELL := 64.0

var player
var camera: Camera2D
var fx
var weapons
var ground
var hud
var levelup
var joystick
var pickup_layer: Node2D
var enemy_layer: Node2D
var proj_layer: Node2D

var enemies: Array = []
var projectiles: Array = []
var pickups: Array = []
var grid := {}

var time := 0.0
var level := 1
var xp := 0.0
var xp_next := 10
var kills := 0
var coins := 0
var spawn_acc := 0.0
var next_swarm := 40.0
var next_elite := 45.0
var boss = null
var boss_spawned := false
var boss_dead := false
var finished := false
var levelup_queue: Array[String] = []
var rerolls := 0
var shake := 0.0
var bot_move = null  # 자동 테스트용 이동 입력
var mode := "normal"  # "normal" 또는 "endless"
var bosses_killed := 0
var next_boss_time := BOSS_TIME
var boss_order: Array = []
var hazards


func _ready() -> void:
	ground = Ground.new()
	add_child(ground)
	pickup_layer = Node2D.new()
	add_child(pickup_layer)
	enemy_layer = Node2D.new()
	add_child(enemy_layer)
	player = Player.new()
	add_child(player)
	weapons = Weapons.new()
	weapons.run = self
	weapons.player = player
	add_child(weapons)
	proj_layer = Node2D.new()
	add_child(proj_layer)
	hazards = Hazards.new()
	add_child(hazards)
	fx = FX.new()
	add_child(fx)
	camera = Camera2D.new()
	add_child(camera)
	camera.make_current()

	# 영구 강화(메타 성장) 적용
	player.max_hp = 100.0 + 15.0 * GameData.get_level("hp")
	player.hp = player.max_hp
	player.damage_mult = 1.0 + 0.08 * GameData.get_level("power")
	player.speed *= 1.0 + 0.04 * GameData.get_level("speed")
	player.magnet *= 1.0 + 0.12 * GameData.get_level("magnet")
	rerolls = GameData.get_level("reroll")
	player.weapons["star"] = 1
	xp_next = _xp_for(level)

	hud = HUD.new()
	hud.run = self
	add_child(hud)
	hud.pause_toggled.connect(_on_pause_toggled)
	hud.give_up.connect(_on_give_up)
	joystick = Joystick.new()
	add_child(joystick)
	levelup = LevelUp.new()
	add_child(levelup)
	levelup.chosen.connect(_on_choice)
	levelup.reroll_requested.connect(_on_reroll)
	boss_order = Enemy.BOSSES.duplicate()
	boss_order.shuffle()
	if mode == "endless":
		next_boss_time = ENDLESS_BOSS_INTERVAL
		hud.banner("무한 모드! 얼마나 버틸까요?", Color("ff6fd8"))
	else:
		hud.banner("말랑이의 모험 시작!", Color("ff9fb2"))


func time_to_boss() -> float:
	return max(0.0, next_boss_time - time)


func _xp_for(lv: int) -> int:
	return int(3 + lv * 2.0 + pow(lv, 1.3))


func _process(delta: float) -> void:
	_cleanup()
	if finished:
		_update_camera(delta)
		hud.update_info(self)
		return
	time += delta
	player.move_input = _read_move_input()
	_spawn(delta)
	_update_enemies(delta)
	_update_projectiles()
	_update_hazards(delta)
	_update_pickups(delta)
	_update_camera(delta)
	hud.update_info(self)


func _read_move_input() -> Vector2:
	if bot_move != null:
		return bot_move
	if joystick.vector.length() > 0.05:
		return joystick.vector
	var v := Vector2.ZERO
	if Input.is_physical_key_pressed(KEY_A) or Input.is_physical_key_pressed(KEY_LEFT):
		v.x -= 1.0
	if Input.is_physical_key_pressed(KEY_D) or Input.is_physical_key_pressed(KEY_RIGHT):
		v.x += 1.0
	if Input.is_physical_key_pressed(KEY_W) or Input.is_physical_key_pressed(KEY_UP):
		v.y -= 1.0
	if Input.is_physical_key_pressed(KEY_S) or Input.is_physical_key_pressed(KEY_DOWN):
		v.y += 1.0
	return v.normalized() if v != Vector2.ZERO else v


func _update_camera(delta: float) -> void:
	shake = max(0.0, shake - 40.0 * delta)
	camera.position = player.position
	camera.offset = Vector2(randf_range(-1, 1), randf_range(-1, 1)) * shake
	ground.focus = player.position


func add_shake(amount: float) -> void:
	shake = min(18.0, max(shake, amount))


# ---------------------------------------------------------------- 정리

func _cleanup() -> void:
	if boss != null and boss.dead:
		boss = null
	var alive: Array = []
	for e in enemies:
		if e.dead:
			e.queue_free()
		else:
			alive.append(e)
	enemies = alive
	var ap: Array = []
	for p in projectiles:
		if p.dead:
			p.queue_free()
		else:
			ap.append(p)
	projectiles = ap
	var ak: Array = []
	for k in pickups:
		if k.dead:
			k.queue_free()
		else:
			ak.append(k)
	pickups = ak
	# 해제된 적이 격자에 남지 않도록 항상 다시 만듭니다.
	_build_grid()


# ---------------------------------------------------------------- 적 생성

func _spawn(delta: float) -> void:
	if boss_dead:
		return
	var rate := 1.4 + time * 0.035
	if boss != null:
		rate *= 0.5
	spawn_acc += rate * delta
	while spawn_acc >= 1.0:
		spawn_acc -= 1.0
		if enemies.size() < MAX_ENEMIES:
			_spawn_enemy(_pick_kind(), _spawn_pos())
	if time >= next_swarm:
		next_swarm += 45.0
		_swarm()
	if time >= next_elite and boss == null:
		next_elite += 45.0
		_spawn_enemy("elite", _spawn_pos())
		hud.banner("왕관 젤리 등장! 보물상자를 노려요", Color("ffb627"))
	if boss == null and not boss_spawned and time >= next_boss_time:
		_spawn_boss()


func _spawn_boss() -> void:
	boss_spawned = true
	var kind: String = boss_order[bosses_killed % boss_order.size()]
	boss = _spawn_enemy(kind, player.position + Vector2(0, -560))
	# 무한 모드: 보스를 잡을수록 더 단단해집니다.
	if mode == "endless":
		boss.max_hp *= 1.0 + 0.35 * bosses_killed
		boss.hp = boss.max_hp
	var title := "" if bosses_killed < boss_order.size() else " (강화 %d단계)" % floori(bosses_killed / float(boss_order.size()))
	hud.banner("%s이(가) 나타났다!%s" % [boss.TYPES[kind]["name"], title], boss.color.darkened(0.2))
	hud.flash(Color(0.2, 0.15, 0.3), 0.35)
	add_shake(14.0)


func _hp_scale() -> float:
	var s := 1.0 + time / 110.0
	if mode == "endless" and time > 180.0:
		s += pow((time - 180.0) / 200.0, 2.0)
	return s


func _dmg_scale() -> float:
	return 1.0 + maxf(0.0, time - 180.0) / 360.0


func _pick_kind() -> String:
	var w := {}
	for k in SPAWN_TABLE:
		var row: Array = SPAWN_TABLE[k]
		if time >= row[0]:
			w[k] = float(row[1]) + (time - float(row[0])) * float(row[2])
	var total := 0.0
	for k in w:
		total += w[k]
	var r := randf() * total
	for k in w:
		r -= w[k]
		if r <= 0.0:
			return k
	return "jelly"


func _spawn_pos() -> Vector2:
	var half := get_viewport_rect().size * 0.5
	var a := randf() * TAU
	return player.position + Vector2(cos(a), sin(a)) * (half.length() + 60.0)


func _spawn_enemy(kind: String, pos: Vector2):
	var e := Enemy.new()
	e.run = self
	e.setup(kind, _hp_scale(), player, _dmg_scale())
	e.position = pos
	enemy_layer.add_child(e)
	enemies.append(e)
	return e


var swarm_count := 0


func _swarm() -> void:
	var kinds := [["jelly", "젤리 떼가 몰려와요!"], ["bat", "박쥐 떼가 날아와요!"], ["minijelly", "꼬마 젤리 대행진!"], ["ghost", "유령들이 둘러쌌어요!"]]
	var avail := 1 + int(time > 90.0) + int(time > 150.0) + int(time > 240.0)
	var pick: Array = kinds[swarm_count % avail]
	swarm_count += 1
	hud.banner(pick[1], Color("b79cf2"))
	var n := 18 + int(time / 60.0) * 2
	var half := get_viewport_rect().size * 0.5
	for i in n:
		var a := TAU * float(i) / float(n)
		_spawn_enemy(pick[0], player.position + Vector2(cos(a), sin(a)) * (half.length() + 30.0))


# ---------------------------------------------------------------- 적의 공격 (enemy.gd 에서 호출)

func boss_summon(pos: Vector2, kind: String, n: int) -> void:
	fx.ring(pos, 160.0, Color("c7a2ff"), 0.5)
	for i in n:
		if enemies.size() >= MAX_ENEMIES + 20:
			return
		var a := TAU * float(i) / float(n)
		_spawn_enemy(kind, pos + Vector2(cos(a), sin(a)) * 120.0)


func enemy_shoot(pos: Vector2, vel: Vector2, r: float, dmg: float, col: Color) -> void:
	if hazards.bullets.size() >= MAX_BULLETS:
		return
	hazards.bullets.append({"pos": pos, "vel": vel, "r": r, "dmg": dmg, "col": col, "life": 5.0})


## kind: "warn"(예고만), "boom"(즉시 폭발), "slam"(T초 후 폭발)
func add_hazard(pos: Vector2, r: float, delay: float, dmg: float, kind: String) -> void:
	if kind == "boom":
		_hazard_explode(pos, r, dmg, Color("ff9f43"))
		return
	hazards.zones.append({"pos": pos, "r": r, "t": 0.0, "T": delay, "dmg": dmg, "kind": kind})


func _hazard_explode(pos: Vector2, r: float, dmg: float, col: Color) -> void:
	fx.orb(pos, r, col, 0.35)
	fx.ring(pos, r, col, 0.4, 6.0)
	fx.burst(pos, col.darkened(0.2), 12, 300.0)
	add_shake(6.0)
	if dmg > 0.0 and player.position.distance_to(pos) < r + player.radius * 0.6:
		_hurt_player(dmg)


## 자폭처럼 보상 없이 사라질 때 (경험치는 줍니다)
func kill_silent(e) -> void:
	if e.dead:
		return
	e.dead = true
	e.visible = false
	kills += 1
	_drop_xp(e.position, e.xp)


func _update_hazards(delta: float) -> void:
	var pp: Vector2 = player.position
	var keep: Array = []
	for b in hazards.bullets:
		b["pos"] += b["vel"] * delta
		b["life"] -= delta
		if b["life"] <= 0.0:
			continue
		if pp.distance_to(b["pos"]) < player.radius * 0.7 + b["r"]:
			_hurt_player(b["dmg"])
			fx.burst(b["pos"], b["col"], 5, 160.0)
			continue
		keep.append(b)
	hazards.bullets = keep
	var kz: Array = []
	for z in hazards.zones:
		z["t"] += delta
		if z["t"] < z["T"]:
			kz.append(z)
		elif z["kind"] == "slam":
			_hazard_explode(z["pos"], z["r"], z["dmg"], Color("c9b8a6"))
	hazards.zones = kz


# ---------------------------------------------------------------- 공간 분할(충돌 최적화)

func _cell(p: Vector2) -> Vector2i:
	return Vector2i(int(floor(p.x / CELL)), int(floor(p.y / CELL)))


func _build_grid() -> void:
	grid.clear()
	for e in enemies:
		if e.dead or e.is_boss:
			continue
		var k := _cell(e.position)
		if grid.has(k):
			grid[k].append(e)
		else:
			grid[k] = [e]


## 반경 안에 닿는 살아있는 적 목록 (적의 반지름 포함)
func enemies_in_radius(pos: Vector2, r: float) -> Array:
	var res: Array = []
	var rc := int(ceil((r + 40.0) / CELL))
	var c := _cell(pos)
	for x in range(c.x - rc, c.x + rc + 1):
		for y in range(c.y - rc, c.y + rc + 1):
			var k := Vector2i(x, y)
			if not grid.has(k):
				continue
			for e in grid[k]:
				if not e.dead and e.position.distance_to(pos) <= r + e.radius:
					res.append(e)
	if boss != null and not boss.dead and boss.position.distance_to(pos) <= r + boss.radius:
		res.append(boss)
	return res


func nearest_enemy(pos: Vector2, max_dist: float):
	var best = null
	var bd := max_dist
	for e in enemies:
		if e.dead:
			continue
		var d: float = e.position.distance_to(pos)
		if d < bd:
			bd = d
			best = e
	return best


# ---------------------------------------------------------------- 적 갱신 / 충돌

func _update_enemies(_delta: float) -> void:
	for e in enemies:
		if e.dead:
			continue
		# 적끼리 겹치지 않게 살짝 밀어내기
		var push := Vector2.ZERO
		if not e.is_boss:
			var c := _cell(e.position)
			for x in range(c.x - 1, c.x + 2):
				for y in range(c.y - 1, c.y + 2):
					var k := Vector2i(x, y)
					if not grid.has(k):
						continue
					for o in grid[k]:
						if o == e:
							continue
						var d: Vector2 = e.position - o.position
						var min_d: float = e.radius + o.radius
						var l := d.length()
						if l < min_d and l > 0.01:
							push += d / l * (min_d - l) * 6.0
		e.sep = push.limit_length(160.0)
		# 플레이어와 접촉
		if not player.dead and e.position.distance_to(player.position) < player.radius + e.radius * 0.8:
			_hurt_player(e.dmg)


func _hurt_player(amount: float) -> void:
	if player.invuln > 0.0 or player.dead or finished:
		return
	player.hp -= amount
	player.invuln = 0.6
	player.hurt_flash = 0.3
	add_shake(9.0)
	fx.text(player.position + Vector2(-10, -50), "-%d" % int(amount), Color("ff5d73"), 30)
	if player.hp <= 0.0:
		player.hp = 0.0
		player.dead = true
		_finish(false)


func deal_damage(e, base: float, kb_dir: Vector2, kb: float, quiet: bool = false) -> void:
	if e.dead or finished:
		return
	var dmg: float = base * player.damage_mult
	var crit: bool = randf() < player.crit_chance
	if crit:
		dmg *= 2.0
	dmg = max(1.0, round(dmg))
	e.hp -= dmg
	e.flash = 0.1
	e.squash = 1.0
	e.knock += kb_dir * kb * (0.05 if e.is_boss else 1.0)
	if crit or not quiet:
		fx.damage_number(e.position + Vector2(randf_range(-12, 12), -e.radius - 6.0), dmg, crit)
	if crit:
		fx.hit(e.position, Color("ffd36e"))
	if e.hp <= 0.0:
		_kill(e)


func _kill(e) -> void:
	e.dead = true
	e.visible = false
	kills += 1
	# 퐁! 하고 터지는 처치 연출
	var big: bool = e.radius > 30.0
	fx.burst(e.position, e.color, 14 if big else 8, 260.0)
	fx.orb(e.position, e.radius * 1.6, e.color.lightened(0.3), 0.25)
	fx.ring(e.position, e.radius * 2.2, e.color.lightened(0.4), 0.3, 3.0)
	if big:
		fx.spark(e.position, Color.WHITE, 5, 22.0, 260.0)
	if e.xp > 0:
		_drop_xp(e.position, e.xp)
	if randf() < e.coin_chance:
		_drop("coin", e.position + Vector2(randf_range(-14, 14), randf_range(-14, 14)), 1)
	var r := randf()
	if r < 0.012:
		_drop("heart", e.position, 1)
	elif r < 0.018:
		_drop("magnet", e.position, 1)
	if e.kind == "elite":
		_drop("chest", e.position, 1)
		add_shake(8.0)
	if e.kind == "splitter":
		for i in 2:
			var m = _spawn_enemy("minijelly", e.position + Vector2(-14 + 28 * i, 0))
			m.knock = Vector2(-1 + 2 * i, -0.4) * 260.0
	if e.is_boss:
		_on_boss_killed(e.position)


func _drop_xp(pos: Vector2, value: int) -> void:
	var xp_count := 0
	for k in pickups:
		if k.kind == "xp" and not k.dead:
			xp_count += 1
	if xp_count >= MAX_XP_PICKUPS:
		# 너무 많으면 기존 사탕 하나에 경험치를 합쳐서 성능을 지킵니다.
		for k in pickups:
			if k.kind == "xp" and not k.dead:
				k.value += value
				k.queue_redraw()
				return
	_drop("xp", pos, value)


func _drop(kind: String, pos: Vector2, value: int) -> void:
	var p := Pickup.new()
	p.kind = kind
	p.value = value
	p.position = pos
	pickup_layer.add_child(p)
	pickups.append(p)


func _on_boss_killed(pos: Vector2) -> void:
	var boss_name: String = boss.TYPES[boss.kind]["name"]
	bosses_killed += 1
	if mode != "endless":
		boss_dead = true
	hud.banner("%s을(를) 물리쳤다!" % boss_name, Color("ffb627"))
	add_shake(18.0)
	fx.ring(pos, 400.0, Color("ffd36e"), 0.8, 10.0)
	fx.ring(pos, 250.0, Color.WHITE, 0.6, 6.0)
	fx.orb(pos, 260.0, Color("ffd36e"), 0.7)
	fx.confetti_burst(pos, 80, 700.0)
	hud.flash(Color.WHITE, 0.9)
	# 보스 보상: 코인 40개 + 바닥에 남은 코인 자동 획득
	var bonus := 40
	for k in pickups:
		if k.kind == "coin" and not k.dead:
			bonus += k.value
			k.dead = true
			k.visible = false
	coins += bonus
	fx.burst(pos, Color("ffd34d"), 40, 420.0)
	fx.text(pos + Vector2(-60, -100), "+%d 코인" % bonus, Color("ffd34d"), 44, 1.6)
	hazards.bullets.clear()
	hazards.zones.clear()
	if mode == "endless":
		# 무한 모드: 보물상자 보상 후 다음 보스 예약
		_drop("chest", pos, 1)
		boss_spawned = false
		next_boss_time = time + ENDLESS_BOSS_INTERVAL
		return
	# 남은 적들도 모두 퐁!
	for e in enemies:
		if not e.dead and not e.is_boss:
			e.dead = true
			e.visible = false
			fx.burst(e.position, e.color, 6)
	_finish(true)


# ---------------------------------------------------------------- 탄환 / 아이템

func spawn_projectile(pos: Vector2, vel: Vector2, dmg: float, pierce: int):
	var p := Projectile.new()
	p.position = pos
	p.vel = vel
	p.dmg = dmg
	p.pierce = pierce
	proj_layer.add_child(p)
	projectiles.append(p)
	return p


func spawn_boomerang(dir: Vector2, st: Dictionary, ev: bool) -> void:
	var p := Projectile.new()
	p.kind = "boomerang"
	p.position = player.position
	p.owner_node = player
	p.out_dir = dir
	p.range_dist = st["range"]
	p.dmg = st["dmg"]
	p.radius = st["size"]
	p.pierce = 9999
	p.rehit = 0.35
	p.life = 3.0
	p.evolved = ev
	p.col = Color("ff9edb") if not ev else Color("ff7bc9")
	proj_layer.add_child(p)
	projectiles.append(p)


func _update_projectiles() -> void:
	var spawn_minis: Array = []
	for p in projectiles:
		if p.dead:
			continue
		for e in enemies_in_radius(p.position, p.radius):
			var id: int = e.get_instance_id()
			if not p.can_hit(id, time):
				continue
			p.mark_hit(id, time)
			var dir: Vector2 = p.vel.normalized() if p.kind != "boomerang" else (e.position - p.position).normalized()
			deal_damage(e, p.dmg, dir, 150.0)
			fx.hit(p.position, p.col)
			if p.split:
				spawn_minis.append([p.position, p.dmg * 0.4, id])
			if p.pierce <= 0:
				p.dead = true
				p.visible = false
				break
			p.pierce -= 1
	# 은하수 별사탕: 맞은 자리에서 작은 별 3개로 분열
	for m in spawn_minis:
		var base := randf() * TAU
		for i in 3:
			var mp = spawn_projectile(m[0], Vector2.from_angle(base + TAU * i / 3.0) * 520.0, m[1], 0)
			mp.kind = "mini"
			mp.radius = 7.0
			mp.life = 0.45
			mp.col = Color("fff6c8")
			mp.hit_ids[m[2]] = INF


func _update_pickups(delta: float) -> void:
	for k in pickups:
		if k.dead:
			continue
		var d: float = k.position.distance_to(player.position)
		if not k.attracted and d < player.magnet:
			k.attracted = true
			k.pull_speed = -180.0  # 살짝 튕겨나갔다가 빨려오는 느낌
		if k.attracted:
			k.pull_speed = min(k.pull_speed + 2200.0 * delta, 1500.0)
			k.position = k.position.move_toward(player.position, k.pull_speed * delta)
		if d < player.radius + 14.0:
			_collect(k)


func _collect(k) -> void:
	k.dead = true
	k.visible = false
	match k.kind:
		"xp":
			_gain_xp(k.value)
		"coin":
			coins += k.value
			hud.pulse_coins()
		"heart":
			player.heal(30.0)
			fx.text(player.position + Vector2(-20, -50), "+30", Color("7ee081"), 30)
		"magnet":
			fx.ring(player.position, 500.0, Color("ff5d73"), 0.5)
			for o in pickups:
				if o.kind == "xp":
					o.attracted = true
		"chest":
			coins += 10
			fx.burst(player.position, Color("ffd36e"), 24, 320.0)
			add_shake(6.0)
			fx.confetti_burst(player.position, 30, 420.0)
			levelup_queue.append("보물상자!")
			_try_open_levelup()


func _gain_xp(v: int) -> void:
	xp += v * player.xp_mult
	while xp >= xp_next:
		xp -= xp_next
		level += 1
		xp_next = _xp_for(level)
		levelup_queue.append("레벨 업!")
		fx.ring(player.position, 160.0, Color("fff07a"), 0.5, 7.0)
		fx.orb(player.position, 90.0, Color("fff07a"), 0.4)
		fx.spark(player.position, Color("fff7b0"), 10, 22.0, 340.0)
	_try_open_levelup()


# ---------------------------------------------------------------- 레벨업

func _try_open_levelup() -> void:
	if finished or levelup.visible or levelup_queue.is_empty():
		return
	var title: String = levelup_queue.pop_front()
	get_tree().paused = true
	levelup.open(title, U.roll_choices(player, 3, title == "보물상자!"), rerolls)


func _on_reroll() -> void:
	if rerolls <= 0:
		return
	rerolls -= 1
	levelup.open(levelup.current_title, U.roll_choices(player), rerolls)


func _on_choice(ch: Dictionary) -> void:
	U.apply_choice(player, ch)
	if ch["type"] == "snack":
		coins += 10
	if ch["type"] == "evolve":
		_celebrate_evolution(ch)
	levelup.close()
	joystick.reset()
	if levelup_queue.is_empty():
		get_tree().paused = false
	else:
		_try_open_levelup()


func _celebrate_evolution(ch: Dictionary) -> void:
	var col: Color = ch["color"]
	hud.flash(Color.WHITE, 0.8)
	hud.banner("조합 성공! %s" % ch["name"], Color("ff6fd8"))
	add_shake(12.0)
	fx.ring(player.position, 420.0, col, 0.8, 10.0)
	fx.ring(player.position, 260.0, Color.WHITE, 0.6, 6.0)
	fx.orb(player.position, 200.0, col, 0.6)
	fx.spark(player.position, col.lightened(0.4), 24, 30.0, 520.0)
	fx.confetti_burst(player.position, 50, 560.0)
	# 주변 적을 한 번 밀어내 숨 돌릴 틈을 줍니다.
	for e in enemies_in_radius(player.position, 300.0):
		deal_damage(e, 40.0, (e.position - player.position).normalized(), 700.0)


# ---------------------------------------------------------------- 일시정지 / 종료

func _on_pause_toggled(paused: bool) -> void:
	get_tree().paused = paused
	joystick.reset()


func _on_give_up() -> void:
	get_tree().paused = false
	_finish(false)


func _finish(victory: bool) -> void:
	if finished:
		return
	finished = true
	player.move_input = Vector2.ZERO
	levelup_queue.clear()
	get_tree().paused = false
	hazards.bullets.clear()
	hazards.zones.clear()
	if not victory:
		hud.banner("말랑이가 지쳤어요…", Color("9aa5b1"))
	await get_tree().create_timer(2.0).timeout
	var greed := 1.0 + 0.15 * GameData.get_level("greed")
	var bonus := 50 if victory else 0
	if mode == "endless":
		bonus = 30 * bosses_killed
	var earned := int(round(coins * greed)) + bonus
	var rec := GameData.record_run(earned, time, level, kills, victory, mode, bosses_killed)
	run_finished.emit({
		"victory": victory, "time": time, "level": level, "kills": kills,
		"coins_raw": coins, "coins": earned, "records": rec, "mode": mode,
		"bosses": bosses_killed, "bonus": bonus,
	})
