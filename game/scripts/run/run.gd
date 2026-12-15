extends Node2D
## 한 판(Run)의 진행: 적 생성, 충돌/피해, 아이템, 경험치/레벨업, 보스, 종료.

signal run_finished(stats: Dictionary)

const Player := preload("res://scripts/run/player.gd")
const Enemy := preload("res://scripts/run/enemy.gd")
const EnemyArt := preload("res://scripts/run/enemy_art.gd")
const EnemyLayer := preload("res://scripts/run/enemy_layer.gd")
const Projectile := preload("res://scripts/run/projectile.gd")
const ProjLayer := preload("res://scripts/run/proj_layer.gd")
const Pickup := preload("res://scripts/run/pickup.gd")
const PickupLayer := preload("res://scripts/run/pickup_layer.gd")
const FX := preload("res://scripts/run/fx.gd")
const Weapons := preload("res://scripts/run/weapons.gd")
const Ground := preload("res://scripts/run/ground.gd")
const HUD := preload("res://scripts/ui/hud.gd")
const LevelUp := preload("res://scripts/ui/levelup.gd")
const Joystick := preload("res://scripts/ui/joystick.gd")
const U := preload("res://scripts/run/upgrades.gd")
const Hazards := preload("res://scripts/run/hazards.gd")
const Pet := preload("res://scripts/run/pet.gd")
const Atmosphere := preload("res://scripts/run/atmosphere.gd")
const Tutorial := preload("res://scripts/ui/tutorial.gd")

const BOSS_TIME := 180.0
const BOSS_HP_MULT := 1.6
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
	"bee": [30.0, 3.0, 0.02],
	"frog": [60.0, 2.0, 0.012],
	"snail": [90.0, 1.5, 0.01],
	"cloudlet": [120.0, 1.5, 0.01],
	"healer": [150.0, 1.2, 0.008],
	"knight": [170.0, 1.5, 0.01],
}
## 지형마다 자주 나오는 잡몹 (가중치 ×BIOME_FAVOR_MULT): 풀밭 / 벚꽃 언덕 / 모래언덕 / 별빛 숲
const BIOME_FAVORS := [["jelly", "bee", "frog"], ["bat", "spitter", "healer"], ["rock", "snail", "bomber", "dasher"],
	["ghost", "cloudlet", "knight"]]
const BIOME_FAVOR_MULT := 1.8
const MAX_ENEMIES := 260
const MAX_XP_PICKUPS := 120
const CELL := 64.0

var player
var camera: Camera2D
var fx
var weapons
var ground
var hud
var levelup
var joystick
var pickup_layer
var enemy_layer
var proj_layer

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
var next_thief := 70.0
var next_shrine := 50.0
var next_milestone := 300.0  # 무한 모드 5분마다 보상
var shrine = null  # 지금 바닥에 있는 행운의 제단 (Pickup)
var buff_id := ""
var buff_t := 0.0
const BUFF_TIME := 20.0
const BUFFS := {"might": ["힘이 솟아요! 공격력 +50%", Color("ff6b81")], "swift": ["바람처럼! 이동 속도 +30%", Color("6ee7ff")],
	"magnet": ["자석 몸! 줍기 범위 ×3", Color("ffb627")], "wisdom": ["똑똑해져요! 경험치 ×2", Color("7ee081")]}
const THIEF_LIFE := 14.0
var boss = null
var boss_spawned := false
var boss_dead := false
var finished := false
var levelup_queue: Array[String] = []
var rerolls := 0
var banishes := 2  # 판마다 카드 제외 2회
var shake := 0.0
var bot_move = null  # 자동 테스트용 이동 입력
var profile := false  # 성능 측정용 (tests/profile_test)
var prof := {}
var mode := "normal"  # "normal", "endless", "daily"(오늘의 도전: 모험 규칙 + 하루 규칙 1개)
var daily_mod := ""  # 오늘의 도전 규칙 id (GameData.DAILY_MODS)
var bosses_killed := 0
var next_boss_time := BOSS_TIME
var boss_order: Array = []
var hazards
var stage := 1  # 모험 모드 스테이지 (1~12)
var evolutions := 0
var combo_pitch := 0.0
var boss_warned := false
var heart_t := 0.0
var step_t := 0.0
var revives := 0
var pet = null
var hard := false  # 어려움 모드 (main 이 정함)
var streak := 0       # 연속 처치 콤보 (2초 안에 다음 처치)
var streak_t := 0.0
var best_streak := 0
var kills_by_kind := {}  # 도감 기록용  # 경험치 사탕을 연달아 먹으면 소리가 점점 높아짐
var atmosphere


func _ready() -> void:
	# Phones should not dim mid-fight; menus let the screen sleep again.
	DisplayServer.screen_set_keep_on(true)
	if mode != "endless":
		stage = clampi(stage, 1, GameData.STAGE_COUNT)
	ground = Ground.new()
	add_child(ground)
	ground.set_biome(GameData.biome_for_stage(stage) if mode != "endless" else 0)
	pickup_layer = PickupLayer.new()
	pickup_layer.run = self
	add_child(pickup_layer)
	enemy_layer = EnemyLayer.new()
	enemy_layer.run = self
	add_child(enemy_layer)
	player = Player.new()
	add_child(player)
	weapons = Weapons.new()
	weapons.run = self
	weapons.player = player
	add_child(weapons)
	proj_layer = ProjLayer.new()
	proj_layer.run = self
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
	revives = GameData.get_level("revive")
	if GameData.selected_pet != "":
		pet = Pet.new()
		pet.id = GameData.selected_pet
		pet.run = self
		pet.position = player.position
		add_child(pet)
		pet.apply_passive(player)
	# 캐릭터 특성
	var ch: Dictionary = GameData.CHARACTERS[GameData.selected_char]
	player.skin = ch["skin"]
	player.max_hp = maxf(40.0, player.max_hp + float(ch["hp"]))
	player.hp = player.max_hp
	player.damage_mult += float(ch["power"])
	player.speed *= 1.0 + float(ch["speed"])
	player.magnet *= 1.0 + float(ch["magnet"])
	player.heal_mult += float(ch.get("heal", 0.0))
	player.coin_mult += float(ch.get("coin", 0.0))
	player.crit_chance += float(ch.get("crit", 0.0))
	player.weapons[ch["weapon"]] = 1
	if mode == "daily":
		daily_mod = GameData.daily_mod()
		_apply_daily_player()
	xp_next = _xp_for(level)

	atmosphere = Atmosphere.new()
	atmosphere.run = self
	add_child(atmosphere)
	atmosphere.set_biome(ground.biome)
	hud = HUD.new()
	hud.run = self
	add_child(hud)
	hud.pause_toggled.connect(_on_pause_toggled)
	hud.give_up.connect(_on_give_up)
	joystick = Joystick.new()
	add_child(joystick)
	joystick.blockers.append(hud.dash_btn)
	levelup = LevelUp.new()
	add_child(levelup)
	levelup.chosen.connect(_on_choice)
	levelup.reroll_requested.connect(_on_reroll)
	levelup.banish_requested.connect(_on_banish)
	boss_order = Enemy.BOSSES.duplicate()
	boss_order.shuffle()
	if mode != "endless":
		boss_order = [GameData.stage_boss(stage)]
	Sound.music("battle")
	if mode != "endless" and stage == 1 and not GameData.tutorial_done:
		var tut := Tutorial.new()
		tut.run = self
		tut.last_pos = player.position
		add_child(tut)
	if mode == "endless":
		next_boss_time = ENDLESS_BOSS_INTERVAL
		hud.banner("무한 모드! 얼마나 버틸까요?", Color("ff6fd8"))
	elif mode == "daily":
		var dm: Dictionary = GameData.DAILY_MODS[daily_mod]
		hud.banner("오늘의 도전 · %s\n%s" % [dm["name"], dm["desc"]], Color("7ad3ff"))
	else:
		if hard:
			hud.banner("어려움 · 스테이지 %d · %s" % [stage, GameData.STAGE_NAMES[stage - 1]], Color("ff5d73"))
		else:
			hud.banner("스테이지 %d · %s" % [stage, GameData.STAGE_NAMES[stage - 1]], Color("ff9fb2"))


func enemy_count() -> int:
	var n := 0
	for e in enemies:
		if not e.dead:
			n += 1
	return n


func time_to_boss() -> float:
	return max(0.0, next_boss_time - time)


## 높은 스테이지는 적이 단단한 만큼 경험치도 더 줍니다(스테이지당 +9%, 소수점은 확률로).
## 자동 플레이 측정: 9스테이지에서 3분에 Lv.12로 성장이 정체돼서 추가.
func _xp_value(base: int) -> int:
	if mode == "endless" or stage <= 1:
		return base
	var v := base * (1.0 + 0.09 * (stage - 1))
	return floori(v) + (1 if randf() < v - floorf(v) else 0)


func _xp_for(lv: int) -> int:
	return int(3 + lv * 2.0 + pow(lv, 1.3))


func _process(delta: float) -> void:
	if _hitstop_until > 0 and Time.get_ticks_msec() >= _hitstop_until:
		_end_hitstop()
	_cleanup()
	if finished:
		_update_camera(delta)
		hud.update_info(self)
		return
	time += delta
	combo_pitch = maxf(0.0, combo_pitch - delta * 0.8)
	# 무한 모드: 5분마다 보물상자 + 코인
	if mode == "endless" and time >= next_milestone:
		var mins := int(next_milestone / 60.0)
		next_milestone += 300.0
		_drop("chest", player.position + Vector2(0, -90), 1)
		coins += 50
		hud.banner("%d분 돌파! 보물상자 + 코인 50" % mins, Color("ffb627"))
		Sound.play("reward")
		fx.confetti_burst(player.position, fx.q(40), 520.0)
	if buff_t > 0.0:
		buff_t -= delta
		if buff_t <= 0.0:
			_end_buff()
	if streak > 0:
		streak_t -= delta
		if streak_t <= 0.0:
			streak = 0
	# 체력 30% 미만: 심장 박동 소리로 위험을 알림 (낮을수록 빠르게)
	if not player.dead and player.hp < player.max_hp * 0.3:
		heart_t -= delta
		if heart_t <= 0.0:
			Sound.play("heart")
			heart_t = lerpf(0.55, 1.0, player.hp / (player.max_hp * 0.3))
	else:
		heart_t = 0.0
	player.move_input = _read_move_input()
	# 걸을 때 발밑에 작은 흙먼지
	if player.move_input.length() > 0.3 and not player.dead:
		step_t -= delta
		if step_t <= 0.0:
			step_t = 0.16
			if GameData.gfx_quality >= 1:
				fx.spark(player.position + Vector2(randf_range(-8, 8), player.radius * 0.8), Color(1, 1, 1, 0.55), 1, 9.0, 40.0)
	var t0 := Time.get_ticks_usec()
	_spawn(delta)
	_update_enemies(delta)
	var t1 := Time.get_ticks_usec()
	_update_projectiles(delta)
	var t2 := Time.get_ticks_usec()
	_update_hazards(delta)
	_update_pickups(delta)
	var t3 := Time.get_ticks_usec()
	_update_camera(delta)
	hud.update_info(self)
	if profile:
		prof["enemies"] = prof.get("enemies", 0) + t1 - t0
		prof["projectiles"] = prof.get("projectiles", 0) + t2 - t1
		prof["pickups"] = prof.get("pickups", 0) + t3 - t2


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.physical_keycode in [KEY_SPACE, KEY_SHIFT]:
			try_dash()
			get_viewport().set_input_as_handled()


func try_dash() -> void:
	if finished or get_tree().paused or not player.try_dash():
		return
	Sound.play("dash")
	fx.ring(player.position, 46.0, Color(1.0, 0.85, 0.95, 0.8), 0.25, 4.0)
	fx.burst(player.position, Color(1.0, 0.9, 0.97), fx.q(8))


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


## 아주 짧게 시간을 멈춰 묵직한 손맛을 줍니다 (실제 시간 기준).
var _hitstop_until := 0  # 밀리초 (실제 시간)
var _hitstop_prev := 1.0


func hitstop(dur: float) -> void:
	if _hitstop_until > 0 or profile:
		return
	_hitstop_prev = Engine.time_scale
	_hitstop_until = Time.get_ticks_msec() + int(dur * 1000.0)
	Engine.time_scale = _hitstop_prev * 0.08


func _end_hitstop() -> void:
	if _hitstop_until > 0:
		_hitstop_until = 0
		Engine.time_scale = _hitstop_prev


func _exit_tree() -> void:
	_end_hitstop()
	DisplayServer.screen_set_keep_on(false)


func add_shake(amount: float) -> void:
	if not GameData.screen_shake:
		return
	shake = min(18.0, max(shake, amount))


# ---------------------------------------------------------------- 정리

func _cleanup() -> void:
	if boss != null and boss.dead:
		boss = null
	var alive: Array = []
	for e in enemies:
		if e.dead:
			if e.art_node != null:
				e.art_node.queue_free()
				e.art_node = null
		else:
			alive.append(e)
	enemies = alive
	var ap: Array = []
	for p in projectiles:
		if not p.dead:
			ap.append(p)
	projectiles = ap
	var ak: Array = []
	for k in pickups:
		if k.dead:
			pass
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
	if daily_mod == "swarm":
		rate *= 1.5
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
	if time >= next_shrine and boss == null:
		next_shrine += 80.0
		var sp: Vector2 = player.position + Vector2.from_angle(randf() * TAU) * 380.0
		shrine = _drop("shrine", sp, 1)
		hud.banner("근처에 행운의 제단이 나타났어요!", Color("b28bff"))
	if time >= next_thief and boss == null:
		next_thief += 100.0
		var th = _spawn_enemy("thief", _spawn_pos())
		th.max_hp *= 0.6
		th.hp = th.max_hp
		hud.banner("보물 다람쥐다! 도망가기 전에 잡아요", Color("e8a25c"))
	if time >= next_elite and boss == null:
		next_elite += 45.0
		var el = _spawn_enemy("elite", _spawn_pos())
		# 두 번째 정예부터는 특성이 붙습니다 (날쌘 / 거대 / 재생)
		if time > 80.0:
			var keys: Array = el.AFFIXES.keys()
			el.apply_affix(keys[randi() % keys.size()])
			hud.banner("%s 왕관 젤리 등장! 보물상자를 노려요" % el.AFFIXES[el.affix]["name"], el.AFFIXES[el.affix]["col"].darkened(0.2))
		else:
			hud.banner("왕관 젤리 등장! 보물상자를 노려요", Color("ffb627"))
	if boss == null and not boss_spawned and time >= next_boss_time:
		_spawn_boss()
	elif boss == null and not boss_spawned and not boss_warned and time >= next_boss_time - 4.0:
		boss_warned = true
		hud.boss_warning()


func _spawn_boss() -> void:
	boss_spawned = true
	var kind: String = boss_order[bosses_killed % boss_order.size()]
	boss = _spawn_enemy(kind, player.position + Vector2(0, -560))
	# 모험 모드: 보스 체력은 시간 배율 대신 고정 배율(1.6) × 스테이지 배율.
	# 자동 플레이 측정에서 시간 배율(3분에 ×2.6)을 그대로 쓰면 보스전이 2분 넘게 늘어져서 바꿨습니다.
	if mode != "endless":
		boss.max_hp = float(Enemy.TYPES[kind]["hp"]) * BOSS_HP_MULT * GameData.stage_hp_scale(stage) * (GameData.HARD_HP if hard else 1.0)
		boss.hp = boss.max_hp
	# 무한 모드: 보스를 잡을수록 더 단단해집니다.
	if mode == "endless":
		boss.max_hp *= 1.0 + 0.35 * bosses_killed
		boss.hp = boss.max_hp
	var title := "" if bosses_killed < boss_order.size() else " (강화 %d단계)" % floori(bosses_killed / float(boss_order.size()))
	boss_warned = false
	hud.boss_cutin(kind, boss.TYPES[kind]["name"] + title, GameData.BOSS_HINTS.get(kind, ""), boss.color)
	hud.flash(Color(0.2, 0.15, 0.3), 0.35)
	Sound.play("boss")
	Sound.music("boss")
	GameData.vibrate(100)
	add_shake(14.0)


func _hp_scale() -> float:
	var s := 1.0 + time / 110.0
	if mode == "endless" and time > 180.0:
		s += pow((time - 180.0) / 200.0, 2.0)
	if mode != "endless":
		s *= GameData.stage_hp_scale(stage) * (GameData.HARD_HP if hard else 1.0)
	return s


func _dmg_scale() -> float:
	var s := 1.0 + maxf(0.0, time - 180.0) / 360.0
	if mode != "endless":
		s *= GameData.stage_dmg_scale(stage) * (GameData.HARD_DMG if hard else 1.0)
	return s


func _pick_kind() -> String:
	var w := {}
	for k in SPAWN_TABLE:
		var row: Array = SPAWN_TABLE[k]
		if time >= row[0]:
			w[k] = float(row[1]) + (time - float(row[0])) * float(row[2])
			if mode != "endless" and BIOME_FAVORS[GameData.biome_for_stage(stage)].has(k):
				w[k] *= BIOME_FAVOR_MULT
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


## 오늘의 도전 규칙 중 플레이어 쪽 효과
func _apply_daily_player() -> void:
	match daily_mod:
		"glass":
			player.damage_mult *= 1.5
			player.max_hp = maxf(30.0, player.max_hp * 0.6)
			player.hp = player.max_hp
		"swarm":
			player.xp_mult += 0.3
		"giant":
			player.coin_mult *= 1.5
		"speedy":
			player.speed *= 1.25
		"lucky":
			player.crit_chance += 0.25
			player.armor -= 0.25


func _spawn_enemy(kind: String, pos: Vector2):
	var e := Enemy.new()
	e.run = self
	e.setup(kind, _hp_scale(), player, _dmg_scale())
	e.position = pos
	if daily_mod == "speedy":
		e.speed *= 1.25
	elif daily_mod == "giant" and not e.is_boss:
		e.max_hp *= 1.3
		e.hp = e.max_hp
		e.size_mult *= 1.3
		e.radius *= 1.3
	if e.is_boss:
		var art := EnemyArt.new()
		art.sync(e)
		enemy_layer.add_child(art)
		e.art_node = art
	elif kind == "elite" or kind == "thief":
		_specials.append(e)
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
	if kind == "slime" and hazards.zones.size() >= 80:
		return
	hazards.zones.append({"pos": pos, "r": r, "t": 0.0, "T": delay, "dmg": dmg, "kind": kind})


func _hazard_explode(pos: Vector2, r: float, dmg: float, col: Color) -> void:
	fx.orb(pos, r, col, 0.35)
	fx.ring(pos, r, col, 0.4, 6.0)
	fx.burst(pos, col.darkened(0.2), 12, 300.0)
	add_shake(6.0)
	if dmg > 0.0 and player.position.distance_to(pos) < r + player.radius * 0.6:
		if player.is_dashing():
			_on_dodge()
		else:
			_hurt_player(dmg)


## 간호 토끼: 반경 안 적의 체력을 최대치의 ratio 만큼 회복
func heal_enemies(src, r: float, ratio: float) -> void:
	fx.ring(src.position, r, Color("8fe388"), 0.5, 4.0)
	fx.flare(src.position, 30.0, Color(0.6, 1.0, 0.6), 0.25)
	for e in enemies_in_radius(src.position, r):
		if e.is_boss or e.hp >= e.max_hp:
			continue
		e.hp = minf(e.max_hp, e.hp + e.max_hp * ratio)
		fx.text(e.position + Vector2(0, -e.radius - 10), "+", Color("5fd35f"), 26, 0.5)


## 자폭처럼 보상 없이 사라질 때 (경험치는 줍니다)
func kill_silent(e) -> void:
	if e.dead:
		return
	e.dead = true
	e.visible = false
	kills += 1
	kills_by_kind[e.kind] = int(kills_by_kind.get(e.kind, 0)) + 1  # 스스로 터진 밤송이도 도감에 기록
	Sound.play("kill", 1.0 if e.radius < 30.0 else 0.7)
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
			if player.is_dashing():
				_on_dodge()
				keep.append(b)  # 대시 중에는 탄이 그대로 통과
				continue
			_hurt_player(b["dmg"])
			fx.burst(b["pos"], b["col"], 5, 160.0)
			continue
		keep.append(b)
	hazards.bullets = keep
	var kz: Array = []
	for z in hazards.zones:
		z["t"] += delta
		if z["kind"] == "slime":
			# 점액: 밟으면 잠시 느려짐 (피해 없음)
			if pp.distance_squared_to(z["pos"]) < float(z["r"]) * float(z["r"]):
				player.slow_t = 0.25
			if z["t"] < z["T"]:
				kz.append(z)
			continue
		if z["t"] < z["T"]:
			kz.append(z)
		elif z["kind"] == "slam":
			_hazard_explode(z["pos"], z["r"], z["dmg"], Color("c9b8a6"))
		elif z["kind"] == "zap":
			fx.bolt(z["pos"], Color("8fb8ff"))
			_hazard_explode(z["pos"], z["r"], z["dmg"], Color("8fb8ff"))
	hazards.zones = kz


# ---------------------------------------------------------------- 공간 분할(충돌 최적화)

## 플레이어 주변 64x64칸(한 칸 64px)만 다루는 평면 격자. 사전(Dictionary)보다 훨씬 빠릅니다.
const GW := 64
var cells: Array = []
var used_cells := PackedInt32Array()
var g_ox := 0
var g_oy := 0
var frame_no := 0


func _cell(p: Vector2) -> Vector2i:
	return Vector2i(floori(p.x / CELL), floori(p.y / CELL))


func _build_grid() -> void:
	if cells.is_empty():
		cells.resize(GW * GW)
		for i in GW * GW:
			cells[i] = []
	for i in used_cells:
		cells[i].clear()
	used_cells.clear()
	g_ox = floori(player.position.x / CELL) - 32  # GW 의 절반
	g_oy = floori(player.position.y / CELL) - 32
	for e in enemies:
		if e.dead or e.is_boss:
			e.cell = -1
			continue
		var cx := floori(e.position.x / CELL) - g_ox
		var cy := floori(e.position.y / CELL) - g_oy
		if cx < 0 or cy < 0 or cx >= GW or cy >= GW:
			e.cell = -1
			continue
		var idx := cx + cy * GW
		var arr: Array = cells[idx]
		if arr.is_empty():
			used_cells.append(idx)
		arr.append(e)
		e.cell = idx


## 반경 안에 닿는 살아있는 적 목록 (적의 반지름 포함)
func enemies_in_radius(pos: Vector2, r: float) -> Array:
	var res: Array = []
	var reach := r + 40.0
	var x0 := maxi(0, floori((pos.x - reach) / CELL) - g_ox)
	var x1 := mini(GW - 1, floori((pos.x + reach) / CELL) - g_ox)
	var y0 := maxi(0, floori((pos.y - reach) / CELL) - g_oy)
	var y1 := mini(GW - 1, floori((pos.y + reach) / CELL) - g_oy)
	for y in range(y0, y1 + 1):
		var row := y * GW
		for x in range(x0, x1 + 1):
			for e in cells[row + x]:
				var rr: float = r + e.radius
				if not e.dead and e.position.distance_squared_to(pos) <= rr * rr:
					res.append(e)
	if boss != null and not boss.dead and boss.position.distance_to(pos) <= r + boss.radius:
		res.append(boss)
	return res


## 가장 가까운 적: 격자를 안쪽부터 한 겹씩 넓혀 가며 찾습니다.
func nearest_enemy(pos: Vector2, max_dist: float):
	var best = null
	var bd := max_dist * max_dist
	if boss != null and not boss.dead:
		var d0: float = boss.position.distance_squared_to(pos)
		if d0 < bd:
			bd = d0
			best = boss
	var cx := floori(pos.x / CELL) - g_ox
	var cy := floori(pos.y / CELL) - g_oy
	var max_ring := int(ceil(max_dist / CELL)) + 1
	for ring in max_ring + 1:
		# 이미 찾은 것보다 먼 고리는 볼 필요가 없습니다.
		if best != null and float(ring - 1) * CELL > sqrt(bd):
			break
		for y in range(cy - ring, cy + ring + 1):
			if y < 0 or y >= GW:
				continue
			var edge := y == cy - ring or y == cy + ring
			var step := 1 if edge else maxi(1, ring * 2)
			var x := cx - ring
			while x <= cx + ring:
				if x >= 0 and x < GW:
					for e in cells[x + y * GW]:
						var d: float = e.position.distance_squared_to(pos)
						if d < bd and not e.dead:
							bd = d
							best = e
				x += step
	return best


# ---------------------------------------------------------------- 적 갱신 / 충돌

const SEP_DX := [0, -1, 1, 0, 0, -1, 1, -1, 1]
const SEP_DY := [0, 0, 0, -1, 1, -1, -1, 1, 1]
const SEP_LOOK := 10


func _update_enemies(delta: float) -> void:
	frame_no += 1
	var n_alive := enemies.size()
	var sep_every := 2 if n_alive < 500 else (3 if n_alive < 1200 else 4)
	var pp: Vector2 = player.position
	var pr: float = player.radius
	var i := 0
	for e in enemies:
		i += 1
		if e.dead:
			continue
		e.update(delta, pp)
		# 적끼리 겹치지 않게 살짝 밀어내기: 화면 근처 적만, 프레임마다 일부만 번갈아 계산.
		# 적이 많을수록 더 드문드문(2~4프레임마다), 이웃도 최대 SEP_LOOK 마리까지만 봅니다.
		if not e.is_boss and e.cell >= 0 and (i + frame_no) % sep_every == 0:
			var dpl: Vector2 = e.position - pp
			if absf(dpl.x) < 700.0 and absf(dpl.y) < 1000.0:
				var push := Vector2.ZERO
				var looked := 0
				var c: int = e.cell
				var cx: int = c & (GW - 1)
				var cy: int = c >> 6  # GW = 64
				var ep: Vector2 = e.position
				var er: float = e.radius
				# 자기 칸부터, 그다음 이웃 8칸
				for n in 9:
					var xx: int = cx + SEP_DX[n]
					var yy: int = cy + SEP_DY[n]
					if xx < 0 or yy < 0 or xx >= GW or yy >= GW:
						continue
					for o in cells[xx + yy * GW]:
						if o == e:
							continue
						looked += 1
						var d: Vector2 = ep - o.position
						var min_d: float = er + o.radius
						var l2 := d.length_squared()
						if l2 < min_d * min_d and l2 > 0.0001:
							var l := sqrt(l2)
							push += d / l * (min_d - l) * 6.0
						if looked >= SEP_LOOK:
							break
					if looked >= SEP_LOOK:
						break
				e.sep = push.limit_length(160.0)
			else:
				e.sep = Vector2.ZERO
		if e.kind == "thief" and e.ai_t2 > THIEF_LIFE:
			_thief_escape(e)
			continue
		# 플레이어와 접촉
		var cr: float = pr + e.radius * 0.8
		if e.dmg > 0.0 and not player.dead and e.position.distance_squared_to(pp) < cr * cr:
			_hurt_player(e.dmg)


## 화면 가장자리에 위치를 표시할 정예·보물 몬스터 (보스 제외). 적 목록을 훑지 않도록 따로 관리합니다.
var _specials: Array = []


func special_enemies() -> Array:
	var out: Array = []
	for e in _specials:
		if not e.dead:
			out.append(e)
	_specials = out
	return out


func _thief_escape(e) -> void:
	e.dead = true
	e.visible = false
	fx.burst(e.position, Color("e8a25c"), fx.q(10), 200.0)
	fx.text(e.position + Vector2(-40, -40), "휘리릭~", Color("e8a25c"), 26)
	hud.banner("보물 다람쥐가 도망쳤어요…", Color("c9a06a"))


func _hurt_player(amount: float) -> void:
	if player.invuln > 0.0 or player.is_dashing() or player.dead or finished:
		return
	amount *= 1.0 - player.armor
	player.hp -= amount
	player.invuln = 0.6
	player.hurt_flash = 0.3
	Sound.play("hurt")
	GameData.vibrate(40)
	add_shake(9.0)
	fx.text(player.position + Vector2(-10, -50), "-%d" % int(amount), Color("ff5d73"), 30)
	if player.hp <= 0.0:
		if revives > 0:
			_revive()
			return
		player.hp = 0.0
		player.dead = true
		hitstop(0.45)  # 쓰러지는 순간 잠깐 멈칫
		add_shake(16.0)
		fx.flare(player.position, 90.0, Color(1.0, 0.6, 0.65), 0.5)
		_finish(false)


## 대시로 탄·폭발을 피하면: "회피!" + 대시 쿨타임 DODGE_REFUND초 돌려받기 (대시 1번에 1회)
const DODGE_REFUND := 0.6
var dodges := 0


func _on_dodge() -> void:
	if player.dodged:
		return
	player.dodged = true
	dodges += 1
	player.dash_cd = maxf(0.0, player.dash_cd - DODGE_REFUND)
	fx.text(player.position + Vector2(-24, -64), "회피!", Color("7ad3ff"), 30, 0.6)
	hud.dash_btn.glow = 1.0
	GameData.vibrate(15)
	fx.ring(player.position, 46.0, Color("bfe9ff"), 0.3, 4.0)
	Sound.play("dash", 1.5)


## 행운의 제단: 20초 동안 무작위 강화 하나
func _start_buff(id: String) -> void:
	if buff_id != "":
		_end_buff()
	buff_id = id
	buff_t = BUFF_TIME
	match id:
		"might":
			player.damage_mult += 0.5
		"swift":
			player.speed *= 1.3
		"magnet":
			player.magnet *= 3.0
		"wisdom":
			player.xp_mult += 1.0
	Sound.play("levelup", 1.2)
	hud.banner(BUFFS[id][0], BUFFS[id][1])
	fx.pillar(player.position, BUFFS[id][1], 700.0, 60.0, 0.8)
	fx.ring(player.position, 220.0, BUFFS[id][1], 0.5, 8.0)


func _end_buff() -> void:
	match buff_id:
		"might":
			player.damage_mult -= 0.5
		"swift":
			player.speed /= 1.3
		"magnet":
			player.magnet /= 3.0
		"wisdom":
			player.xp_mult -= 1.0
	buff_id = ""
	buff_t = 0.0


## 폭탄 사탕: 화면 안의 잡몹에게 큰 피해, 보스에게는 최대 체력 4%
func _screen_bomb() -> void:
	Sound.play("boss_kill", 1.3)
	GameData.vibrate(80)
	add_shake(14.0)
	hud.flash(Color(1.0, 0.85, 0.6), 0.8)
	fx.ring(player.position, 700.0, Color("ffb627"), 0.6, 12.0)
	fx.orb(player.position, 260.0, Color(1.0, 0.8, 0.5), 0.4)
	dmg_src = ""
	var half := get_viewport().get_visible_rect().size / 2.0
	for e in enemies:
		if e.dead:
			continue
		var d: Vector2 = e.position - camera.position
		if absf(d.x) > half.x + 40.0 or absf(d.y) > half.y + 40.0:
			continue
		if e.is_boss:
			e.hp -= e.max_hp * 0.04
			e.flash = 0.15
			if e.hp <= 0.0:
				e.hp = 1.0
		else:
			deal_damage(e, 150.0 * _hp_scale(), d.normalized(), 500.0, true)


func on_boss_enraged(e) -> void:
	hud.banner("%s 화났다! 더 빨라져요" % e.TYPES[e.kind]["name"], Color("ff5d73"))
	Sound.play("boss", 1.15)
	add_shake(10.0)
	fx.ring(e.position, e.radius * 3.0, Color(1.0, 0.35, 0.35), 0.5, 8.0)
	GameData.vibrate(60)


## 부활 깃털: 체력 40%로 일어나며 주변 적과 탄을 날려 버립니다.
func _revive() -> void:
	revives -= 1
	player.hp = player.max_hp * 0.4
	player.invuln = 2.5
	Sound.play("evolve")
	GameData.vibrate(120)
	hud.flash(Color(1.0, 0.95, 0.8), 0.9)
	hud.banner("부활 깃털! 다시 일어났어요", Color("ffb627"))
	fx.pillar(player.position, Color("ffe08a"), 900.0, 80.0, 1.0)
	fx.ring(player.position, 380.0, Color("ffe08a"), 0.7, 10.0)
	fx.confetti_burst(player.position, fx.q(40), 520.0)
	hazards.bullets.clear()
	dmg_src = ""
	for e in enemies_in_radius(player.position, 380.0):
		if not e.is_boss:
			deal_damage(e, 60.0, (e.position - player.position).normalized(), 900.0, true)
		else:
			e.knock += (e.position - player.position).normalized() * 600.0


## 스킬별 누적 피해 (결과 화면 "활약한 스킬"). 무기 코드가 피해를 주기 전에 dmg_src 를 정합니다.
var dmg_src := ""
var dmg_by_src := {}


func deal_damage(e, base: float, kb_dir: Vector2, kb: float, quiet: bool = false) -> void:
	if e.dead or finished:
		return
	var dmg: float = base * player.damage_mult
	var crit: bool = randf() < player.crit_chance
	if crit:
		dmg *= player.crit_mult
	# 방패 도토리: 정면(플레이어 쪽)에서 밀려오는 공격은 70% 막음. 번개·얼음처럼 밀어내지 않는 공격은 못 막음
	if e.kind == "knight" and kb_dir != Vector2.ZERO:
		if kb_dir.dot((e.position - player.position).normalized()) > 0.3:
			dmg *= 0.3
			if not quiet:
				fx.ring(e.position + (player.position - e.position).normalized() * e.radius, 16.0, Color("dfe8ff"), 0.15, 3.0)
	dmg = max(1.0, round(dmg))
	if dmg_src != "":
		dmg_by_src[dmg_src] = float(dmg_by_src.get(dmg_src, 0.0)) + minf(dmg, maxf(e.hp, 0.0))
	e.hp -= dmg
	e.flash = 0.1
	e.squash = 1.0
	e.knock += kb_dir * kb * (0.05 if e.is_boss else 1.0)
	if not quiet:
		Sound.play("crit" if crit else "hit")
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
	streak += 1
	streak_t = 2.0
	best_streak = maxi(best_streak, streak)
	if streak > 0 and streak % 50 == 0:
		hud.banner("%d 콤보!" % streak, Color("ff6fd8"))
		Sound.play("reward", 1.0 + minf(0.5, streak / 400.0))
	# 퐁! 하고 터지는 처치 연출 (화면 밖이면 생략)
	var big: bool = e.radius > 30.0
	var dc: Vector2 = e.position - camera.position
	if absf(dc.x) < 460.0 and absf(dc.y) < 760.0:
		fx.burst(e.position, e.color, 14 if big else 8, 260.0)
		fx.orb(e.position, e.radius * 1.6, e.color.lightened(0.3), 0.25)
		fx.ring(e.position, e.radius * 2.2, e.color.lightened(0.4), 0.3, 3.0)
		fx.streak_burst(e.position, e.color.lightened(0.5), 6 if big else 3, 380.0)
		fx.flare(e.position, e.radius * 1.2, e.color.lightened(0.6), 0.16, big)
		if big:
			fx.spark(e.position, Color.WHITE, 5, 22.0, 260.0)
	if e.kind == "elite":
		hitstop(0.06)
	kills_by_kind[e.kind] = int(kills_by_kind.get(e.kind, 0)) + 1
	if e.xp > 0:
		_drop_xp(e.position, _xp_value(e.xp))
	if randf() < e.coin_chance:
		_drop("coin", e.position + Vector2(randf_range(-14, 14), randf_range(-14, 14)), 1)
	var r := randf()
	if r < 0.012:
		_drop("heart", e.position, 1)
	elif r < 0.018:
		_drop("magnet", e.position, 1)
	elif r < 0.0215:
		_drop("bomb", e.position, 1)
	elif r < 0.025:
		_drop("clock", e.position, 1)
	if e.kind == "thief":
		for i in 10:
			_drop("coin", e.position + Vector2.from_angle(TAU * i / 10.0) * randf_range(20, 60), 1)
		fx.confetti_burst(e.position, fx.q(18))
		Sound.play("reward")
		hud.banner("보물 획득! 코인 +10", Color("ffb627"))
	if e.kind == "elite":
		_drop("chest", e.position, 1)
		add_shake(8.0)
	if e.kind == "splitter":
		for i in 2:
			var m = _spawn_enemy("minijelly", e.position + Vector2(-14 + 28 * i, 0))
			m.knock = Vector2(-1 + 2 * i, -0.4) * 260.0
	if e.is_boss:
		_on_boss_killed(e.position)


var xp_on_ground := 0


func _drop_xp(pos: Vector2, value: int) -> void:
	if xp_on_ground >= MAX_XP_PICKUPS:
		# 바닥 사탕이 너무 많으면 가장 가까운 사탕에 경험치를 합칩니다 (경험치 손실 없음).
		var best = null
		var bd := INF
		for k in pickups:
			if k.kind == "xp" and not k.dead and not k.attracted:
				var d: float = k.position.distance_squared_to(pos)
				if d < bd:
					bd = d
					best = k
		if best != null:
			best.value += value
			best.queue_redraw()
			return
	xp_on_ground += 1
	_drop("xp", pos, value)


func _count_pickups(kind: String) -> int:
	var n := 0
	for k in pickups:
		if k.kind == kind and not k.dead:
			n += 1
	return n


func _drop(kind: String, pos: Vector2, value: int):
	# 줍지 않은 코인이 너무 많으면 가장 가까운 코인에 합칩니다 (코인 손실 없음).
	if kind == "coin" and _count_pickups("coin") >= 60:
		var best = null
		var bd := INF
		for k in pickups:
			if k.kind == "coin" and not k.dead:
				var d: float = k.position.distance_squared_to(pos)
				if d < bd:
					bd = d
					best = k
		if best != null:
			best.value += value
			return
	if (kind == "heart" or kind == "magnet") and _count_pickups(kind) >= 4:
		return
	if (kind == "bomb" or kind == "clock") and _count_pickups(kind) >= 2:
		return
	var p := Pickup.new()
	p.kind = kind
	p.value = value
	p.position = pos
	pickups.append(p)
	return p


func _on_boss_killed(pos: Vector2) -> void:
	var boss_name: String = boss.TYPES[boss.kind]["name"]
	Sound.music("battle")
	bosses_killed += 1
	if mode != "endless":
		boss_dead = true
	hud.banner("%s 물리쳤다!" % GameData.josa(boss_name, "을", "를"), Color("ffb627"))
	Sound.play("boss_kill")
	GameData.vibrate(150)
	add_shake(18.0)
	hitstop(0.2)
	fx.pillar(pos, Color("ffd36e"), 1100.0, 110.0, 1.3)
	fx.streak_burst(pos, Color("fff3c4"), 40, 1100.0)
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
		# 무한 모드: 보물상자 보상 후 다음 보스 예약, 지형 테마가 바뀝니다.
		_drop("chest", pos, 1)
		var nb := bosses_killed % Ground.BIOMES.size()
		ground.set_biome(nb)
		atmosphere.set_biome(nb)
		hud.flash(Ground.BIOMES[nb]["ambient_col"], 0.6)
		boss_spawned = false
		next_boss_time = time + ENDLESS_BOSS_INTERVAL
		return
	# 남은 적들도 모두 퐁!
	for e in enemies:
		if not e.dead and not e.is_boss:
			e.dead = true
			e.visible = false
			fx.burst(e.position, e.color, 6)
	# 바닥에 남은 코인은 자동으로 회수 (이겼는데 코인을 못 줍는 아쉬움 방지)
	var swept := 0
	for k in pickups:
		if not k.dead and k.kind == "coin":
			swept += int(k.value)
			k.dead = true
			k.visible = false
			hud.fly_coin(k.position)
	if swept > 0:
		coins += swept
		fx.text(player.position + Vector2(-70, -90), "남은 코인 +%d" % swept, Color("ffd34d"), 32, 1.4)
	_finish(true)


# ---------------------------------------------------------------- 탄환 / 아이템

func spawn_projectile(pos: Vector2, vel: Vector2, dmg: float, pierce: int):
	var p := Projectile.new()
	p.position = pos
	p.vel = vel
	p.dmg = dmg
	p.pierce = pierce
	p.src = dmg_src
	projectiles.append(p)
	return p


func spawn_boomerang(dir: Vector2, st: Dictionary, ev: bool) -> void:
	var p := Projectile.new()
	p.kind = "boomerang"
	p.src = "boomerang"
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
	projectiles.append(p)


func _update_projectiles(delta: float) -> void:
	var spawn_minis: Array = []
	for p in projectiles:
		if p.dead:
			continue
		p.update(delta)
		if p.dead:
			continue
		for e in enemies_in_radius(p.position, p.radius):
			var id: int = e.get_instance_id()
			if not p.can_hit(id, time):
				continue
			p.mark_hit(id, time)
			var dir: Vector2 = p.vel.normalized() if p.kind != "boomerang" else (e.position - p.position).normalized()
			dmg_src = p.src
			deal_damage(e, p.dmg, dir, 150.0)
			fx.hit(p.position, p.col)
			if p.split:
				spawn_minis.append([p.position, p.dmg * 0.4, id, p.src])
			if p.pierce <= 0:
				p.dead = true
				p.visible = false
				break
			p.pierce -= 1
	# 은하수 별사탕: 맞은 자리에서 작은 별 3개로 분열
	for m in spawn_minis:
		dmg_src = m[3]
		var base := randf() * TAU
		for i in 3:
			var mp = spawn_projectile(m[0], Vector2.from_angle(base + TAU * i / 3.0) * 520.0, m[1], 0)
			mp.kind = "mini"
			mp.radius = 7.0
			mp.life = 0.45
			mp.col = Color("fff6c8")
			mp.hit_ids[m[2]] = INF


func _update_pickups(delta: float) -> void:
	var low_hp: bool = player.hp < player.max_hp * 0.3
	for k in pickups:
		if k.dead:
			continue
		var d: float = k.position.distance_to(player.position)
		# 체력 30% 미만이면 하트는 2.5배 먼 곳에서도 끌려옴 (위기 때 회복 기회)
		var reach: float = player.magnet * (2.5 if k.kind == "heart" and low_hp else 1.0)
		if not k.attracted and d < reach and k.kind != "shrine":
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
			xp_on_ground -= 1
			Sound.play("xp", 1.0 + minf(0.5, combo_pitch))
			combo_pitch += 0.02
			_gain_xp(k.value)
		"coin":
			# 복주머니: 소수점 부분은 확률로 1개 더
			var v: float = k.value * player.coin_mult
			coins += floori(v) + (1 if randf() < v - floorf(v) else 0)
			Sound.play("coin")
			hud.pulse_coins()
			hud.fly_coin(k.position)
		"heart":
			var hv: float = 30.0 * player.heal_mult
			player.heal(hv)
			Sound.play("heal")
			fx.text(player.position + Vector2(-20, -50), "+%d" % int(hv), Color("7ee081"), 30)
		"magnet":
			fx.ring(player.position, 500.0, Color("ff5d73"), 0.5)
			for o in pickups:
				if o.kind == "xp" or o.kind == "coin":
					o.attracted = true
		"bomb":
			_screen_bomb()
		"shrine":
			_start_buff(BUFFS.keys()[randi() % BUFFS.size()])
		"clock":
			Sound.play("evolve", 0.7)
			hud.flash(Color(0.75, 0.92, 1.0), 0.5)
			hud.banner("얼음 시계! 3초 동안 꽁꽁", Color("6ec6ff"))
			fx.ring(player.position, 600.0, Color("bfe8ff"), 0.6, 8.0)
			for e in enemies:
				if not e.dead:
					e.freeze_t = maxf(e.freeze_t, 3.0)
		"chest":
			Sound.play("chest")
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
		Sound.play("levelup")
		fx.ring(player.position, 160.0, Color("fff07a"), 0.5, 7.0)
		fx.orb(player.position, 90.0, Color("fff07a"), 0.4)
		fx.spark(player.position, Color("fff7b0"), 10, 22.0, 340.0)
		fx.pillar(player.position, Color("fff07a"))
		fx.flare(player.position, 60.0, Color(1.0, 0.95, 0.6), 0.3)
	_try_open_levelup()


# ---------------------------------------------------------------- 레벨업

func _try_open_levelup() -> void:
	if finished or levelup.visible or levelup_queue.is_empty():
		return
	var title: String = levelup_queue.pop_front()
	get_tree().paused = true
	levelup.open(title, U.roll_choices(player, 3, title == "보물상자!"), rerolls, banishes)


func _on_reroll() -> void:
	if rerolls <= 0:
		return
	rerolls -= 1
	var t: String = levelup.current_title
	levelup.open(t, U.roll_choices(player, 3, t == "보물상자!"), rerolls, banishes)


## 카드 한 장을 이번 판에서 빼고, 그 자리에 다른 카드를 채웁니다.
func _on_banish(i: int) -> void:
	if banishes <= 0 or i < 0 or i >= levelup.choices.size():
		return
	var ch: Dictionary = levelup.choices[i]
	if ch["type"] != "weapon" and ch["type"] != "passive":
		return
	banishes -= 1
	player.banned[ch["id"]] = true
	var chs: Array = levelup.choices.duplicate()
	chs.remove_at(i)
	var have := {}
	for c in chs:
		have[c["id"]] = true
	for c in U.roll_choices(player, 6):
		if not have.has(c["id"]) and c["type"] != "evolve":
			chs.insert(i, c)
			break
	if chs.is_empty():
		chs = U.roll_choices(player)
	Sound.play("click")
	levelup.open(levelup.current_title, chs, rerolls, banishes)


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
	evolutions += 1
	Sound.play("evolve")
	GameData.vibrate(80)
	hud.flash(Color.WHITE, 0.8)
	hud.banner("조합 성공! %s" % ch["name"], Color("ff6fd8"))
	add_shake(12.0)
	fx.ring(player.position, 420.0, col, 0.8, 10.0)
	fx.ring(player.position, 260.0, Color.WHITE, 0.6, 6.0)
	fx.orb(player.position, 200.0, col, 0.6)
	fx.spark(player.position, col.lightened(0.4), 24, 30.0, 520.0)
	fx.confetti_burst(player.position, 50, 560.0)
	fx.pillar(player.position, col, 900.0, 70.0, 1.1)
	fx.streak_burst(player.position, col.lightened(0.5), 24, 900.0)
	fx.flare(player.position, 110.0, Color(1, 1, 1, 0.9), 0.4)
	hitstop(0.12)
	# 주변 적을 한 번 밀어내 숨 돌릴 틈을 줍니다.
	dmg_src = ""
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
		Sound.play("lose")
	await get_tree().create_timer(2.0).timeout
	var greed := 1.0 + 0.15 * GameData.get_level("greed")
	var bonus := GameData.stage_clear_bonus(stage) if victory else 0
	var hard_first := false
	if hard and victory:
		bonus = int(bonus * GameData.HARD_BONUS)
		hard_first = GameData.record_hard(stage)
	if mode == "endless":
		bonus = 30 * bosses_killed
	var daily_reward := 0
	if mode == "daily" and victory and GameData.take_daily_clear():
		daily_reward = GameData.DAILY_REWARD
		bonus += daily_reward
	var first_win := 0
	if victory and mode == "normal" and GameData.take_first_win():
		first_win = bonus
		bonus += first_win
	var earned := int(round(coins * greed)) + bonus
	var rec := GameData.record_run(earned, time, level, kills, victory, mode, bosses_killed, stage)
	# 별 3개: 보스 처치 / 남은 체력 50% 이상 / 조합 진화 1회 이상
	var stars: Array[bool] = [victory, victory and player.hp >= player.max_hp * 0.5, victory and evolutions >= 1]
	var star_n := 0
	for st in stars:
		if st:
			star_n += 1
	var new_stars := 0
	var prev_max := GameData.max_stage
	if mode == "normal":
		new_stars = GameData.record_stage(stage, star_n)
	var stats := {
		"victory": victory, "time": time, "level": level, "kills": kills,
		"coins_raw": coins, "coins": earned, "records": rec, "mode": mode,
		"bosses": bosses_killed, "bonus": bonus, "stage": stage, "stars": stars,
		"new_stars": new_stars, "evolutions": evolutions, "dmg_by_src": dmg_by_src.duplicate(), "best_streak": best_streak, "hard": hard, "hard_first": hard_first, "first_win": first_win,
		"daily_reward": daily_reward, "daily_mod": daily_mod, "dodges": dodges,
		"boss_left": (boss.hp / boss.max_hp) if (not victory and boss != null and not boss.dead) else -1.0,
		"unlocked": GameData.max_stage > prev_max,
	}
	stats["account"] = GameData.add_account_xp(GameData.run_account_xp(kills, time, victory, bosses_killed if mode == "endless" else 0))
	GameData.add_mission_progress(stats)
	GameData.best_combo = maxi(GameData.best_combo, best_streak)
	GameData.record_collection(kills_by_kind, player.evolved, bosses_killed)
	run_finished.emit(stats)
