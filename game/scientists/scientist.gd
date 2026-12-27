## 무장 과학자: 총을 쏘는 적 NPC. 규칙 기반 AI(생각은 간격을 두고, 움직임은 매 물리 프레임).
## 평소(POST) 자리를 지키거나 순찰 → 소리·그림자(SUSPECT) 살피기 → 교전(COMBAT) 엄폐해서 끊어 쏘기 → 놓치면 수색(SEARCH) → 복귀(RETURN).
## 동료와 아는 것을 나누고 쏘는 차례를 지키는 일은 ScientistSquad, 엄폐 자리는 CoverMap, 세우고 저장하는 일은 ScientistSystem이 한다.
class_name Scientist
extends Creature

enum State { POST, SUSPECT, COMBAT, SEARCH, RETURN, DEAD, INACTIVE }
## 교전 중 하는 일: 자리 고르기, 자리로 뛰기, 숨기, 내다보며 겨누기, 쏘기, 트인 곳에서 버티기, 밀고 들어가기
enum Act { NONE, MOVE, HIDE, PEEK, FIRE, HOLD, ADVANCE }

const EYE_STAND := 1.5
const EYE_CROUCH := 0.95
const CHEST := 1.05
const LAYER_PLAYER := 4
const TURN_SPEED := 7.0
const CORPSE_SEC := 14.0
const WATCHED := 45.0
const CLASH := 7.0  # 플레이어가 멀 때 좀비가 과학자에게 덤비는 거리
const ARRIVE := 0.6

var rifle := ScientistRifle.new(self)  ## 총 쏘기
var tactics := ScientistTactics.new(self)  ## 싸우는 법
var figure := ScientistFigure.new(self)  ## 모델과 동작
var state := State.INACTIVE
var act := Act.NONE
var act_time := 0.0
var squad: ScientistSquad
## 맡은 자리 {key, pos, yaw, patrol: [월드 좌표], fixed}
var post: Dictionary = {}
var gun: Dictionary = {}
var mag := 0
var reload_left := 0.0
var crouched := false
## 엄폐 자리 {pos, peek, low}. 없으면 {}
var spot: Dictionary = {}
## 플레이어를 알아챈 정도 0~1(1이면 교전)
var awareness := 0.0
var sees_player := false
## 이어서 보고 있는 시간(조준이 안정될수록 정확하다)
var tracked_for := 0.0
var foe: Creature = null  ## 플레이어 말고 지금 상대하는 것(좀비, 플레이어의 동료)
var walks_to_noise := false
## 시험·점검용
var shots := 0
var hits_on_player := 0

var _think_left := 0.0
var _speed := 0.0
var _goal := Vector3.ZERO
var _direct := false  # 길찾기 없이 곧장(엄폐물 옆으로 한 걸음)
var _face := Vector3.INF
var _wait := 0.0
var _call_left := -1.0
var _aim_time := 0.0
var _cool := 0.0
var _bursts := 0
var _misses := 0
var _exposed_for := 0.0
var _side_to := Vector3.INF  # 숨을 곳이 없을 때 옆으로 디딜 자리
var _path_checked := false
var _avoid: Array = []  # 길이 너무 멀어 버린 자리
var _suspect_pos := Vector3.ZERO
var _look_left := 0.0
var _look_yaw := 0.0
var _patrol_i := 0
var _search_point: Variant = null
var _aim_at := Vector3.ZERO  # 마지막으로 보인 부위(눈 또는 가슴)
var _oneshot := ""
var _flash: OmniLight3D = null
var _shape: CollisionShape3D

## 지금 서 있는 과학자들(좀비가 먹잇감을 고를 때 훑는다)
static var everyone: Array[Scientist] = []


func _init() -> void:
	var v := Node3D.new()
	v.name = "Visual"
	add_child(v)
	_shape = CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.35
	cap.height = 1.8
	_shape.shape = cap
	_shape.position.y = 0.9
	add_child(_shape)


func _ready() -> void:
	super()
	add_to_group("scientists")
	if state == State.INACTIVE:
		_set_enabled(false)


# ---------------------------------------------------------------- 세우기·내리기

func activate(p_type: String, p_post: Dictionary, p_squad: ScientistSquad, seed_value := 0) -> void:
	net_id = 0
	puppet = null
	type_id = p_type
	cfg = ScientistDB.get_type(p_type)
	gun = cfg["gun"]
	post = p_post
	squad = p_squad
	if not squad.members.has(self):
		squad.members.append(self)
	_rng.seed = seed_value if seed_value != 0 else randi()
	max_health = float(cfg["health"])
	health = max_health
	mag = int(gun["magazine"])
	global_position = post.get("spawn", post["pos"])
	rotation.y = float(post.get("yaw", 0.0))
	velocity = Vector3.ZERO
	awareness = 0.0
	sees_player = false
	tracked_for = 0.0
	foe = null
	stun_left = 0.0
	reload_left = 0.0
	crouched = false
	spot = {}
	_call_left = -1.0
	_patrol_i = 0
	_search_point = null
	_avoid.clear()
	_oneshot = ""
	_hit_impulse = Vector3.ZERO
	_think_left = _rng.randf() * 0.3
	_look_yaw = rotation.y
	_look_left = _rng.randf_range(1.0, 4.0)
	_drop_ragdoll()
	_clear_arrows()
	nav.reset()
	nav.deck = p_squad.cover.deck
	figure.ensure_model()
	_set_enabled(true)
	_set_state(State.POST)


func deactivate() -> void:
	if squad != null:
		squad.give_turn(self)
		squad.members.erase(self)
	net_id = 0
	puppet = null
	_drop_ragdoll()
	_clear_arrows()
	nav.reset()
	state = State.INACTIVE
	_set_enabled(false)


## 배와 함께: 외워 둔 자리들도 배를 따라간다.
func carry(d: Transform3D) -> void:
	super(d)
	var turn := d.basis.get_euler().y
	_goal = d * _goal
	_suspect_pos = d * _suspect_pos
	_aim_at = d * _aim_at
	_look_yaw += turn
	if _side_to != Vector3.INF:
		_side_to = d * _side_to
	if _search_point != null:
		_search_point = d * (_search_point as Vector3)
	_avoid = _avoid.map(func(p: Vector3) -> Vector3: return d * p)
	if not spot.is_empty():
		spot["pos"] = d * (spot["pos"] as Vector3)
		if spot.has("peek"):
			spot["peek"] = d * (spot["peek"] as Vector3)
	post["pos"] = d * (post["pos"] as Vector3)
	post["yaw"] = float(post["yaw"]) + turn
	post["patrol"] = (post["patrol"] as Array).map(func(p: Vector3) -> Vector3: return d * p)


## 배 위에서는 물리 몸이 갑판에서 미끄러지므로 쓰러지는 동작으로 대신한다.
func _start_ragdoll() -> bool:
	return false if nav.deck != null else super()


func is_active() -> bool:
	return state != State.INACTIVE


func is_dead() -> bool:
	return state == State.DEAD


## 좀비가 노릴 수 있는가(망루 위는 닿지 않는다).
func is_target() -> bool:
	return is_inside_tree() and is_active() and not is_dead() and not is_fixed()


## 안전 거점 경비인가
func is_ally() -> bool:
	return bool(cfg.get("ally", false))


## 이 사람을 건드리지 않는 경비(적대 상태가 아닐 때)
func is_peaceful(p := _get_player()) -> bool:
	return is_ally() and not SafeZone.is_hostile(p)


func _notices_person(p: Player) -> bool:
	return not is_peaceful(p) and can_see(p)


func is_fixed() -> bool:
	return bool(post.get("fixed", false))


func _set_enabled(on: bool) -> void:
	visible = on
	collision_layer = LAYER_BODY if on else 0
	collision_mask = (LAYER_WORLD | LAYER_PLAYER | LAYER_BODY | LAYER_STRUCTURE) if on else 0
	set_physics_process(on)
	everyone.erase(self)
	if on:
		everyone.append(self)


func _exit_tree() -> void:
	everyone.erase(self)


func _model_height() -> float:
	return float(ScientistDB.cfg()["model"]["height"])


# ---------------------------------------------------------------- 상태 바꾸기

func _set_state(s: State) -> void:
	state = s
	act_time = 0.0
	if s != State.COMBAT:
		act = Act.NONE
		spot = {}
		crouched = false
		if squad != null:
			squad.give_turn(self)
	figure.show_glint(false)


func _set_act(a: Act, wait := 0.0) -> void:
	act = a
	act_time = 0.0
	_wait = wait
	_aim_time = 0.0
	_exposed_for = 0.0
	if a != Act.PEEK:
		figure.show_glint(false)


## 교전에 들어간다.
func engage() -> void:
	if state in [State.COMBAT, State.DEAD, State.INACTIVE]:
		return
	awareness = 1.0
	_call_left = -1.0
	_set_state(State.COMBAT)
	_bursts = 0
	_misses = 0
	_avoid.clear()
	_set_act(Act.NONE, _rng.randf_range(0.15, 0.5))
	squad.cover.request(global_position, 15.0)


## 지원 병력: 나온 방에 숨지 않고 먼저 맡은 자리까지 달려 나간다.
func rush_out() -> void:
	engage()
	spot = {"pos": post["pos"], "open": true}
	_path_checked = true
	_set_act(Act.MOVE)


## 동료의 무전: sec 뒤에 알아듣고 함께 싸운다.
func hear_call(sec: float) -> void:
	if state != State.COMBAT and _call_left < 0.0:
		_call_left = sec


## 무언가 수상하다: 두 명까지는 가 보고 나머지는 그쪽을 본다.
func suspect(pos: Vector3) -> void:
	if state in [State.COMBAT, State.DEAD, State.INACTIVE] or is_peaceful():
		return
	# 지하를 지키는 사람은 지상의 소리에 올라오지 않는다(역 경비가 시설 정문 싸움에 끼어들지 않게)
	var upstairs := bool(post.get("below", false)) and pos.y > float(post["pos"].y) + 4.5
	var go := not is_fixed() and not upstairs and squad.investigators() < 2 and global_position.distance_to(pos) < 45.0
	if state == State.SUSPECT and walks_to_noise:
		go = not upstairs
	_set_state(State.SUSPECT)
	walks_to_noise = go
	_suspect_pos = pos
	_look_left = 3.0 if go else 5.0


func start_search() -> void:
	_set_state(State.SEARCH)
	_search_point = null
	_look_left = 0.0


func go_back() -> void:
	awareness = 0.0
	_set_state(State.RETURN)


## 지금 자리를 버리고 다른 자리를 찾는다.
func leave_spot() -> void:
	if state != State.COMBAT or is_fixed():
		return
	spot = {}
	_bursts = 0
	_misses = 0
	squad.give_turn(self)
	_set_act(Act.NONE, 0.1)


# ---------------------------------------------------------------- 매 프레임

func _physics_process(delta: float) -> void:
	if state == State.DEAD:
		corpse_left -= delta
		if ragdoll == null and _anim != null and _anim.is_playing():
			_anim.advance(delta)
		if not is_on_floor():
			velocity.y -= _gravity * delta
			move_and_slide()
		return
	rifle.tick_gun(delta)
	if puppet != null:
		puppet.follow(delta)
		return
	_speed = 0.0
	_direct = false
	_face = Vector3.INF
	if stun_left > 0.0:
		stun_left -= delta
		_move(delta)
		return
	if _call_left >= 0.0:
		_call_left -= delta
		if _call_left < 0.0 and squad.contact:
			engage()
	var p := _get_player()
	_think_left -= delta
	if _think_left <= 0.0:
		var dt := _think_every(p)
		_think_left += dt
		mind_people()
		p = _get_player()
		_sense(p, dt)
	act_time += delta
	if not tactics.fight_zombie(delta):
		match state:
			State.POST:
				_stand_post(delta)
			State.SUSPECT:
				_check_noise(delta)
			State.COMBAT:
				tactics.fight(p, delta)
			State.SEARCH:
				_search(delta)
			State.RETURN:
				_go(post["pos"], float(cfg["walk_speed"]) * 1.25)
				if _arrived(post["pos"]) or act_time > 60.0:
					_look_yaw = float(post.get("yaw", 0.0))
					_look_left = 2.0
					_set_state(State.POST)
	_move(delta)


func _think_every(p: Player) -> float:
	if state == State.COMBAT:
		return 0.12
	return 0.2 if p != null and p.global_position.distance_to(global_position) < 55.0 else 0.5


## 정한 속도로 정한 곳을 향해 움직이고, 볼 곳으로 몸을 돌린다.
func _move(delta: float) -> void:
	var dir := Vector3.ZERO
	if _speed > 0.0:
		dir = (_goal if _direct else nav.next_position(global_position, delta)) - global_position
		dir.y = 0.0
		if dir.length() < 0.05 and not nav.finished:
			dir = _goal - global_position
			dir.y = 0.0
		dir = dir.normalized() if dir.length() > 0.05 else Vector3.ZERO
	velocity.x = dir.x * _speed
	velocity.z = dir.z * _speed
	var look := _face - global_position if _face != Vector3.INF else dir
	look.y = 0.0
	if look.length() > 0.05:
		rotation.y = rotate_toward(rotation.y, atan2(-look.x, -look.z), TURN_SPEED * delta)
	var moving := _speed if dir != Vector3.ZERO else 0.0
	figure.animate(delta, moving)
	figure.footsteps(delta, moving)
	if not is_on_floor():
		velocity.y -= _gravity * delta
	elif moving == 0.0 and velocity.y <= 0.0:
		return  # 서 있으면 물리 이동 계산을 생략한다
	step_and_slide(moving, delta)


func _touching_step() -> bool:
	return _hit_static_wall() or super()


func _go(to: Vector3, speed: float) -> void:
	_goal = to
	_speed = speed
	nav.set_target(to)


func _arrived(to: Vector3) -> bool:
	var d := to - global_position
	return Vector2(d.x, d.z).length() < ARRIVE and absf(d.y) < 1.6


# ---------------------------------------------------------------- 알아채기

func get_eye_position() -> Vector3:
	return global_position + Vector3.UP * (EYE_CROUCH if crouched else EYE_STAND)


## 서 있는 곳이 어두우면 덜 보이고, 어두운 데서 손전등을 켜면 오히려 눈에 띈다.
static func light_on(p: Player) -> float:
	var now := Engine.get_physics_frames()
	var s := p.senses
	if absi(now - s.lit_at) < 15:
		return s.lit
	s.lit_at = now
	s.lit = 1.0
	if WorldTime.is_night() or p.senses.is_underground():
		if p.flashlight.on:
			s.lit = float(ScientistDB.senses("torch_sight"))
		elif not LightMap.is_lit(p.get_tree(), p.global_position):
			s.lit = float(ScientistDB.senses("dark_sight"))
	return s.lit


func sight_range(p: Player) -> float:
	return float(cfg["sight_range"]) * WorldTime.zombie_sight_multiplier() * light_on(p)


## 플레이어의 눈이나 가슴이 보이는가(거리·시야각·가림).
func can_see(p: Player) -> bool:
	var eye := get_eye_position()
	var head := p.get_eye_position()
	var to := head - eye
	var dist := to.length()
	if dist > sight_range(p) * (1.2 if state == State.COMBAT else 1.0):
		return false
	if dist > float(ScientistDB.senses("close_m")) and _off_axis(p.global_position) > float(200.0 if state in [State.COMBAT, State.SEARCH] else cfg["fov_deg"]) * 0.5:
		return false
	var space := get_world_3d().direct_space_state
	var chest := p.get_chest_position()
	for at: Vector3 in [chest, head + Vector3.DOWN * 0.1]:
		if not AreaHit.is_covered(space, eye, at):
			_aim_at = at
			return true
	return false


## 몸 앞에서 벗어난 각도(도).
func _off_axis(pos: Vector3) -> float:
	var to := pos - global_position
	return absf(rad_to_deg(angle_difference(rotation.y, atan2(-to.x, -to.z))))


func _sense(p: Player, dt: float) -> void:
	tactics.find_zombie()
	if is_peaceful():
		_ignore_player()
		return
	sees_player = p != null and not p.stats.dead and can_see(p)
	if not sees_player:
		tracked_for = maxf(0.0, tracked_for - dt * 2.0)
		if awareness >= 0.45 and state in [State.POST, State.RETURN]:
			suspect(_suspect_pos)
		awareness = maxf(0.0, awareness - dt / float(ScientistDB.senses("forget_sec")))
		return
	tracked_for += dt
	if state == State.COMBAT or (squad.contact and state != State.COMBAT):
		squad.report(self, p.global_position, p.velocity)
		engage()
		return
	_suspect_pos = p.global_position
	var far := clampf(global_position.distance_to(p.global_position) / maxf(sight_range(p), 1.0), 0.0, 1.0)
	var see: Array = ScientistDB.senses("see_sec")
	var rate := 1.0 / lerpf(float(see[0]), float(see[1]), far)
	if _off_axis(p.global_position) > float(cfg["fov_deg"]) * 0.3:
		rate *= 0.6
	if state in [State.SEARCH, State.SUSPECT] or squad.wary_left > 0.0:
		rate *= float(ScientistDB.senses("wary"))
	awareness += dt * rate
	if awareness >= 1.0:
		squad.report(self, p.global_position, p.velocity)
		engage()


## 적대 상태가 풀렸거나 처음부터 아닌 플레이어: 싸우던 중이면 그만두고 돌아간다.
func _ignore_player() -> void:
	sees_player = false
	awareness = 0.0
	tracked_for = 0.0
	if squad.contact or squad.search_left > 0.0:
		squad.stand_down()
	if state in [State.COMBAT, State.SEARCH, State.SUSPECT]:
		go_back()


## 소리: 총소리처럼 크면 싸우는 중에도 위치를 다시 안다.
func hear(pos: Vector3, radius: float) -> void:
	if state in [State.DEAD, State.INACTIVE] or is_peaceful():
		return
	var reach := radius * float(cfg["hearing"]) * WorldTime.zombie_hearing_multiplier()
	if absf(pos.y - global_position.y) > 4.5:
		reach *= 0.5  # 다른 층의 소리는 덜 들린다
	if global_position.distance_to(pos) > reach:
		return
	if state == State.COMBAT:
		if radius >= 20.0:
			squad.hear_shot(pos)
		return
	suspect(pos)


## 플레이어가 볼 만한 거리인가. 멀면 좀비와 과학자가 서로 바로 곁에 올 때만 싸운다
## (플레이어가 오기도 전에 시설이 비어 버리지 않게).
static func is_watched(at: Vector3) -> bool:
	return Players.distance(at) < WATCHED


# ---------------------------------------------------------------- 평소·살피기·수색

func _stand_post(delta: float) -> void:
	_look_left -= delta
	var patrol: Array = post.get("patrol", [])
	if awareness > 0.3:  # 무언가 봤다: 멈춰서 바라본다
		_face = _suspect_pos
		return
	if not patrol.is_empty() and _look_left <= 0.0:
		var to: Vector3 = patrol[_patrol_i % patrol.size()]
		_go(to, float(cfg["walk_speed"]))
		if _arrived(to) or act_time > 40.0:
			act_time = 0.0
			_patrol_i += 1
			_look_left = _rng.randf_range(2.0, 6.0)
			_look_yaw = rotation.y
		return
	act_time = 0.0
	_look_around(float(post.get("yaw", 0.0)) if patrol.is_empty() else _look_yaw, 0.6)
	if patrol.is_empty() and _look_left <= 0.0:
		_look_left = _rng.randf_range(2.5, 6.0)


## 두리번거린다: 가운데 방향에서 좌우로 천천히.
func _look_around(center: float, swing: float) -> void:
	var a := center + sin(_look_left * 1.1 + float(get_instance_id() % 7)) * swing
	_face = global_position + Vector3(-sin(a), 0, -cos(a)) * 5.0


func _check_noise(delta: float) -> void:
	if walks_to_noise and not _arrived(_suspect_pos) and act_time < 14.0 and not (nav.finished and act_time > 1.0):
		_go(_suspect_pos, float(cfg["walk_speed"]) * 1.4)
		_look_yaw = rotation.y
		return
	_look_left -= delta
	if walks_to_noise:
		_look_around(_look_yaw, 1.3)
	else:
		_face = _suspect_pos
	if _look_left <= 0.0:
		go_back()


func is_searching_somewhere() -> bool:
	return state == State.SEARCH and _search_point != null


func _search(delta: float) -> void:
	if _look_left > 0.0:
		_look_left -= delta
		_look_around(_look_yaw, 1.3)
		return
	if _search_point == null:
		if is_fixed():
			_face = squad.last_seen
			return
		_search_point = squad.next_search_point(self)
		act_time = 0.0
		if _search_point == null:
			if not squad.still_searching():
				squad.search_left = minf(squad.search_left, 3.0)
			_look_around(_look_yaw, 1.3)
			return
	_go(_search_point, float(cfg["walk_speed"]) * 1.7)
	if _arrived(_search_point) or act_time > 14.0 or (nav.finished and act_time > 1.0):
		_search_point = null
		_look_yaw = rotation.y
		_look_left = _rng.randf_range(0.9, 1.8)


# ---------------------------------------------------------------- 맞기·죽기

func body_radius() -> float:
	return 0.35


## 좀비의 손톱처럼 "맞는 쪽"으로 부르는 피해(플레이어와 같은 형식).
func apply_damage(amount: float, _bleed := false, _infect := false, _hit := "") -> void:
	take_damage(amount)


func _absorb(amount: float, _source: Node3D, pierce: float) -> float:
	pierce = minf(pierce, amount)
	return pierce + (amount - pierce) * (1.0 - float(cfg["armor"]))


func _on_struck(_amount: float, _source: Node3D) -> void:
	if act != Act.FIRE and _oneshot == "" and figure.play("hit", 0.08):
		_oneshot = "hit"


func _on_wounded(_amount: float, source: Node3D) -> void:
	if source is SettlerBody and not is_ally():
		squad.report(self, source.global_position)
		engage()
		return
	if source is Player:
		var zone := SafeZone.find(get_tree()) if is_ally() else null
		if zone != null:
			zone.offend(source)
		if is_peaceful(source):
			return
		var d := source.global_position.distance_to(global_position)
		var blur := Vector3(_rng.randf_range(-1, 1), 0, _rng.randf_range(-1, 1)) * d * 0.06
		squad.report(self, source.global_position + blur)
		engage()
		if act == Act.HOLD or act == Act.ADVANCE and not cfg.has("push"):
			_set_act(Act.NONE)  # 트인 곳에서 맞으면 숨을 곳을 찾는다


func _die() -> void:
	Net.foes.fell(self)
	_set_state(State.DEAD)
	everyone.erase(self)
	squad.give_turn(self)
	velocity = Vector3.ZERO
	collision_layer = 0
	corpse_left = CORPSE_SEC
	if _flash != null:
		_flash.visible = false
	if not _start_ragdoll() and _anim != null:
		figure.play("death", 0.1)
	Sfx.play("guard_down", global_position + Vector3.UP * 1.4)
	EventBus.scientist_killed.emit(type_id, global_position)
	if puppet != null:
		corpse_left = INF  # 방장이 거둘 때까지
		return
	GameCommands.gather.drop_loot(global_position, cfg.get("loot", []), _rng)
	_drop_arrows()
	# 쓰러지는 것을 본 동료는 때린 쪽을 살핀다(조용한 활이라도 들킨다)
	var from := global_position - _hit_impulse.normalized() * 8.0 if _hit_impulse.length() > 0.1 else global_position
	for m in squad.alive():
		if m != self and m.global_position.distance_to(global_position) < 16.0 and not AreaHit.is_covered(get_world_3d().direct_space_state, m.get_eye_position(), global_position + Vector3.UP):
			m.suspect(from)


# ---------------------------------------------------------------- 손님의 화면

## 방장이 손님에게 알려 줄 모습: 하는 일 3비트, 웅크림, 조준경 반짝임.
func look_bits() -> int:
	return int(state) | (8 if crouched else 0) | (16 if figure.is_glinting() else 0)


func show_as(look: int, _lean: int, pace: float, delta: float) -> void:
	state = mini(look & 7, State.RETURN) as State
	crouched = look & 8 != 0
	_aim_time += delta
	figure.show_glint(look & 16 != 0)
	figure.animate(delta, pace)
	figure.footsteps(delta, pace)


func show_act(_kind: int) -> void:
	if figure.play("hit", 0.08):
		_oneshot = "hit"


# ---------------------------------------------------------------- 저장

func save_state() -> Dictionary:
	var p := global_position
	var d := {"type": type_id, "post": post["key"], "position": [p.x, p.y, p.z], "yaw": rotation.y, "health": health, "mag": mag}
	_save_arrows(d)
	return d


func load_state(d: Dictionary) -> void:
	var pos: Variant = d.get("position")
	if pos is Array and (pos as Array).size() == 3:
		global_position = Vector3(float(pos[0]), float(pos[1]), float(pos[2]))
	rotation.y = float(d.get("yaw", 0.0))
	health = clampf(float(d.get("health", max_health)), 1.0, max_health)
	mag = clampi(int(d.get("mag", mag)), 0, int(gun["magazine"]))
	_load_arrows(d)
	if not is_fixed() and not _arrived(post["pos"]):
		_set_state(State.RETURN)
