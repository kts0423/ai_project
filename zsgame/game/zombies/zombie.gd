## 좀비 AI: 시야(거리·시야각·가림 판정)와 소리로 플레이어를 찾고, 길찾기로 추적해 공격한다.
## 생각(판단)은 거리별 간격으로만 하고 이동은 매 물리 프레임 처리한다(대량 처리 최적화).
## 스포너가 개체를 재사용하므로 죽어도 삭제하지 않고 비활성화한다.
class_name Zombie
extends Creature

enum State { IDLE, WANDER, INVESTIGATE, CHASE, ATTACK, DEAD, INACTIVE }

const EYE_HEIGHT := 1.6
const NEAR_FEEL_RADIUS := 2.5
const LOSE_TARGET_SEC := 6.0
const WANDER_RADIUS := 8.0
const CORPSE_SEC := 3.0
const BLOCKED_BEFORE_BASH := 0.4
## 길찾기로는 목표에 못 가는데(건축물로 막힘) 소리를 들었으면 이만큼(초) 곧장 밀고 간다 → 막히면 부숨
const UNREACHABLE_PUSH_SEC := 3.0
const BASH_NOISE := 6.0
const STRIKE_AT := 0.36  # 때리기 시작해 손이 닿을 때까지(초). 동작(tools/art/people/make_fight_anims.py의 HIT)과 같은 값
const REACH_SLACK := 0.5  # 손이 닿는 순간 공격 거리보다 이만큼 멀어도 맞는다(m)
const LUNGE_SPEED := 0.8  # 때리는 중에 다가가는 빠르기
const CLIMB_GAP := 0.75  # 담을 오를 때 담 가운데에서 떨어진 거리(m)
const CLIMB_DOWN := 2.2  # 넘은 뒤 이만큼은 붙어 내려오다가 뛰어내린다(m)

var figure := ZombieFigure.new(self)  ## 모델·동작·색
var state := State.INACTIVE
var last_known_pos := Vector3.ZERO
var home := Vector3.ZERO
## 마지막 판단 시각 기준 남은 시간들
var think_left := 0.0
var attack_left := 0.0
var strike_left := -1.0  ## 휘두른 손이 닿을 때까지(초), 음수 = 안 때림
var _strike_on: Node3D
var lost_sight_for := 0.0
var idle_left := 0.0
var think_count := 0
## 좀비마다 다른 값(0~1). 여러 마리가 같은 프레임에 판단하지 않게 흩는 데 쓴다.
var _think_offset := 0.0

## 지금 노리는 상대: 플레이어, 또는 더 가까이 보이는 무장 과학자·큰 동물
var prey: Node3D
## 길을 막은 건축물(부수는 중)
var bash_target: StructurePiece
var bash_hits := 0
## 높은 담을 기어오르는 중(야행꾼): 남은 길의 점들. 비어 있으면 안 오름
var climb_path := PackedVector3Array()
var climb_falls := 0  # 철조망에 걸려 떨어진 횟수
var _blocked_time := 0.0
var _push_left := -1.0  # 길이 끊긴 목표로 곧장 밀고 가는 남은 시간(-1 = 아직 시작 안 함)
## 습격 좀비: 플레이어 위치를 계속 알고 찾아온다
var hunting := false
## 큰 시설의 주둔 자리("시설 id#번호", 없으면 빈 문자열). FacilitySystem이 정하고, 내려가면 지워진다.
var post := ""
## 동굴에 사는 좀비: 이 높이보다 아래면 낮에도 어둡다(주둔 자리를 잡을 때 정함)
var dark_below := -INF
## 쓰러진 것을 스포너가 셌는가
var counted := false
const HUNT_SPEED_RATIO := 0.75
## 특수 능력(data/zombies.json "special")
var screams := 0
var scream_left := 0.0
var fuse_left := -1.0
var exploded := false
## 던지기·내려치기·방어판·격분(특수 좀비)
var skills := ZombieSkills.new(self)
const BOSS_GROUP := "zombie_boss"
## 종류별 몸 충돌 캡슐(data "body")과 문에 안 걸리게 따로 둔 머리 판정(data "head_hitbox")
@onready var _shape: CollisionShape3D = $CollisionShape3D
var _default_shape: Shape3D = null
static var _body_shapes: Dictionary = {}
var _head_hitbox: ZombieHitbox = null
## 다음 신음 소리까지 남은 시간
var groan_left := 0.0
const GROAN_MIN_SEC := 5.0
const BASH_FX := {"wood": "chips_wood", "stone": "chips_stone", "metal": "chips_metal", "machine": "chips_metal"}
const GROAN_MAX_SEC := 12.0
## 몸 색(종류별). 재질은 같은 색·빛끼리 함께 쓴다(좀비마다 만들면 그리기 비용이 늘어난다).
var _base_color := Color.WHITE
var _meshes: Array[MeshInstance3D] = []
const NO_GLOW := Color(0, 0, 0, 0)
const FUSE_GLOW := Color(1.0, 0.8, 0.1)

@onready var _arm_l: Node3D = $Visual/ArmL
@onready var _arm_r: Node3D = $Visual/ArmR
@onready var _head: Node3D = $Visual/Head

## 코드 애니메이션(모델 교체 전 임시): 걷기 흔들림·팔 휘젓기, 공격 시 팔 뻗기, 맞으면 뒤로 젖힘, 비명 시 고개 젖힘.
## 플레이어에서 ANIM_DISTANCE 밖이면 계산하지 않는다.
const ANIM_DISTANCE := 45.0
var _arm_l_base: Transform3D
var _arm_r_base: Transform3D
var _head_base: Transform3D
var _model_spec: Dictionary = {}  # 모델 설정(걷기·뛰기 기준 속도 포함)
var _prim_meshes: Array[MeshInstance3D] = []
var _anim_names: Dictionary = {}  # 동작(idle, walk, run, attack, attack_move, hit, death) -> 모델 안 애니메이션 이름

func _init() -> void:
	type_id = "walker"


func _ready() -> void:
	super()
	add_to_group("zombies")
	for m in visual.get_children():
		if m is MeshInstance3D:
			_meshes.append(m)
			_prim_meshes.append(m)
	_arm_l_base = _arm_l.transform
	_arm_r_base = _arm_r.transform
	_head_base = _head.transform
	_default_shape = _shape.shape
	figure.stagger = int(get_instance_id() % 4)
	_think_offset = _rng.randf()
	EventBus.noise_emitted.connect(hear_noise)
	EventBus.zombie_bash_noise.connect(_on_bash_noise)
	if state == State.INACTIVE:
		_set_enabled(false)


## 스포너가 호출: 종류를 정하고 위치에 세운다(재사용 포함).
func activate(p_type: String, pos: Vector3, seed_value: int = 0, model := -1) -> void:
	net_id = 0
	puppet = null
	type_id = p_type
	cfg = ZombieDB.get_type(p_type)
	if cfg.is_empty():
		push_error("Zombie: 모르는 종류 %s" % p_type)
		cfg = ZombieDB.get_type("walker")
	_rng.seed = seed_value if seed_value != 0 else randi()
	max_health = float(cfg["health"])
	health = max_health
	global_position = pos
	_apply_body()
	home = pos
	velocity = Vector3.ZERO
	visual.rotation = Vector3.ZERO
	figure.ensure_model(seed_value, model)
	figure.reset_pose()
	visual.scale = figure.base_visual_scale()
	_base_color = Color.from_string(str(cfg.get("color", "#5d7a4a")), Color.DARK_OLIVE_GREEN)
	attack_left = 0.0
	strike_left = -1.0
	lost_sight_for = 0.0
	hunting = false
	counted = false
	post = ""
	dark_below = -INF
	screams = 0
	scream_left = 0.0
	fuse_left = -1.0
	exploded = false
	bash_target = null
	prey = null
	bash_hits = 0
	climb_path = PackedVector3Array()
	climb_falls = 0
	stun_left = 0.0
	_stall_time = 0.0
	_hit_impulse = Vector3.ZERO
	_drop_ragdoll()
	_clear_arrows()
	nav.reset()
	skills.setup(cfg.get("special", {}), _rng)
	figure.show_armor(skills.armor > 0.0)
	figure.set_look(NO_GLOW)
	think_left = _rng.randf() * 0.2
	idle_left = _rng.randf_range(0.5, 3.0)
	groan_left = _rng.randf_range(1.0, GROAN_MAX_SEC)
	_set_enabled(true)
	_set_state(State.IDLE)
	if is_boss():
		add_to_group(BOSS_GROUP)


func deactivate() -> void:
	net_id = 0
	puppet = null
	post = ""
	_clear_arrows()
	_drop_ragdoll()
	_leave_boss_group()
	_set_state(State.INACTIVE)
	_set_enabled(false)
	nav.reset()


func is_active() -> bool:
	return state != State.INACTIVE


func is_dead() -> bool:
	return state == State.DEAD


func is_boss() -> bool:
	return bool(cfg.get("boss", false))


func _leave_boss_group() -> void:
	if is_in_group(BOSS_GROUP):
		remove_from_group(BOSS_GROUP)


## 최대 체력을 늘린다(회차가 오를수록 강해지는 보스).
func scale_health(mult: float) -> void:
	max_health = float(cfg["health"]) * mult
	health = max_health


func _set_enabled(on: bool) -> void:
	visible = on
	collision_layer = 8 if on else 0
	# 보스는 다른 좀비를 뚫고 걷는다(떼에 갇혀 못 오는 일이 없게). 다른 좀비는 보스에 막힌다.
	collision_mask = (1 | 4 | (0 if is_boss() else 8) | LAYER_STRUCTURE) if on else 0
	if _head_hitbox != null:
		_head_hitbox.collision_layer = ZombieHitbox.LAYER if on else 0
	set_physics_process(on)


## 종류에 맞는 충돌 캡슐과 머리 판정. 풀에서 다른 종류로 다시 쓰일 수 있으므로 매번 맞춘다.
func body_radius() -> float:
	return (_shape.shape as CapsuleShape3D).radius


func _apply_body() -> void:
	var b: Dictionary = cfg.get("body", {})
	var shape := _default_shape
	if not b.is_empty():
		if not _body_shapes.has(type_id):
			var capsule := CapsuleShape3D.new()
			capsule.radius = float(b["radius"])
			capsule.height = float(b["height"])
			_body_shapes[type_id] = capsule
		shape = _body_shapes[type_id]
	if _shape.shape != shape:
		_shape.shape = shape
		_shape.position.y = (shape as CapsuleShape3D).height * 0.5
	if _head_hitbox != null:
		_head_hitbox.queue_free()
		_head_hitbox = null
	var h: Dictionary = cfg.get("head_hitbox", {})
	if not h.is_empty():
		_head_hitbox = ZombieHitbox.new(self, float(h["height"]), float(h["radius"]))
		add_child(_head_hitbox)


func _set_state(s: State) -> void:
	state = s
	_push_left = -1.0
	if s not in [State.CHASE, State.INVESTIGATE]:
		bash_target = null
		_blocked_time = 0.0


func _absorb(amount: float, source: Node3D, pierce: float) -> float:
	return skills.absorb(amount, source, pierce)


func _blocked_last_hit() -> bool:
	return skills.last_blocked


func _on_struck(_amount: float, _source: Node3D) -> void:
	figure.flash()
	if not is_boss():  # 보스는 맞아도 움찔하지 않는다
		figure.hit_anim = 1.0


func _on_wounded(_amount: float, source: Node3D) -> void:
	skills.on_hurt()
	# 맞으면 공격자를 알아챈다
	if source != null:
		last_known_pos = source.global_position
		if state != State.ATTACK:
			_set_state(State.CHASE)
			think_left = 0.0


## 확률 p로 참(이 좀비의 난수).
func roll(p: float) -> bool:
	return _rng.randf() < p


## 던진 것을 맡는 곳(스포너가 만든 좀비만 있다).
func projectiles() -> ZombieProjectiles:
	var sp := get_parent() as ZombieSpawner
	return sp.projectiles if sp != null else null


func _fallback_head_y() -> float:
	return _head.global_position.y - 0.2 * visual.scale.y


func hear_noise(pos: Vector3, radius: float) -> void:
	if puppet != null or state in [State.DEAD, State.INACTIVE, State.CHASE, State.ATTACK]:
		return
	if global_position.distance_to(pos) <= radius * float(cfg.get("hearing_multiplier", 1.0)) * WorldTime.zombie_hearing_multiplier():
		# 소리 하나에 수십 마리가 같은 프레임에 판단하지 않게 최대 0.1초로 나눈다(그동안은 소리 난 곳으로 걷는다)
		go_investigate(pos)
		think_left = minf(think_left, _think_offset * 0.1)


## 지정한 곳으로 찾아가게 한다(습격·떠도는 무리 생성 직후).
func go_investigate(pos: Vector3) -> void:
	last_known_pos = pos
	_set_state(State.INVESTIGATE)
	nav.set_target(pos)


## 다른 좀비가 건축물을 부수는 소리: 그 좀비의 목표 지점으로 함께 몰려간다.
## (소리 난 자리로 가면 도착 후 멈춰 버리므로 목표를 넘겨받는다. 자기 소리는 무시.)
func _on_bash_noise(pos: Vector3, radius: float, target: Vector3, source: Node) -> void:
	if source == self:
		return
	hear_noise(pos, radius)
	if state == State.INVESTIGATE and last_known_pos == pos:
		go_investigate(target)


func special_kind() -> String:
	return str(cfg.get("special", {}).get("kind", ""))


func _special(key: String, default: Variant) -> Variant:
	return cfg.get("special", {}).get(key, default)


## 비명꾼: 플레이어를 보면 소리를 질러 주변 좀비를 부른다(횟수·간격 제한).
func _try_scream() -> void:
	if special_kind() != "scream" or scream_left > 0.0 or screams >= int(_special("max", 1)):
		return
	screams += 1
	scream_left = float(_special("cooldown", 15.0))
	figure.scream_anim = 1.0
	figure.flash_color(Color(0.9, 0.9, 0.9), 0.4)
	EventBus.noise_emitted.emit(global_position, float(_special("radius", 40.0)))
	EventBus.zombie_screamed.emit(global_position, int(_special("calls", 0)), self)


## 자폭꾼: 가까이 오거나 막히면 심지에 불이 붙고 잠시 뒤 터진다.
func _light_fuse() -> void:
	if fuse_left >= 0.0 or exploded:
		return
	fuse_left = float(_special("fuse", 0.8))
	figure.set_look(FUSE_GLOW)
	Net.world.sound("fuse", global_position + Vector3.UP)


## 폭발: 주변 플레이어·건축물·좀비에게 거리에 따라 줄어드는 피해.
func explode() -> void:
	if exploded:
		return
	exploded = true
	fuse_left = -1.0
	Blast.explode(self, global_position + Vector3.UP * 0.8, cfg.get("special", {}), self)
	if state != State.DEAD:
		health = 0.0
		_die()


func _die() -> void:
	Net.foes.fell(self)
	_leave_boss_group()
	skills.cancel()
	if _head_hitbox != null:
		_head_hitbox.collision_layer = 0
	_set_state(State.DEAD)
	var falling := _start_ragdoll()
	if not falling:
		figure.reset_pose()
	velocity = Vector3.ZERO
	collision_layer = 0
	corpse_left = CORPSE_SEC
	# 자폭꾼은 쓰러질 때도 터진다(멀리서 쏘아 맞히면 안전)
	if special_kind() == "explode" and not exploded and puppet == null:
		explode()
	elif special_kind() == "gas" and is_inside_tree():  # 오염체는 쓰러지며 독가스를 내뿜는다
		GasCloud.release(get_parent(), global_position, cfg["special"])
		Sfx.play("gas_burst", global_position + Vector3.UP)
	if falling:
		pass  # 몸은 물리가 쓰러뜨린다
	elif _anim != null and _anim_names.has("death"):
		figure.start_oneshot("death")  # 쓰러지는 애니메이션(끝 자세로 멈춤)
	else:
		var tw := create_tween()
		tw.tween_property(visual, "rotation:x", -PI / 2, 0.35)
	EventBus.zombie_killed.emit(type_id, global_position)
	if puppet != null:
		corpse_left = INF  # 방장이 거둘 때까지
		return
	GameCommands.gather.drop_loot(global_position, cfg.get("loot", []), _rng)
	_drop_arrows()


func _model_height() -> float:
	return float(_model_spec.get("height", 1.8)) * visual.scale.y


func _notices_person(p: Player) -> bool:
	return can_see(p)


## 플레이어를 볼 수 있는가(거리·시야각·벽 가림).
func can_see(p: Node3D) -> bool:
	var eye := global_position + Vector3.UP * EYE_HEIGHT
	var target: Vector3 = p.get_eye_position() if p.has_method("get_eye_position") else p.global_position
	var to := target - eye
	var dist := to.length()
	var exposed: float = p.flashlight.exposure() if p is Player else 1.0  # 켠 손전등은 멀리서도 보인다
	if dist > sight_range() * exposed:
		return false
	if dist > NEAR_FEEL_RADIUS:
		var fwd := -global_transform.basis.z
		var flat := Vector3(to.x, 0, to.z).normalized()
		if rad_to_deg(fwd.angle_to(flat)) > float(cfg["fov_deg"]) * 0.5:
			return false
	var q := PhysicsRayQueryParameters3D.create(eye, target, LAYER_WORLD | LAYER_STRUCTURE)
	return get_world_3d().direct_space_state.intersect_ray(q).is_empty()


## 어두운 곳인가: 밤이거나, 낮에도 해가 안 드는 동굴 속. 어두우면 빨라지고 야행꾼은 더 멀리 본다.
func in_dark() -> bool:
	return global_position.y < dark_below or WorldTime.is_night()


## 날씨·밤을 반영한 시야 거리.
func sight_range() -> float:
	var r := float(cfg["sight_range"]) * (1.0 if global_position.y < dark_below else WorldTime.zombie_sight_multiplier())  # 동굴에는 비도 안개도 없다
	if in_dark():
		r *= float(cfg.get("night_sight_multiplier", 0.8))
	return r


## 밤에 빨라지는 추적 속도.
func chase_speed() -> float:
	var s := float(cfg["chase_speed"])
	if in_dark():
		s *= float(cfg.get("night_speed_multiplier", 1.0))
	return s * skills.speed_multiplier()


## 다음 판단까지의 시간. 좀비마다 ±15% 달라서, 한 번 겹쳐도(같은 소리를 들음) 곧 다시 흩어진다.
func _think_interval(dist: float) -> float:
	var sec := 1.0
	if dist < 30.0:
		sec = 0.2
	elif dist < 70.0:
		sec = 0.5
	return sec * (0.85 + 0.3 * _think_offset)


func _physics_process(delta: float) -> void:
	if state == State.DEAD:
		corpse_left -= delta
		if ragdoll == null and _anim != null and _anim.is_playing():
			_anim.advance(delta)  # 쓰러지는 동작은 끝날 때까지 매 프레임
		if not is_on_floor():
			velocity.y -= _gravity * delta
			move_and_slide()
		return
	if puppet != null:
		puppet.follow(delta)
		return
	if scream_left > 0.0:
		scream_left -= delta
	_groan(delta)
	if fuse_left >= 0.0:
		fuse_left -= delta
		# 심지가 타는 동안 부풀었다 줄었다 한다
		visual.scale = figure.base_visual_scale() * (1.0 + 0.08 * sin(fuse_left * 40.0))
		if _anim != null:
			figure.animate_model(delta, 0.0, 0.0)
		if fuse_left <= 0.0:
			explode()
		return
	var player := _get_player()
	var dist := 1e9
	if player != null:
		dist = global_position.distance_to(player.global_position)
	if not is_instance_valid(prey) or (prey is Creature and not (prey as Creature).is_target()):  # 쫓던 생존자가 멀어져 사라졌을 수 있다
		prey = null
	var p: Node3D = prey if prey != null else player
	var reach := dist if p == player else global_position.distance_to(p.global_position)
	var busy := skills.enabled and skills.tick(delta, p)
	if state == State.DEAD:  # 햇빛에 타 쓰러졌다
		return
	if busy:
		# 기술을 준비하는 동안에는 그 자리에 선다
		velocity.x = 0.0
		velocity.z = 0.0
		if dist < ANIM_DISTANCE:
			figure.view_dist = dist
			figure.animate(delta, 0.0)
		if not is_on_floor():
			velocity.y -= _gravity * delta
			move_and_slide()
		return
	if stun_left > 0.0:
		stun_left -= delta
		velocity.x = 0.0
		velocity.z = 0.0
		if dist < ANIM_DISTANCE:
			figure.view_dist = dist
			figure.animate(delta, 0.0)
		if not is_on_floor():
			velocity.y -= _gravity * delta
			move_and_slide()
		return
	think_left -= delta
	if think_left <= 0.0:
		think_left = _think_interval(dist)
		mind_people()
		if _player != player:
			player = _player
			dist = global_position.distance_to(player.global_position)
		_choose_prey(player, dist)
		p = prey if prey != null else player
		reach = dist if p == player else global_position.distance_to(p.global_position)
		_think(p, reach)
	attack_left = maxf(0.0, attack_left - delta)
	if not climb_path.is_empty():
		_climb_step(delta, dist)
		return

	var speed := 0.0
	var goal := global_position
	match state:
		State.IDLE:
			idle_left -= delta
			if idle_left <= 0.0:
				var a := _rng.randf() * TAU
				goal = home + Vector3(cos(a), 0, sin(a)) * _rng.randf_range(2.0, WANDER_RADIUS)
				last_known_pos = goal
				nav.set_target(goal)
				_set_state(State.WANDER)
		State.WANDER:
			speed = float(cfg["wander_speed"])
		State.INVESTIGATE:
			# 습격 좀비는 목적지를 알고 서둘러 온다
			speed = chase_speed() * HUNT_SPEED_RATIO if hunting else float(cfg["wander_speed"]) * 1.6
		State.CHASE:
			speed = chase_speed()
		State.ATTACK:
			speed = 0.0
			if p != null:
				face(p.global_position)
				if special_kind() == "explode" and reach <= float(cfg["attack_range"]) + 0.3:
					_light_fuse()
				elif attack_left <= 0.0 and reach <= float(cfg["attack_range"]) + 0.3 and not skills.slam.is_empty():
					skills.start_slam(p.global_position)
				elif attack_left <= 0.0 and reach <= float(cfg["attack_range"]) + 0.3:
					Net.world.sound("zombie_attack", global_position + Vector3.UP * 1.5)
					_strike(p)
	if strike_left >= 0.0:
		speed = minf(speed, LUNGE_SPEED)
		strike_left -= delta
		if strike_left < 0.0:
			_land_strike()
	if state in [State.CHASE, State.INVESTIGATE]:
		if skills.holding:
			speed = 0.0
			face(last_known_pos)
		elif _update_bash():  # 길을 막은 건축물을 부수는 중이면 멈춰서 공격한다
			speed = 0.0

	var on_floor := is_on_floor()
	if speed > 0.0:
		var next := nav.next_position(global_position, delta)
		var dir := next - global_position
		dir.y = 0.0
		if dir.length() < 0.05:
			dir = last_known_pos - global_position
			dir.y = 0.0
		if dir.length() > 0.05:
			dir = dir.normalized()
			velocity.x = dir.x * speed
			velocity.z = dir.z * speed
			face(global_position + dir)
		var arrived := global_position.distance_to(last_known_pos) < 1.0
		if state in [State.WANDER, State.INVESTIGATE] and (arrived or nav.finished):
			# 길이 끝났는데 목표가 아직 멀면(기지가 막혀 있음) 잠시 곧장 밀고 간다 → 건축물에 막히면 부순다
			if state == State.INVESTIGATE and not arrived and _keep_pushing(delta):
				pass
			else:
				_set_state(State.IDLE)
				idle_left = _rng.randf_range(2.0, 5.0)
	else:
		velocity.x = 0.0
		velocity.z = 0.0
	if dist < ANIM_DISTANCE:
		figure.view_dist = dist
		figure.animate(delta, speed)
	if not on_floor:
		velocity.y -= _gravity * delta
	elif speed == 0.0 and velocity.y <= 0.0:
		# 서 있는 좀비는 물리 이동 계산을 생략한다
		return
	step_and_slide(speed, delta)
	if state == State.DEAD:
		return
	if speed > 0.0 and state in [State.CHASE, State.INVESTIGATE]:
		_check_blocked(speed, delta)


func _groan(delta: float) -> void:
	groan_left -= delta
	if groan_left <= 0.0:
		groan_left = _rng.randf_range(GROAN_MIN_SEC, GROAN_MAX_SEC)
		if not cfg.get("silent", false):
			Sfx.play("groan", global_position + Vector3.UP * 1.5)


# ---------------------------------------------------------------- 손님의 화면

const LOOKS := [NO_GLOW, ZombieSkills.SPIT_GLOW, ZombieSkills.SLAM_GLOW, ZombieSkills.RAGE_GLOW, FUSE_GLOW]


## 방장이 손님에게 알려 줄 모습: 하는 일 3비트, 몸의 빛 3비트, 방어판, 습격 무리인지.
func look_bits() -> int:
	var glow := LOOKS.find(FUSE_GLOW if fuse_left >= 0.0 and not exploded else skills.glow())
	return int(state) | maxi(glow, 0) << 3 | (64 if skills.armor > 0.0 else 0) | (128 if hunting else 0)


func show_as(look: int, lean: int, pace: float, delta: float) -> void:
	state = mini(look & 7, State.ATTACK) as State
	hunting = look & 128 != 0
	health = max_health * maxf(lean, 1.0) / 255.0
	var glow: Color = LOOKS[mini(look >> 3 & 7, LOOKS.size() - 1)]
	if glow != puppet.glow:
		puppet.glow = glow
		skills.enraged = skills.enraged or glow == ZombieSkills.RAGE_GLOW
		figure.set_look(glow)
	var plated := look & 64 != 0
	if plated != (skills.armor > 0.0):
		figure.show_armor(plated)
	skills.armor = 1e9 if plated else 0.0  # 앞에서 맞으면 쇳소리가 나게
	_groan(delta)
	if glow == FUSE_GLOW:
		visual.scale = figure.base_visual_scale() * (1.0 + 0.08 * sin(Time.get_ticks_msec() * 0.04))
	var dist := Players.distance(global_position)
	if dist < ANIM_DISTANCE:
		figure.view_dist = dist
		figure.animate(delta, pace)


func show_act(kind: int) -> void:
	match kind:
		FoePose.ATTACK:
			figure.attack_anim = 1.0
		FoePose.HIT:
			figure.flash()
			if not is_boss():
				figure.hit_anim = 1.0
		FoePose.CALL:
			figure.scream_anim = 1.0
			Sfx.play("boss_roar" if is_boss() else "scream", global_position)


func _keep_pushing(delta: float) -> bool:
	if _push_left < 0.0:
		_push_left = UNREACHABLE_PUSH_SEC
	_push_left -= delta
	return _push_left > 0.0


## 이동 중 건축물에 막혀 거의 못 가고 있으면 잠시 뒤 그것을 부수기 시작한다.
func _check_blocked(speed: float, delta: float) -> void:
	var piece: StructurePiece = null
	for i in get_slide_collision_count():
		var col := get_slide_collision(i)
		var c := col.get_collider()
		if not c is StructurePiece:
			continue
		# 딛고 선 바닥(토대·바닥·계단 윗면)은 막은 것이 아니다
		if col.get_normal().y >= 0.7:
			continue
		# 걸을 수 있는 부품의 낮은 턱(계단 앞면·토대 가장자리)은 오를 곳이지 부술 곳이 아니다
		if (c as StructurePiece).is_nav_walkable() and col.get_position().y - global_position.y <= STEP_HEIGHT + 0.05:
			continue
		piece = c
		break
	var rv := get_real_velocity()
	if piece != null and Vector2(rv.x, rv.z).length() < speed * 0.35:
		_blocked_time += delta
		if _blocked_time >= BLOCKED_BEFORE_BASH:
			_blocked_time = 0.0
			if not _start_climb(piece):
				bash_target = piece
	else:
		_blocked_time = 0.0


## 막은 것이 높은 담이나 대문이면 기어오르기 시작한다(special.climb이 있는 종류만). 철조망에 여러 번 떨어졌으면 부수기로 바꾼다.
func _start_climb(piece: StructurePiece) -> bool:
	var spec: Dictionary = _special("climb", {})
	if spec.is_empty() or StructureDB.piece_class(piece.type) != "outer" or climb_falls >= int(spec["tries"]):
		return false
	var at := piece.to_local(global_position)
	var side := signf(at.z) if at.z != 0.0 else 1.0
	var x := clampf(at.x, -OuterShapes.W * 0.5 + 0.4, OuterShapes.W * 0.5 - 0.4)
	var top := OuterShapes.WIRE_AT + 0.15
	climb_path = PackedVector3Array([
		piece.to_global(Vector3(x, top, side * CLIMB_GAP)),
		piece.to_global(Vector3(x, top + 0.1, -side * CLIMB_GAP)),
		piece.to_global(Vector3(x, top - CLIMB_DOWN, -side * CLIMB_GAP * 1.3)),
	])
	velocity = Vector3.ZERO
	face(climb_path[1])
	return true


## 담을 오르는 한 걸음. 꼭대기의 철조망에 닿으면 다치고 떨어진다.
func _climb_step(delta: float, dist: float) -> void:
	var spec: Dictionary = _special("climb", {})
	var before := global_position
	global_position = global_position.move_toward(climb_path[0], float(spec["speed"]) * delta)
	velocity = Vector3.ZERO
	if dist < ANIM_DISTANCE:
		figure.view_dist = dist
		figure.animate(delta, float(spec["speed"]))
	if global_position.distance_to(climb_path[0]) > 0.02:
		return
	climb_path.remove_at(0)
	if climb_path.is_empty():
		nav.set_target(last_known_pos)  # 담 안에서 길을 새로 찾는다
		return
	if climb_path.size() != 2:
		return
	var wire := _wire_at(before)
	if wire == null:
		return
	climb_path = PackedVector3Array()
	climb_falls += 1
	stun_left = float(spec["stun"])
	Net.world.sound("wire_snag", wire.global_position)
	Net.world.burst("blood", global_position + Vector3.UP)
	wire.apply_damage(float(spec["wire_wear"]), global_position)
	take_damage(float(spec["wire_damage"]))


func _wire_at(at: Vector3) -> StructurePiece:
	var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem
	if bs == null:
		return null
	for p: StructurePiece in bs.pieces.values():
		if p.type == "wire_top" and p.global_position.distance_to(at) < OuterShapes.W:
			var l := p.to_local(at)
			if absf(l.x) <= OuterShapes.W * 0.5 and absf(l.z) < CLIMB_GAP * 1.5:
				return p
	return null


## 막은 건축물을 공격한다. 부수는 중이면 true(그 자리에 멈춤).
func _update_bash() -> bool:
	if bash_target == null:
		return false
	if not is_instance_valid(bash_target) or not bash_target.is_inside_tree() or bash_target.hp <= 0.0:
		bash_target = null
		return false
	if special_kind() == "explode":
		_light_fuse()
		return true
	if attack_left <= 0.0 and not skills.slam.is_empty():
		bash_hits += 1
		skills.start_slam(_bash_point(bash_target))
	elif attack_left <= 0.0:
		_strike(bash_target)
	return true


## 때리기 시작한다. 손이 닿는 STRIKE_AT초 뒤에 다친다.
func _strike(on: Node3D) -> void:
	attack_left = float(cfg["attack_cooldown"])
	strike_left = STRIKE_AT
	_strike_on = on
	figure.attack_anim = 1.0


## 손이 닿는 순간: 그사이 REACH_SLACK보다 멀리 물러났으면 헛친다.
func _land_strike() -> void:
	if not is_instance_valid(_strike_on) or not _strike_on.is_inside_tree():
		return
	if _strike_on is StructurePiece:
		_bash(_strike_on as StructurePiece)
	elif _strike_on.has_method("apply_damage") and _strike_on.global_position.distance_to(global_position) <= float(cfg["attack_range"]) + REACH_SLACK:
		_strike_on.apply_damage(float(cfg["damage"]) * skills.damage_multiplier(), _rng.randf() < float(cfg["bleed_chance"]), _rng.randf() < float(cfg.get("infect_chance", 0.0)), "bite")
		if _strike_on is Player and cfg.has("toxin"):
			(_strike_on as Player).stats.poison(float(cfg["toxin"]))


## 때리는 자리. 폭 6m 담은 가까운 곳.
func _bash_point(piece: StructurePiece) -> Vector3:
	var at := piece.closest_point(global_position) if piece.is_outer() else piece.global_position
	at.y = piece.global_position.y
	return at


func _bash(piece: StructurePiece) -> void:
	if piece.hp <= 0.0:
		return
	bash_hits += 1
	var at := _bash_point(piece)
	EventBus.zombie_bash_noise.emit(global_position, BASH_NOISE, last_known_pos, self)
	Net.world.sound(Sfx.hit_sound_for_tier(piece.tier), at + Vector3.UP)
	Sfx.say("bash", at + Vector3.UP)
	Net.world.burst(BASH_FX.get(piece.tier, "chips_wood"), global_position.lerp(at, 0.6) + Vector3.UP)
	piece.apply_damage(float(cfg["damage"]) * float(cfg.get("structure_damage_multiplier", 1.0)), global_position + Vector3.UP)


## 플레이어보다 가까이 보이는 과학자나 큰 동물, 기지에 사는 사람이 있으면 그쪽을 노린다. 사람이 탄 말은 언제나 말이 먼저 물린다.
func _choose_prey(player: Node3D, dist: float) -> void:
	prey = player
	var best := minf(dist, sight_range())
	for s: Creature in Scientist.everyone + Animal.everyone + SettlerBody.everyone:
		if not s.is_target():
			continue
		var d := s.global_position.distance_to(global_position)
		if d < best and (d < Scientist.CLASH or Scientist.is_watched(global_position)) and can_see(s):
			best = d
			prey = s


func _think(p: Node3D, dist: float) -> void:
	think_count += 1
	skills.holding = false
	if p == null or (p.get("stats") != null and p.stats.dead):
		if state in [State.CHASE, State.ATTACK]:
			_set_state(State.IDLE)
			idle_left = 2.0
		return
	var sees := can_see(p)
	if sees:
		_try_scream()
		last_known_pos = p.global_position
		lost_sight_for = 0.0
		if dist <= float(cfg["attack_range"]):
			if state != State.ATTACK:
				attack_left = maxf(attack_left, 0.05)
			_set_state(State.ATTACK)
		else:
			_set_state(State.CHASE)
	elif state in [State.CHASE, State.ATTACK]:
		lost_sight_for += _think_interval(dist)
		_set_state(State.CHASE)
		if lost_sight_for > LOSE_TARGET_SEC or global_position.distance_to(last_known_pos) < 1.0:
			_set_state(State.INVESTIGATE)
	# 습격 좀비는 플레이어가 어디 있는지 안다(보지 못해도 계속 찾아옴)
	if hunting and not sees and state in [State.IDLE, State.WANDER, State.INVESTIGATE]:
		last_known_pos = p.global_position
		_set_state(State.INVESTIGATE)
	if skills.enabled:
		skills.think(p, dist, sees and p == _get_player())  # 던지기는 플레이어에게만
	if state in [State.CHASE, State.INVESTIGATE] and not skills.holding:
		nav.set_target(last_known_pos)


func save_state() -> Dictionary:
	var p := global_position
	var d := {"type": type_id, "position": [p.x, p.y, p.z], "health": health, "yaw": rotation.y, "hunting": hunting}
	if max_health != float(cfg["health"]):
		d["max_health"] = max_health
	if not post.is_empty():
		d["post"] = post
	skills.save_into(d)
	_save_arrows(d)
	return d


## 저장한 상태를 되돌린다(종류·위치는 스포너가 정한 뒤).
func load_state(d: Dictionary) -> void:
	max_health = maxf(float(d.get("max_health", max_health)), 1.0)
	health = clampf(float(d.get("health", max_health)), 1.0, max_health)
	rotation.y = float(d.get("yaw", 0.0))
	hunting = bool(d.get("hunting", false))
	post = str(d.get("post", ""))
	skills.load_from(d)
	_load_arrows(d)
