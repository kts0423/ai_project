## 야생 동물 한 마리(닭·늑대·곰·말). 규칙 기반: 생각은 간격을 두고, 움직임은 매 물리 프레임.
## 성격(data/animals.json "mood"): timid = 사람을 피해 달아남, steady = 사람은 괜찮고 위험하면 달아남,
## hunter = 무리로 사냥, warner = 먼저 경고하고 덤빔. 세우고 거두고 저장하는 일은 AnimalSystem, 말 타기는 HorseRide.
class_name Animal
extends Creature

enum State { REST, WANDER, FLEE, WARN, HUNT, RIDDEN, DEAD, INACTIVE }

const LAYER_PLAYER := 4
const FIRE_FEAR := 0.5  # 모닥불 온기가 이보다 센 곳에는 늑대·곰이 다가가지 않는다
const ANGRY_SEC := 20.0
const SATED_SEC := 240.0
const PACK_BROKEN_SEC := 60.0
const CIRCLE := 4.2  # 차례를 기다리는 늑대가 도는 거리

var mind := AnimalMind.new(self)  ## 살피기·달아나기·사냥
var figure := AnimalFigure.new(self)  ## 모델과 동작
var state := State.INACTIVE
var model_id := ""
var herd := 0  # 같은 무리 번호
var home := Vector3.ZERO
var prey: Node3D = null
var ride: HorseRide = null  # 말만
var cuts_left := 0
var taken: Dictionary = {}  # 아직 못 준 자투리 양
## 시험·점검용
var bites := 0

var _hitbox: AnimalBody
var _shapes: Array[CollisionShape3D] = []
var _rider_shape: CollisionShape3D
var _think_left := 0.0
var _state_time := 0.0
var _rest_left := 0.0
var _eating := false
var _goal := Vector3.ZERO
var _speed := 0.0
var _yaw_to := 0.0
var _flee_left := 0.0
var _warned := 0.0
var _angry := 0.0
var _shy := 0.0  # 플레이어를 쫓지 않는 남은 시간(포기했거나 불이 무서움)
var _sated := 0.0
var _stuck := 0.0
var _howled := false
var _laid := false
var _company := 0  # 함께 덤빈 무리의 수
var _attack_left := 0.0
var _bite_left := -1.0
var _dodge_left := 0.0
var _voice_left := 0.0
var _step_dist := 0.0
var _oneshot := ""
var _pitch := 0.0
var _dist := 0.0

## 지금 살아 있는 동물들(좀비가 먹잇감을 고를 때 훑는다)
static var everyone: Array[Animal] = []


func _init() -> void:
	var v := Node3D.new()
	v.name = "Visual"
	add_child(v)


func _ready() -> void:
	super()
	add_to_group("animals")
	if state == State.INACTIVE:
		_set_enabled(false)


# ---------------------------------------------------------------- 세우기·내리기

func activate(p_type: String, pos: Vector3, p_herd := 0, seed_value := 0, p_model := "") -> void:
	net_id = 0
	puppet = null
	var fresh := type_id != p_type
	type_id = p_type
	cfg = AnimalDB.get_type(p_type)
	_rng.seed = seed_value if seed_value != 0 else randi()
	max_health = float(cfg["health"])
	health = max_health
	herd = p_herd
	home = pos
	global_position = pos
	velocity = Vector3.ZERO
	rotation.y = _rng.randf() * TAU
	_yaw_to = rotation.y
	if fresh:
		_build_body()
	var models: Array = cfg["models"]
	model_id = p_model if models.has(p_model) else str(models[_rng.randi() % models.size()])
	if p_type == "horse":
		if ride == null:
			ride = HorseRide.new(self)
		ride.reset(_rng.randf() < float(cfg["saddled_share"]))
	else:
		ride = null
	prey = null
	stun_left = 0.0
	corpse_left = 0.0
	cuts_left = int(cfg["cuts"])
	taken = {}
	bites = 0
	_warned = 0.0
	_angry = 0.0
	_shy = 0.0
	_sated = _rng.randf_range(20.0, SATED_SEC)
	_howled = false
	_company = 0
	_attack_left = 0.0
	_bite_left = -1.0
	_dodge_left = 0.0
	_stall_time = 0.0
	_pitch = 0.0
	_oneshot = ""
	_hit_impulse = Vector3.ZERO
	_voice_left = _next_voice() * _rng.randf()
	_think_left = _rng.randf() * 0.3
	_clear_arrows()
	nav.reset()
	visual.transform = Transform3D.IDENTITY
	figure.refresh_model()
	_hitbox.position = Vector3(0, float(cfg["hit"]["y"]), 0)
	_set_enabled(true)
	_rest(_rng.randf_range(1.0, 6.0))


func deactivate() -> void:
	if ride != null:
		ride.dismount()
	net_id = 0
	puppet = null
	_clear_arrows()
	nav.reset()
	prey = null
	state = State.INACTIVE
	_set_enabled(false)


func is_active() -> bool:
	return state != State.INACTIVE


func is_dead() -> bool:
	return state == State.DEAD


func is_ridden() -> bool:
	return ride != null and ride.rider != null


func is_predator() -> bool:
	return cfg.get("mood", "") in ["hunter", "warner"]


func is_threat() -> bool:
	return is_predator()


## 좀비는 닭을 쫓지 않는다.
func is_target() -> bool:
	return is_inside_tree() and is_active() and not is_dead() and cfg["mood"] != "timid"


func body_radius() -> float:
	return float(cfg["body"]["radius"]) + float(cfg["body"].get("front", 0.0))


func body_rids() -> Array[RID]:
	return [get_rid(), _hitbox.get_rid()]


func hitbox() -> AnimalBody:
	return _hitbox


func aim_height() -> float:
	return float(cfg["hit"]["y"])


func _set_enabled(on: bool) -> void:
	visible = on
	collision_layer = LAYER_BODY if on else 0
	collision_mask = (LAYER_WORLD | LAYER_PLAYER | LAYER_BODY | LAYER_STRUCTURE) if on else 0
	if _hitbox != null:
		_hitbox.set_layers(on, on and ride != null)
	set_physics_process(on)
	everyone.erase(self)
	if on:
		everyone.append(self)


func _exit_tree() -> void:
	everyone.erase(self)


## 종류에 맞는 충돌 캡슐(가운데 또는 앞뒤 둘)과 가로로 긴 몸통 판정.
func _build_body() -> void:
	for s in _shapes:
		s.free()
	_shapes.clear()
	if _rider_shape != null:
		_rider_shape.free()
		_rider_shape = null
	if _hitbox != null:
		_hitbox.free()
	var b: Dictionary = cfg["body"]
	var spots: Array = [0.0] if not b.has("front") else [-float(b["front"]), float(b["back"])]
	for z: float in spots:
		_shapes.append(_capsule(float(b["radius"]), float(b["height"]), Vector3(0, float(b["height"]) * 0.5, z)))
	if type_id == "horse":  # 탄 사람 몫의 높이: 낮은 문이나 가지 밑으로 들어가지 못한다
		_rider_shape = _capsule(0.28, 1.3, Vector3(0, 1.85, 0.1))
		_rider_shape.disabled = true
	_hitbox = AnimalBody.new(self, cfg["hit"])
	add_child(_hitbox)
	floor_snap_length = 0.45 if b.has("front") else 0.25


func _capsule(radius: float, height: float, at: Vector3) -> CollisionShape3D:
	var c := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = radius
	cap.height = maxf(height, radius * 2.0)
	c.shape = cap
	c.position = at
	add_child(c)
	return c


# ---------------------------------------------------------------- 맞기

## 좀비가 물 때 부른다(사람과 같은 이름).
func apply_damage(amount: float, _bleed := false, _infect := false, _hit := "") -> void:
	take_damage(amount, mind.nearest_zombie(3.5))


## 좀비보다 앞으로 긴 몸이라 높이만 보면 등에 맞은 것도 머리가 된다 → 머리 뼈 둘레로 본다.
func is_head_hit(pos: Vector3) -> bool:
	if _skel == null or _head_bone < 0:
		return false
	return (_skel.global_transform * _skel.get_bone_global_pose(_head_bone).origin).distance_to(pos) < float(cfg["head_radius"])


func _on_wounded(_amount: float, source: Node3D) -> void:
	_voice("hurt")
	if _bite_left < 0.0 and state != State.RIDDEN:
		figure.start_oneshot("hit")
	if is_ridden():
		return
	var from := source.global_position if source != null else global_position - _hit_dir() * 3.0
	if not is_predator() or not source is Node3D or source is StructurePiece or health < max_health * float(cfg.get("flee_health", 0.0)):
		mind.flee(from, 9.0)
		if is_predator():
			_shake_pack()
		return
	_angry = ANGRY_SEC
	_shy = 0.0
	mind.hunt(source)
	mind.share_prey()


func _hit_dir() -> Vector3:
	var d := Vector3(_hit_impulse.x, 0, _hit_impulse.z)
	return d.normalized() if d.length() > 0.01 else -global_transform.basis.z


func _die() -> void:
	Net.foes.fell(self)
	if ride != null:
		ride.dismount(true)
	_voice("death")
	state = State.DEAD
	velocity = Vector3(0, minf(velocity.y, 0.0), 0)
	collision_layer = 0
	collision_mask = LAYER_WORLD | LAYER_STRUCTURE
	_hitbox.set_layers(false, true)
	everyone.erase(self)
	_shake_pack()
	corpse_left = float(AnimalDB.cfg()["butcher"]["corpse_sec"]) if puppet == null else INF  # 손님의 화면에서는 방장이 거둘 때까지
	_hitbox.position = Vector3(0, float(cfg["hit"]["radius"]) * 1.2, 0)
	_laid = false
	_bite_left = -1.0
	prey = null
	_oneshot = ""
	figure.start_oneshot("death")
	_drop_arrows()


## 무리의 절반이 쓰러지거나 크게 다쳐 달아나면 남은 늑대도 겁을 먹고 한동안 덤비지 않는다. 함께 덤빈 수(_company) 기준.
func _shake_pack() -> void:
	if not (cfg.get("attack", {}) as Dictionary).has("together"):
		return
	var most := _company
	var left: Array[Animal] = []
	for a in mind.pack():
		most = maxi(most, a._company)
		if a != self and a.state == State.HUNT and a.mind._was_after_player:
			left.append(a)
	if left.size() * 2 <= most:
		for a in left:
			a.mind.back_off(global_position, PACK_BROKEN_SEC)


## 다 쓰러지면 판정을 실제로 누운 몸통에 맞춘다(옆으로 넘어가 발 자리에서 비껴 있다).
func _lay_hitbox() -> void:
	_laid = true
	if _skel == null:
		return
	var a := to_local(_skel.global_transform * _skel.get_bone_global_pose(_skel.find_bone("Body")).origin)
	var chest := _skel.find_bone("Chest")
	var b := to_local(_skel.global_transform * _skel.get_bone_global_pose(chest).origin) if chest >= 0 else a
	_hitbox.position = Vector3((a.x + b.x) * 0.5, maxf((a.y + b.y) * 0.5, float(cfg["hit"]["radius"]) * 0.7), (a.z + b.z) * 0.5)


# ---------------------------------------------------------------- 바라보고 하는 일(시체 해체, 말)

func can_interact() -> bool:
	return is_dead() or (ride != null and ride.rider == null and ride.other == null)


func get_interaction_prompt() -> String:
	var name := AnimalDB.display_name(type_id)
	var p := Players.viewer()
	if is_dead():
		if p != null and AnimalDB.butcher_share(str(p.get("equipped_id"))) < 0.99:
			return L.t("[E] %s 해체하기 · 칼을 들면 더 많이 얻음") % name
		return L.t("[E] %s 해체하기") % name
	if ride.saddled:
		return L.t("[E] 말 타기 · 지구력 %d%% · 배부름 %d%%") % [roundi(ride.stamina / float(ride.cfg["stamina"]) * 100.0), roundi(ride.fed)]
	if p != null and p.get("inventory") != null and p.inventory.count_item("saddle") > 0:
		return L.t("[E] 말에 안장 얹기")
	return L.t("말 · 안장이 있어야 탈 수 있음")


func interact(player: Node) -> void:
	if is_dead():
		player.butcher(self)
	else:
		GameCommands.rides.request_horse(player, self)


## 한 번 자른 몫 {아이템: 개수}. share = 도구에 따른 비율. 자투리는 다음 번에 더한다.
func cut(share: float) -> Dictionary:
	var out := {}
	if cuts_left <= 0:
		return out
	cuts_left -= 1
	var all: Dictionary = cfg["yield"]
	for id: String in all:
		taken[id] = float(taken.get(id, 0.0)) + float(all[id]) * share / float(cfg["cuts"])
		var n := roundi(taken[id]) if cuts_left == 0 else floori(float(taken[id]) + 0.001)
		if n > 0:
			out[id] = n
			taken[id] -= n
	if cuts_left == 0:
		corpse_left = 0.0
	return out


## 먹이를 받아먹는다.
func nibble() -> void:
	_rest(4.0)
	_eating = true
	Net.world.sound("horse_snort", global_position + Vector3.UP * 1.5)


func on_ridden(on: bool) -> void:
	_rider_shape.disabled = not on
	nav.reset()
	prey = null
	_oneshot = ""
	if on:
		state = State.RIDDEN
	elif state == State.RIDDEN:
		home = global_position
		velocity.x = 0.0
		velocity.z = 0.0
		_rest(12.0)
	_hitbox.set_layers(true, not on)


# ---------------------------------------------------------------- 생각

func _set_state(s: State) -> void:
	state = s
	_state_time = 0.0
	_stuck = 0.0


func _rest(sec: float) -> void:
	_set_state(State.REST)
	_rest_left = sec
	_speed = 0.0
	_eating = _rng.randf() < float(cfg["eat_share"])


## 가장 가까운 걸을 수 있는 자리.
func _ground(p: Vector3) -> Vector3:
	var sys := get_parent() as AnimalSystem
	return sys.ground_at(p) if sys != null else p


## 큰 소리(총소리)에 놀란다.
func hear(pos: Vector3, radius: float) -> void:
	var k := float(cfg["hearing"])
	if k <= 0.0 or radius < 18.0 or state in [State.FLEE, State.RIDDEN, State.DEAD, State.INACTIVE]:
		return
	if global_position.distance_to(pos) < radius * k:
		mind.flee(pos, 5.0)


# ---------------------------------------------------------------- 매 프레임

func _notices_person(p: Player) -> bool:
	return not mind._off_limits(p.global_position) and mind.notices(p, p.global_position.distance_to(global_position))


func _physics_process(delta: float) -> void:
	var player := _get_player()
	_dist = global_position.distance_to(player.global_position) if player != null else 1e9
	if state == State.DEAD:
		corpse_left -= delta
		_fall(delta)
		figure.tilt(delta)
		figure.animate(delta, 0.0)
		if not _laid and (_anim == null or not _anim.is_playing()):
			_lay_hitbox()
		return
	if puppet != null and not is_ridden():  # 내가 탄 말은 내 화면에서 달린다
		puppet.follow(delta)
		return
	_state_time += delta
	_attack_left = maxf(0.0, _attack_left - delta)
	_angry = maxf(0.0, _angry - delta)
	_shy = maxf(0.0, _shy - delta)
	_sated = maxf(0.0, _sated - delta)
	_voice_left -= delta
	if _voice_left <= 0.0:
		_voice_left = _next_voice()
		if state in [State.REST, State.WANDER, State.RIDDEN]:
			_voice("idle")
	if state == State.RIDDEN and ride.is_told():
		ride.follow(delta)
		figure.tilt(delta)
		_footsteps(delta, absf(ride.v))
		figure.animate(delta, ride.v)
		return
	if state == State.RIDDEN:
		ride.drive(delta)
		if is_dead() or not is_ridden():
			return
		if not is_on_floor():
			velocity.y -= _gravity * delta
		step_and_slide(absf(ride.v), delta)
		if is_dead():
			return
		ride.after_move()
		_yaw_to = rotation.y
		figure.tilt(delta)
		_footsteps(delta, absf(ride.v))
		figure.animate(delta, ride.v)
		return
	if ride != null:
		ride.rest(delta, state == State.REST and _eating)
	if stun_left > 0.0:
		stun_left -= delta
		_fall(delta)
		return
	_think_left -= delta
	if _think_left <= 0.0:
		var every := mind.think_interval() * _rng.randf_range(0.85, 1.15)
		_think_left = every
		mind_people()
		mind.think(_get_player(), every)
	_act(delta)


func _fall(delta: float) -> void:
	velocity.x = 0.0
	velocity.z = 0.0
	if not is_on_floor():
		velocity.y -= _gravity * delta
		move_and_slide()


func _act(delta: float) -> void:
	_speed = 0.0
	match state:
		State.REST:
			_rest_left -= delta
			if _rest_left <= 0.0:
				_wander()
		State.WANDER:
			_speed = float(cfg["walk_speed"])
			if nav.finished or global_position.distance_to(_goal) < 0.8 or _state_time > 25.0:
				_rest(_rng.randf_range(4.0, 14.0))
		State.FLEE:
			_flee_left -= delta
			_speed = float(cfg["run_speed"])
		State.HUNT:
			_attack(delta)
	if _oneshot == "call":
		_speed = 0.0
		if prey != null and is_instance_valid(prey):
			_face_to(prey.global_position)
	if _speed > 0.0:
		var next := nav.next_position(global_position, delta)
		var dir := next - global_position
		dir.y = 0.0
		if dir.length() < 0.05 and not nav.has_path():
			dir = _goal - global_position
			dir.y = 0.0
		if dir.length() > 0.05:
			dir = dir.normalized()
			_yaw_to = atan2(-dir.x, -dir.z)
			var off := absf(angle_difference(rotation.y, _yaw_to))
			var s := _speed * (0.35 if off > 1.6 else (0.7 if off > 0.8 else 1.0))  # 크게 돌 때는 느려진다
			var now := Vector2(velocity.x, velocity.z).move_toward(Vector2(dir.x, dir.z) * s, delta * 22.0)
			velocity.x = now.x
			velocity.z = now.y
		else:
			_speed = 0.0
	if _speed <= 0.0:
		var slow := Vector2(velocity.x, velocity.z).move_toward(Vector2.ZERO, delta * 26.0)
		velocity.x = slow.x
		velocity.z = slow.y
	rotation.y = rotate_toward(rotation.y, _yaw_to, float(cfg["turn"]) * delta)
	var pace := Vector2(velocity.x, velocity.z).length()
	_footsteps(delta, pace)
	figure.animate(delta, pace)
	figure.tilt(delta)
	if not is_on_floor():
		velocity.y -= _gravity * delta
	elif pace < 0.01 and velocity.y <= 0.0:
		return  # 서 있으면 물리 이동 계산을 생략한다
	step_and_slide(_speed, delta)


func _wander() -> void:
	var a := _rng.randf() * TAU
	_goal = _ground(home + Vector3(cos(a), 0, sin(a)) * _rng.randf_range(0.3, 1.0) * float(cfg["wander"]))
	if _goal.distance_to(global_position) < 1.0:
		_rest(_rng.randf_range(2.0, 6.0))
		return
	nav.set_target(_goal)
	_set_state(State.WANDER)


func _face_to(p: Vector3) -> void:
	var d := p - global_position
	if Vector2(d.x, d.z).length() > 0.05:
		_yaw_to = atan2(-d.x, -d.z)


## 쫓아가 물거나 할퀸다. 늑대는 문 뒤 가끔 옆으로 빠졌다가 다시 덤빈다.
func _attack(delta: float) -> void:
	if not AnimalMind._alive(prey):
		return
	var a: Dictionary = cfg["attack"]
	var reach := prey.global_position.distance_to(global_position)
	_speed = float(cfg["run_speed"])
	if _bite_left >= 0.0:
		_bite_left -= delta
		_face_to(prey.global_position)
		_speed = 0.0
		if _bite_left < 0.0:
			if reach <= float(a["range"]) + 0.45 and absf(angle_difference(rotation.y, _yaw_to)) < 1.1:
				_bite(prey)
			if _rng.randf() < float(a.get("dodge", 0.0)):
				_dodge_left = _rng.randf_range(0.7, 1.3)
				var side := (global_position - prey.global_position).normalized().rotated(Vector3.UP, _rng.randf_range(0.8, 1.6) * (1.0 if _rng.randf() < 0.5 else -1.0))
				_goal = _ground(prey.global_position + side * 4.5)
				nav.set_target(_goal)
		return
	if _dodge_left > 0.0:
		_dodge_left -= delta
		return
	if reach < CIRCLE + 1.0 and _waits_turn():
		_circle()
		return
	if reach > float(a["range"]):
		if reach < float(a["range"]) + 0.5 and _attack_left > 0.0:
			_speed *= 0.4
		return
	_speed = 0.0
	_face_to(prey.global_position)
	if _attack_left <= 0.0 and _oneshot != "call" and absf(angle_difference(rotation.y, _yaw_to)) < 0.9:
		_attack_left = float(a["cooldown"]) * _rng.randf_range(0.9, 1.2)
		_bite_left = float(a["at"])
		_oneshot = ""
		figure.start_oneshot("attack")
		Net.world.sound(str(a["sound"]), global_position + Vector3.UP * float(cfg["eye"]))


## 무리가 한 사람을 한꺼번에 물지 않는다: attack.together마리까지만 붙고, 나머지는 둘레를 돌며 차례를 기다린다.
func _waits_turn() -> bool:
	var most := int(cfg["attack"].get("together", 0))
	if most <= 0 or not (prey is Player or (prey is Animal and (prey as Animal).is_ridden())):
		return false
	var mine := prey.global_position.distance_squared_to(global_position)
	var ahead := 0
	for a in mind.pack():
		if a != self and a.state == State.HUNT and a.prey == prey and a._dodge_left <= 0.0 and (a._bite_left >= 0.0 or a.global_position.distance_squared_to(prey.global_position) < mine):
			ahead += 1
	return ahead >= most


func _circle() -> void:
	_dodge_left = _rng.randf_range(0.6, 1.1)
	var out := global_position - prey.global_position
	out.y = 0.0
	out = out.normalized() if out.length() > 0.1 else Vector3.FORWARD
	_goal = _ground(prey.global_position + out.rotated(Vector3.UP, _rng.randf_range(0.5, 1.0) * (1.0 if get_instance_id() % 2 == 0 else -1.0)) * CIRCLE)
	nav.set_target(_goal)


func _bite(target: Node3D) -> void:
	bites += 1
	var a: Dictionary = cfg["attack"]
	var dmg := float(a["damage"])
	var dir := target.global_position - global_position
	dir.y = 0.0
	dir = dir.normalized()
	if target is Player:
		var p := target as Player
		p.apply_damage(dmg, _rng.randf() < float(a["bleed"]), false, "bite")
		if a.has("push"):
			p.push(dir * float(a["push"]) + Vector3.UP * 1.5)
	elif target is Creature:
		var c := target as Creature
		var at := c.global_position + Vector3.UP * 0.9
		c.note_hit(at, dir * dmg * HIT_PUSH)
		c.take_damage(dmg * (1.0 if target is Animal else 1.4), self)
		c.hit_fx(at, -dir)


# ---------------------------------------------------------------- 소리·동작

func _next_voice() -> float:
	var r: Array = cfg["idle_sound_every"]
	return _rng.randf_range(r[0], r[1])


func _voice(kind: String) -> void:
	var s := str((cfg["sounds"] as Dictionary).get(kind, ""))
	if s != "" and _dist < 90.0:
		Net.world.sound(s, global_position + Vector3.UP * float(cfg["eye"]))


func _footsteps(delta: float, pace: float) -> void:
	if type_id != "horse" or not (is_on_floor() or puppet != null) or pace < 0.3 or _dist > 60.0:
		return
	_step_dist += pace * delta
	var stride := 0.75 if pace < 2.6 else (1.25 if pace < 6.5 else 2.4)
	if _step_dist >= stride:
		_step_dist = fmod(_step_dist, stride)
		Sfx.play("hoof" if pace < 6.5 else "hoof_gallop", global_position, 0.0 if pace > 2.6 else -5.0)


# ---------------------------------------------------------------- 손님의 화면

## 방장이 손님에게 알려 줄 모습: 하는 일 3비트, 풀을 뜯는지, 안장. 비탈에 기운 정도는 따로(lean).
func look_bits() -> int:
	return int(state) | (8 if _eating else 0) | (16 if ride != null and ride.saddled else 0)


func show_as(look: int, lean: int, pace: float, delta: float) -> void:
	state = mini(look & 7, State.RIDDEN) as State
	_eating = look & 8 != 0
	if ride != null and ride.saddled != (look & 16 != 0):
		ride.saddled = not ride.saddled
		figure.refresh_model()
	_pitch = lerpf(_pitch, (lean - 128) / 127.0 * AnimalFigure.STEEP, 1.0 - exp(-9.0 * delta))
	figure.lean()
	_footsteps(delta, pace)
	figure.animate(delta, pace)


func show_act(kind: int) -> void:
	_oneshot = ""
	figure.start_oneshot({FoePose.ATTACK: "attack", FoePose.HIT: "hit", FoePose.CALL: "call"}.get(kind, "hit"))


func fall_as_told(laid: bool) -> void:
	super(laid)
	if laid and _anim != null:
		_anim.advance(10.0)
		_lay_hitbox()


# ---------------------------------------------------------------- 저장

func save_state() -> Dictionary:
	var p := global_position
	var d := {"type": type_id, "model": model_id, "position": [p.x, p.y, p.z], "yaw": rotation.y, "health": health, "herd": herd}
	if ride != null:
		ride.save_into(d)
	if is_dead():
		d["dead"] = true
		d["cuts"] = cuts_left
		d["taken"] = taken.duplicate()
		d["corpse"] = corpse_left
	_save_arrows(d)
	return d


func load_state(d: Dictionary) -> void:
	health = clampf(float(d.get("health", max_health)), 1.0, max_health)
	rotation.y = float(d.get("yaw", 0.0))
	_yaw_to = rotation.y
	if ride != null:
		ride.load_from(d)
		figure.refresh_model()
	_load_arrows(d)
	if bool(d.get("dead", false)):
		var left: Variant = d.get("taken")
		health = 0.0
		_clear_arrows()
		_die()
		cuts_left = clampi(int(d.get("cuts", cuts_left)), 1, int(cfg["cuts"]))
		corpse_left = float(d.get("corpse", corpse_left))
		if left is Dictionary:
			for id: String in left:
				taken[id] = float(left[id])
		if _anim != null:
			_anim.advance(10.0)  # 이미 누워 있는 자세로
			_lay_hitbox()
