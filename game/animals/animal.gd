## 야생 동물 한 마리(닭·늑대·곰·말). 규칙 기반: 생각은 간격을 두고, 움직임은 매 물리 프레임.
## 성격(data/animals.json "mood"): timid = 사람을 피해 달아남, steady = 사람은 괜찮고 위험하면 달아남,
## hunter = 무리로 사냥, warner = 먼저 경고하고 덤빔. 세우고 거두고 저장하는 일은 AnimalSystem, 말 타기는 HorseRide.
class_name Animal
extends Creature

enum State { REST, WANDER, FLEE, WARN, HUNT, RIDDEN, DEAD, INACTIVE }

const LAYER_PLAYER := 4
const ANIM_DISTANCE := 90.0
const FIRE_FEAR := 0.5  # 모닥불 온기가 이보다 센 곳에는 늑대·곰이 다가가지 않는다
const PACK_SHARE := 40.0  # 무리가 사냥감을 함께 쫓는 거리
const ZOMBIE_NEAR := 9.0
const GIVE_UP_SEC := 14.0
const ANGRY_SEC := 20.0
const SATED_SEC := 240.0
const PACK_BROKEN_SEC := 60.0
const CIRCLE := 4.2  # 차례를 기다리는 늑대가 도는 거리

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

var _player: Node3D
var _hitbox: AnimalBody
var _shapes: Array[CollisionShape3D] = []
var _rider_shape: CollisionShape3D
var _model: Node3D
var _mesh: MeshInstance3D
var _made_model := ""
var _think_left := 0.0
var _state_time := 0.0
var _rest_left := 0.0
var _eating := false
var _goal := Vector3.ZERO
var _speed := 0.0
var _yaw_to := 0.0
var _threat := Vector3.ZERO
var _flee_left := 0.0
var _warned := 0.0
var _angry := 0.0
var _shy := 0.0  # 플레이어를 쫓지 않는 남은 시간(포기했거나 불이 무서움)
var _sated := 0.0
var _lost := 0.0
var _stuck := 0.0
var _howled := false
var _laid := false
var _was_after_player := false
var _company := 0  # 함께 덤빈 무리의 수
var _attack_left := 0.0
var _bite_left := -1.0
var _dodge_left := 0.0
var _voice_left := 0.0
var _step_dist := 0.0
var _oneshot := ""
var _anim_accum := 0.0
var _anim_tick := 0
var _pitch := 0.0
var _dist := 0.0
var _shadow_on := false
var _fur_on := ""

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
	refresh_model()
	_hitbox.position = Vector3(0, float(cfg["hit"]["y"]), 0)
	_set_enabled(true)
	_rest(_rng.randf_range(1.0, 6.0))


func deactivate() -> void:
	if ride != null:
		ride.dismount()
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


## 모델을 맞춘다. 말은 안장을 얹으면 안장 있는 모델로 바뀐다.
func refresh_model() -> void:
	var want := model_id + (str(cfg["saddled_suffix"]) if ride != null and ride.saddled else "")
	if want != _made_model:
		_clear_arrows()
		if _model != null:
			visual.remove_child(_model)
			_model.free()
		_model = null
		_anim = null
		_skel = null
		var m := Beasts.make(want, float(cfg.get("size", 1.0)))
		if m.is_empty():
			return
		_made_model = want
		_model = m["root"]
		visual.add_child(_model)
		_mesh = m["mesh"]
		_anim = m["player"]
		_skel = m["skeleton"]
		_head_bone = _skel.find_bone("Head")
		_shadow_on = false
		_fur_on = ""
	if _anim != null:
		_anim.stop()
		_play("idle", 0.0)
		_anim.seek(_rng.randf() * 2.0, true)


## 그림자와 털은 가까운 몇 마리만(AnimalSystem이 정한다). fur = 품질 단계, 빈 문자열이면 끔.
func set_detail(shadow: bool, fur: String) -> void:
	if _mesh == null:
		return
	if shadow != _shadow_on:
		_shadow_on = shadow
		_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if shadow else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if fur != _fur_on:
		_fur_on = fur
		_mesh.material_overlay = Beasts.fur_material(model_id, fur) if fur != "" else null


# ---------------------------------------------------------------- 맞기

## 좀비가 물 때 부른다(사람과 같은 이름).
func apply_damage(amount: float, _bleed := false, _infect := false, _hit := "") -> void:
	take_damage(amount, _nearest_zombie(3.5))


## 좀비보다 앞으로 긴 몸이라 높이만 보면 등에 맞은 것도 머리가 된다 → 머리 뼈 둘레로 본다.
func is_head_hit(pos: Vector3) -> bool:
	if _skel == null or _head_bone < 0:
		return false
	return (_skel.global_transform * _skel.get_bone_global_pose(_head_bone).origin).distance_to(pos) < float(cfg["head_radius"])


func _on_wounded(_amount: float, source: Node3D) -> void:
	_voice("hurt")
	if _bite_left < 0.0 and state != State.RIDDEN:
		_start_oneshot("hit")
	if is_ridden():
		return
	var from := source.global_position if source != null else global_position - _hit_dir() * 3.0
	if not is_predator() or not source is Node3D or source is StructurePiece or health < max_health * float(cfg.get("flee_health", 0.0)):
		flee(from, 9.0)
		if is_predator():
			_shake_pack()
		return
	_angry = ANGRY_SEC
	_shy = 0.0
	_hunt(source)
	_share_prey()


func _hit_dir() -> Vector3:
	var d := Vector3(_hit_impulse.x, 0, _hit_impulse.z)
	return d.normalized() if d.length() > 0.01 else -global_transform.basis.z


func _die() -> void:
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
	corpse_left = float(AnimalDB.cfg()["butcher"]["corpse_sec"])
	_hitbox.position = Vector3(0, float(cfg["hit"]["radius"]) * 1.2, 0)
	_laid = false
	_bite_left = -1.0
	prey = null
	_oneshot = ""
	_start_oneshot("death")
	_drop_arrows()


## 무리의 절반이 쓰러지거나 크게 다쳐 달아나면 남은 늑대도 겁을 먹고 한동안 덤비지 않는다. 함께 덤빈 수(_company) 기준.
func _shake_pack() -> void:
	if not (cfg.get("attack", {}) as Dictionary).has("together"):
		return
	var most := _company
	var left: Array[Animal] = []
	for a in pack():
		most = maxi(most, a._company)
		if a != self and a.state == State.HUNT and a._was_after_player:
			left.append(a)
	if left.size() * 2 <= most:
		for a in left:
			a.back_off(global_position, PACK_BROKEN_SEC)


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
	return is_dead() or (ride != null and ride.rider == null)


func get_interaction_prompt() -> String:
	var name := AnimalDB.display_name(type_id)
	var p := _get_player()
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
		GameCommands.request_horse(player, self)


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
	Sfx.play("horse_snort", global_position + Vector3.UP * 1.5)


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


## from에서 멀어지는 쪽으로 sec초 달아난다.
func flee(from: Vector3, sec: float) -> void:
	if state in [State.DEAD, State.INACTIVE, State.RIDDEN]:
		return
	_threat = from
	_flee_left = maxf(sec, _flee_left if state == State.FLEE else 0.0)
	if state != State.FLEE:
		_set_state(State.FLEE)
		_voice("scared")
		_oneshot = "" if _oneshot != "death" else _oneshot
		_pick_escape()


## 달아날 곳: 위험에서 가장 멀어지는, 걸을 수 있는 자리.
func _pick_escape() -> void:
	var away := global_position - _threat
	away.y = 0.0
	away = away.normalized() if away.length() > 0.1 else Vector3.FORWARD.rotated(Vector3.UP, _rng.randf() * TAU)
	var reach := 9.0 if cfg["mood"] == "timid" else 24.0
	var best := -INF
	for a: float in [0.0, 0.6, -0.6, 1.3, -1.3]:
		var at := _ground(global_position + away.rotated(Vector3.UP, a + _rng.randf_range(-0.25, 0.25)) * reach)
		var score := at.distance_to(_threat) - absf(a) * 1.5
		if at.distance_to(global_position) > 2.0 and score > best:
			best = score
			_goal = at
	if best == -INF:
		_goal = global_position + away * reach
	nav.set_target(_goal)


## 가장 가까운 걸을 수 있는 자리.
func _ground(p: Vector3) -> Vector3:
	var sys := get_parent() as AnimalSystem
	return sys.ground_at(p) if sys != null else p


func _think_interval() -> float:
	if state in [State.HUNT, State.FLEE, State.WARN]:
		return 0.15
	return 0.3 if _dist < 45.0 else 0.8


func _think(player: Player, dt: float) -> void:
	if state == State.FLEE:
		if nav.finished or global_position.distance_to(_goal) < 1.5:
			if _flee_left > 0.0 and global_position.distance_to(_threat) < 30.0:
				_pick_escape()
			else:
				_calm_down()
		return
	match str(cfg["mood"]):
		"timid":
			_watch_timid(player)
		"steady":
			_watch_steady()
		"hunter":
			_think_hunter(player, dt)
		"warner":
			_think_warner(player, dt)


func _calm_down() -> void:
	_flee_left = 0.0
	if ride == null or not ride.owned:  # 타던 말은 있던 자리로 돌아온다
		home = global_position
	_rest(_rng.randf_range(2.0, 6.0))


func _watch_timid(player: Player) -> void:
	if player != null and not player.stats.dead:
		var r := float(cfg["sight"]) * (0.45 if player.is_crouching else (1.4 if player.is_sprinting else 1.0))
		if player.global_position.distance_to(global_position) < r:
			flee(player.global_position, 2.5)
			return
	var z := _nearest_danger(6.0, 9.0)
	if z != null:
		flee(z.global_position, 3.0)


func _watch_steady() -> void:
	var z := _nearest_danger(7.0, 17.0)
	if z != null:
		flee(z.global_position, 6.0)


## 가까운 좀비나 맹수.
func _nearest_danger(zombie_r: float, beast_r: float) -> Creature:
	var best: Creature = null
	var best_d := INF
	for a in everyone:
		var d := a.global_position.distance_to(global_position)
		if a.is_predator() and d < beast_r and d < best_d:
			best = a
			best_d = d
	var z := _nearest_zombie(minf(zombie_r, best_d))
	return z if z != null else best


func _nearest_zombie(r: float) -> Zombie:
	var best: Zombie = null
	for n in get_tree().get_nodes_in_group("zombies"):
		var z := n as Zombie
		if z == null or not z.is_active() or z.is_dead():
			continue
		var d := z.global_position.distance_to(global_position)
		if d < r:
			r = d
			best = z
	return best


## 플레이어가 보이는가(웅크리면 가까이까지 모른다).
func notices(p: Player, dist: float) -> bool:
	var r := sight_range()
	if p.is_crouching:
		r *= 0.5
	r *= p.flashlight.exposure()
	if dist > r:
		return false
	if dist > r * 0.45:
		var to := p.global_position - global_position
		to.y = 0.0
		if rad_to_deg((-global_transform.basis.z).angle_to(to)) > 105.0:
			return false
	return _clear_view(p.get_eye_position())


func sight_range() -> float:
	return float(cfg.get("night_sight", cfg["sight"])) if WorldTime.is_night() else float(cfg["sight"])


func _clear_view(at: Vector3) -> bool:
	var q := PhysicsRayQueryParameters3D.create(global_position + Vector3.UP * float(cfg["eye"]), at, LAYER_WORLD | LAYER_STRUCTURE)
	return get_world_3d().direct_space_state.intersect_ray(q).is_empty()


## 다가가지 않는 곳: 안전 거점과 타오르는 모닥불 곁.
func _off_limits(at: Vector3) -> bool:
	var sys := get_parent() as AnimalSystem
	return sys != null and sys.is_off_limits(at)


func pack() -> Array[Animal]:
	var out: Array[Animal] = []
	for a in everyone:
		if a.herd == herd and a.type_id == type_id and a.global_position.distance_to(global_position) < PACK_SHARE:
			out.append(a)
	return out


func _share_prey() -> void:
	for a in pack():
		if a != self and a.prey == null and a._shy <= 0.0 and a.state != State.FLEE:
			a._angry = maxf(a._angry, _angry)
			a._howled = true
			a._hunt(_get_player() if _was_after_player else prey)


## 사냥감 정하기. 탄 사람은 말을 노린다.
func _hunt(target: Node3D) -> void:
	if target == self or target == null:
		return
	_was_after_player = target is Player
	if _was_after_player and (target as Player).mount != null:
		target = (target as Player).mount
	if target != prey:
		_lost = 0.0
	prey = target
	if state != State.HUNT:
		_set_state(State.HUNT)
		_company = maxi(_company, pack().size())
		_goal = target.global_position
		nav.set_target(_goal)
		_voice("angry")


static func _alive(n: Node3D) -> bool:
	if n == null or not is_instance_valid(n) or not n.is_inside_tree():
		return false
	if n is Player:
		return not (n as Player).stats.dead
	return n is Creature and (n as Creature).is_active() and not (n as Creature).is_dead()


func _think_hunter(player: Player, dt: float) -> void:
	if state == State.HUNT:
		_chase(dt)
		return
	if player != null and not player.stats.dead and _shy <= 0.0 and not _off_limits(player.global_position):
		var d := player.global_position.distance_to(global_position)
		if (_angry > 0.0 or WorldTime.is_night() or d < float(cfg["alone_range"]) or pack().size() >= 2) and notices(player, d):
			_hunt(player)
			if not _howled and d > 11.0:
				call_out()
			_howled = true
			_share_prey()
			return
	var z := _nearest_zombie(ZOMBIE_NEAR)
	if z != null:
		_hunt(z)
		_share_prey()
		return
	if _sated > 0.0:
		return
	for a in everyone:
		if (cfg["hunts"] as Array).has(a.type_id) and not a.is_ridden() and not (a.ride != null and a.ride.owned) and a.global_position.distance_to(global_position) < 22.0 and _clear_view(a.global_position + Vector3.UP * a.aim_height()):
			_hunt(a)
			_share_prey()
			return


func _think_warner(player: Player, dt: float) -> void:
	if state == State.HUNT:
		_chase(dt)
		return
	var z := _nearest_zombie(ZOMBIE_NEAR)
	if z != null:
		_hunt(z)
		return
	var d := player.global_position.distance_to(global_position) if player != null else INF
	if player == null or player.stats.dead or _shy > 0.0 or _off_limits(player.global_position) or not notices(player, d):
		_warned = maxf(0.0, _warned - dt * 0.5)
		if state == State.WARN and _oneshot != "call":
			_rest(3.0)
		return
	if state != State.WARN:
		_set_state(State.WARN)
		_speed = 0.0
		nav.reset()
		_voice("angry")
	_face_to(player.global_position)
	if d < sight_range() * 0.75:
		if not _howled:
			_howled = true
			call_out()
		_warned += dt
	if _oneshot != "call" and (d < float(cfg["charge_range"]) or (_warned > float(cfg["warn_sec"]) and d < float(cfg["charge_range"]) * 1.6)):
		_hunt(player)


func _chase(dt: float) -> void:
	# 탔던 사람이 내리면 말 대신 그 사람을, 올라타면 말을 노린다
	var p := _get_player() as Player
	if _was_after_player and _alive(p):
		_hunt(p)
	if not _alive(prey):
		if prey is Animal and is_instance_valid(prey) and (prey as Animal).is_dead():
			_sated = SATED_SEC
		_stop_hunt(0.0)
		return
	var at := prey.global_position
	var d := at.distance_to(global_position)
	if (prey is Player or (prey is Animal and (prey as Animal).is_ridden())) and _off_limits(at):
		_stop_hunt(GIVE_UP_SEC, true)
		return
	var seen := _clear_view(at + Vector3.UP * (1.2 if prey is Player else 0.6))
	_lost = 0.0 if seen else _lost + dt
	if d > float(cfg["lose_range"]) or _lost > float(cfg["lose_sec"]):
		_stop_hunt(3.0)
		return
	if d > float(cfg["attack"]["range"]) + 0.7 and nav.finished:  # 바위나 지붕 위라 닿을 수 없다
		_stuck += dt
		if _stuck > 2.5:
			_stop_hunt(GIVE_UP_SEC, true)
			return
	elif _speed == 0.0 or not nav.finished:
		_stuck = 0.0
	if _dodge_left <= 0.0 and _lost < 1.5:  # 놓치면 마지막으로 본 곳까지 간다
		_goal = at
		nav.set_target(_goal)


## 쫓기를 그만둔다. shy초 동안 플레이어를 다시 쫓지 않는다.
func _stop_hunt(shy: float, away := false) -> void:
	var from := prey.global_position if prey != null and is_instance_valid(prey) else global_position
	prey = null
	_shy = maxf(_shy, shy)
	_warned = 0.0
	_howled = false
	_bite_left = -1.0
	_dodge_left = 0.0
	if away:
		flee(from, 5.0)
	else:
		home = global_position
		_rest(2.0)


## 플레이어가 침대에서 깨어날 때: 곁에 있던 사나운 짐승은 물러나 shy초 동안 다시 덤비지 않는다.
func back_off(from: Vector3, shy: float) -> void:
	if is_target() and state != State.RIDDEN:
		_stop_hunt(shy)
		flee(from, 6.0)


## 울기(늑대)·일어서서 포효(곰). 그동안은 제자리.
func call_out() -> void:
	if not cfg.has("call"):
		return
	_oneshot = ""
	_start_oneshot("call")
	Sfx.play(str(cfg["call"]["sound"]), global_position + Vector3.UP)


## 큰 소리(총소리)에 놀란다.
func hear(pos: Vector3, radius: float) -> void:
	var k := float(cfg["hearing"])
	if k <= 0.0 or radius < 18.0 or state in [State.FLEE, State.RIDDEN, State.DEAD, State.INACTIVE]:
		return
	if global_position.distance_to(pos) < radius * k:
		flee(pos, 5.0)


# ---------------------------------------------------------------- 매 프레임

func _get_player() -> Node3D:
	if _player == null or not is_instance_valid(_player):
		_player = get_tree().get_first_node_in_group("player")
	return _player


func _physics_process(delta: float) -> void:
	var player := _get_player() as Player
	_dist = global_position.distance_to(player.global_position) if player != null else 1e9
	if state == State.DEAD:
		corpse_left -= delta
		_fall(delta)
		_tilt(delta)
		_animate(delta, 0.0)
		if not _laid and (_anim == null or not _anim.is_playing()):
			_lay_hitbox()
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
		_tilt(delta)
		_footsteps(delta, absf(ride.v))
		_animate(delta, ride.v)
		return
	if ride != null:
		ride.rest(delta, state == State.REST and _eating)
	if stun_left > 0.0:
		stun_left -= delta
		_fall(delta)
		return
	_think_left -= delta
	if _think_left <= 0.0:
		var every := _think_interval() * _rng.randf_range(0.85, 1.15)
		_think_left = every
		_think(player, every)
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
	_animate(delta, pace)
	_tilt(delta)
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
	if not _alive(prey):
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
		_start_oneshot("attack")
		Sfx.play(str(a["sound"]), global_position + Vector3.UP * float(cfg["eye"]))


## 무리가 한 사람을 한꺼번에 물지 않는다: attack.together마리까지만 붙고, 나머지는 둘레를 돌며 차례를 기다린다.
func _waits_turn() -> bool:
	var most := int(cfg["attack"].get("together", 0))
	if most <= 0 or not (prey is Player or (prey is Animal and (prey as Animal).is_ridden())):
		return false
	var mine := prey.global_position.distance_squared_to(global_position)
	var ahead := 0
	for a in pack():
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
		Sfx.play(s, global_position + Vector3.UP * float(cfg["eye"]))


func _footsteps(delta: float, pace: float) -> void:
	if type_id != "horse" or not is_on_floor() or pace < 0.3 or _dist > 60.0:
		return
	_step_dist += pace * delta
	var stride := 0.75 if pace < 2.6 else (1.25 if pace < 6.5 else 2.4)
	if _step_dist >= stride:
		_step_dist = fmod(_step_dist, stride)
		Sfx.play("hoof" if pace < 6.5 else "hoof_gallop", global_position, 0.0 if pace > 2.6 else -5.0)


## 비탈에서는 몸을 땅의 기울기에 맞춘다.
func _tilt(delta: float) -> void:
	var want := 0.0
	if is_on_floor() and _dist < ANIM_DISTANCE:
		var n := get_floor_normal()
		want = clampf(atan2(global_transform.basis.z.dot(n), n.y), -0.6, 0.6)
	_pitch = lerpf(_pitch, want, 1.0 - exp(-9.0 * delta))
	visual.rotation.x = _pitch
	visual.position.y = -absf(tan(_pitch)) * float(cfg["body"].get("front", 0.0))


func _play(action: String, blend := 0.2) -> bool:
	if _anim == null or not _anim.has_animation(action):
		return false
	if String(_anim.current_animation) != action or not _anim.is_playing():
		_anim.play(action, blend)
	return true


func _start_oneshot(action: String) -> void:
	if _oneshot == "death" or (action == "hit" and _oneshot != ""):
		return
	if _anim == null or not _anim.has_animation(action):
		return
	_oneshot = action
	_anim.stop(true)
	_anim.speed_scale = 1.0
	_anim.play(action, 0.12)


## 지금 재생 중인 동작(시험용).
func current_action() -> String:
	return _oneshot if _oneshot != "" else (String(_anim.assigned_animation) if _anim != null else "")


## 속도에 맞는 걸음을 고른다. 멀수록 드물게 갱신한다.
func _animate(delta: float, pace: float) -> void:
	if _anim == null:
		return
	if _oneshot != "":
		if not _anim.is_playing():
			if _oneshot == "death":
				return
			_oneshot = ""
	_anim_accum += delta
	_anim_tick += 1
	var every := 1 if _dist < 16.0 else (2 if _dist < 35.0 else (4 if _dist < ANIM_DISTANCE else 12))
	if (_anim_tick + get_index()) % every != 0 and _oneshot != "death":
		return
	if _oneshot == "":
		var gait := _gait(absf(pace))
		_play(gait, 0.25)
		_anim.speed_scale = 1.0
		if gait not in ["idle", "eat"]:
			_anim.speed_scale = clampf(absf(pace) / float(cfg[gait + "_ref"]), 0.5, 2.2) * (-1.0 if pace < 0.0 else 1.0)
	_anim.advance(_anim_accum)
	_anim_accum = 0.0


func _gait(pace: float) -> String:
	if pace < 0.12:
		return "eat" if state == State.REST and _eating else "idle"
	var walk := float(cfg["walk_ref"])
	var run := float(cfg["run_ref"])
	if not cfg.has("trot_ref"):
		return "walk" if pace < (walk + run) * 0.45 else "run"
	var trot := float(cfg["trot_ref"])
	if pace < (walk + trot) * 0.5:
		return "walk"
	return "trot" if pace < trot + (run - trot) * 0.36 else "run"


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
	if not lodged.is_empty():
		d["arrows"] = lodged.duplicate()
	return d


func load_state(d: Dictionary) -> void:
	health = clampf(float(d.get("health", max_health)), 1.0, max_health)
	rotation.y = float(d.get("yaw", 0.0))
	_yaw_to = rotation.y
	if ride != null:
		ride.load_from(d)
		refresh_model()
	var arrows: Variant = d.get("arrows")
	if arrows is Dictionary:
		for id: String in arrows:
			if not ItemDB.get_arrow(id).is_empty():
				lodged[id] = maxi(0, int(arrows[id]))
	if bool(d.get("dead", false)):
		var left: Variant = d.get("taken")
		health = 0.0
		lodged.clear()
		_die()
		cuts_left = clampi(int(d.get("cuts", cuts_left)), 1, int(cfg["cuts"]))
		corpse_left = float(d.get("corpse", corpse_left))
		if left is Dictionary:
			for id: String in left:
				taken[id] = float(left[id])
		if _anim != null:
			_anim.advance(10.0)  # 이미 누워 있는 자세로
			_lay_hitbox()
