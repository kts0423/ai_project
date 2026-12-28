## 전투 동료의 눈에 보이는 몸이 하는 일: 앞서가는 사람을 따라가고, 표적을 골라 싸우고, 스스로 치료하고, 차를 함께 탄다.
## 규칙(명령·끼니·쓰러짐)은 SettlerCrew, 총과 근접 무기는 SettlerArms, 길 가기는 SettlerRoute가 맡는다.
class_name SettlerEscort
extends RefCounted

const GOAL_STEP := 1.5  # 앞사람이 이만큼 움직여야 갈 곳을 고친다(문 앞에서 처음부터 다시 하지 않게)
const SIDE := 1.1  # 둘이 따라갈 때 옆으로 벌리는 거리
const BOARD_NEAR := 14.0
const BOARD_REACH := 2.6
const WADE_REACH := 7.0  # 물에 뜬 배는 더 못 다가가는 물가에서 이만큼 건너 올라탄다
const WADE_WAIT := 0.7
const HAIL := 30.0  # 배가 떠나지 않았으면 이만큼 떨어져 있어도 물가로 온다
const LOST_SEC := 7.0  # 이만큼 오래 처져 있으면 안 보이는 발자취로 옮긴다
const HIT_MEMORY := 5.0
const HURT_MEMORY := 5.0
const STICK_SEC := 2.5
const BACK_STEP := 3.5
const SEAT_DROP := 1.22  # 앉은 눈에서 발까지(work_sit)

var me: SettlerBody
var arms: SettlerArms
var riding: Vehicle = null
var crouched := false

var _look_left := 0.0
var _calm_for := 10.0  # 적이 안 보인 지
var _seen_for := 0.0  # 지금 표적을 이어서 본 지
var _heal_left := 0.0
var _behind := 0.0
var _goal := Vector3.INF
var _back := Vector3.INF
var _back_left := 0.0
var _hurt_by: Creature = null
var _hurt_left := 0.0
var _running := false
var _halted := 0.0  # 타러 가다가 더 못 다가간 지
var _shore_left := 0.0


func _init(o: SettlerBody) -> void:
	me = o
	arms = SettlerArms.new(o)


static func _c(key: String) -> float:
	return SettlerDB.num("escort", key)


func is_calm() -> bool:
	return me.foe == null and _calm_for > 3.0


func is_healing() -> bool:
	return _heal_left > 0.0


## 하던 일을 멈춘다(명령이 바뀜, 기지에서 쉼).
func stop() -> void:
	get_off()
	me.foe = null
	_heal_left = 0.0
	_goal = Vector3.INF
	crouched = false
	me.route.stop_walking()


func on_hurt(by: Creature) -> void:
	_heal_left = 0.0
	if is_instance_valid(_hurt_by) and not _hurt_by.is_dead() and _hurt_left > HURT_MEMORY - STICK_SEC:
		return  # 둘에게 번갈아 물려도 하나씩 상대한다
	if by != null and not SettlerArms.is_friend(by):
		_hurt_by = by
		_hurt_left = HURT_MEMORY
		_look_left = 0.0


# ---------------------------------------------------------------- 매 프레임

func tick(delta: float) -> void:
	arms.tick(delta)
	_hurt_left -= delta
	var lead := SettlerCrew.leader_of(me.who)
	if riding != null:
		_ride_along(lead)
		return
	if me.who.parting > 0.0:
		_leave(delta)
		return
	_look_left -= delta
	if _look_left <= 0.0:
		_look_left = _c("scan")
		_choose_foe(lead)
	_calm_for = 0.0 if me.foe != null else _calm_for + delta
	crouched = lead != null and lead.is_crouching and lead.global_position.distance_to(me.global_position) < 20.0
	me.who.mood = ""
	if me.foe != null:
		_heal_left = 0.0
		_fight(lead, delta)
	elif _wants_medicine(delta):
		me.route.stop_walking()
	elif me.who.order == "stay":
		_hold_post()
	elif lead != null:
		_follow(lead, delta)
	else:
		me.route.stop_walking()
	if me.foe == null:
		arms.rest()
	me.route.move(delta)
	me.who.pos = me.global_position


## 기지로 떠난다: 집 쪽으로 걸어가다 아무도 안 보면 사라진다(SettlerCrew.tick).
func _leave(delta: float) -> void:
	me.foe = null
	if _goal == Vector3.INF or me.global_position.distance_to(_goal) < 3.0:
		var out := me.who.home - me.global_position
		out.y = 0.0
		_goal = me.global_position + out.normalized() * minf(30.0, out.length())
	me.route.walk_to(_goal, _c("walk_speed"))
	me.route.move(delta)
	me.who.pos = me.global_position


# ---------------------------------------------------------------- 따라가기

func _hold_post() -> void:
	if me.who.post.distance_to(me.global_position) > (1.5 if me._speed > 0.0 else 3.0):
		me.route.walk_to(me.who.post, _c("walk_speed"))
	else:
		me.route.stop_walking()


func _follow(lead: Player, delta: float) -> void:
	var car := lead.seat.driving
	if car != null and _board(car, delta):
		return
	var to := lead.global_position
	var far := to.distance_to(me.global_position)
	var wait := ""
	if lead.stats.dead:
		wait = "여기서 기다리는 중"
	elif lead.water.swimming or car is Boat:
		wait = "물가에서 기다리는 중"
	elif car is Heli and (car as Heli).is_flying():
		wait = "헬기가 내려오기를 기다리는 중"
	elif MovingFloor.under(lead) != MovingFloor.NONE:
		wait = "내리기를 기다리는 중"
	if wait != "":
		me.who.mood = wait
		me.route.stop_walking()
		return
	_mind_distance(lead, far, delta)
	var near := far < _c("near") and absf(to.y - me.global_position.y) < 1.6
	var closed := far < _c("far") and absf(to.y - me.global_position.y) < 1.6 and me._speed == 0.0
	if near or closed:
		_goal = Vector3.INF
		me.route.stop_walking()
		_running = false
		return
	var busy := me._door != null or not me._climb.is_empty()
	if _goal == Vector3.INF or not busy and _goal.distance_to(_spot_by(lead)) > GOAL_STEP:
		_goal = _spot_by(lead)
	_running = far > _c("hurry") or _running and far > _c("far") or lead.is_sprinting
	var speed := _c("run_speed") if _running else (_c("crouch_speed") if crouched and far < 6.0 else _c("walk_speed"))
	me.route.walk_to(_goal, speed, 0.9)


## 앞사람의 뒤쪽 옆자리. 거기에 길찾기 바닥이 없으면 앞사람의 발밑.
func _spot_by(lead: Player) -> Vector3:
	var to := lead.global_position
	if to.distance_to(me.global_position) > _c("hurry"):
		return to
	var mates := SettlerCrew.mates(me.sys, lead)
	var side := SIDE if mates.find(me.who) % 2 == 0 else -SIDE
	var at := to + Basis(Vector3.UP, lead.rotation.y) * Vector3(side, 0.0, _c("near") * 0.7)
	var map := me.get_world_3d().navigation_map
	if NavigationServer3D.map_get_iteration_id(map) > 0:
		var on := NavigationServer3D.map_get_closest_point(map, at)
		if Vector2(on.x - at.x, on.z - at.z).length() > 0.4 or absf(on.y - at.y) > 1.2:
			return to
	return at


## 너무 처졌거나 길이 막혔으면 아무도 안 보는 때에 앞사람의 발자취로 옮긴다.
func _mind_distance(lead: Player, far: float, delta: float) -> void:
	var stuck := far > 9.0 and me.route.is_cut() and me._door == null and me._climb.is_empty()
	_behind = _behind + delta * (2.0 if far > _c("lost") else 1.0) if stuck or far > 20.0 else maxf(0.0, _behind - delta * 2.0)
	if _behind < LOST_SEC or not lead.is_on_floor() or SettlerCrew.is_seen(me.sys, me.global_position):
		return
	var at := SettlerCrew.hidden_crumb(me.sys, lead)
	if at == Vector3.INF or at.distance_to(lead.global_position) > far - 4.0:
		return
	_behind = 0.0
	_goal = Vector3.INF
	me.hops += 1
	me.route.snap_to(at)


# ---------------------------------------------------------------- 함께 타기

## 앞사람이 탄 차에 빈 옆자리가 있고 가까우면 가서 탄다. 타러 가는 중이면 true.
func _board(car: Vehicle, delta: float) -> bool:
	var at := car.crew.find(null, 1)
	var door := car.closest_point(me.global_position)
	var far := door.distance_to(me.global_position)
	if at < 1 or far > (HAIL if car is Boat else BOARD_NEAR) or car.pace().length() > 4.0:
		return false
	_halted = _halted + delta if Vector2(me.velocity.x, me.velocity.z).length() < 0.3 else 0.0
	if far < BOARD_REACH or car is Boat and far < WADE_REACH and _halted > WADE_WAIT:
		_halted = 0.0
		riding = car
		car.crew[at] = me
		me.collision_layer = 0
		me.route.stop_walking()
		_ride_along(SettlerCrew.leader_of(me.who))
		return true
	_behind = maxf(0.0, _behind - delta)
	if _goal == Vector3.INF or _goal.distance_to(door) > GOAL_STEP:
		_goal = door
	me.route.walk_to(_goal, _c("run_speed"), 0.5)
	return true


func _ride_along(lead: Player) -> void:
	var gone := not is_instance_valid(riding) or not riding.is_inside_tree()
	var at := riding.crew.find(me) if not gone else -1
	if at < 0 or lead == null or me.who.is_down():
		get_off()
		return
	var parted := lead.seat.driving != riding or me.who.order != "follow"
	if parted and (not riding is Boat or _can_step_ashore()):
		get_off()
		return
	me.foe = null
	me.velocity = Vector3.ZERO
	me.who.mood = "배에서 기다리는 중" if parted else "함께 타고 가는 중"
	var b := riding.global_transform.basis.orthonormalized() * Basis(Vector3.UP, PI)
	me.global_transform = Transform3D(b, riding.eye_point(at) - b.y * SEAT_DROP)
	me.who.pos = me.global_position
	me._animate(me.get_physics_process_delta_time(), 0.0)
	if parted:
		_swim_after(lead)


## 배 옆에 발이 닿는 곳이 있는가(깊은 물에는 내리지 않는다).
func _can_step_ashore() -> bool:
	_shore_left -= me.get_physics_process_delta_time()
	if _shore_left > 0.0:
		return false
	_shore_left = 0.5
	return (riding as Boat).has_footing(me.get_rid())


## 앞사람이 배를 두고 헤엄쳐 뭍에 올랐으면, 아무도 안 볼 때 그 발자취로 따라 나온다.
func _swim_after(lead: Player) -> void:
	var ashore := me.who.order == "follow" and lead.is_on_floor() and not lead.stats.dead and lead.seat.driving == null and lead.global_position.distance_to(me.global_position) > 9.0
	_behind = _behind + me.get_physics_process_delta_time() if ashore else 0.0
	if _behind < LOST_SEC or SettlerCrew.is_seen(me.sys, me.global_position):
		return
	var at := SettlerCrew.hidden_crumb(me.sys, lead)
	if at == Vector3.INF:
		return
	_behind = 0.0
	get_off()
	me.hops += 1
	me.route.snap_to(at)


func get_off() -> void:
	if riding == null:
		return
	var car := riding
	riding = null
	me.collision_layer = Creature.LAYER_BODY
	var yaw := me.global_rotation.y
	if is_instance_valid(car) and car.is_inside_tree():
		var at := car.crew.find(me)
		if at >= 0:
			car.crew[at] = null
		me.global_position = car._landing(me)
	me.global_basis = Basis(Vector3.UP, yaw)
	me.velocity = Vector3.ZERO
	me.nav.reset()
	_goal = Vector3.INF
	if me.who.order == "stay":
		me.who.post = me.global_position


# ---------------------------------------------------------------- 표적 고르기

## 상대의 급한 정도(m로 친 거리. 작을수록 먼저). 상대하지 않을 것이면 INF.
func _urgency(c: Creature, lead: Player, quiet: bool) -> float:
	var d := c.global_position.distance_to(me.global_position)
	if d > _c("aware") or not c.is_active() or c.is_dead():
		return INF
	if lead != null and me.who.order == "follow" and c.global_position.distance_to(lead.global_position) > _c("aware"):
		return INF
	var score := d
	var hot := false
	if c is Zombie:
		hot = (c as Zombie).state in [Zombie.State.CHASE, Zombie.State.ATTACK] and _minds_us(c)
	elif c is Animal:
		var a := c as Animal
		hot = a.is_predator() and a.state == Animal.State.HUNT
		if not a.is_predator():
			return INF
	elif c is Scientist:
		if (c as Scientist).is_ally():
			return INF
		hot = (c as Scientist).state == Scientist.State.COMBAT
	if hot:
		score -= 14.0
	if c == _hurt_by and _hurt_left > 0.0:
		hot = true
		score -= 22.0
	if is_instance_valid(c.struck_by) and c.struck_by is Player and Engine.get_physics_frames() - c.struck_at < HIT_MEMORY * Engine.physics_ticks_per_second:
		hot = true
		score -= 18.0
	if not hot and (quiet or c is Scientist or d > _c("calm")):
		return INF
	return score


## 쫓는 상대가 사람 쪽인가: 멀리서 다른 것과 싸우는 좀비에게 끼어들지 않는다.
func _minds_us(z: Zombie) -> bool:
	return z.prey == null or z.prey is Player or z.prey is SettlerBody


func _choose_foe(lead: Player) -> void:
	var was := me.foe
	me.foe = null
	if me.who.is_down():
		return
	var quiet := me.who.quiet or lead != null and lead.is_crouching
	var gun := me.who.bag.inputs.keys().any(func(id: String) -> bool: return SettlerArms.is_firearm(id) and SettlerArms.rounds_left(me.who, id) > 0)
	var list: Array = []
	for c: Creature in _around():
		var u := _urgency(c, lead, quiet)
		if u == INF or c == me._given_up and me._given_up_left > 0.0 and u > 3.0:
			continue
		var d := c.global_position.distance_to(me.global_position)
		if not gun and (d > _c("melee_sight") or c is Zombie and (c as Zombie).special_kind() == "explode"):
			continue
		list.append([u - (4.0 if c == was else 0.0), c])
	list.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
	for e: Array in list.slice(0, 6):  # 급한 것부터 보이는지 살핀다
		if me._clear_shot(e[1]):
			me.foe = e[1]
			break
	if me.foe != was:  # 여럿이 번갈아 달려들어도 겨누기를 처음부터 다시 하지 않는다
		_seen_for = 0.0 if was == null or me.foe == null else minf(_seen_for, _c("settle") * 0.6)
		_back = Vector3.INF


func _around() -> Array:
	var out: Array = me.get_tree().get_nodes_in_group("zombies").filter(func(n: Node) -> bool: return n is Zombie)
	out.append_array(Animal.everyone)
	out.append_array(Scientist.everyone)
	return out


# ---------------------------------------------------------------- 싸우기

func _fight(lead: Player, delta: float) -> void:
	var foe := me.foe
	if not is_instance_valid(foe) or foe.is_dead() or not foe.is_active():
		me.foe = null
		_look_left = 0.0
		return
	me._face = foe.global_position
	_seen_for += delta
	var far := foe.global_position.distance_to(me.global_position)
	var tied := me.who.post if me.who.order == "stay" or lead == null else lead.global_position
	var strayed := tied.distance_to(me.global_position) > _c("leash")
	arms.pick(far)
	if arms.has_gun():
		if strayed and me.who.order == "follow":
			_walk_fighting(tied, _c("run_speed") if far > 8.0 or tied.distance_to(me.global_position) > _c("leash") * 1.5 else _c("walk_speed"))
		elif far < _c("keep") and not foe is Scientist:
			_back_off(foe, delta)
		else:
			me.route.stop_walking()
		if _seen_for > _c("settle") and me._facing(foe.global_position) < 0.25 and me._clear_shot(foe):
			arms.shoot(foe, 1.0 if me._speed == 0.0 else 1.5)
		return
	var reach := float(arms.blade()["range"]) - 0.1 + foe.body_radius() * 0.5
	if far <= reach:
		me.route.stop_walking()
		if arms.cool <= 0.0 and me._facing(foe.global_position) < 0.7:
			arms.strike(foe)
	elif strayed and foe.global_position.distance_to(tied) > _c("leash"):
		me._given_up = foe
		me._given_up_left = 4.0
		me.foe = null
	else:
		me.route.walk_to(foe.global_position, _c("run_speed") * 0.8)


func _walk_fighting(to: Vector3, speed: float) -> void:
	if _goal == Vector3.INF or _goal.distance_to(to) > GOAL_STEP:
		_goal = to
	me.route.walk_to(_goal, speed)


## 달라붙는 것에게서 쏘면서 물러난다. 물러날 곳이 없으면 버틴다.
func _back_off(foe: Creature, delta: float) -> void:
	_back_left -= delta
	if _back == Vector3.INF or _back_left <= 0.0 or _back.distance_to(me.global_position) < 0.7:
		_back_left = 1.2
		_back = _way_back(foe)
	if _back == Vector3.INF:
		me.route.stop_walking()
	else:
		me.route.walk_to(_back, _c("walk_speed"), 0.4)


func _way_back(foe: Creature) -> Vector3:
	var map := me.get_world_3d().navigation_map
	if NavigationServer3D.map_get_iteration_id(map) == 0:
		return Vector3.INF
	var away := me.global_position - foe.global_position
	away.y = 0.0
	away = away.normalized() if away.length() > 0.1 else Vector3.BACK
	for turn: float in [0.0, 0.7, -0.7, 1.3, -1.3]:
		var at := me.global_position + away.rotated(Vector3.UP, turn) * BACK_STEP
		var on := NavigationServer3D.map_get_closest_point(map, at)
		if Vector2(on.x - at.x, on.z - at.z).length() < 0.5 and absf(on.y - me.global_position.y) < 1.5 and me.route._in_sight(Vector3(at.x, me.global_position.y, at.z)):
			return on
	return Vector3.INF


# ---------------------------------------------------------------- 치료

## 다쳤고 잠잠하면 멈춰 서서 짐의 붕대를 감는다. 감는 중이면 true.
func _wants_medicine(delta: float) -> bool:
	if _heal_left > 0.0:
		_heal_left -= delta
		if _heal_left <= 0.0:
			SettlerCrew.use_medicine(me.sys, me.who)
		return _heal_left > 0.0
	if _calm_for < 2.0 or me.who.health > SettlerDB.num("health", "max") * _c("heal_below") or not SettlerCrew.has_medicine(me.who):
		return false
	_heal_left = _c("heal_sec")
	Net.world.sound("wrap_bandage", me.global_position + Vector3.UP)
	return true


# ---------------------------------------------------------------- 모습

## 지금 보일 동작(SettlerBody.ANIMS).
func pose(speed: float) -> String:
	if riding != null:
		return "sit"
	if me.who.is_fallen():
		return "downed"
	if _heal_left > 0.0:
		return "low"
	var kind := ""
	if arms.has_gun():
		kind = "p_" if PersonView.hold_of(arms.held) == "pistol" else "r_"
	if speed > 3.2:
		return kind + "run"
	if speed > 0.1:
		return {"": "walk", "p_": "aim_walk", "r_": "r_walk"}[kind]
	if arms.is_reloading() and kind != "":
		return kind + "reload"
	if crouched:
		return kind + "crouch" if kind != "" else "low"
	return {"": "idle", "p_": "aim" if me.foe != null else "idle", "r_": "r_idle"}[kind]


func in_hand() -> String:
	return "" if riding != null or me.who.is_fallen() or _heal_left > 0.0 else arms.held
