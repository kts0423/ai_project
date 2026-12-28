## 과학자의 총: 끊어 쏘기·흩어짐·재장전과 맞은 자리.
class_name ScientistRifle
extends RefCounted

static var shown := 0  ## 이 화면에서 난 총소리의 수(점검용)
var me: Scientist

const SHOT_MASK := Creature.LAYER_WORLD | Scientist.LAYER_PLAYER | Creature.LAYER_BODY | Creature.LAYER_STRUCTURE | ZombieHitbox.LAYER
const NEAR_MISS := 1.3  # 총알이 머리에서 이 안으로 지나가면 휙 소리
const FLASH_SEC := 0.05
var _burst_left := 0
var _blind := false
var _flash_left := 0.0


func _init(o: Scientist) -> void:
	me = o


func start_burst(blind: bool) -> void:
	_blind = blind
	_burst_left = me._rng.randi_range(int(me.gun["burst"][0]), int(me.gun["burst"][1]))
	me._set_act(Scientist.Act.FIRE)


func fire_at_player(p: Player, _delta: float) -> void:
	me.crouched = false
	if _burst_left <= 0 or me.mag <= 0 or p == null or p.stats.dead or me.act_time > 4.0:
		_end_burst()
		return
	if me._cool > 0.0 or me._off_axis(me.squad.last_seen) > 12.0:
		return
	if not me.sees_player and not _blind:
		_end_burst()
		return
	var aim := me.squad.last_seen + Vector3.UP * Scientist.CHEST if not me.sees_player else me._aim_at
	_burst_left -= 1
	if not shoot(aim, spread_deg(p), p, p if me.sees_player else null):
		_end_burst()  # 동료가 사선에 있다


func _end_burst() -> void:
	me.squad.give_turn(me)
	me._bursts += 1
	var rest := me._rng.randf_range(float(me.gun["rest"][0]), float(me.gun["rest"][1]))
	if me.spot.is_empty():
		me._set_act(Scientist.Act.NONE, rest * 0.6)
	elif me._bursts >= 3 and not me.is_fixed():
		me.leave_spot()  # 같은 자리에서 계속 쏘지 않는다
	else:
		me._set_act(Scientist.Act.HIDE, rest)


## 지금 쏘면 얼마나 퍼지는지(도): 막 겨눴을 때, 표적이 빠를 때, 걸으며 쏠 때, 어두울 때 커진다.
func spread_deg(p: Player) -> float:
	var s := float(me.gun["spread_deg"])
	s *= lerpf(ScientistDB.aim("unsettled"), 1.0, clampf(me.tracked_for / ScientistDB.aim("settle_sec"), 0.0, 1.0))
	s *= 1.0 + Vector2(p.velocity.x, p.velocity.z).length() * ScientistDB.aim("per_speed")
	if me._speed > 0.0:
		s *= ScientistDB.aim("moving")
	if Scientist.light_on(p) < 0.9:
		s *= ScientistDB.aim("dark")
	return s


# ---------------------------------------------------------------- 총

func start_reload() -> void:
	if me.reload_left <= 0.0 and me.mag < int(me.gun["magazine"]):
		me.reload_left = float(me.gun["reload"])
		Net.world.sound("reload", me.global_position + Vector3.UP)


func tick_gun(delta: float) -> void:
	me._cool = maxf(0.0, me._cool - delta)
	if me.reload_left > 0.0:
		me.reload_left -= delta
		if me.reload_left <= 0.0:
			me.mag = int(me.gun["magazine"])
	if _flash_left > 0.0:
		_flash_left -= delta
		if _flash_left <= 0.0 and me._flash != null:
			me._flash.visible = false


## 한 발 쏜다. 동료가 사선에 있으면 쏘지 않고 false. p = 곁을 스치면 휙 소리를 들을 사람, mark = 움직임을 내다보고 앞을 겨눌 표적.
func shoot(aim: Vector3, spread: float, p: Player = null, mark: Node3D = null) -> bool:
	var from := me.get_eye_position()
	var speed := float(ItemDB.get_gun(str(me.gun["model"]))["speed"])
	aim = BulletFlight.lead(from, aim, BulletFlight.pace_of(mark) - BulletFlight.carried(me) if mark != null else Vector3.ZERO, speed)
	var space := me.get_world_3d().direct_space_state
	var straight := space.intersect_ray(PhysicsRayQueryParameters3D.create(from, aim, SHOT_MASK, [me.get_rid()]))
	var in_line := ZombieHitbox.owner_of(straight.get("collider"))
	if in_line is Scientist or (me.is_ally() and (in_line is Survivor or (in_line is Player and me.is_peaceful(in_line)))):
		return false
	me.mag -= 1
	me.shots += 1
	me._cool = float(me.gun["interval"])
	var dir := _scatter((aim - from).normalized(), deg_to_rad(spread))
	BulletFlight.fire(me, from, [dir], speed, float(me.gun["range"]), _muzzle(),
		func(a: Vector3, b: Vector3) -> Dictionary: return _pass(a, b, p),
		func(hits: Array) -> void: _land(hits[0], dir, from.distance_to(hits[0]["position"])))
	show_shot()
	Net.foes.shot(me, dir)
	EventBus.noise_emitted.emit(me.global_position, float(me.gun["noise"]))
	return true


## 총알이 a에서 b까지 간다. 맞은 것(없으면 {}). 사람의 귓가를 지나거나 바로 앞에 맞으면 휙 소리.
func _pass(a: Vector3, b: Vector3, p: Variant) -> Dictionary:
	var hit := me.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(a, b, SHOT_MASK, [me.get_rid()]))
	if not is_instance_valid(p) or hit.get("collider") == p:
		return hit
	var head: Vector3 = (p as Player).get_eye_position()
	var end: Vector3 = hit.get("position", b)
	var along := (head - a).dot((end - a).normalized())
	if along >= 0.0 and (along < a.distance_to(end) or not hit.is_empty()) and Geometry3D.get_closest_point_to_segment(head, a, end).distance_to(head) < NEAR_MISS:
		Net.world.sound("bullet_whiz", head)
	return hit


func _muzzle() -> Vector3:
	return me.get_eye_position() + me.global_transform.basis * Vector3(0.1, -0.12, -0.8)


## 총소리와 불꽃.
func show_shot() -> void:
	shown += 1
	Sfx.play(str(me.gun["sound"]), me.get_eye_position())
	if me._flash != null:
		me._flash.visible = true
		_flash_left = FLASH_SEC
		me.figure.layer.kick()


## 손님의 화면: 방장이 알려 준 한 발.
func show_told(dir: Vector3) -> void:
	show_shot()
	BulletFlight.show(me, me.get_eye_position(), dir, ItemDB.get_gun(str(me.gun["model"])), float(me.gun["range"]), _muzzle())


func _scatter(dir: Vector3, spread: float) -> Vector3:
	var side := dir.cross(Vector3.UP)
	side = side.normalized() if side.length() > 0.01 else Vector3.RIGHT
	var up := side.cross(dir)
	var a := me._rng.randf() * TAU
	var r := tan(spread) * sqrt(me._rng.randf())
	return (dir + side * cos(a) * r + up * sin(a) * r).normalized()


func _land(hit: Dictionary, dir: Vector3, dist: float) -> void:
	var dmg := float(me.gun["damage"]) * lerpf(1.0, 0.6, clampf((dist - float(me.gun["far"])) / float(me.gun["far"]), 0.0, 1.0))
	var target := ZombieHitbox.owner_of(hit["collider"])
	if target is Player and me.is_peaceful(target):
		return  # 좀비를 쏘다 빗나간 총알이 손님을 다치게 하지는 않는다
	if target is Player:
		me.hits_on_player += 1
		(target as Player).on_screen(EventBus.player_shot_from, me.global_position)
		(target as Player).apply_damage(dmg, me._rng.randf() < 0.12, false, "bullet")
	elif target is Creature:
		(target as Creature).note_hit(hit["position"], dir * dmg * Creature.HIT_PUSH)
		(target as Creature).take_damage(dmg * (1.0 if target is SettlerBody else 1.6), me)  # 좀비는 급소를 겨눈다
		(target as Creature).hit_fx(hit["position"], hit["normal"])
	else:
		Net.world.burst("impact", hit["position"], hit["normal"])
