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
	if not shoot(aim, spread_deg(p), p):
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


## 한 발 쏜다. 동료가 사선에 있으면 쏘지 않고 false.
func shoot(aim: Vector3, spread: float, p: Player = null) -> bool:
	var from := me.get_eye_position()
	var space := me.get_world_3d().direct_space_state
	var straight := space.intersect_ray(PhysicsRayQueryParameters3D.create(from, aim, SHOT_MASK, [me.get_rid()]))
	var in_line := ZombieHitbox.owner_of(straight.get("collider"))
	if in_line is Scientist or (me.is_ally() and (in_line is Survivor or (in_line is Player and me.is_peaceful(in_line)))):
		return false
	me.mag -= 1
	me.shots += 1
	me._cool = float(me.gun["interval"])
	var dir := _scatter((aim - from).normalized(), deg_to_rad(spread))
	var to := from + dir * float(me.gun["range"])
	var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(from, to, SHOT_MASK, [me.get_rid()]))
	if not hit.is_empty():
		to = hit["position"]
		_land(hit, dir, from.distance_to(to))
	if p != null and hit.get("collider") != p:
		var head := p.get_eye_position()
		if Geometry3D.get_closest_point_to_segment(head, from, to).distance_to(head) < NEAR_MISS:
			Net.world.sound("bullet_whiz", head)
	show_shot(to)
	Net.foes.shot(me, to)
	EventBus.noise_emitted.emit(me.global_position, float(me.gun["noise"]))
	return true


## 총소리와 불꽃, 탄이 지나간 줄.
func show_shot(to: Vector3) -> void:
	shown += 1
	var from := me.get_eye_position()
	Sfx.play(str(me.gun["sound"]), from)
	Fx.tracer(from + me.global_transform.basis * Vector3(0.1, -0.12, -0.8), to)
	if me._flash != null:
		me._flash.visible = true
		_flash_left = FLASH_SEC
		me.figure.layer.kick()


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
