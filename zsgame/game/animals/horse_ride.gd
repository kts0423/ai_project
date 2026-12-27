## 말의 탈것 부분: 안장, 지구력과 배부름, 탄 사람의 조종.
## 앞으로 = 속보, 달리기 키 = 습보(지구력을 씀), 좌우 = 방향, 점프 = 낮은 장애물 넘기. 깊은 물에는 들어가지 않는다.
class_name HorseRide
extends RefCounted

const FEED_COOLDOWN := 0.8
const HIT_WAIT := 0.8

var horse: Animal
var cfg: Dictionary
var saddled := false
## 한 번이라도 탄 말: 멀어져도 사라지지 않고 그 자리에서 기다린다
var owned := false
var rider: Player = null
var other: NetPerson = null  ## 손님의 화면: 다른 사람이 타고 있음
var track := RideTrack.new()  ## 방장: 손님이 타고 있는 동안 받은 모습
var jumps := 0  ## 뛴 횟수(0~255)
var _jumps_seen := 0
var stamina := 100.0
var fed := 70.0
var tired := false
## 조종 입력(Player가 매 물리 프레임 넣는다)
var throttle := 0.0
var steer := 0.0
var gallop := false
var jump := false
## 앞으로 가는 속도(m/s, 뒤로는 음수)
var v := 0.0
var bob := 0.0
var _phase := 0.0
var _hits: Dictionary = {}  # 치인 몸 -> 다시 칠 수 있을 때까지


func _init(p_horse: Animal) -> void:
	horse = p_horse
	cfg = AnimalDB.get_type("horse")["ride"]


func reset(p_saddled: bool) -> void:
	saddled = p_saddled
	owned = false
	rider = null
	other = null
	track.clear()
	stamina = float(cfg["stamina"])
	fed = 70.0
	tired = false
	v = 0.0
	_hits.clear()
	_let_go()


## 배고플수록 지구력이 덜 찬다.
func cap() -> float:
	return float(cfg["stamina"]) * lerpf(float(cfg["hungry_cap"]), 1.0, clampf(fed / 60.0, 0.0, 1.0))


func eat(food: Dictionary) -> bool:
	if fed >= 99.0 and horse.health >= horse.max_health and stamina >= cap():
		return false
	fed = minf(100.0, fed + float(food["fed"]))
	horse.health = minf(horse.max_health, horse.health + float(food["health"]))
	stamina = minf(cap(), stamina + float(food["stamina"]))
	tired = false
	return true


## 아무도 안 탔을 때: 쉬면 지구력이, 풀을 뜯으면 배가 찬다.
func rest(delta: float, grazing: bool) -> void:
	if grazing:
		fed = minf(100.0, fed + float(cfg["graze"]) * delta)
	stamina = minf(cap(), stamina + float(cfg["recover_stand"]) * delta)
	tired = tired and stamina < float(cfg["tired"])


# ---------------------------------------------------------------- 타고 내리기

func mount(p: Player) -> bool:
	if rider != null or not saddled or p.seat.is_mounted() or horse.is_dead() or p.stats.dead:
		return false
	sit(p)
	return true


## p를 앉힌다(손님의 화면에서는 방장이 알린 대로).
func sit(p: Player) -> void:
	rider = p
	owned = true
	v = 0.0
	track.clear()
	_jumps_seen = -1
	_let_go()
	p.seat.on_mounted(horse)
	horse.add_collision_exception_with(p)
	horse.on_ridden(true)


## 손님: 내가 내렸다고 방장이 알렸다.
func let_go_as_told() -> void:
	if rider != null:
		horse.remove_collision_exception_with(rider)
	rider = null
	_let_go()
	horse.on_ridden(false)
	v = 0.0


## 방장의 월드에서 손님이 타고 있는가. 움직임은 그 손님이 보낸다.
func is_told() -> bool:
	return rider != null and not rider.is_local


## 손님이 보낸 모습대로 움직인다. 지구력·배부름·부딪힌 것은 여기서 셈한다.
func follow(delta: float) -> void:
	var pose := track.at(Time.get_ticks_msec() / 1000.0)
	if pose == null:
		horse.velocity = Vector3.ZERO
		return
	var was := horse.global_position
	horse.global_position = pose.at
	horse.rotation = Vector3(0.0, pose.turn.get_euler().y, 0.0)
	horse.velocity = horse.velocity.lerp((horse.global_position - was) / maxf(delta, 0.001), minf(delta * 12.0, 1.0)).limit_length(30.0)
	v = pose.v
	if _jumps_seen >= 0 and _jumps_seen != pose.jumps:
		stamina = maxf(0.0, stamina - float(cfg["jump_stamina"]))
	_jumps_seen = pose.jumps
	_spend(delta, pose.has(RidePose.GALLOP))
	_ram(delta)


func pose_now() -> RidePose:
	var s := RidePose.new()
	s.id = horse.net_id
	s.at = horse.global_position
	s.turn = Quaternion(Vector3.UP, horse.rotation.y)
	s.v = v
	s.flags = RidePose.GALLOP if is_galloping() else 0
	s.jumps = jumps
	return s


func _let_go() -> void:
	throttle = 0.0
	steer = 0.0
	gallop = false
	jump = false


## 내린다. thrown = 떨어져 나감(다침).
func dismount(thrown := false) -> void:
	if rider == null:
		return
	var p := rider
	rider = null
	_let_go()
	horse.remove_collision_exception_with(p)
	horse.on_ridden(false)
	p.seat.on_dismounted(_landing(p), horse.velocity * (0.8 if thrown else 0.4))
	if thrown and not p.stats.dead:
		p.apply_damage(float(cfg["throw_damage"]) + absf(v) * 0.8, false, false, "fall")
		p.tell_with(func(_p: Player) -> String: return L.t("말에서 떨어졌습니다"))
	v = 0.0


## 내려설 빈자리: 왼쪽, 오른쪽, 뒤, 앞. 모두 막혔으면 안장 높이 그대로.
func _landing(p: Player) -> Vector3:
	var space := horse.get_world_3d().direct_space_state
	var shape := CapsuleShape3D.new()
	shape.radius = 0.32
	shape.height = 1.7
	for off: Vector3 in [Vector3(-1.0, 0, 0.1), Vector3(1.0, 0, 0.1), Vector3(0, 0, 1.7), Vector3(0, 0, -1.9)]:
		var at: Vector3 = horse.global_transform * off
		var from := horse.global_position + Vector3.UP * 1.3
		var side := PhysicsRayQueryParameters3D.create(from, at + Vector3.UP * 1.3, Animal.LAYER_WORLD | Animal.LAYER_STRUCTURE, [horse.get_rid(), p.get_rid()])
		if not space.intersect_ray(side).is_empty():
			continue
		var down := space.intersect_ray(PhysicsRayQueryParameters3D.create(at + Vector3.UP * 1.3, at + Vector3.DOWN * 1.6, Animal.LAYER_WORLD | Animal.LAYER_STRUCTURE))
		if down.is_empty():
			continue
		var stand: Vector3 = (down["position"] as Vector3) + Vector3.UP * 0.04
		var q := PhysicsShapeQueryParameters3D.new()
		q.shape = shape
		q.transform = Transform3D(Basis.IDENTITY, stand + Vector3.UP * 0.95)
		q.collision_mask = Animal.LAYER_WORLD | Animal.LAYER_STRUCTURE | Animal.LAYER_BODY
		q.exclude = [horse.get_rid(), p.get_rid()]
		if space.intersect_shape(q, 1).is_empty():
			return stand
	return seat()


## 탄 사람의 발 위치(눈높이는 여기서 1.5m 위).
func seat() -> Vector3:
	var s: Array = cfg["seat"]
	return horse.global_transform * Vector3(s[0], s[1], s[2]) + Vector3.UP * horse.visual.position.y


# ---------------------------------------------------------------- 달리기

func top_speed() -> float:
	if throttle < 0.0:
		return -float(cfg["back"]) * -throttle
	return float(cfg["gallop"]) if is_galloping() else float(cfg["trot"]) * throttle


func is_galloping() -> bool:
	return gallop and throttle > 0.1 and not tired and stamina > 0.0


## 한 물리 프레임. 말의 velocity와 방향을 정한다(움직이는 것은 Animal).
func drive(delta: float) -> void:
	var fwd := -horse.global_transform.basis.z
	var fast := is_galloping()
	var want := top_speed()
	var floor_now := horse.is_on_floor()
	if floor_now and want > 0.0:
		want *= clampf(1.0 + fwd.dot(horse.get_floor_normal()) * 1.1, 0.35, 1.08)  # 오르막은 느리게
	if absf(want) > 0.01 and _too_deep(fwd * signf(want)):
		want = 0.0
		v = move_toward(v, 0.0, 30.0 * delta)
	var rate := float(cfg["brake"])
	if signf(want) == signf(v) or absf(v) < 0.1:
		rate = (float(cfg["gallop_accel"]) if fast else float(cfg["accel"])) if absf(want) > absf(v) else float(cfg["brake"]) * (0.45 if want != 0.0 else 0.6)
	if floor_now:
		v = move_toward(v, want, rate * delta)
	var k := clampf(absf(v) / float(cfg["gallop"]), 0.0, 1.0)
	var turn := -steer * lerpf(float(cfg["turn_slow"]), float(cfg["turn_fast"]), k) * delta
	if absf(v) < 0.4:
		turn *= 0.7
	horse.rotate_y(turn)
	if rider != null:
		rider.rotate_y(turn)  # 보던 쪽을 말과 함께 돌린다
	fwd = -horse.global_transform.basis.z
	horse.velocity.x = fwd.x * v
	horse.velocity.z = fwd.z * v
	if jump and floor_now and stamina >= float(cfg["jump_stamina"]):
		horse.velocity.y = float(cfg["jump"])
		stamina -= float(cfg["jump_stamina"])
		jumps = (jumps + 1) & 0xff
	jump = false
	_spend(delta, fast)
	if not Net.is_guest():  # 손님의 말이 무엇을 쳤는지는 방장의 월드에서 정한다
		_ram(delta)
	_phase = fmod(_phase + absf(v) * delta * (0.9 if absf(v) > 6.5 else 2.2), TAU)
	bob = sin(_phase) * clampf(absf(v) / 5.0, 0.0, 1.0) * (0.06 if absf(v) > 6.5 else 0.035)


## 벽에 막혀 못 간 만큼 속도를 잃는다.
func after_move() -> void:
	if horse.is_on_wall():
		var real := horse.get_real_velocity()
		v = signf(v) * minf(absf(v), Vector2(real.x, real.z).length() + 0.6)


func _spend(delta: float, fast: bool) -> void:
	if fast and v > float(cfg["trot"]) * 0.8:
		stamina -= float(cfg["gallop_cost"]) * delta
	else:
		var gain := float(cfg["recover_stand"]) if absf(v) < 2.0 else float(cfg["recover_trot"])
		if stamina < cap():
			stamina = minf(cap(), stamina + gain * delta)
	if stamina <= 0.0:
		stamina = 0.0
		if not tired:
			tired = true
			if rider != null and not Net.is_guest():
				rider.tell_with(func(_p: Player) -> String: return L.t("말이 지쳤습니다. 천천히 가면 숨을 고릅니다"))
	elif stamina > float(cfg["tired"]):
		tired = false
	fed = maxf(0.0, fed - absf(v) * delta * float(cfg["hunger_per_100m"]) * (1.5 if fast else 1.0) / 100.0)


func _too_deep(dir: Vector3) -> bool:
	if rider == null:
		return false
	var g := rider.water.gen_of(rider)
	if g == null:
		return false
	var here := horse.global_position
	var ahead := here + dir * 1.6
	return depth_at(g, ahead) > maxf(float(cfg["wade"]), depth_at(g, here))


static func depth_at(g: TerrainGen, p: Vector3) -> float:
	var level := g.water_level(p.x, p.z)
	if level > -INF and g.atlas.on_bridge(p):
		return 0.0
	return maxf(level - minf(p.y, g.height(p.x, p.z)), 0.0) if level > -INF else 0.0


## 달리는 말에 치인 좀비는 넘어지거나 밀려난다. 말도 느려진다.
func _ram(delta: float) -> void:
	for k: Variant in _hits.keys():
		_hits[k] -= delta
		if _hits[k] <= 0.0:
			_hits.erase(k)
	if v < float(cfg["ram_speed"]):
		return
	var inv := horse.global_transform.affine_inverse()
	for n in horse.get_tree().get_nodes_in_group(Creature.GROUP):
		var z := n as Creature
		if z == null or z == horse or not z.is_active() or z.is_dead() or _hits.has(z.get_instance_id()):
			continue
		var q := inv * z.global_position
		if absf(q.x) > 0.55 + z.body_radius() or absf(q.y) > 1.2 or q.z > 0.0 or -q.z > 1.5 + z.body_radius():
			continue
		_hits[z.get_instance_id()] = HIT_WAIT
		var push := (-horse.global_transform.basis.z + Vector3.UP * 0.3 + horse.global_transform.basis.x * (0.5 if q.x >= 0.0 else -0.5)).normalized()
		z.note_hit(z.global_position + Vector3.UP, push * v * 16.0)
		z.take_damage(float(cfg["ram_damage"]) * v, rider)
		Net.world.sound("hit_flesh", z.global_position + Vector3.UP)
		slow_by(0.15 if z.is_dead() else 0.5)


func slow_by(lose: float) -> void:
	if is_told():
		Net.rides.slow(rider, lose)
	else:
		v *= 1.0 - lose


# ---------------------------------------------------------------- 저장

func save_into(d: Dictionary) -> void:
	d["saddled"] = saddled
	d["owned"] = owned
	d["stamina"] = stamina
	d["fed"] = fed
	if rider != null and rider.is_local:
		d["ridden"] = true


func load_from(d: Dictionary) -> void:
	saddled = bool(d.get("saddled", false))
	owned = bool(d.get("owned", false))
	stamina = clampf(float(d.get("stamina", 100.0)), 0.0, float(cfg["stamina"]))
	fed = clampf(float(d.get("fed", 70.0)), 0.0, 100.0)
