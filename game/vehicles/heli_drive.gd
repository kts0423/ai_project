## 헬기의 비행: 큰 날개가 몸통 위쪽으로 밀어 올리고, 기운 쪽으로 나아간다. 상승·하강 키는 원하는 오르내림 속도, 마우스는 원하는 기울기다.
## 손을 떼면 그 높이에 머물지만 앞으로 가던 속도는 남으므로, 세우려면 뒤로 젖히거나 멈추기(점프)를 누른다.
## 날개가 제 속도로 돌아야 뜬다. 엔진이 꺼지면 내려가는 바람에 저절로 돌며 비스듬히 내려앉는다.
class_name HeliDrive
extends VehicleDrive

const G := 9.8
const LIFT_MOST := 1.75  # 제 무게의 몇 배까지 밀어 올리나
const IDLE_LIFT := 0.25  # 땅에 앉아 있을 때
const TAKE_OFF := 0.82  # 이만큼 돌아야 뜬다
const ROLL_HOME := 0.55  # 손을 떼면 옆 기울기가 바로 서는 빠르기(1/s)
const BRAKE_LEAN := 0.13  # 멈추기: 속도 1m/s마다 반대로 기울이는 각(라디안)
const CALM := 0.05  # 느릴 때도 조금씩 멎게 하는 저항(1/s)
const SPIN_LOSS := 0.09  # 엔진이 꺼지면 초당 줄어드는 회전
const GLIDE_SPIN := 0.72  # 내려가는 바람이 지켜 주는 회전
const SLIP := 0.35
const SKID_REACH := 0.28
const SKID_GRIP := 5.0
const DECK_GRIP := 20.0  # 달리는 배의 갑판에서는 배를 놓치지 않게

## 조종하는 사람이 원하는 기울기(라디안): x 오른쪽, y 앞으로
var lean := Vector2.ZERO
var rotor := 0.0  ## 날개 회전 0~1
var height := 0.0  ## 바로 아래 땅·지붕·물에서 발까지(m). 멀면 땅 높이로 셈한다
var climb := 0.0  ## 지금 오르내리는 속도(m/s)
var _touch := 0.0  # 마지막으로 기울기를 바꾼 뒤 지난 시간
var _near_left := 0.0


func let_go() -> void:
	throttle = 0.0
	steer = 0.0
	lean = Vector2.ZERO
	handbrake = false


## 마우스나 스틱: 시점을 돌릴 때와 같은 각(라디안).
func tip(by: Vector2) -> void:
	lean = Vector2(clampf(lean.x + by.x, -_most("roll"), _most("roll")), clampf(lean.y + by.y, -_most("tilt") * 0.8, _most("tilt")))
	_touch = 0.0


func _most(key: String) -> float:
	return deg_to_rad(float(car.def[key]))


## 남이 모는 헬기: 날개와 조종간만 스스로 움직인다.
func follow(pose: RidePose, delta: float) -> void:
	v = pose.v
	throttle = pose.throttle
	steer_angle = pose.steer
	grounded = 4 if pose.has(RidePose.AFLOAT) else 0
	spin(delta, pose.has(RidePose.SPIN))
	_near_left -= delta
	_measure()


## 엔진이 돌면 날개가 빨라지고, 꺼지면 느려진다.
func spin(delta: float, power: bool) -> void:
	if power:
		rotor = move_toward(rotor, 1.0, delta / float(car.def["spool"]))
	else:
		var keep := GLIDE_SPIN if grounded == 0 and climb < -3.0 and throttle < 0.1 else 0.0
		rotor = move_toward(rotor, keep if rotor > keep else rotor, delta * SPIN_LOSS * (3.0 if grounded > 0 else 1.0))


func step(delta: float, power: bool) -> void:
	var xf := car.global_transform
	var up := xf.basis.y
	var flat := Vector3(xf.basis.z.x, 0, xf.basis.z.z).normalized()
	var side := Vector3.UP.cross(flat)  # 왼쪽
	var vel := car.linear_velocity
	v = vel.dot(flat)
	climb = vel.y
	_near_left -= delta
	_measure()
	spin(delta, power)
	_touch += delta
	if _touch > 0.35:
		lean.x *= 1.0 - minf(delta * ROLL_HOME * 2.0, 1.0)
	var cfg: Dictionary = VehicleDB.heli_cfg()
	# 오르내림: 원하는 속도에 맞춰 미는 힘을 정한다
	var want := 0.0
	var resting := grounded >= 2 and throttle < 0.05
	if power and rotor >= TAKE_OFF:
		want = throttle * float(car.def["climb"] if throttle > 0.0 else car.def["sink"])
		var top := ceiling()
		if top < INF:
			want = minf(want, (top - xf.origin.y) * float(car.def["climb"]) / float(cfg["ceiling"]["soft"]))
		if throttle < 0.0 and height < 6.0:  # 땅 가까이에서는 살며시
			want = maxf(want, -maxf(1.4, height * 0.9))
	elif power:  # 아직(또는 무엇을 쳐서) 날개가 느리다
		want = -float(cfg["glide"]["sink"]) * (1.0 - rotor / TAKE_OFF)
	else:
		var g: Dictionary = cfg["glide"]
		want = -float(g["wreck"] if car.hp <= 0.0 else g["sink"])
		if throttle > 0.1 and rotor > 0.15 and car.driver != null:
			want = -float(g["flare"])
			rotor = maxf(0.0, rotor - float(g["spend"]) * delta)
	var bite := clampf(rotor * rotor * 1.25, 0.0, 1.0) if power else clampf(rotor / GLIDE_SPIN, 0.0, 1.0)
	var lift := clampf((G + (want - vel.y) * 2.2) / maxf(up.y, 0.55), 0.0, G * LIFT_MOST) * bite
	if resting:
		lift = minf(lift, G * IDLE_LIFT * rotor)
	elif not power and grounded >= 2:
		lift = 0.0
	var push := up * lift
	# 공기: 앞으로는 날렵하고 옆으로는 많이 받는다
	var under := floor_speed()
	var calm := (vel - (under if grounded >= 2 else Vector3.ZERO)) * -CALM
	calm.y = -vel.y * 0.05
	push += calm - flat * v * absf(v) * _front_drag() - side * vel.dot(side) * absf(vel.dot(side)) * float(car.def["side_drag"])
	if grounded >= 2:
		push += (under - vel).slide(Vector3.UP).limit_length(3.0) * (SKID_GRIP if under == Vector3.ZERO else DECK_GRIP) * (1.0 - clampf(lift / G, 0.0, 1.0) if rotor >= TAKE_OFF or under == Vector3.ZERO else 1.0)
	car.physics_material_override.friction = SLIP if under == Vector3.ZERO else 0.0  # 갑판은 자리만 옮겨지므로 문지르면 배에서 밀려난다
	car.apply_central_force(push * car.mass)
	_hold_attitude(delta, flat, side, resting)
	braking = handbrake
	steer_angle = move_toward(steer_angle, -steer, delta * 4.0)


## 다 기울였을 때 speed에 이르게 하는 앞쪽 저항.
func _front_drag() -> float:
	var top := float(car.def["speed"])
	return maxf(0.0, G * tan(_most("tilt")) - (CALM + car.linear_damp) * top) / (top * top)


## 원하는 기울기로 몸통을 돌린다. 날개가 돌 때만 듣고, 땅에 앉아 있으면 거의 듣지 않는다.
func _hold_attitude(delta: float, flat: Vector3, side: Vector3, resting: bool) -> void:
	var w := car.angular_velocity
	var bite := clampf(rotor * 1.4 - 0.3, 0.0, 1.0)
	if resting or bite <= 0.0:
		if grounded == 0:
			_keep_upright(car.global_transform.basis.y)
		car.angular_velocity = w * (1.0 - minf(delta * (4.0 if grounded > 0 else 0.6), 1.0))
		return
	var goal := lean
	var vel := car.linear_velocity - floor_speed()
	if handbrake or car.driver == null:  # 가던 쪽의 반대로 젖혀 세운다
		var most := minf(_most("tilt"), _most("roll")) * 0.8
		goal = Vector2(vel.dot(side), -vel.dot(flat)) * BRAKE_LEAN
		goal = goal.limit_length(most)
		if car.driver != null:
			lean = lean.move_toward(Vector2.ZERO, delta * 1.5)
	elif car is Heli and (car as Heli).is_failing():
		goal += Vector2(sin(Time.get_ticks_msec() * 0.0021), cos(Time.get_ticks_msec() * 0.0027)) * 0.09
	var up := (Vector3.UP * cos(goal.length()) + (flat * sin(goal.y) - side * sin(goal.x))).normalized()
	var now := car.global_transform.basis.y
	var axis := now.cross(up)
	var turn := -steer * deg_to_rad(float(car.def["turn"])) * lerpf(1.0, 0.55, clampf(absf(v) / float(car.def["speed"]), 0.0, 1.0))
	if absf(v) > 4.0:  # 옆으로 기울인 채 나아가면 그쪽으로 돌아 나간다
		turn -= clampf(G * tan(goal.x) / maxf(absf(v), 9.0), -0.8, 0.8) * clampf((absf(v) - 4.0) / 8.0, 0.0, 1.0) * signf(v)
	if car.hp <= 0.0 and grounded == 0:
		turn = 2.4
	var follow_ := float(car.def["agile"])
	var goal_w := axis * follow_ + Vector3.UP * turn
	car.angular_velocity = w.lerp(goal_w, minf(delta * follow_ * 2.2 * bite, 1.0))


## 이 월드에서 올라갈 수 있는 높이. 섬이 없으면 끝이 없다.
func ceiling() -> float:
	var g := car.gen()
	return g.island.sea + float(VehicleDB.heli_cfg()["ceiling"]["above_sea"]) if g != null and g.island != null else INF


## 움직이는 화물선 갑판에 내려앉았으면 그 배의 빠르기.
func floor_speed() -> Vector3:
	var ship := (car as Heli).deck()
	return ship.speed if ship != null else Vector3.ZERO


## 땅에 닿은 발의 수와, 발밑에서 가장 가까운 것까지의 높이.
func _measure() -> void:
	var xf := car.global_transform
	var space := car.get_world_3d().direct_space_state
	var s: Array = car.def["skids"]
	var skip: Array[RID] = [car.get_rid()]
	if not car.is_told():
		grounded = 0
		if height < 4.0 or _near_left <= 0.0:
			for x: float in [s[0], -float(s[0])]:
				for z: float in [s[1], s[2]]:
					var from := xf * Vector3(x, 0.3, z)
					if not space.intersect_ray(PhysicsRayQueryParameters3D.create(from, from - xf.basis.y * (0.3 + SKID_REACH), MASK, skip)).is_empty():
						grounded += 1
	if _near_left > 0.0:
		return
	_near_left = 0.1
	var at := xf.origin
	var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(at + Vector3.UP * 0.3, at + Vector3.DOWN * 60.0, MASK, skip))
	var below := (hit["position"] as Vector3).y if not hit.is_empty() else -INF
	var g := car.gen()
	if g != null:
		if hit.is_empty():
			below = g.height(at.x, at.z)
		if g.island != null:
			below = maxf(below, g.water_level(at.x, at.z))
	height = maxf(0.0, at.y - below) if below > -INF else 60.0
