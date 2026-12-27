## 차의 달리기: 바퀴마다 아래로 쏜 광선이 스프링이 되고(서스펜션), 땅에 닿은 바퀴만 밀고 꺾고 멈춘다.
## 힘은 물리 엔진(Jolt)의 강체에 주므로 언덕에서 느려지고, 턱에서 튀고, 부딪히면 튕긴다.
class_name VehicleDrive
extends RefCounted

const MASK := 1 | 16  # 지형·건물과 건축물
const SAG := 0.13  # 서 있을 때 스프링이 눌린 길이
const UP_TRAVEL := 0.3  # 거기서 더 눌릴 수 있는 길이
const DAMPING := 0.55
const GRIP_ROAD := 1.05
const GRIP_WILD := 0.78
const GRIP_WET := 0.85  # 비 올 때 곱함
const SLIDE_GRIP := 0.4  # 손 브레이크를 잡은 뒷바퀴
const BRAKE := 9.0
const COAST := 0.8  # 가속하지 않을 때 저절로 느려짐(m/s²)
const ROAD_CHECK_SEC := 0.15

const LEAN_FREE := 0.42  # 이만큼(라디안)까지는 비탈에서 자연스러운 기울기
const LEAN_LOST := 1.6  # 옆으로 다 넘어가면 돕지 않는다(끌어내기)
const LEAN_PUSH := 45.0
const LEAN_CALM := 6.0

var car: Vehicle
## 조종 입력(Player가 매 물리 프레임 넣는다). throttle 앞 +1·뒤 -1, steer 오른쪽 +1
var throttle := 0.0
var steer := 0.0
var handbrake := false
var v := 0.0  # 앞으로 가는 속도(m/s)
var steer_angle := 0.0  # 앞바퀴가 꺾인 각(라디안, 왼쪽 +)
var on_road := true
var grounded := 0  # 땅에 닿은 바퀴 수
var braking := false
var wheel_y: PackedFloat32Array = []  # 바퀴 가운데 높이(차 기준)
var roll: PackedFloat32Array = []
var _road_left := 0.0


func _init(p_car: Vehicle) -> void:
	car = p_car
	for w: Dictionary in car.wheels:
		wheel_y.append(w["r"])
		roll.append(0.0)


func let_go() -> void:
	throttle = 0.0
	steer = 0.0
	handbrake = true


## 남이 모는 차: 받은 모습대로 바퀴와 핸들을 보인다.
func follow(pose: RidePose, delta: float) -> void:
	v = pose.v
	throttle = pose.throttle
	steer_angle = pose.steer
	braking = pose.has(RidePose.BRAKE)
	grounded = 4 if pose.has(RidePose.AFLOAT) else 0
	for i in car.wheels.size():
		wheel_y[i] = car.wheels[i]["r"]
		roll[i] += v * delta / float(car.wheels[i]["r"])


## 지금 땅에서 낼 수 있는 최고 속도(m/s).
func top_speed() -> float:
	return float(car.def["speed"]) * (1.0 if on_road else float(car.def["offroad"])) * (1.0 if car.hp > car.max_hp() * 0.25 else 0.6)


## 한 물리 프레임. power = 엔진이 도는가.
func step(delta: float, power: bool) -> void:
	_road_left -= delta
	if _road_left <= 0.0:
		_road_left = ROAD_CHECK_SEC
		on_road = _check_road()
	var b := car.global_transform.basis
	var fwd := b.z
	var vel := car.linear_velocity
	v = vel.dot(fwd)
	var fast := clampf(absf(v) / float(car.def["speed"]), 0.0, 1.0)
	var want := -steer * deg_to_rad(float(car.def["steer_deg"])) * lerpf(1.0, 0.2, pow(fast, 0.7))
	steer_angle = move_toward(steer_angle, want, delta * lerpf(1.9, 0.9, fast))
	var accel := _engine_accel(power)
	braking = handbrake or (throttle < -0.05 and v > 0.6) or (throttle > 0.05 and v < -0.6)
	var brake := BRAKE if braking else (COAST * (1.0 if on_road else 2.0) if absf(accel) < 0.01 else 0.0)
	var over := absf(v) - (top_speed() if v > 0.0 else float(car.def["reverse"]))
	if over > 0.0 and not braking:  # 길 밖으로 나오면 서서히 느려진다
		brake = maxf(brake, minf(over * 1.5, 3.0))
	_push_wheels(delta, accel, brake)


func _engine_accel(power: bool) -> float:
	if not power or handbrake or absf(throttle) < 0.05:
		return 0.0
	if throttle > 0.0:
		return 0.0 if v < -0.6 else float(car.def["accel"]) * throttle * maxf(0.0, 1.0 - pow(maxf(v, 0.0) / top_speed(), 2.0))
	return 0.0 if v > 0.6 else float(car.def["accel"]) * 0.7 * throttle * maxf(0.0, 1.0 - pow(minf(v, 0.0) / float(car.def["reverse"]), 2.0))


func _push_wheels(delta: float, accel: float, brake: float) -> void:
	var xf := car.global_transform
	var up := xf.basis.y
	var space := car.get_world_3d().direct_space_state
	var n := car.wheels.size()
	var share := car.mass / n
	var stiff := share * 9.8 / SAG
	var damp := 2.0 * sqrt(stiff * share) * DAMPING
	var com := xf * car.center_of_mass
	var grip := (GRIP_ROAD if on_road else GRIP_WILD) * (GRIP_WET if WorldTime.is_wet() else 1.0)
	grounded = 0
	for i in n:
		var w: Dictionary = car.wheels[i]
		var r: float = w["r"]
		var top := xf * Vector3(w["x"], r + UP_TRAVEL + 0.1, w["z"])
		var reach := r + UP_TRAVEL + 0.1 + SAG
		var q := PhysicsRayQueryParameters3D.create(top, top - up * reach, MASK, [car.get_rid()])
		var hit := space.intersect_ray(q)
		if hit.is_empty() or (hit["normal"] as Vector3).dot(up) < 0.3:
			wheel_y[i] = move_toward(wheel_y[i], r - SAG, delta * 1.5)
			roll[i] += v * delta / r
			continue
		grounded += 1
		var at: Vector3 = hit["position"]
		var squeeze := reach - top.distance_to(at)
		wheel_y[i] = r - SAG + minf(squeeze, SAG + UP_TRAVEL)
		var arm := at - com
		var vel := car.linear_velocity + car.angular_velocity.cross(arm)
		var load_ := stiff * minf(squeeze, SAG + UP_TRAVEL) - damp * vel.dot(up)
		if squeeze > SAG + UP_TRAVEL * 0.7:  # 끝까지 눌리면 단단해진다
			load_ += stiff * 4.0 * (squeeze - SAG - UP_TRAVEL * 0.7)
		load_ = clampf(load_, 0.0, share * 9.8 * 5.0)
		car.apply_force(up * load_, at - xf.origin)
		var normal: Vector3 = hit["normal"]
		var face := xf.basis.z
		if w["steer"]:
			face = face.rotated(up, steer_angle)
		face = (face - normal * face.dot(normal)).normalized()
		var side := normal.cross(face)
		# 옆으로 미끄러지는 속도와 굴러가는 속도를 이번 프레임에 없앨 힘. 바퀴가 견디는 만큼만 낸다
		var slide := -vel.dot(side) * share / delta * 0.55
		var along := vel.dot(face)
		var push := share * accel
		if brake > 0.0:
			push += clampf(-along * share / delta * 0.55, -share * brake, share * brake)
		var hold := load_ * grip * (SLIDE_GRIP if handbrake and not w["steer"] and absf(v) > 4.0 else 1.0)
		var f := side * slide + face * push
		if f.length() > hold:
			f = f.normalized() * hold
		# 닿은 곳보다 무게중심에 가까운 높이에서 밀어 급하게 꺾어도 잘 뒤집히지 않게
		car.apply_force(f, at + up * maxf(-arm.dot(up), 0.0) * 0.75 - xf.origin)
		if not (handbrake and not w["steer"]):
			roll[i] += along * delta / r
	_keep_upright(up)
	if grounded == 0:
		car.angular_velocity = car.angular_velocity.lerp(Vector3.ZERO, delta * 1.2)


## 바위에 올라타거나 비탈을 비껴 달려 크게 기울면 바로 서려는 힘을 더한다(걸핏하면 뒤집히지 않게).
func _keep_upright(up: Vector3) -> void:
	var lean := up.angle_to(Vector3.UP)
	if lean < LEAN_FREE or lean > LEAN_LOST:
		return
	var axis := up.cross(Vector3.UP).normalized()
	var spin := car.angular_velocity.dot(axis)
	car.apply_torque(axis * car.mass * (LEAN_PUSH * (lean - LEAN_FREE) - LEAN_CALM * spin))


## 도로나 포장된 바닥 위인가.
func _check_road() -> bool:
	var g := car.gen()
	return g == null or paved(g, car.global_position)


static func paved(g: TerrainGen, p: Vector3) -> bool:
	if not g.atlas.facility_at(p.x, p.z).is_empty():
		return true
	if g.roads == null:
		return false
	for r: Vector2i in g.roads.roads_near(p.x, p.z, p.x, p.z, g.roads.half_width + 1.0):
		if absf(g.roads.distance(r, p.x, p.z)) < g.roads.half_width + 0.6:
			return true
	return false
