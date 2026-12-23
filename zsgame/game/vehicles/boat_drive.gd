## 배의 움직임: 네 점이 물에 잠긴 만큼 떠오르고, 물에 닿아 있을 때만 밀고 돈다. 옆으로는 물이 크게 막아 앞으로 곧게 나간다.
class_name BoatDrive
extends VehicleDrive

const BOB := 0.05  # 물결 높이(m)
const HEAVE_DAMP := 0.55
const SIDE_DRAG := 2.4  # 옆으로 미끄러지는 속도가 줄어드는 빠르기(1/s)
const GLIDE := 0.32  # 밀지 않을 때 앞으로 가는 속도가 줄어드는 빠르기(1/s)
const HOLD := 1.6  # 멈추기(점프)를 누를 때
const LIFT := 0.35  # 빠를 때 뱃머리가 들리는 정도(잠기는 깊이의 비율)
const SURGE_HEAVE := 5.0  # 한 점이 낼 수 있는 가장 큰 힘(제 몫의 무게 배수)

## 시험용: 지형 없는 곳의 수면 높이(NAN = 지형에서 읽음)
var test_level := NAN
var _time := 0.0


func _init(p_car: Vehicle) -> void:
	super(p_car)
	on_road = true


## 이 자리의 수면(물결 포함). 물이 없으면 -INF.
func surface(x: float, z: float) -> float:
	var level := test_level
	if is_nan(level):
		var g := car.gen()
		level = g.water_level(x, z) if g != null else -INF
	return level + BOB * sin(_time * 1.3 + x * 0.35) * cos(_time * 0.9 + z * 0.3) if level > -INF else level


func top_speed() -> float:
	return float(car.def["speed"]) * (1.0 if car.hp > car.max_hp() * 0.25 else 0.6)


func step(delta: float, power: bool) -> void:
	_time += delta
	var xf := car.global_transform
	var fwd := Vector3(xf.basis.z.x, 0, xf.basis.z.z).normalized()
	v = car.linear_velocity.dot(fwd)
	_float(xf, delta)
	steer_angle = move_toward(steer_angle, -steer * 0.5, delta * 1.8)
	braking = handbrake or (throttle < -0.05 and v > 0.6)
	if grounded == 0:
		return
	var wet := grounded / 4.0
	var accel := _engine_accel(power)
	if handbrake:
		accel -= v * HOLD
	elif throttle < -0.05 and v > 0.6 and power:
		accel -= float(car.def["accel"]) * 0.8
	elif absf(accel) < 0.01:
		accel -= v * GLIDE
	var side := Vector3.UP.cross(fwd)
	accel = clampf(accel, -8.0, 8.0)
	car.apply_central_force((fwd * accel - side * clampf(car.linear_velocity.dot(side) * SIDE_DRAG, -9.0, 9.0)) * car.mass * wet)
	# 키: 물살이 있어야 듣는다. 노는 제자리에서도 돈다
	var bite := maxf(float(car.def["pivot"]) * float(power), clampf(absf(v) / 3.5, 0.0, 1.0))
	var want := -steer * deg_to_rad(float(car.def["turn"])) * bite * (-1.0 if v < -0.4 else 1.0)
	car.angular_velocity.y = move_toward(car.angular_velocity.y, want, delta * 1.6 * wet)


## 네 점의 부력과 출렁임. 물에 닿은 점의 수를 grounded에 적는다.
func _float(xf: Transform3D, delta: float) -> void:
	var f: Array = car.def["float"]
	var draft := float(car.def["draft"])
	var share := car.mass / 4.0
	var damp := 2.0 * sqrt(9.8 / draft) * share * HEAVE_DAMP
	var lift := draft * LIFT * clampf(v / float(car.def["speed"]), 0.0, 1.0)
	grounded = 0
	for x: float in [f[0], -float(f[0])]:
		for z: float in [f[1], f[2]]:
			var p := xf * Vector3(x, 0, z)
			var level := surface(p.x, p.z)
			var deep := level - p.y + (lift if z > 0.0 else -lift * 0.4)
			if level == -INF or deep <= 0.0:
				continue
			grounded += 1
			var arm := p - xf.origin
			var vy := (car.linear_velocity + car.angular_velocity.cross(p - xf * car.center_of_mass)).y
			car.apply_force(Vector3.UP * clampf(share * 9.8 * deep / draft - damp * vy, 0.0, share * 9.8 * SURGE_HEAVE), arm)
	if grounded > 0:  # 물이 옆흔들림을 잡아 준다
		var w := car.angular_velocity
		var calm := 1.0 - minf(delta * 1.4, 1.0)
		car.angular_velocity = Vector3(w.x * calm, w.y, w.z * calm)
	_keep_upright(xf.basis.y)
