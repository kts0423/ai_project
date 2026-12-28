## 손과 든 물건이 몸을 따라 움직이는 정도: 걸음, 달리는 자세, 시선을 따라 늦게 도는 무게, 뛰고 내려앉기, 숨, 반동.
## 모두 카메라 기준의 이동과 회전(라디안)으로 나온다. 규칙에는 영향이 없다.
class_name HandSway
extends RefCounted

const RUN_IN := 7.0  # 달리는 자세로 바뀌는 빠르기
const RUN_OUT := 11.0
const TURN_LAG := 0.055  # 시선을 돌린 빠르기(라디안/초)마다 뒤처지는 각도
const TURN_MAX := 0.13
const LEAN := 0.022  # 옆걸음 1m/s마다 기우는 각도

## 걸음의 세기: 0 = 섬, 1 = 걷기, 달리면 run이 함께 오른다
var walk := 0.0
var run := 0.0
var stride := 0.0  ## 걸음의 위상(걸음 수, 정수 = 발이 닿음). 짝수 = 오른발
var breath := 0.0  ## 숨 쉬는 흔들림의 크기(0 = 끔)
var bump := Spring.new(210.0, 17.0)  ## 반동·부딪힘·재장전의 손놀림: 이동
var twist := Spring.new(190.0, 15.0)  ## 같은 것의 회전
var amount := 1.0  ## 설정에서 흔들림을 끄면 0

var _lag := Spring.new(130.0, 18.0)
var _air := Spring.new(120.0, 15.0)
var _lean := 0.0
var _time := 0.0
var _still := true


class Spring:
	extends RefCounted
	var x := Vector3.ZERO
	var v := Vector3.ZERO
	var k: float
	var c: float

	func _init(stiffness: float, damping: float) -> void:
		k = stiffness
		c = damping

	func push(impulse: Vector3) -> void:
		v += impulse

	func step(delta: float, goal := Vector3.ZERO) -> void:
		var n := ceili(delta / 0.009)
		var h := delta / n
		for i in n:
			v += ((goal - x) * k - v * c) * h
			x += v * h

	func at_rest() -> bool:
		return x.length_squared() < 0.0000002 and v.length_squared() < 0.00001

	func stop() -> void:
		x = Vector3.ZERO
		v = Vector3.ZERO


## look = 시선이 돈 빠르기(라디안/초: 좌우, 위아래), side = 옆으로 가는 속도, up = 오르내리는 속도(땅이면 0).
func step(delta: float, speed: float, sprinting: bool, look: Vector2, side: float, up: float) -> void:
	_time += delta
	walk = lerpf(walk, clampf(speed / 2.8, 0.0, 1.0), 1.0 - exp(-9.0 * delta))
	run = lerpf(run, 1.0 if sprinting else 0.0, 1.0 - exp(-(RUN_IN if sprinting else RUN_OUT) * delta))
	if walk < 0.002:
		walk = 0.0
	if run < 0.002:
		run = 0.0
	_lean = lerpf(_lean, clampf(-side * LEAN, -0.07, 0.07), 1.0 - exp(-8.0 * delta))
	if absf(_lean) < 0.0002:
		_lean = 0.0
	var goal := Vector3(clampf(-look.y * TURN_LAG, -TURN_MAX, TURN_MAX), clampf(-look.x * TURN_LAG, -TURN_MAX, TURN_MAX), 0.0)
	_lag.step(delta, goal)
	_air.step(delta, Vector3(0, clampf(-up * 0.016, -0.06, 0.07), 0))
	bump.step(delta)
	twist.step(delta)
	_still = walk == 0.0 and run == 0.0 and _lean == 0.0 and breath == 0.0 and goal == Vector3.ZERO and up == 0.0 \
			and _lag.at_rest() and _air.at_rest() and bump.at_rest() and twist.at_rest()
	if _still:
		for s: Spring in [_lag, _air, bump, twist]:
			s.stop()


func is_still() -> bool:
	return _still


func reset() -> void:
	walk = 0.0
	run = 0.0
	_lean = 0.0
	for s: Spring in [_lag, _air, bump, twist]:
		s.stop()
	_still = true


## 발이 땅에 닿을 때 손이 아래로 처진다. hard = 세기(달리기 1, 높은 곳에서 내려앉으면 더 크게).
func landed(hard: float) -> void:
	_air.push(Vector3(0, -0.55 * hard, 0.12 * hard))
	twist.push(Vector3(-0.9 * hard, 0, 0))


## 두 걸음이 한 바퀴인 사인(−1 = 왼발, 1 = 오른발이 앞).
func swing() -> float:
	return sin(stride * PI)


## 걸음에 맞춘 이동. 발이 닿은 직후 가장 낮고, 좌우로는 두 걸음에 한 번 오간다(누운 8자).
func offset(hold: float) -> Vector3:
	var pace := walk * (1.0 - run)
	var beat := cos(stride * TAU - 0.55)  # 카메라보다 조금 늦게 따라온다
	var o := Vector3(swing() * 0.011, -beat * 0.0075, 0.0) * pace
	o += Vector3(swing() * 0.05, -beat * 0.034 - 0.01, absf(swing()) * -0.02) * run
	o += Vector3(0, sin(_time * 1.5) * 0.0022, 0) * breath * (1.0 - walk)
	return (o * amount + _air.x * amount) * hold + bump.x + Vector3(_lag.x.y * 0.10, -_lag.x.x * 0.09, 0) * hold


func turn(hold: float) -> Vector3:
	var beat := cos(stride * TAU - 0.9)
	var r := Vector3(beat * 0.006, swing() * 0.008, -swing() * 0.012) * walk * (1.0 - run)
	r += Vector3(beat * 0.05, swing() * 0.09, -swing() * 0.09) * run
	r += Vector3(sin(_time * 1.5 + 0.6) * 0.004, 0, sin(_time * 0.8) * 0.003) * breath * (1.0 - walk)
	return (r * amount + Vector3(_air.x.y * 0.8, 0, _lean) * amount + _lag.x) * hold
