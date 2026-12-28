## 1인칭 팔 하나: 손이 놓일 자리만 정하면 손목·팔꿈치·어깨를 사람 관절이 움직이는 한도 안에서 푼다.
## 왼팔은 오른팔을 좌우로 뒤집은 것이라, 안에서는 언제나 오른팔로 계산한다(HandPose의 뒤집은 세상).
class_name ArmRig
extends Node3D

const SHOULDER := Vector3(0.21, -0.27, 0.04)  # 오른 어깨(카메라 기준)
const REACH := 0.985  # 팔을 다 펴도 이만큼까지만
## 손목이 편한 범위와 한도(도): [편한 아래, 편한 위, 한도 아래, 한도 위, 무게]
const TILT := [0.0, 35.0, -55.0, 62.0, 1.0]  # 손등 쪽(+)·손바닥 쪽(−)으로 젖힘
const LEAN := [-4.0, 16.0, -18.0, 30.0, 1.3]  # 새끼 쪽(+)·엄지 쪽(−)으로 꺾임
const TWIST := [-45.0, 45.0, -80.0, 80.0, 0.8]  # 아래팔 비틀림(0 = 엄지가 팔꿈치 접히는 쪽)
const SWIVEL := 2.36  # 팔꿈치가 어깨와 손목을 잇는 축을 도는 범위(라디안)
const SWIVEL_RATE := 7.0  # 그 빠르기 한도(라디안/초)
const SCAN := 24  # 막 든 물건은 이만큼 나눠 다 훑는다
const STRAINED := 1.1  # 이보다 불편하면 다시 다 훑는다
const EASED := Vector3(-14, 10, 4)  # 아무것도 안 쥔 손의 비틀림·젖힘·꺾임(도)
const EDGE := Vector2(1.22, 0.74)  # 화면 가장자리(깊이 1m에서). 팔꿈치가 이 안으로 들어오지 않게 한다
enum { UPPER = 1, FORE0, FORE1, FORE2, HAND, FINGERS }

var side := "right"
var left := false
var near := true  ## 1인칭 화면의 팔(손만의 시야각)
var shoulder := SHOULDER  ## 어깨(카메라 기준, 왼팔은 뒤집은 값)
var hand := Transform3D.IDENTITY  ## 지금 손목(뒤집은 세상)
var elbow := Vector3.ZERO  ## 지금 팔꿈치(뒤집은 세상)
var bend := Vector3.ZERO  ## 지금 손목 각도(도): 젖힘, 꺾임, 비틀림
var forced := 0.0  ## 손목이 한도를 넘어 아래팔을 옮겨 맞춘 정도(도). 동작이 자연스러우면 0
var fresh := true  ## 막 든 물건: 앞 자세를 잇지 않는다
var budget := 0.0  ## 이번에 팔꿈치가 돌 수 있는 각도(라디안)
var skel: Skeleton3D

var _upper: float  # 위팔·아래팔 길이
var _fore: float
var _rest: Array[Quaternion] = []  # 손가락 뼈의 쉬는 방향
var _hinge: Vector3  # 쉬는 자세에서 팔꿈치가 접히는 축(손 기준)
var _along: Vector3  # 쉬는 자세의 아래팔 방향(손 기준)
var _fingers := PackedFloat32Array()
var _shade := Vector3(-2, -2, 0)
var _swivel := 0.0
# 한 번 풀 때 함께 쓰는 값
var _mid: Vector3
var _down: Vector3
var _side: Vector3
var _from: Vector3
var _round: float


func _init(p_side: String, p_near := true) -> void:
	side = p_side
	left = side == "left"
	near = p_near
	name = side.capitalize() + "Arm"
	if left:
		scale = HandPose.MIRROR
	skel = ArmMesh.make(near)
	add_child(skel)
	var at := func(i: int) -> Transform3D: return skel.get_bone_global_rest(i)
	_upper = (at.call(UPPER) as Transform3D).origin.distance_to((at.call(FORE0) as Transform3D).origin)
	_fore = (at.call(FORE0) as Transform3D).origin.length()
	_hinge = (at.call(FORE0) as Transform3D).basis.x
	_along = -(at.call(FORE0) as Transform3D).basis.z
	for i in range(FINGERS, skel.get_bone_count()):
		_rest.append(skel.get_bone_rest(i).basis.get_rotation_quaternion())


## 입은 장갑과 소매. 빈 Dictionary = 맨손에 걷은 소매.
func wear(look: Dictionary) -> void:
	ArmMesh.dress(skel, look, near)


## 쥔 물건의 가운데쯤(카메라 기준).
func palm() -> Vector3:
	return (hand * Vector3(-0.036, 0.0, -0.072)) * (HandPose.MIRROR if left else Vector3.ONE)


## 쥔 손을 놓고 팔을 푼다. pose는 카메라 기준(왼팔은 뒤집은 세상).
func put(pose: HandPose) -> void:
	hand = pose.place
	_stretch(hand.origin)
	_turn_elbow()
	_settle()
	_bend_fingers(pose.fingers)
	_shade_hand(pose.shade)


## 아무것도 쥐지 않은 손: 팔을 먼저 놓고 손을 아래팔에 맞춘다.
func reach(wrist: Vector3, turn: Vector3, shape: HandPose, out := 0.15) -> void:
	hand = eased(wrist, turn, out)
	_swivel = out
	_settle()
	_bend_fingers(shape.fingers)
	_shade_hand(shape.shade)


## 쥐는 모양이 크게 바뀌는 길: 손을 풀고 aside만큼 비켜 돌아가서 다시 쥔다. u = 0~1.
func regrasp(from: HandPose, to: HandPose, u: float, aside: Vector3) -> HandPose:
	if u <= 0.0 or u >= 1.0:
		return from if u <= 0.0 else to
	var at := from.place.origin.lerp(to.place.origin, smoothstep(0.0, 1.0, u)) + aside * sin(u * PI)
	var free := HandPose.of("", "loose").at(eased(at, EASED))
	if u < 0.5:
		return from.at(Transform3D(from.place.basis, at)).mix(free, smoothstep(0.0, 0.5, u))
	return free.mix(to.at(Transform3D(to.place.basis, at)), smoothstep(0.5, 1.0, u))


## 손목이 wrist에 있을 때 아래팔에 자연스럽게 이어지는 손의 자세.
## turn = 아래팔에 견준 비틀림·젖힘·꺾임(도), out = 팔꿈치가 벌어진 정도(라디안).
func eased(wrist: Vector3, turn: Vector3, out := 0.15) -> Transform3D:
	_stretch(wrist)
	var elbow_side := _down * cos(out) + _side * sin(out)
	var fore := (wrist - _mid - elbow_side * _round) / _fore
	var y := _across(-elbow_side, fore).rotated(fore, deg_to_rad(turn.x))
	return Transform3D(_frame(y.cross(-fore), -fore) * Basis(Vector3.UP, -deg_to_rad(turn.y)) * Basis(Vector3.RIGHT, -deg_to_rad(turn.z)), wrist)


## 어깨와 손목을 잇는 축과, 팔꿈치가 도는 둥근 길.
func _stretch(wrist: Vector3) -> void:
	_from = shoulder
	var way := wrist - _from
	var dist := way.length()
	if dist > (_upper + _fore) * REACH:  # 모자라면 어깨가 따라 나간다
		dist = (_upper + _fore) * REACH
		_from = wrist - way.normalized() * dist
	var axis := (wrist - _from) / dist
	var open := acos(clampf((_upper * _upper + dist * dist - _fore * _fore) / (2.0 * _upper * dist), -1.0, 1.0))
	_mid = _from + axis * cos(open) * _upper
	_round = sin(open) * _upper
	_down = _across(Vector3(0.35, -1.0, 0.0), axis)
	_side = axis.cross(_down)


## 팔꿈치를 편한 쪽으로 돌린다: 막 든 물건은 다 훑고, 그 뒤로는 이웃한 각도로만 옮겨 간다.
## 이어 오다 막다른 곳에 들어 손목이 힘들어졌으면 다시 훑어서 더 편한 쪽으로 빠져나온다.
func _turn_elbow() -> void:
	if fresh:
		fresh = false
		_swivel = _easiest()
		for step: float in [0.09, 0.04]:
			_swivel += _downhill(step, step)
	elif budget > 0.0:
		if _strain(_swivel) > STRAINED:
			_swivel = move_toward(_swivel, _easiest(), budget)
		else:
			_swivel = clampf(_swivel + _downhill(0.08, budget), -SWIVEL, SWIVEL)


func _easiest() -> float:
	var best := INF
	var at := 0.0
	for i in SCAN:
		var t := (float(i) / (SCAN - 1) - 0.5) * 2.0 * SWIVEL
		var c := _strain(t)
		if c < best:
			best = c
			at = t
	return at


## 이웃한 두 각도와 견주어 덜 힘든 쪽으로 옮길 만큼.
func _downhill(step: float, limit: float) -> float:
	var a := _strain(_swivel - step)
	var b := _strain(_swivel)
	var c := _strain(_swivel + step)
	var curve := a + c - 2.0 * b
	var move := (a - c) / (2.0 * curve) * step if curve > 0.0001 else signf(a - c) * step
	return clampf(move, -minf(limit, step * 2.0), minf(limit, step * 2.0))


## 팔꿈치를 t만큼 돌렸을 때의 불편한 정도.
func _strain(t: float) -> float:
	var out := _down * cos(t) + _side * sin(t)
	var e := _mid + out * _round
	var w := _angles((hand.origin - e) / _fore, out)
	var cost := 0.25 * (1.0 - cos(t)) + _soft(w.x, TILT) + _soft(w.y, LEAN) + _soft(w.z, TWIST)
	if e.z < -0.05:  # 팔꿈치는 화면 밖에
		cost += maxf(0.0, 1.0 - maxf(absf(e.x / e.z) / EDGE.x, e.y / e.z / EDGE.y)) * 9.0
	return cost


## 손목 각도(도). fore = 팔꿈치에서 손목 쪽, out = 팔꿈치가 튀어나온 쪽.
func _angles(fore: Vector3, out: Vector3) -> Vector3:
	var d := fore * hand.basis  # 손에서 본 아래팔 방향. 곧으면 (0, 0, -1)
	var fold := _across(-out, fore)
	var thumb := _across(hand.basis.y, fore)
	return Vector3(rad_to_deg(atan2(-d.x, -d.z)), rad_to_deg(asin(clampf(d.y, -1.0, 1.0))), rad_to_deg(atan2(fold.cross(thumb).dot(fore), fold.dot(thumb))))


## 편한 범위 안이면 0, 한도에서 1, 넘으면 빠르게 커진다.
static func _soft(x: float, range_: Array) -> float:
	var over := 0.0
	if x < range_[0]:
		over = (range_[0] - x) / (range_[0] - range_[2])
	elif x > range_[1]:
		over = (x - range_[1]) / (range_[3] - range_[1])
	else:
		return 0.0
	return (over * over if over < 1.0 else 1.0 + 8.0 * (over - 1.0)) * float(range_[4])


## 고른 팔꿈치로 팔뼈를 놓는다. 그래도 손목이 한도를 넘으면 아래팔을 한도에 맞추고, 화면 밖의 어깨를 옮긴다.
func _settle() -> void:
	var wrist := hand.origin
	var out := _down * cos(_swivel) + _side * sin(_swivel)
	elbow = _mid + out * _round
	var fore := (wrist - elbow) / _fore
	bend = _angles(fore, out)
	var tilt := clampf(bend.x, TILT[2], TILT[3])
	var lean := clampf(bend.y, LEAN[2], LEAN[3])
	forced = maxf(absf(tilt - bend.x), absf(lean - bend.y))
	if tilt != bend.x or lean != bend.y:
		var flat := cos(deg_to_rad(lean))
		fore = hand.basis * Vector3(-sin(deg_to_rad(tilt)) * flat, sin(deg_to_rad(lean)), -cos(deg_to_rad(tilt)) * flat)
		elbow = wrist - fore * _fore
		_from = elbow + (_from - elbow).normalized() * _upper
		bend.x = tilt
		bend.y = lean
	var hinge := fore.cross(_across(-out, fore))
	# 손목의 꺾임을 뺀 손의 비틀림: 아래팔 셋이 나눠 돈다
	var straight := Quaternion((hand.basis * _along).normalized(), fore)
	var twist := hinge.signed_angle_to(_across(straight * (hand.basis * _hinge), fore), fore)
	var up := (elbow - _from) / _upper
	skel.set_bone_pose(UPPER, Transform3D(_frame(_across(hinge, up), -up), _from))
	for i in 3:
		skel.set_bone_pose(FORE0 + i, Transform3D(_frame(hinge.rotated(fore, twist * 0.5 * i), -fore), elbow + fore * _fore * 0.5 * i))
	skel.set_bone_pose(HAND, hand)


func _bend_fingers(angles: PackedFloat32Array) -> void:
	if angles == _fingers:
		return
	_fingers = angles
	for f in 5:
		for k in 3:
			var i := f * HandPose.JOINTS
			var q := Quaternion(Vector3.RIGHT, angles[i + 1 + k])
			if k == 0:
				q = Quaternion(Vector3.FORWARD, angles[i]) * q * Quaternion(Vector3.UP, angles[i + 4])
			skel.set_bone_pose_rotation(FINGERS + f * 3 + k, _rest[f * 3 + k] * q)


func _shade_hand(rows: Vector3) -> void:
	if rows == _shade:
		return
	_shade = rows
	for part: String in ["Palm", "Glove"]:
		var m := ArmMesh.part(skel, part).material_override as ShaderMaterial
		m.set_shader_parameter("shade_rows", rows)


static func _frame(x: Vector3, z: Vector3) -> Basis:
	return Basis(x, z.cross(x), z)


static func _across(v: Vector3, axis: Vector3) -> Vector3:
	var flat := v - axis * v.dot(axis)
	return flat.normalized() if flat.length_squared() > 0.000001 else axis.cross(Vector3.RIGHT).normalized()
