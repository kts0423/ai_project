## 1인칭 팔 하나: 손은 물건을 쥔 채 물건을 따라가고, 손목·팔꿈치가 꺾이며 어깨까지 이어진다.
## 메시의 자리 = 쥔 곳, +Y = 엄지 쪽, +Z = 손목 쪽(ArmMesh). 뼈 세 개(손·아래팔·위팔)는 매번 두 관절 풀이로 놓는다.
class_name ArmRig
extends MeshInstance3D

const UPPER := 0.33  # 위팔 길이(m)
const WRIST_LIMIT := deg_to_rad(66.0)  # 손목이 꺾이는 한도
const KEEP := 0.25  # 팔꿈치가 자루와 나란해질 때 손이 홱 돌지 않게 원래 쥔 쪽으로 붙드는 정도
const ROLL_RATE := 13.0  # 자루를 축으로 손이 도는 빠르기 한도(라디안/초)
const SHOULDER := Vector3(0.21, -0.27, 0.04)  # 오른 어깨(카메라 기준)
const POLE := Vector3(0.55, -0.85, 0.15)  # 팔꿈치가 향하는 쪽(오른팔)

var side := "right"
var shoulder := SHOULDER
var fresh := true  ## 막 든 물건: 앞 자세를 잇지 않는다
var budget := 0.0  ## 이번에 자루를 축으로 돌릴 수 있는 각도(라디안)
var elbow := Vector3.ZERO  ## 지금 팔꿈치(카메라 기준)

var _pole := POLE
var _skel := Skeleton3D.new()
var _wrist := Vector3.ZERO
var _reach := 0.09  # 쥔 곳에서 손목까지


func _init(p_side: String) -> void:
	side = p_side
	name = side.capitalize() + "Arm"
	cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if side == "left":
		_pole.x = -_pole.x
	shoulder = home()
	_skel.name = "Joints"
	for bone: String in ["Hand", "Forearm", "Upper"]:
		_skel.add_bone(bone)
	add_child(_skel)


## 가만히 있을 때의 어깨(카메라 기준).
func home() -> Vector3:
	return SHOULDER * Vector3(-1.0 if side == "left" else 1.0, 1, 1)


func wear(m: ArrayMesh) -> void:
	if mesh == m:
		return
	mesh = m
	_wrist = ArmMesh.wrist_of(m)
	_reach = _wrist.z
	var s := Skin.new()
	for origin: Vector3 in [Vector3.ZERO, _wrist, _wrist + ArmMesh.AXIS * ArmMesh.FOREARM]:
		s.add_bind(s.get_bind_count(), Transform3D(Basis.IDENTITY, -origin))
	skin = s
	skeleton = NodePath("Joints")


## 물건(held: 카메라 기준)의 hand 자리를 쥔다. hand = {at, thumb, elbow}(ModelLibrary.held_hands).
func grab(hand: Dictionary, held: Transform3D) -> void:
	put(held * (hand["at"] as Vector3), held.basis * (hand["thumb"] as Vector3), held.basis * ModelLibrary.arm_side(hand))


## 손을 at에 두고 엄지를 thumb 쪽으로. keep = 손목이 있으면 좋을 쪽(쥔 물건을 따라 도는 방향).
## loose = 손목이 편한 쪽으로 엄지 방향을 푸는 정도(물건을 쥐지 않은 주먹).
func put(at: Vector3, thumb: Vector3, keep: Vector3, loose := 0.0) -> void:
	var y := thumb.normalized()
	_lean_to(at)
	if loose > 0.0:
		elbow = _bend(at + keep.normalized() * _reach)
		y = y.lerp(_across(y, (elbow - at).normalized()), loose).normalized()
	var z := _across(keep, y)
	for i in 2:  # 손목 자리와 팔꿈치 자리가 서로를 정하므로 두 번 맞춘다
		elbow = _bend(at + z * _reach)
		z = _across((elbow - at).normalized() + keep.normalized() * KEEP, y)
	z = _steady(y, z)
	var b := Basis(y.cross(z), y, z)
	transform = Transform3D(b, at)
	var wrist := at + b * _wrist
	elbow = _bend(wrist)
	var fore := (b.inverse() * (elbow - wrist)).normalized()
	var turn := Quaternion(ArmMesh.AXIS, fore)
	if turn.get_angle() > WRIST_LIMIT:
		turn = Quaternion(turn.get_axis(), WRIST_LIMIT)
	var joint := _wrist + turn * ArmMesh.AXIS * ArmMesh.FOREARM
	elbow = transform * joint
	_skel.set_bone_pose_position(1, _wrist)
	_skel.set_bone_pose_rotation(1, turn)
	_skel.set_bone_pose_position(2, joint)
	_skel.set_bone_pose_rotation(2, Quaternion(ArmMesh.AXIS, (b.inverse() * (shoulder - elbow)).normalized()))


## 손이 팔 길이보다 멀리 나가면 몸이 따라 나가 어깨도 앞으로 간다(화면 아래로 비켜서).
func _lean_to(at: Vector3) -> void:
	var need := at - shoulder
	var over := need.length() - (UPPER + ArmMesh.FOREARM + _reach * 0.6)
	if over > 0.0:
		shoulder += need.normalized() * over + Vector3.DOWN * over * 0.45


## 손이 자루를 축으로 홱 돌지 않게, 바로 앞 자세에서 budget만큼만 따라 돌린다.
func _steady(y: Vector3, z: Vector3) -> Vector3:
	if fresh:
		fresh = false
		return z
	var was := basis.orthonormalized()
	var from := (Quaternion(was.y, y) * was.z) if was.y.dot(y) > -0.999 else was.z
	from = _across(from, y)
	return from.rotated(y, clampf(from.signed_angle_to(z, y), -budget, budget))


static func _across(v: Vector3, axis: Vector3) -> Vector3:
	var flat := v - axis * v.dot(axis)
	return flat.normalized() if flat.length_squared() > 0.000001 else axis.cross(Vector3.RIGHT).normalized()


## 어깨와 손목 사이의 팔꿈치. 손이 너무 멀면 팔을 곧게 편다.
func _bend(wrist: Vector3) -> Vector3:
	var d := wrist - shoulder
	var dist := maxf(d.length(), 0.05)
	var dir := d / dist
	if dist >= UPPER + ArmMesh.FOREARM:
		return wrist - dir * ArmMesh.FOREARM
	var cos_a := clampf((UPPER * UPPER + dist * dist - ArmMesh.FOREARM * ArmMesh.FOREARM) / (2.0 * UPPER * dist), -1.0, 1.0)
	return shoulder + dir * (UPPER * cos_a) + _across(_pole, dir) * (UPPER * sqrt(1.0 - cos_a * cos_a))
