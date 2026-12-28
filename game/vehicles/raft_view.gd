## 뗏목의 겉모습: 노와 노를 쥔 두 손. 한쪽에서 몇 번 젓고 뱃머리 앞으로 돌려 반대쪽으로 넘기며, 그때 두 손이 자리를 바꿔 쥔다.
## 자리는 모두 모는 사람의 눈 기준(앞 = -Z, m)으로 오른쪽에서 저을 때를 적고, 왼쪽은 좌우를 뒤집는다.
class_name RaftView
extends VehicleView

## 한 번 젓기: [시각 0~1, 손잡이 끝의 자리, 노깃 쪽 방향]
const STROKE := [
	[0.0, Vector3(0.14, -0.13, -0.27), Vector3(0.7, -0.6, -0.32)], [0.28, Vector3(0.13, -0.11, -0.35), Vector3(0.78, -0.625, 0.0)],
	[0.55, Vector3(0.13, -0.15, -0.4), Vector3(0.76, -0.55, 0.3)], [0.78, Vector3(0.1, -0.21, -0.32), Vector3(0.92, -0.38, 0.02)],
]
const STROKES := 3  # 한쪽에서 이만큼 젓고 반대쪽으로 넘긴다
const EXIT := 0.55  # 노깃이 물에서 나오는 시각
## 반대쪽으로 넘기는 길(마지막으로 저은 뒤)
const PASS := [[0.66, Vector3(-0.11, -0.17, 0.0), Vector3(0.78, -0.46, -0.42)], [0.78, Vector3(-0.08, -0.08, 0.25), Vector3(0.18, -0.51, -0.84)], [0.9, Vector3(-0.02, -0.2, 0.04), Vector3(-0.49, -0.3, -0.82)]]
## 손을 바꿔 쥐는 때: 손잡이 끝을 쥔 손이 먼저 놓고 자루를 새로 잡으면(SWAP), 자루를 쥐었던 손이 놓고 1.0에 손잡이 끝을 잡는다
const SWAP := 0.77
const ASIDE := [Vector3(0.0, 0.04, -0.05), Vector3(0.13, 0.04, -0.05)]  # 그때 노에서 비켜나는 쪽
const LONG := 1.15  # 노 모델을 늘리는 배율(뗏목 가운데에서 물에 닿게)
const LYING := Vector3(0.47, 0.445, 0.25)  # 아무도 안 저을 때 갑판에 놓인 자리(모델 기준)
const TOP := 0.745  # 손잡이 끝(모델 기준)
const TOP_HAND := 0.05  # 손잡이 끝에서 두 손까지(m)
const LOW_HAND := 0.6
const NEXT_HAND := 0.41  # 넘기면서 새로 잡는 곳. 저으며 LOW_HAND까지 내려간다
## 노를 쥔 팔: [팔꿈치가 있는 쪽, 어깨가 나간 만큼](오른팔). 위를 쥔 손, 아래를 쥔 손, 넘기는 동안의 두 손(놓을 손, 새로 잡은 손)
const ARMS := [
	[Vector3(-0.02, -0.43, 0.04), Vector3(-0.02, -0.1, -0.17)], [Vector3(0.58, -0.42, -0.03), Vector3(0.22, -0.18, -0.15)],
	[Vector3(0.61, -0.8, 0.13), Vector3(0.02, -0.14, 0.0)], [Vector3(0.68, -0.64, -0.02), Vector3(0.17, -0.11, 0.0)],
]

var _top := Vector3.ZERO  # 손잡이 끝
var _blade := Vector3.RIGHT  # 노깃 쪽
var _side := 1.0  # 젓는 쪽: 오른쪽 +1, 왼쪽 -1
var _time := 0.0  # 그쪽에서 저은 횟수(소수 = 한 번 젓는 가운데)


func setup(p_def: Dictionary, wheel_list: Array) -> void:
	super(p_def, wheel_list)
	lay_paddle()


## 아무도 젓지 않으면 노는 갑판에 놓여 있다.
func lay_paddle() -> void:
	_steer.transform = Transform3D(Basis(Vector3.RIGHT, PI * 0.5).scaled_local(Vector3(1, LONG, 1)), LYING)


## 노 젓기: phase는 저은 만큼(π마다 한 번), push는 힘(0이면 물에 가만히 담가 둔다).
func pose_paddle(phase: float, push: float) -> void:
	_time = fposmod(phase / PI, STROKES * 2)
	_side = 1.0 if _time < STROKES else -1.0
	_time = fmod(_time, STROKES)
	var t := fmod(_time, 1.0)
	var now: Array
	if is_passing(phase):
		now = _along([STROKE[1], STROKE[2]] + PASS + [_other_side(STROKE[0]), _other_side(STROKE[1])], t)
	elif _time > STROKES - 1 and t > float(STROKE[1][0]):
		now = _along([STROKE[0], STROKE[1], STROKE[2], PASS[0]], t)
	else:
		var last: Array = STROKE[-1]
		var round_ := [[float(last[0]) - 1.0, last[1], last[2]]]
		round_.append_array(STROKE)
		for k: Array in STROKE.slice(0, 2):
			round_.append([float(k[0]) + 1.0, k[1], k[2]])
		now = _along(round_, t)
	var still: Array = STROKE[1]
	var hold := maxf(push, _crossing())
	var flip := Vector3(_side, 1.0, 1.0)
	_top = (still[1] as Vector3).lerp(now[0], hold) * flip
	_blade = ((still[2] as Vector3).normalized().lerp(now[1], hold) * flip).normalized()
	var e: Array = def["eye"]
	var eye := Transform3D(Basis(Vector3.UP, PI), Vector3(e[0], e[1], e[2]))
	var up := eye.basis * -_blade
	var flat := up.cross(Vector3.BACK).normalized() if absf(up.z) < 0.9 else Vector3.RIGHT
	_steer.transform = Transform3D(Basis(flat, up, flat.cross(up)), eye * _top) * Transform3D(Basis.from_scale(Vector3(1, LONG, 1)), Vector3(0, -TOP * LONG, 0))
	_place_hands()


## 노를 반대쪽으로 넘기는 중인가. 이때 멈추면 어정쩡하므로 끝까지 넘긴다.
static func is_passing(phase: float) -> bool:
	var t := fposmod(phase / PI, STROKES)
	return t > STROKES - 1 + EXIT


## 넘기는 정도 0 → 1 → 0.
func _crossing() -> float:
	var t := _time - (STROKES - 1)
	return smoothstep(EXIT, 0.68, t) * (1.0 - smoothstep(0.88, 1.0, t))


## 열쇠들을 매끈하게 이은 길의 t에서의 [손잡이 끝, 노깃 쪽]. 맨 앞과 맨 뒤 열쇠는 이어 주는 데만 쓴다.
static func _along(keys: Array, t: float) -> Array:
	var i := 2
	while i < keys.size() - 2 and t > float(keys[i][0]):
		i += 1
	var a: Array = keys[i - 1]
	var b: Array = keys[i]
	var h := float(b[0]) - float(a[0])
	var u := clampf((t - float(a[0])) / h, 0.0, 1.0)
	var out := []
	for k in [1, 2]:
		var p: Vector3 = a[k]
		var q: Vector3 = b[k]
		out.append(p.cubic_interpolate_in_time(q, keys[i - 2][k], keys[i + 1][k], u, h, float(keys[i - 2][0]) - float(a[0]), float(keys[i + 1][0]) - float(a[0])))
	out[1] = (out[1] as Vector3).normalized()
	return out


static func _other_side(key: Array) -> Array:
	return [float(key[0]) + 1.0, (key[1] as Vector3) * HandPose.MIRROR, (key[2] as Vector3) * HandPose.MIRROR]


## 젓는 쪽의 손이 자루를, 다른 손이 손잡이 끝을 쥔다. 넘길 때는 손잡이 끝을 쥔 손이 먼저 자루로 옮겨 잡고, 자루를 쥔 손이 끝으로 간다.
func _place_hands() -> void:
	for side: String in _hands:
		var arm: ArmRig = _hands[side]
		if not arm.visible:
			continue
		var low := arm.left == (_side < 0.0)
		var t := _time - (STROKES - 1)
		if t < EXIT:
			var slid := smoothstep(0.0, 0.3, _time)  # 막 바꿔 쥔 손이 자루를 따라 내려간다
			_grasp(arm, _arm(1, 1, 0.0) if low else _arm(0, 0, 0.0), lerpf(NEXT_HAND, LOW_HAND, slid) if low else TOP_HAND)
		elif low:  # 자루를 쥔 채 노를 돌리고, 다른 손이 잡으면 손잡이 끝으로 간다
			_regrasp(arm, _arm(1, 2, smoothstep(EXIT, 0.72, t)), LOW_HAND, _arm(0, 0, 0.0), TOP_HAND, (t - SWAP) / (1.0 - SWAP), ASIDE[1])
		else:  # 자루를 새로 잡고, 노가 이쪽으로 넘어오는 대로 젓는 자세가 된다
			_regrasp(arm, _arm(0, 0, 0.0), TOP_HAND, _arm(3, 1, smoothstep(0.84, 1.0, t)), NEXT_HAND, (t - EXIT) / (SWAP - EXIT), ASIDE[0])


## 두 자세 사이의 [팔꿈치가 있는 쪽, 어깨가 나간 만큼].
static func _arm(from: int, to: int, k: float) -> Array[Vector3]:
	return [(ARMS[from][0] as Vector3).lerp(ARMS[to][0], k), (ARMS[from][1] as Vector3).lerp(ARMS[to][1], k)]


## 노를 쥔 손. mark = 손잡이 끝에서 잰 자리.
func _grasp(arm: ArmRig, how: Array[Vector3], mark: float) -> void:
	arm.shoulder = ArmRig.SHOULDER + how[1]
	arm.budget = 1.0
	arm.put(_at(arm, how[0], mark))


func _at(arm: ArmRig, elbow: Vector3, mark: float) -> HandPose:
	var mirror := HandPose.MIRROR if arm.left else Vector3.ONE
	return HandPose.of("pole", "right").around((_top + _blade * mark) * mirror, -_blade * mirror, elbow)


## 노를 놓고 aside 쪽으로 비켜 돌아가 다른 자리를 잡는다. u = 0(쥐고 있음) → 1(새로 쥠).
func _regrasp(arm: ArmRig, from: Array[Vector3], mark: float, to: Array[Vector3], next: float, u: float, aside: Vector3) -> void:
	arm.shoulder = ArmRig.SHOULDER + from[1].lerp(to[1], smoothstep(0.0, 1.0, u))
	arm.budget = 1.0
	arm.put(arm.regrasp(_at(arm, from[0], mark), _at(arm, to[0], next), u, aside))
