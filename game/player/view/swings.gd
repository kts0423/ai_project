## 휘두르기 동작표와 재생. 물건마다 쉬는 자세가 달라도 같은 표를 쓴다: 자세는 쥔 손의 자리와 자루·날이 향하는 쪽으로 적고,
## 0(들고 있음) → 젖힘 → 닿음까지는 한 길, 그 뒤는 맞았는지에 따라 갈라진다(빗나감 = 끝까지 휘두름, 맞음 = 멈칫하고 튕겨 나옴).
class_name Swings
extends RefCounted

const LONGEST := 0.95  # 한 번 휘두르는 가장 긴 시간(초)
const FULL := 0.97  # 공격 간격에서 동작이 차지하는 비율
const COMBO := 0.9  # 이만큼 안에 다시 휘두르면 다음 모양으로 잇는다(초)
## 누른 뒤 닿기까지: 공격 간격의 비율과 한도(초)
const STRIKE_SHARE := 0.32
const STRIKE_MIN := 0.12
const STRIKE_MAX := 0.28
const HOLD := 0.055  # 맞았을 때 멈칫하는 시간(초)

## 자세 = [시각, 손 자리(카메라 기준 m), 자루 끝이 향하는 쪽, 날이 향하는 쪽, 지나가는 기세(0 = 거기서 멈춤, 1 = 그대로 지나감)].
## strike의 시각은 0 = 누름, 1 = 닿음. miss·hit의 시각은 0 = 닿음, 1 = 다시 든 자세.
const TRACKS := {
	# 도끼: 오른 어깨 위로 젖혔다가 왼쪽 아래로 비스듬히 찍는다
	"chop": [{
		"strike": [[0.55, Vector3(0.22, 0.03, -0.33), Vector3(0.34, 0.86, 0.3), Vector3(-0.45, 0.45, -0.8), 0.15]],
		"hit_at": [Vector3(0.16, -0.18, -0.56), Vector3(-0.52, 0.47, -0.71), Vector3(-0.62, -0.72, -0.2)],
		"miss": [[0.16, Vector3(0.0, -0.32, -0.52), Vector3(-0.7, -0.42, -0.56), Vector3(-0.35, -0.75, 0.5), 0.8],
			[0.34, Vector3(-0.08, -0.4, -0.42), Vector3(-0.8, -0.5, -0.2), Vector3(-0.1, -0.5, 0.8), 0.1],
			[0.68, Vector3(0.12, -0.36, -0.36), Vector3(-0.35, 0.7, -0.62), Vector3(-0.3, -0.5, -0.8), 0.9]],
	}, {
		"strike": [[0.55, Vector3(0.16, 0.06, -0.34), Vector3(0.12, 0.9, 0.36), Vector3(-0.2, 0.45, -0.88), 0.15]],
		"hit_at": [Vector3(0.12, -0.18, -0.57), Vector3(-0.32, 0.5, -0.8), Vector3(-0.3, -0.86, -0.4)],
		"miss": [[0.16, Vector3(0.01, -0.34, -0.52), Vector3(-0.3, -0.62, -0.72), Vector3(-0.2, -0.72, 0.66), 0.8],
			[0.34, Vector3(0.03, -0.42, -0.42), Vector3(-0.4, -0.88, -0.2), Vector3(-0.1, -0.2, 0.95), 0.1],
			[0.68, Vector3(0.13, -0.36, -0.36), Vector3(-0.28, 0.72, -0.62), Vector3(-0.2, -0.55, -0.8), 0.9]],
	}],
	# 곡괭이: 머리 위로 들어 곧게 내리찍는다
	"pick": [{
		"strike": [[0.58, Vector3(0.13, 0.08, -0.32), Vector3(0.1, 0.8, 0.55), Vector3(0.0, 0.6, -0.8), 0.1]],
		"hit_at": [Vector3(0.1, -0.18, -0.56), Vector3(-0.2, 0.52, -0.83), Vector3(-0.1, -0.86, -0.5)],
		"miss": [[0.16, Vector3(0.03, -0.33, -0.52), Vector3(-0.12, -0.55, -0.82), Vector3(0.0, -0.8, 0.55), 0.8],
			[0.34, Vector3(0.02, -0.42, -0.42), Vector3(-0.1, -0.85, -0.5), Vector3(0, -0.5, 0.85), 0.1],
			[0.68, Vector3(0.11, -0.36, -0.36), Vector3(-0.2, 0.72, -0.66), Vector3(0, -0.6, -0.75), 0.9]],
	}],
	# 몽둥이: 오른쪽에서 왼쪽으로 후려치고, 이어서 치면 되돌려 친다
	"bash": [{
		"strike": [[0.55, Vector3(0.28, -0.03, -0.32), Vector3(0.7, 0.62, 0.3), Vector3(-0.6, 0.3, -0.7), 0.15]],
		"hit_at": [Vector3(0.14, -0.16, -0.57), Vector3(-0.46, 0.36, -0.81), Vector3(-0.85, -0.4, 0.2)],
		"miss": [[0.16, Vector3(-0.08, -0.22, -0.52), Vector3(-0.92, 0.0, -0.36), Vector3(-0.35, -0.5, 0.78), 0.8],
			[0.36, Vector3(-0.16, -0.34, -0.38), Vector3(-0.92, 0.1, 0.36), Vector3(0.2, -0.5, 0.8), 0.1],
			[0.7, Vector3(0.07, -0.34, -0.36), Vector3(-0.5, 0.68, -0.5), Vector3(-0.4, -0.5, -0.75), 0.9]],
	}, {
		"strike": [[0.55, Vector3(-0.08, -0.1, -0.36), Vector3(-0.74, 0.62, 0.16), Vector3(0.5, 0.3, -0.8), 0.15]],
		"hit_at": [Vector3(0.06, -0.18, -0.57), Vector3(-0.14, 0.42, -0.9), Vector3(0.85, -0.45, -0.2)],
		"miss": [[0.16, Vector3(0.19, -0.24, -0.5), Vector3(0.72, -0.05, -0.68), Vector3(0.5, -0.6, 0.6), 0.8],
			[0.36, Vector3(0.28, -0.34, -0.36), Vector3(0.96, 0.05, -0.1), Vector3(0.1, -0.6, 0.75), 0.1],
			[0.7, Vector3(0.19, -0.33, -0.36), Vector3(0.2, 0.75, -0.6), Vector3(0.1, -0.5, -0.8), 0.9]],
	}],
	# 칼: 찌르기와 옆으로 긋기를 번갈아
	"stab": [{
		"strike": [[0.5, Vector3(0.21, -0.17, -0.24), Vector3(-0.16, 0.18, -0.97), Vector3(-0.25, -0.95, -0.1), 0.1]],
		"hit_at": [Vector3(0.06, -0.19, -0.58), Vector3(-0.17, 0.33, -0.93), Vector3(-0.35, -0.93, -0.1)],
		"miss": [[0.14, Vector3(0.02, -0.18, -0.63), Vector3(-0.2, 0.3, -0.93), Vector3(-0.4, -0.9, 0.0), 0.0],
			[0.6, Vector3(0.17, -0.24, -0.38), Vector3(-0.2, 0.5, -0.84), Vector3(-0.2, -0.8, -0.5), 0.8]],
	}, {
		"strike": [[0.5, Vector3(0.31, -0.06, -0.34), Vector3(0.45, 0.55, -0.7), Vector3(-0.8, 0.2, -0.5), 0.15]],
		"hit_at": [Vector3(0.07, -0.13, -0.58), Vector3(-0.3, 0.16, -0.94), Vector3(-0.9, -0.4, 0.2)],
		"miss": [[0.18, Vector3(-0.14, -0.22, -0.48), Vector3(-0.9, -0.04, -0.42), Vector3(-0.4, -0.5, 0.75), 0.6],
			[0.36, Vector3(-0.16, -0.32, -0.38), Vector3(-0.96, 0.05, -0.1), Vector3(-0.1, -0.7, 0.7), 0.1],
			[0.72, Vector3(0.07, -0.3, -0.36), Vector3(-0.5, 0.55, -0.66), Vector3(-0.3, -0.7, -0.6), 0.9]],
	}],
	# 창: 뒤로 당겼다가 곧게 내지른다
	"thrust": [{
		"strike": [[0.55, Vector3(0.18, -0.2, -0.16), Vector3(-0.13, 0.1, -0.98), Vector3(0, -1, 0), 0.05]],
		"hit_at": [Vector3(0.09, -0.13, -0.58), Vector3(-0.09, 0.08, -0.99), Vector3(0, -1, 0)],
		"miss": [[0.14, Vector3(0.06, -0.13, -0.62), Vector3(-0.09, 0.06, -0.99), Vector3(0, -1, 0), 0.0],
			[0.6, Vector3(0.15, -0.22, -0.3), Vector3(-0.16, 0.12, -0.98), Vector3(0, -1, 0), 0.6]],
	}],
	# 망치·붓처럼 가볍게 두드리는 도구
	"tap": [{
		"strike": [[0.5, Vector3(0.16, -0.08, -0.36), Vector3(0.05, 0.96, 0.05), Vector3(-0.2, 0.1, -0.97), 0.15]],
		"hit_at": [Vector3(0.12, -0.17, -0.52), Vector3(-0.3, 0.45, -0.84), Vector3(-0.3, -0.85, -0.42)],
		"miss": [[0.2, Vector3(0.09, -0.23, -0.52), Vector3(-0.36, 0.16, -0.92), Vector3(-0.3, -0.92, -0.1), 0.4],
			[0.6, Vector3(0.13, -0.24, -0.42), Vector3(-0.28, 0.66, -0.7), Vector3(-0.2, -0.7, -0.66), 0.8]],
	}],
	# 낚싯대: 어깨 너머로 젖혔다가 앞으로 휙 넘긴다
	"cast": [{
		"strike": [[0.6, Vector3(0.19, -0.08, -0.3), Vector3(0.12, 0.93, 0.34), Vector3(0, 0.34, -0.93), 0.05]],
		"hit_at": [Vector3(0.15, -0.12, -0.54), Vector3(-0.08, 0.5, -0.86), Vector3(0, -0.86, -0.5)],
		"miss": [[0.2, Vector3(0.11, -0.17, -0.56), Vector3(-0.1, 0.16, -0.98), Vector3(0, -0.98, -0.16), 0.3],
			[0.6, Vector3(0.13, -0.19, -0.48), Vector3(-0.12, 0.34, -0.93), Vector3(0, -0.93, -0.34), 0.8]],
	}],
	# 던지기: 물건은 이미 손을 떠났다(젖히는 앞부분 없음)
	"throw": [{
		"strike": [[0.4, Vector3(0.21, 0.05, -0.36), Vector3(0.1, 0.95, 0.1), Vector3(0, 0.1, -1), 0.6]],
		"hit_at": [Vector3(0.07, -0.02, -0.64), Vector3(-0.2, 0.3, -0.92), Vector3(0, -0.92, -0.3)],
		"miss": [[0.3, Vector3(0.02, -0.26, -0.56), Vector3(-0.35, -0.5, -0.78), Vector3(0, -0.8, 0.5), 0.6],
			[1.0, Vector3(0.07, -0.6, -0.3), Vector3(-0.2, -0.2, -0.95), Vector3(0, -0.95, 0.2), 0.0]],
	}],
}
## 주먹: [시각, 지르는 주먹의 자리, 다른 주먹의 자리, 기세]. 오른손 기준이고 왼손은 좌우를 뒤집는다. 뻗으며 엄지가 안쪽으로 돈다.
const PUNCH := {
	"strike": [[0.45, Vector3(0.17, -0.22, -0.3), Vector3(-0.09, -0.17, -0.42), 0.1]],
	"hit_at": [Vector3(0.04, -0.07, -0.7), Vector3(-0.14, -0.22, -0.32)],
	"miss": [[0.13, Vector3(0.0, -0.06, -0.73), Vector3(-0.15, -0.23, -0.31), 0.0], [0.55, Vector3(0.12, -0.2, -0.4), Vector3(-0.12, -0.21, -0.4), 0.7]],
}

var kind := "chop"
var strike := 0.2  ## 누른 뒤 닿기까지(초)
var length := 0.6  ## 다시 들 때까지(초)
var time := -1.0  ## 지난 시간(초). 음수 = 안 휘두름
var landed := -1  ## 닿은 순간의 결과: -1 = 아직, 0 = 빗나감, 1 = 맞음
var turn := 0  ## 이어 치는 모양의 번호
var _since := 99.0  # 앞 동작이 시작되고 지난 시간
var _rest := Transform3D.IDENTITY
var _path: Array = []  # 닿을 때까지의 열쇠 자세: [시각(초), 자리, 회전 벡터, 기세]
var _after: Array = []  # 닿은 뒤


## 이 공격 간격에서 누른 뒤 닿기까지 걸리는 시간.
static func strike_time(cooldown: float) -> float:
	return clampf(cooldown * STRIKE_SHARE, STRIKE_MIN, STRIKE_MAX)


func active() -> bool:
	return time >= 0.0


## 지금 얼마나 휘둘렀는가: 0 = 시작, 1 = 닿음, 2 = 끝.
func progress() -> float:
	if time < 0.0:
		return 0.0
	return time / strike if time < strike else 1.0 + (time - strike) / maxf(length - strike, 0.01)


func start(p_kind: String, cooldown: float, rest: Transform3D) -> void:
	kind = p_kind
	var shapes: Array = TRACKS.get(kind, [{}])
	turn = (turn + 1) if _since < maxf(COMBO, cooldown + 0.35) else 0
	strike = strike_time(cooldown)
	length = minf(cooldown * FULL, LONGEST)
	time = 0.0
	_since = 0.0
	landed = -1
	_rest = rest
	if kind == "punch":
		return
	var shape: Dictionary = shapes[turn % shapes.size()]
	var at: Array = shape["hit_at"]
	_path = [_key(0.0, rest.origin, rest.basis, 0.0)]
	for k: Array in shape["strike"]:
		_path.append(_key(float(k[0]) * strike, k[1], _facing(k[2], k[3]), k[4]))
	_path.append(_key(strike, at[0], _facing(at[1], at[2]), 1.6))  # 닿을 때가 가장 빠르게
	_after = _rest_of(shape["miss"], 1.0)
	_unwind(_path)


func stop() -> void:
	time = -1.0
	_since = 99.0


func step(delta: float) -> void:
	_since += delta
	if time < 0.0:
		return
	time += delta
	if time >= length:
		time = -1.0


## 닿은 순간: 맞았으면 그 자리에서 멈칫하고 튕겨 나온다.
func land(hit: bool) -> void:
	landed = 1 if hit else 0
	if not hit or kind == "punch" or _path.is_empty():
		return
	var at: Array = _path[-1]
	var back: Array = _path[-2]
	var rebound := 0.0 if kind in ["stab", "thrust"] else 0.22
	var from := strike + HOLD
	_after = [[strike, at[1], at[2], 0.0], [from, (at[1] as Vector3) + Vector3(0, -0.006, -0.01), at[2], 0.0]]
	_after.append([from + (length - from) * 0.3, (at[1] as Vector3).lerp(back[1], 0.3) + Vector3(0, 0, 0.05), (at[2] as Vector3).lerp(back[2], rebound), 0.5])
	_after.append([length, _rest.origin, _vec(_rest.basis), 0.0])
	_unwind(_after)


## 지금 물건의 자세(카메라 기준).
func pose() -> Transform3D:
	var keys := _path if time < strike else _after
	var v := _sample(keys, time)
	return Transform3D(_basis(v[1]), v[0])


## 주먹의 자리: [지르는 손, 다른 손]. rest = 쉬는 자리(둘 다 오른손 기준으로 뒤집은 값).
func fists(rest: Vector3) -> Array[Vector3]:
	var other := rest * Vector3(-1, 1, 1)
	var keys: Array = [[0.0, rest, other, 0.0]]
	for k: Array in PUNCH["strike"]:
		keys.append([float(k[0]) * strike, k[1], k[2], k[3]])
	keys.append([strike, PUNCH["hit_at"][0], PUNCH["hit_at"][1], 1.0 if landed != 1 else 0.0])
	if landed == 1:
		keys.append([strike + HOLD, PUNCH["hit_at"][0], PUNCH["hit_at"][1], 0.0])
	for k: Array in PUNCH["miss"].slice(1 if landed == 1 else 0):
		keys.append([strike + float(k[0]) * (length - strike), k[1], k[2], k[3]])
	keys.append([length, rest, other, 0.0])
	var v := _sample(keys, time)
	return [v[0], v[1]]


func _rest_of(shape: Array, flow: float) -> Array:
	var out: Array = [[strike, _path[-1][1], _path[-1][2], flow]]
	for k: Array in shape:
		out.append(_key(strike + float(k[0]) * (length - strike), k[1], _facing(k[2], k[3]), k[4]))
	if float(shape[-1][0]) < 1.0:
		out.append(_key(length, _rest.origin, _rest.basis, 0.0))
	_unwind(out)
	return out


func _key(t: float, at: Vector3, b: Basis, flow: float) -> Array:
	return [t, at, _vec(b), flow]


## 자루 끝이 haft, 날이 blade 쪽을 보는 자세(모델: -Z = 자루 끝, -Y = 날).
static func _facing(haft: Vector3, blade: Vector3) -> Basis:
	var z := -haft.normalized()
	var y := -(blade - z * blade.dot(z)).normalized()
	return Basis(y.cross(z), y, z)


## 쉬는 자세에서 본 회전 벡터(축 × 각도).
func _vec(b: Basis) -> Vector3:
	var q := (_rest.basis.inverse() * b).get_rotation_quaternion()
	if q.w < 0.0:
		q = -q
	return q.get_axis() * q.get_angle() if q.get_angle() > 0.0001 else Vector3.ZERO


func _basis(v: Vector3) -> Basis:
	var angle := v.length()
	return _rest.basis * Basis(v / angle, angle) if angle > 0.0001 else _rest.basis


## 이웃한 자세끼리 짧은 쪽으로 돌게 회전 벡터를 고른다.
static func _unwind(keys: Array) -> void:
	for i in range(1, keys.size()):
		var a: Vector3 = keys[i - 1][2]
		var b: Vector3 = keys[i][2]
		if b.length() < 0.0001:
			continue
		var other := b - b.normalized() * TAU
		if other.distance_squared_to(a) < b.distance_squared_to(a):
			keys[i][2] = other


## 열쇠 사이를 3차 곡선으로 잇는다. 기세가 0인 열쇠에서는 멈추고, 1이면 이웃 열쇠를 잇는 빠르기로 지나간다.
static func _sample(keys: Array, t: float) -> Array[Vector3]:
	var n := keys.size()
	var i := 1
	while i < n - 1 and t > float(keys[i][0]):
		i += 1
	var a: Array = keys[i - 1]
	var b: Array = keys[i]
	var h := maxf(float(b[0]) - float(a[0]), 0.0001)
	var u := clampf((t - float(a[0])) / h, 0.0, 1.0)
	var out: Array[Vector3] = []
	for c: int in [1, 2]:
		var va := _speed(keys, i - 1, c) * h
		var vb := _speed(keys, i, c) * h
		var p: Vector3 = a[c]
		var q: Vector3 = b[c]
		var u2 := u * u
		var u3 := u2 * u
		out.append(p * (2.0 * u3 - 3.0 * u2 + 1.0) + va * (u3 - 2.0 * u2 + u) + q * (3.0 * u2 - 2.0 * u3) + vb * (u3 - u2))
	return out


static func _speed(keys: Array, i: int, c: int) -> Vector3:
	var flow: float = keys[i][3]
	if flow <= 0.0 or keys.size() < 2:
		return Vector3.ZERO
	var a: Array = keys[maxi(i - 1, 0)]
	var b: Array = keys[mini(i + 1, keys.size() - 1)]
	return ((b[c] as Vector3) - (a[c] as Vector3)) / maxf(float(b[0]) - float(a[0]), 0.0001) * flow
