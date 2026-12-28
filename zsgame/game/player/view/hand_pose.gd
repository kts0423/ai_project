## 손 하나의 모양: 손목의 자리와 방향, 손가락 마디 각도, 그 자세로 구운 그늘.
## 손 좌표: 원점 = 손목, +X = 손등, +Y = 엄지 쪽, +Z = 팔꿈치 쪽. 왼손은 좌우를 뒤집은 세상에서 오른손처럼 적는다.
class_name HandPose
extends RefCounted

const FILE := "res://data/grips.json"
const JOINTS := 5  # 손가락마다 [벌림, 굽힘 셋, 돌림]
const MIRROR := Vector3(-1, 1, 1)
## 힘을 뺄 때 손가락이 풀리는 정도(도, 새끼 쪽일수록 크게)와 꽉 쥘 때 더 굽는 정도
const LOOSE := [0.0, 0.25, 0.5, 0.9, 1.2]
const LOOSEN := Vector3(5, 9, 6)
const SQUEEZE := Vector3(1.5, 2, 2)

static var _cfg: Dictionary = {}
static var _cache: Dictionary = {}

var place := Transform3D.IDENTITY
var fingers := PackedFloat32Array()  ## 라디안. 엄지·검지·중지·약지·새끼 차례
var shade := Vector3(-1, -1, 0)  ## 구운 그늘: 칸, 옮겨 가는 칸, 옮겨 간 정도


## item을 쥔 손(hand = right·left·magazine·knob …). item이 ""이면 맨손. 적힌 것이 없으면 null.
static func of(item: String, hand: String) -> HandPose:
	var key := item + "/" + hand
	if not _cache.has(key):
		var d: Dictionary = data().get(item if not item.is_empty() else "bare", {}).get(hand, {})
		_cache[key] = _read(d) if not d.is_empty() else null
	return _cache[key]


static func data() -> Dictionary:
	if _cfg.is_empty():
		_cfg = JSON.parse_string(FileAccess.get_file_as_string(FILE))
	return _cfg


static func _read(d: Dictionary) -> HandPose:
	var p := HandPose.new()
	var t: Array = d["turn"]
	var a: Array = d["at"]
	p.place = Transform3D(Basis(Quaternion(t[0], t[1], t[2], t[3]).normalized()), Vector3(a[0], a[1], a[2]))
	for f: Array in d["fingers"]:
		for v: float in f:
			p.fingers.append(deg_to_rad(v))
	p.shade = Vector3(d.get("shade", -1), d.get("shade", -1), 0)
	return p


## 물건(held: 카메라 기준)을 쥔 자리로 옮긴 손.
func on(held: Transform3D, left := false) -> HandPose:
	return at((flipped(held) if left else held) * place)


func at(where: Transform3D) -> HandPose:
	var p := HandPose.new()
	p.place = where
	p.fingers = fingers
	p.shade = shade
	return p


## 막대(원점을 지나는 +Y축)를 쥔 모양을 다른 막대의 p에 옮긴다. up = 엄지 쪽, 막대를 축으로 도는 각은 아래팔이 elbow를 향하게.
func around(p: Vector3, up: Vector3, elbow: Vector3) -> HandPose:
	var y := up.normalized()
	var z := elbow - p
	z = (z - y * z.dot(y)).normalized()
	return at(Transform3D(Basis(y.cross(z), y, z), p) * place)


## to로 k만큼 옮겨 간 손.
func mix(to: HandPose, k: float) -> HandPose:
	if k <= 0.0:
		return self
	if k >= 1.0:
		return to
	var p := HandPose.new()
	p.place = Transform3D(Basis(Quaternion(place.basis).slerp(Quaternion(to.place.basis), k)), place.origin.lerp(to.place.origin, k))
	p.fingers.resize(fingers.size())
	for i in fingers.size():
		p.fingers[i] = lerpf(fingers[i], to.fingers[i], k)
	p.shade = Vector3(shade.x, to.shade.x, k)
	return p


## 손아귀의 힘: 음수면 새끼손가락부터 헐거워지고, 양수면 더 꽉 쥔다.
func gripped(power: float) -> HandPose:
	if absf(power) < 0.005:
		return self
	var p := at(place)
	p.fingers = fingers.duplicate()
	for f in range(1, 5):
		var by := SQUEEZE * power if power > 0.0 else LOOSEN * float(LOOSE[f]) * power
		for k in 3:
			p.fingers[f * JOINTS + 1 + k] += deg_to_rad(by[k])
	return p


## 손가락 하나를 더 굽히거나 편다(도). 방아쇠를 당기는 검지 따위.
func bent(finger: int, by: Vector3) -> HandPose:
	var p := at(place)
	p.fingers = fingers.duplicate()
	for k in 3:
		p.fingers[finger * JOINTS + 1 + k] += deg_to_rad(by[k])
	return p


## 좌우를 뒤집은 세상에서 본 자세.
static func flipped(t: Transform3D) -> Transform3D:
	var b := t.basis
	return Transform3D(Basis(Vector3(b.x.x, -b.x.y, -b.x.z), Vector3(-b.y.x, b.y.y, b.y.z), Vector3(-b.z.x, b.z.y, b.z.z)), t.origin * MIRROR)
