## 띄엄띄엄 오는 모습들을 부드럽게 잇는다: 조금(DELAY) 지난 때를 보여 주어, 늦거나 빠진 묶음이 있어도 앞뒤 사이를 채운다.
## 시각은 보낸 컴퓨터의 것이다. 오는 데 걸린 시간이 들쭉날쭉해도 가장 빨리 온 것을 기준으로 맞춘다.
class_name PoseTrack
extends RefCounted

const DELAY := 0.13
const COAST := 0.12  ## 새 소식이 없을 때 가던 대로 더 가 보는 시간
const JUMP := 6.0  ## 두 소식 사이가 이만큼(m) 넘게 벌어지면 순간이동으로 보고 잇지 않는다
const KEEP := 24
const FORGET := 0.02  ## 시계 차이의 기준을 1초에 이만큼(초) 늦춘다: 길이 바뀌어 늘 늦어졌을 때 따라가게

var _list: Array = []  # [보낸 시각(초), PersonPose]
var _offset := INF  # 받은 시각 - 보낸 시각의 가장 작은 값
var _offset_at := 0.0


func add(sent: float, pose: PersonPose, now: float) -> void:
	if not _list.is_empty() and sent < float(_list[-1][0]) + 0.004:  # 순서가 뒤바뀌었거나 같은 소식을 다시 받음
		return
	var gap := now - sent
	if _offset != INF:
		_offset += (now - _offset_at) * FORGET
	_offset = minf(_offset, gap)
	_offset_at = now
	_list.append([sent, pose])
	if _list.size() > KEEP:
		_list.pop_front()


func is_empty() -> bool:
	return _list.is_empty()


func latest() -> PersonPose:
	return _list[-1][1] if not _list.is_empty() else null


## 마지막 소식의 나이(초).
func age(now: float) -> float:
	return now - _offset - float(_list[-1][0]) if not _list.is_empty() else INF


## 지금(now) 보여 줄 모습. 아직 아무 소식도 없으면 null.
func at(now: float) -> PersonPose:
	if _list.is_empty():
		return null
	var t := now - _offset - DELAY
	if _list.size() == 1 or t <= float(_list[0][0]):
		return _list[0][1]
	var i := _list.size() - 1
	while i > 0 and float(_list[i][0]) > t:
		i -= 1
	if i == _list.size() - 1:
		i -= 1
		t = minf(t, float(_list[i + 1][0]) + COAST)
	var a: PersonPose = _list[i][1]
	var b: PersonPose = _list[i + 1][1]
	var k := (t - float(_list[i][0])) / maxf(0.001, float(_list[i + 1][0]) - float(_list[i][0]))
	var out := PersonPose.new()
	out.flags = b.flags
	out.held = b.held
	out.act = b.act
	out.base = b.base
	out.lying = b.lying
	if a.base != b.base or a.lying != b.lying or a.at.distance_to(b.at) > JUMP:
		out.at = b.at
		out.yaw = b.yaw
		out.pitch = b.pitch
		return out
	if b.has(PersonPose.DEAD) or b.has(PersonPose.SEATED):
		k = minf(k, 1.0)
	out.at = a.at.lerp(b.at, k)
	out.yaw = lerp_angle(a.yaw, b.yaw, minf(k, 1.0))
	out.pitch = lerpf(a.pitch, b.pitch, minf(k, 1.0))
	return out
