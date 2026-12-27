## 남이 모는 탈것의 모습들을 부드럽게 잇는다. 하는 일은 PoseTrack과 같고 기울기와 조종까지 잇는다.
class_name RideTrack
extends RefCounted

const DELAY := 0.13
const COAST := 0.15  ## 새 소식이 없을 때 가던 대로 더 가 보는 시간
const JUMP := 9.0
const KEEP := 24
const LULL := 0.3  ## 서 있는 것은 알리지 않으므로, 이보다 뜸하다 오면 방금 움직이기 시작한 것

var _list: Array = []  # [보낸 시각(초), RidePose]
var _offset := INF
var _offset_at := 0.0


func add(sent: float, pose: RidePose, now: float) -> void:
	if not _list.is_empty() and sent < float(_list[-1][0]) + 0.004:
		return
	if _offset != INF:
		_offset += (now - _offset_at) * PoseTrack.FORGET
	_offset = minf(_offset, now - sent)
	_offset_at = now
	if not _list.is_empty() and sent - float(_list[-1][0]) > LULL:
		_list.append([sent - 0.05, _list[-1][1]])
	_list.append([sent, pose])
	while _list.size() > KEEP:
		_list.pop_front()


func is_empty() -> bool:
	return _list.is_empty()


func clear() -> void:
	_list.clear()


func latest() -> RidePose:
	return _list[-1][1] if not _list.is_empty() else null


## 마지막 소식을 보낸 때(보낸 컴퓨터의 시각, 초).
func last_sent() -> float:
	return float(_list[-1][0]) if not _list.is_empty() else -INF


## 다 보여 주었는가: 마지막 모습까지 지나갔다.
func is_over(now: float) -> bool:
	return _list.is_empty() or now - _offset - DELAY > float(_list[-1][0]) + COAST


## 지금(now) 보여 줄 모습. 소식이 없으면 null.
func at(now: float) -> RidePose:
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
	var a: RidePose = _list[i][1]
	var b: RidePose = _list[i + 1][1]
	if a.at.distance_to(b.at) > JUMP:
		return b
	var k := (t - float(_list[i][0])) / maxf(0.001, float(_list[i + 1][0]) - float(_list[i][0]))
	var near := minf(k, 1.0)
	var out := RidePose.new()
	out.id = b.id
	out.at = a.at.lerp(b.at, k)
	out.turn = a.turn.slerp(b.turn, near)
	out.v = lerpf(a.v, b.v, near)
	out.steer = lerpf(a.steer, b.steer, near)
	out.throttle = b.throttle
	out.flags = b.flags
	out.jumps = b.jumps
	return out
